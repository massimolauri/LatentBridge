"""
Training loop for the Latent Bridge system.

Trains ONLY the bridge's W_sync matrices, keeping the base model frozen.
Supports:
  - HotpotQA from HuggingFace (multi-hop QA)
  - Custom JSON datasets
  - Synthetic dataset for testing
  - Logging with diagnostic bridge metrics
  - Periodic checkpoints
  - Gradient clipping for bfloat16 stability

JSON dataset format:
[
    {
        "prompt_A": "Text that Agent A sees",
        "prompt_B": "Text that Agent B sees",
        "target": "Expected answer"
    },
    ...
]
"""

print("[DEBUG-TRAIN] Importing datasets...")
import datasets  # FIX: Initialize pyarrow before torch to avoid segfaults on Windows
print("[DEBUG-TRAIN] Importing json/time...")
import json
import time
print("[DEBUG-TRAIN] Importing torch...")
import torch
import torch.nn.functional as F
import torch.optim as optim
print("[DEBUG-TRAIN] Importing pathlib and transformers...")
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

print("[DEBUG-TRAIN] Importing config, bridge, data_loader...")
from config import BridgeConfig
from bridge import LatentBridge
from data_loader import load_data, preview_dataset
print("[DEBUG-TRAIN] Imports complete!")



# ============================================================
# Batch Preparation
# ============================================================

def format_prompt(text: str, tokenizer, system_prompt: str = "") -> str:
    """
    Formats the prompt with the chat template if available.

    Args:
        text: User message content
        tokenizer: Tokenizer with chat_template
        system_prompt: System prompt (agent identity/role)
            Ex: "You are an expert Python coder."
    """
    if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": text})
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return text


def prepare_batch(
    sample: dict,
    tokenizer,
    max_seq_len: int,
    device: str,
    role_A: str = "",
    role_B: str = "",
) -> dict:
    """
    Prepares a single sample for the forward pass using Teacher Forcing.

    Concatenates the prompt and the expected target for Agent A, creating `labels` 
    where the prompt is masked with -100 so that the loss is only calculated 
    on the generated answer.
    """
    text_A = format_prompt(sample["prompt_A"], tokenizer, system_prompt=role_A)
    text_B = format_prompt(sample["prompt_B"], tokenizer, system_prompt=role_B)
    
    full_text_A = text_A + sample["target"]

    # Tokenize the full text for A (Prompt + Target)
    tok_A_full = tokenizer(
        full_text_A,
        return_tensors="pt",
        padding=False,
        truncation=True,
        max_length=max_seq_len,
    )
    
    # Tokenize only the prompt to find the length to mask
    tok_A_prompt = tokenizer(
        text_A,
        return_tensors="pt",
        padding=False,
        truncation=True,
        max_length=max_seq_len,
    )
    prompt_len = tok_A_prompt.input_ids.shape[1]
    
    # Create the labels (Copy of input_ids_A, with -100 instead of the prompt)
    labels = tok_A_full.input_ids.clone()
    labels[0, :prompt_len] = -100

    # Tokenize agent B's prompt
    tok_B = tokenizer(
        text_B,
        return_tensors="pt",
        padding=False,
        truncation=True,
        max_length=max_seq_len,
    )

    input_ids_A = tok_A_full.input_ids.to(device)
    mask_A = tok_A_full.attention_mask.to(device)
    labels = labels.to(device)
    
    input_ids_B = tok_B.input_ids.to(device)
    mask_B = tok_B.attention_mask.to(device)

    return {
        "input_ids_A": input_ids_A,
        "attention_mask_A": mask_A,
        "input_ids_B": input_ids_B,
        "attention_mask_B": mask_B,
        "labels": labels,
    }


# ============================================================
# Loss Calculation (The Judge)
# ============================================================

def compute_loss(
    model_output,
    labels: torch.Tensor,
) -> torch.Tensor:
    """
    Computes the loss using Teacher Forcing on the entire answer.
    Shifts the logits to compute cross-entropy only where labels != -100.
    """
    logits = model_output.logits  # [batch, seq_len, vocab_size]
    
    # Shift logits and labels for next token prediction
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    
    # Prevent NaN if all labels are -100 (e.g. text truncated)
    if (shift_labels != -100).sum() == 0:
        return shift_logits.sum() * 0.0

    # Cast to float32: bfloat16 + vocab 248k = softmax overflow → NaN
    loss = F.cross_entropy(
        shift_logits.float().view(-1, shift_logits.size(-1)),
        shift_labels.view(-1)
    )
    return loss


# ============================================================
# Main Training Loop
# ============================================================

def train(config: BridgeConfig = None):
    """
    Full training loop for the Latent Bridge.

    Phases:
    1. Load base model and freeze it
    2. Create LatentBridge and attach it to the model
    3. Load/generate dataset
    4. Train W_sync with backpropagation through the bridge
    5. Save checkpoints periodically
    """
    if config is None:
        config = BridgeConfig()

    # ── 1. Base Model (Frozen) ──
    print(f"[Train] Loading {config.model_name} in {config.dtype}...")
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    dtype = dtype_map.get(config.dtype, torch.bfloat16)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        dtype=dtype,
    ).to(config.device)

    # Freeze ENTIRE base model
    for param in model.parameters():
        param.requires_grad = False
    model.eval()  # Disable dropout etc.

    # ── 2. Latent Bridge ──
    hidden_dim = model.config.hidden_size
    if getattr(config, "resume", None):
        print(f"[Train] Resuming training from checkpoint: {config.resume}")
        bridge = LatentBridge.load(config.resume, dtype=dtype)
    else:
        bridge = LatentBridge(
            hidden_dim=hidden_dim,
            target_layers=config.target_layers,
            mode=config.mode,
            bridge_type=config.bridge_type,
            dtype=dtype,
        )
    bridge.to(config.device)
    bridge.attach(model)

    print(f"\n{bridge}\n")

    # ── 3. Dataset ──
    source = config.dataset_path if config.dataset_path else "reasoning_dataset.json"
    dataset = load_data(
        source=source,
        role_A=config.role_A,
        role_B=config.role_B,
    )
    preview_dataset(dataset, n=2)

    # ── 4. Optimizer (ONLY bridge parameters) ──
    optimizer = optim.AdamW(bridge.parameters(), lr=config.lr)

    # Learning rate scheduler with linear warmup
    def lr_lambda(step):
        if step < config.warmup_steps:
            return step / max(1, config.warmup_steps)
        return 1.0
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ── 5. Training Loop ──
    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    total_loss = 0.0
    start_time = time.time()

    print("=" * 60)
    print("  LATENT BRIDGE TRAINING")
    print("=" * 60)

    accumulation_steps = 8
    optimizer.zero_grad()

    for epoch in range(config.num_epochs):
        print(f"\n--- Epoch {epoch + 1}/{config.num_epochs} ---")

        for i, sample in enumerate(dataset):
            # Prepare batch (A and B stacked)
            batch = prepare_batch(
                sample, tokenizer, config.max_seq_len, config.device,
                role_A=config.role_A, role_B=config.role_B,
            )

            # Phase 1: Forward Agent B (no bridge modifications)
            bridge.clear_context()
            outputs_B = model(
                input_ids=batch["input_ids_B"],
                attention_mask=batch["attention_mask_B"],
                output_hidden_states=True
            )
            # Save the context computed by B
            bridge.set_context(outputs_B.hidden_states)

            # Phase 2: Forward Agent A (bridge injects context)
            outputs_A = model(
                input_ids=batch["input_ids_A"],
                attention_mask=batch["attention_mask_A"],
            )

            # Calculate loss and scale for accumulation (only on A)
            loss = compute_loss(outputs_A, batch["labels"])
            scaled_loss = loss / accumulation_steps
            scaled_loss.backward()

            total_loss += loss.item()

            # Execute step only every N batches
            if (i + 1) % accumulation_steps == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    bridge.parameters(), config.max_grad_norm
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % config.log_every == 0:
                    avg_loss = total_loss / (config.log_every * accumulation_steps)
                    elapsed = time.time() - start_time
                    lr_current = scheduler.get_last_lr()[0]

                    diag = bridge.diagnostics()
                    diag_str = " | ".join(
                        f"L{k.split('_')[1]}: W_ab={v['W_ab_norm']:.4f}"
                        + (f", W_ba={v['W_ba_norm']:.4f}" if 'W_ba_norm' in v else "")
                        for k, v in diag.items()
                    )

                    print(
                        f"  Step {global_step:5d} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"Grad: {grad_norm:.4f} | "
                        f"LR: {lr_current:.2e} | "
                        f"{diag_str} | "
                        f"Time: {elapsed:.1f}s"
                    )
                    total_loss = 0.0

                # ── Checkpoint ──
                if global_step % config.checkpoint_every == 0:
                    ckpt_path = checkpoint_dir / f"bridge_step_{global_step}.pt"
                    bridge.save(str(ckpt_path))

                # ── Max steps ──
                if config.max_steps > 0 and global_step >= config.max_steps:
                    print(f"\n  Reached max_steps={config.max_steps}, stopping.")
                    break

        # Check again after inner for
        if config.max_steps > 0 and global_step >= config.max_steps:
            break

    # ── Final Save ──
    final_path = checkpoint_dir / "bridge_final.pt"
    bridge.save(str(final_path))

    # Cleanup
    bridge.detach()

    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"  TRAINING COMPLETED")
    print(f"  Total steps: {global_step}")
    print(f"  Total time: {elapsed:.1f}s")
    print(f"  Final checkpoint: {final_path}")
    print(f"{'=' * 60}")

    return bridge


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    import argparse
    from config import CONFIGS

    _defaults = BridgeConfig()

    parser = argparse.ArgumentParser(description="Train the Latent Bridge")
    parser.add_argument("--preset", choices=list(CONFIGS.keys()), help="Predefined config (1.5B, 4B)")
    parser.add_argument("--model", default=None, help="Base model")
    parser.add_argument("--source", default="reasoning_dataset.json", help="Path to JSON dataset")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit dataset samples")
    parser.add_argument("--role-a", default="", help="Agent A role")
    parser.add_argument("--role-b", default="", help="Agent B role")
    parser.add_argument("--layers", nargs="+", type=int, default=None, help="Target layers")
    parser.add_argument("--mode", default=None, choices=["bidirectional", "A_from_B"])
    parser.add_argument("--bridge-type", default=None, choices=["linear", "mlp"])
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--resume", default=None, help="Path to checkpoint (.pt) to resume training from")
    args = parser.parse_args()

    # Start from preset or defaults
    if args.preset:
        cfg = CONFIGS[args.preset]
        print(f"\n  Using preset: {args.preset}")
    else:
        cfg = BridgeConfig()

    # CLI arguments override
    if args.model:
        cfg.model_name = args.model
    cfg.dataset_path = args.source
    if args.layers:
        cfg.target_layers = args.layers
    if args.mode:
        cfg.mode = args.mode
    if args.bridge_type:
        cfg.bridge_type = args.bridge_type
    if args.lr:
        cfg.lr = args.lr
    if args.epochs:
        cfg.num_epochs = args.epochs
    if args.max_steps:
        cfg.max_steps = args.max_steps
    if args.checkpoint_dir:
        cfg.checkpoint_dir = args.checkpoint_dir
    if args.role_a:
        cfg.role_A = args.role_a
    if args.role_b:
        cfg.role_B = args.role_b
    if args.resume:
        cfg.resume = args.resume

    train(cfg)

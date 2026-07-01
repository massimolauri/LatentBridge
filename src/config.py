"""
Latent Bridge system configuration.
All hyperparameters are centralized in this dataclass.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class BridgeConfig:
    """Configuration for the latent communication bridge between agents."""

    # --- Base Model ---
    model_name: str = "Qwen/Qwen3.5-4B"
    checkpoint_path: str = "checkpoints/bridge_step_4000.pt"
    dtype: str = "bfloat16"  # "float16" or "bfloat16"
    device: str = "cuda"
    quantization: str = "none" # "none", "8bit", "4bit"

    # --- Bridge Architecture ---
    # Network layers where communication hooks will be installed.
    # For 1.5B (28 layers): [10, 14, 18]
    # For 4B (36 layers):   [11, 19, 27]
    target_layers: List[int] = field(default_factory=lambda: [11, 19, 27])

    # Bridge type: "linear" (single matrix) or "mlp" (2 layers with GELU)
    bridge_type: str = "mlp"

    # Communication mode:
    #   "bidirectional" — A↔B, both influence each other (no loop)
    #   "A_from_B"      — only A receives from B
    mode: str = "A_from_B"

    # --- Training ---
    lr: float = 5e-4
    max_grad_norm: float = 1.0
    num_epochs: int = 3
    log_every: int = 10           # Log every N steps
    checkpoint_every: int = 100   # Save checkpoint every N steps
    warmup_steps: int = 50        # Warmup steps for learning rate
    max_steps: int = 5000         # Stop after N steps (0 = no limit)

    # --- Dataset ---
    # Data source: path to JSON file
    dataset_path: str = "reasoning_dataset.json"
    max_seq_len: int = 256        # Maximum sequence length (padding/truncation)

    # --- Agent Identities ---
    role_A: str = ""  # e.g. "You are a logical analyst."
    role_B: str = ""  # e.g. "You are a data expert."

    # --- Checkpoints ---
    checkpoint_dir: str = "checkpoints"


# ════════════════════════════════════════════════════
# Predefined Configurations
# ════════════════════════════════════════════════════

CONFIGS = {
    "1.5B": BridgeConfig(
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        target_layers=[10, 14, 18],
        max_seq_len=1024,
    ),
    "4B": BridgeConfig(
        model_name="Qwen/Qwen3.5-4B",
        target_layers=[11, 19, 27],
        max_seq_len=1024,
        max_steps=10000,
        lr=3e-5,
        checkpoint_every=1000,
    ),
}

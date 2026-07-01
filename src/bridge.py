"""
LatentBridge — Neural communication bridge between agents.

Implements a unidirectional latent space fusion for an LLM,
allowing Agent A to receive the "thoughts" of Agent B directly
into its hidden states, bypassing the need for textual output.

Architecture (for each target layer):

    ┌─────────────────────────────────────────┐
    │             Layer N (hook)              │
    │                                         │
    │   H_A ──────┬───────────────► H_A'      │
    │             │    W_ab(H_B)    ↑         │
    │             │       │         │ (+)     │
    │   H_B ─────┼───────┘         │         │
    │             │   Gate          │         │
    │             └─────────────────┘         │
    │                                         │
    │   NOTE: W_ab reads the original         │
    │   pre-fusion states. Zero loops.        │
    └─────────────────────────────────────────┘
"""

import torch
import torch.nn as nn
from pathlib import Path


class LatentBridge(nn.Module):
    """
    Latent communication bridge between two agents sharing
    the same base model (LLM).

    The bridge intercepts hidden states at specific layers and fuses
    the "thoughts" of B into A via trainable projections,
    while the rest of the base model remains frozen.

    Supports two architectures:
      - "linear": single linear matrix (fast, less expressive)
      - "mlp": 2-layer MLP with GELU (more expressive, transfers exact facts)

    Args:
        hidden_dim: Latent space dimension of the base model
        target_layers: List of layer indices where hooks will be attached
        bridge_type: "linear" or "mlp"
        dtype: Data type for the matrices
    """

    def __init__(
        self,
        hidden_dim: int,
        target_layers: list[int],
        bridge_type: str = "mlp",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.target_layers = sorted(target_layers)
        self.bridge_type = bridge_type
        self._hooks = []
        self._context_B = {}  # layer_idx -> B's contextual hidden state
        self._gen_scale = 1.0
        self._decay_rate = 1.0

        # --- Synchronization Projections ---
        # W_ab: translates B's thoughts into A's latent space
        self.W_ab = nn.ModuleDict()
        for layer_idx in self.target_layers:
            self.W_ab[str(layer_idx)] = self._make_projection(hidden_dim)

        # Gate: dynamically controls how much of B's information to inject,
        # conditioned on the states of both agents.
        self.gate = nn.ModuleDict()
        for layer_idx in self.target_layers:
            self.gate[str(layer_idx)] = self._make_gate(hidden_dim)

        # Convert to specified dtype
        self.to(dtype=dtype)

    def _make_projection(self, dim: int) -> nn.Module:
        """
        Creates a projection module.
        - linear: single linear matrix (initialized to zero)
        - mlp: 2-layer MLP with bottleneck and GELU
        """
        if self.bridge_type == "linear":
            w = nn.Linear(dim, dim, bias=False)
            nn.init.zeros_(w.weight)
            return w
        else:  # mlp
            bottleneck = dim // 2  # Bottleneck: compresses and expands
            mlp = nn.Sequential(
                nn.Linear(dim, bottleneck, bias=False),
                nn.GELU(),
                nn.Linear(bottleneck, dim, bias=False),
            )
            # Initialize the last layer to zero: starts as identity mapping
            nn.init.zeros_(mlp[2].weight)
            return mlp

    def _make_gate(self, dim: int) -> nn.Module:
        """
        Creates a trainable gate to control the injection.
        gate = σ(proj_a(H_A) + proj_b(B_ctx))
        Initialized to ~open (bias=2 → sigmoid≈0.88) to not alter
        the initial behavior too drastically.
        """
        proj_a = nn.Linear(dim, dim, bias=False)
        proj_b = nn.Linear(dim, dim, bias=True)
        nn.init.zeros_(proj_a.weight)
        nn.init.zeros_(proj_b.weight)
        nn.init.constant_(proj_b.bias, 2.0)  # sigmoid(2) ≈ 0.88
        return nn.ModuleList([proj_a, proj_b])

    def set_context(self, hidden_states: tuple):
        """
        Saves Agent B's context (the last token) for the target layers.
        To be called after B's forward pass.
        """
        self._context_B.clear()
        # hidden_states is a tuple: (layer_0_out, layer_1_out, ...)
        # For Llama/Qwen, len(hidden_states) = num_layers + 1 (including embeddings)
        self._precomputed_B = {}
        for layer_idx in self.target_layers:
            # Output of layer N is at index N+1 (since index 0 is embeddings)
            idx_b = layer_idx + 1
            if idx_b < len(hidden_states):
                # Extract only the last token: shape [batch, 1, hidden_dim]
                H_B = hidden_states[idx_b]
                if isinstance(H_B, tuple):
                    H_B = H_B[0]
                B_ctx = H_B[:, -1:, :].detach()
                self._context_B[layer_idx] = B_ctx
                
                # Precompute static projections to save microseconds during generation
                try:
                    dev = next(self.W_ab[str(layer_idx)].parameters()).device
                    B_ctx_dev = B_ctx.to(dev)
                    w_ab_b = self.W_ab[str(layer_idx)](B_ctx_dev)
                    gate_b = self.gate[str(layer_idx)][1](B_ctx_dev).to(torch.float32)
                    self._precomputed_B[layer_idx] = (w_ab_b, gate_b)
                except Exception:
                    pass

    def clear_context(self):
        """Clears the saved context."""
        self._context_B.clear()

    def _create_hook(self, layer_idx: int):
        """
        Creates the hook function for a specific layer.
        Injects B's context (if present) into A's states,
        modulated by a trainable gate conditioned on both contexts.
        """
        w_ab = self.W_ab[str(layer_idx)]
        gate_mod = self.gate[str(layer_idx)]

        def hook_fn(module, input_args, output):
            if isinstance(output, torch.Tensor):
                hidden_states = output
                is_raw_tensor = True
            elif isinstance(output, tuple):
                hidden_states = output[0]
                is_raw_tensor = False
            else:
                hidden_states = output[0]
                is_raw_tensor = False

            if layer_idx in self._context_B:
                decay = self._gen_scale
                if decay < 0.01:
                    return output

                H_A_new = hidden_states.clone()
                
                # Use precomputed B projections if available for extreme speed
                if hasattr(self, "_precomputed_B") and layer_idx in self._precomputed_B:
                    w_ab_b, gate_b = self._precomputed_B[layer_idx]
                    # Ensure device match for multi-gpu
                    if w_ab_b.device != hidden_states.device:
                        w_ab_b = w_ab_b.to(hidden_states.device)
                        gate_b = gate_b.to(hidden_states.device)
                else:
                    B_ctx = self._context_B[layer_idx].to(hidden_states.device)
                    w_ab_b = w_ab(B_ctx)
                    gate_b = gate_mod[1](B_ctx).to(torch.float32)
                
                # Dynamic gate calculation
                gate_logits = gate_mod[0](hidden_states).to(torch.float32) + gate_b
                gate = torch.sigmoid(gate_logits).to(hidden_states.dtype)
                
                injection = gate * w_ab_b * decay
                H_A_new = H_A_new + injection

                if is_raw_tensor:
                    return H_A_new
                else:
                    return (H_A_new,) + output[1:]

            return output

        return hook_fn

    def enable_generation_mode(self, decay_rate: float = 0.85):
        """Activates temporal decay for token-by-token generation."""
        self._gen_scale = 1.0
        self._decay_rate = decay_rate

    def step_generation(self):
        """Must be called after each generated token to decay the bridge injection."""
        self._gen_scale *= self._decay_rate

    def disable_generation_mode(self):
        """Clears context and resets the generation decay."""
        self.clear_context()
        self._gen_scale = 1.0

    def attach(self, model):
        """
        Installs the communication hooks on the model.

        Args:
            model: The HuggingFace model (e.g. AutoModelForCausalLM)
        """
        # Remove any existing hooks
        self.detach()

        for layer_idx in self.target_layers:
            layer = model.model.layers[layer_idx]
            
            # Support multi-GPU (device_map="auto"): move bridge modules to the layer's specific device
            try:
                layer_device = next(layer.parameters()).device
                self.W_ab[str(layer_idx)].to(layer_device)
                self.gate[str(layer_idx)].to(layer_device)
            except StopIteration:
                pass

            hook = layer.register_forward_hook(
                self._create_hook(layer_idx)
            )
            self._hooks.append(hook)

        layer_str = ", ".join(str(l) for l in self.target_layers)
        n_params = sum(p.numel() for p in self.parameters())
        print(f"[LatentBridge] Bridge installed at layers [{layer_str}] "
              f"| Trainable parameters: {n_params:,}")

    def detach(self):
        """Removes all hooks from the model."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def save(self, path: str):
        """Saves ONLY the bridge weights (not the entire base model)."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.state_dict(),
            "config": {
                "hidden_dim": self.hidden_dim,
                "target_layers": self.target_layers,
                "bridge_type": self.bridge_type,
            }
        }, save_path)
        print(f"[LatentBridge] Weights saved to {save_path}")

    @classmethod
    def load(cls, path: str, dtype: torch.dtype = torch.bfloat16):
        """
        Loads a bridge from a checkpoint.

        Returns:
            LatentBridge with loaded weights
        """
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        bridge = cls(
            hidden_dim=config["hidden_dim"],
            target_layers=config["target_layers"],
            bridge_type=config.get("bridge_type", "linear"),
            dtype=dtype,
        )
        missing, unexpected = bridge.load_state_dict(checkpoint["state_dict"], strict=False)
        if missing:
            print(f"[LatentBridge] Gate initialized from scratch ({len(missing)} new keys)")
        print(f"[LatentBridge] Weights loaded from {path} (type={bridge.bridge_type})")
        return bridge

    def diagnostics(self) -> dict:
        """
        Returns diagnostic metrics on the bridge's weights and gradients.
        Useful during training to monitor what it is learning.
        """
        def _get_norm(module):
            """Computes total parameter norm for a module."""
            total = 0.0
            for p in module.parameters():
                total += p.data.norm().item() ** 2
            return total ** 0.5

        info = {}
        for layer_idx in self.target_layers:
            key = str(layer_idx)
            w_ab = self.W_ab[key]

            gate = self.gate[key]
            # Average gate activation (how "open" it is)
            gate_bias = gate[1].bias.data
            gate_openness = torch.sigmoid(gate_bias).mean().item()

            layer_info = {
                "W_ab_norm": _get_norm(w_ab),
                "gate_openness": f"{gate_openness:.3f}",
            }

            info[f"layer_{layer_idx}"] = layer_info

        return info

    def __repr__(self):
        n_params = sum(p.numel() for p in self.parameters())
        return (
            f"LatentBridge(\n"
            f"  layers={self.target_layers},\n"
            f"  hidden_dim={self.hidden_dim},\n"
            f"  bridge_type='{self.bridge_type}',\n"
            f"  trainable_params={n_params:,}\n"
            f")"
        )

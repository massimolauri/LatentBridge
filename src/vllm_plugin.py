"""
LatentBridge vLLM Plugin

Provides the wrappers and utilities needed to run LatentBridge seamlessly 
inside the vLLM inference engine, handling tensor shape adaptations 
without modifying the original bridge.py codebase.
"""

import torch
from typing import List
from vllm import LLM
from bridge import LatentBridge

class VLLMBridgeDecayProcessor:
    """
    LogitsProcessor compatible with vLLM that advances the bridge decay 
    after each generated token.
    
    Usage:
        processor = VLLMBridgeDecayProcessor(bridge)
        sampling_params = SamplingParams(..., logits_processors=[processor])
    """
    def __init__(self, bridge: LatentBridge):
        self.bridge = bridge

    def __call__(self, prompt_tokens_ids: List[int], past_token_ids: List[int], logits: torch.Tensor) -> torch.Tensor:
        # Advance the decay parameter to simulate temporal decay
        self.bridge.step_generation()
        return logits

def attach_to_vllm(llm: LLM, bridge: LatentBridge):
    """
    Locates the underlying PyTorch model inside a vLLM worker and 
    attaches the LatentBridge communication hooks to it.
    
    Note: This assumes tensor_parallel_size=1 (a single worker).
    """
    # Navigate the vLLM tree to find the model runner
    worker = llm.llm_engine.model_executor.driver_worker
    vllm_model = worker.model_runner.model
    
    # If it is a multimodal model (e.g. Qwen3.5, LLaVA), vLLM wraps 
    # the textual part in .language_model
    if hasattr(vllm_model, "language_model"):
        vllm_model = vllm_model.language_model
        
    # The bridge.attach function leverages model.model.layers, 
    # which fortunately maps exactly to the vLLM textual architecture.
    bridge.attach(vllm_model)

def prepare_context_for_vllm(bridge: LatentBridge):
    """
    vLLM uses flattened 2D tensors [num_tokens, hidden_dim] during generation,
    while HuggingFace outputs 3D tensors [batch, seq_len, hidden_dim].
    
    This function removes the extra batch dimension from the captured context
    so that when LatentBridge adds the context to the hidden states, PyTorch 
    broadcasting perfectly maintains the 2D shape without crashing vLLM.
    
    Must be called AFTER bridge.set_context(...) and BEFORE generation.
    """
    for layer_idx, ctx in list(bridge._context_B.items()):
        if ctx.dim() == 3 and ctx.shape[0] == 1:
            bridge._context_B[layer_idx] = ctx.squeeze(0)
    
    # Fix also the precomputed matrices if available
    if hasattr(bridge, "_precomputed_B"):
        for layer_idx, (w_ab_b, gate_b) in list(bridge._precomputed_B.items()):
            if w_ab_b.dim() == 3 and w_ab_b.shape[0] == 1:
                bridge._precomputed_B[layer_idx] = (w_ab_b.squeeze(0), gate_b.squeeze(0))

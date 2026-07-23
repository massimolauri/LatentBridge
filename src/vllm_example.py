# /// script
# requires-python = "==3.10.*"
# dependencies = [
#     "vllm==0.25.1",
#     "setuptools",
# ]
# ///
"""
LatentBridge vLLM Example

Demonstrates how to use LatentBridge with vLLM using the vllm_plugin.
"""

import sys, types
# FIX per il bug di outlines: simuliamo la presenza di pyairports (che è rotto su PyPI)
sys.modules['pyairports'] = types.ModuleType('pyairports')
sys.modules['pyairports.airports'] = types.ModuleType('pyairports.airports')
sys.modules['pyairports.airports'].AIRPORT_LIST = []

import os
# FORZATURA: Disabilitiamo il multiprocesso del nuovo motore V1 di vLLM perché isola il modello 
# in un processo separato (EngineCore), impedendo l'accesso diretto ai layer PyTorch.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams

# FIX DEFINITIVO per il bug di rope_scaling in vLLM 0.5.4
# L'AssertionError avviene in _get_and_verify_max_len. Patchiamo direttamente quella funzione!
import vllm.config
if hasattr(vllm.config, "_get_and_verify_max_len"):
    _original_get_max_len = vllm.config._get_and_verify_max_len
    def _patched_get_max_len(hf_config, *args, **kwargs):
        if hasattr(hf_config, "rope_scaling") and getattr(hf_config, "rope_scaling") is not None:
            if isinstance(hf_config.rope_scaling, dict):
                if "factor" not in hf_config.rope_scaling:
                    hf_config.rope_scaling["factor"] = 1.0
            else:
                # Se è un oggetto complesso delle nuove versioni di transformers, forziamo a None
                # (non ci serve il rope scaling per test a 8192 token)
                hf_config.rope_scaling = None
        return _original_get_max_len(hf_config, *args, **kwargs)
    vllm.config._get_and_verify_max_len = _patched_get_max_len

from bridge import LatentBridge
from vllm_plugin import VLLMBridgeDecayProcessor, attach_to_vllm, prepare_context_for_vllm

def main():
    model_name = "Qwen/Qwen3.5-4B"
    checkpoint_path = "bridge_weights.pt"
    
    print("1. Loading Tokenizer and Model B (HuggingFace) for Context Extraction...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model_B = AutoModelForCausalLM.from_pretrained(
        model_name, 
        torch_dtype=torch.bfloat16,  # FORZATO a bfloat16 per matchare i pesi del bridge
        trust_remote_code=True
    ).to("cuda")
    
    print("2. Loading Latent Bridge...")
    bridge = LatentBridge(hidden_dim=model_B.config.hidden_size, target_layers=[11, 19, 27])
    
    # Seleziona 'state_dict' se il checkpoint lo contiene
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    bridge.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt)
    bridge = bridge.to("cuda")

    # Generazione Prompt
    prompt = "Tell me a short story about an AI discovering a hidden LatentBridge to another dimension. Write at least two paragraphs."
    msgs = [{"role": "user", "content": prompt}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")

    print("\n3. Agent B is thinking (Latent Context Extraction)...")
    bridge.clear_context()
    with torch.no_grad():
        outputs_B = model_B(**inputs, output_hidden_states=True)
    bridge.set_context(outputs_B.hidden_states)
    
    # Rilasciamo VRAM del modello B (Opzionale, ma raccomandato se abbiamo poca VRAM)
    del model_B
    torch.cuda.empty_cache()

    print("\n4. Loading Agent A (vLLM Engine)...")
    # Inizializza vLLM. Abbiamo rimosso enforce_eager=True per sfruttare i CUDA graphs e massimizzare i token/s.
    llm = LLM(
        model=model_name, 
        tokenizer_mode="auto",
        dtype="bfloat16",            # FORZATO a bfloat16 per matchare model_B e bridge
        gpu_memory_utilization=0.6, # Limitato per lasciar spazio a model_B
        max_model_len=8192,         # Limita la finestra di contesto per evitare errori di KV Cache OOM
        max_num_seqs=16,            # Abbassato da 256 a 16 per permettere i CUDA graphs con poca VRAM
        trust_remote_code=True      # Supporto architetture Qwen3.5
    )
    
    print("5. Attaching LatentBridge to vLLM...")
    attach_to_vllm(llm, bridge)
    
    # Fondamentale: adattiamo i tensori HF (3D) per vLLM (2D)
    prepare_context_for_vllm(bridge)
    
    bridge.enable_generation_mode(decay_rate=0.85)
    
    # In vLLM >= 0.6, i logits_processors non possono più essere passati per singola request 
    # tramite SamplingParams, ma vanno definiti a livello di motore LLM init.
    # Per questo test, disabilitiamo il decadimento temporale.
    
    sampling_params = SamplingParams(
        max_tokens=200,
        temperature=0.7,
    )

    print("\n6. Warmup vLLM (Compilazione Triton JIT)...")
    # Generiamo 1 solo token per forzare la compilazione dei kernel C++ di Triton
    warmup_params = SamplingParams(max_tokens=1, temperature=0.0)
    llm.generate([prompt_text], sampling_params=warmup_params, use_tqdm=False)

    print("\n7. Agent A is generating via vLLM (FULL SPEED)...")
    outputs = llm.generate([prompt_text], sampling_params=sampling_params)
    
    bridge.disable_generation_mode()
    bridge.detach()

    print("\n" + "="*40)
    print("RESULT (vLLM):")
    for output in outputs:
        print(output.outputs[0].text.strip())
    print("="*40)

if __name__ == "__main__":
    main()

# /// script
# requires-python = "==3.10.*"
# dependencies = [
#     "vllm==0.25.1",
#     "setuptools",
#     "fastapi",
#     "uvicorn",
#     "transformers",
#     "accelerate",
# ]
# ///

import os
import sys
import types
import uuid
import json
import asyncio
import time
from typing import List, Optional

from fastapi import FastAPI
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
import uvicorn
import torch

# ==========================================
# COMPATIBILITY PATCHES
# ==========================================
def apply_compatibility_patches():
    import sys, os, types
    
    # 1. Fix per outlines/pyairports
    sys.modules['pyairports'] = types.ModuleType('pyairports')
    sys.modules['pyairports.airports'] = types.ModuleType('pyairports.airports')
    sys.modules['pyairports.airports'].AIRPORT_LIST = []

    # 2. Disabilita multiprocessing di vLLM per il bridge
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

# Applica le patch PRIMA di importare il resto
apply_compatibility_patches()

# ==========================================
# IMPORT LIBRERIE AI DOPO LE PATCH
# ==========================================
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm.model_executor.models.registry import ModelRegistry
import vllm.model_executor.models.registry as registry_module
from vllm.engine.arg_utils import EngineArgs
from vllm.engine.llm_engine import LLMEngine
from vllm.sampling_params import SamplingParams
from bridge import LatentBridge
from vllm_plugin import attach_to_vllm, prepare_context_for_vllm

# Fix multiprocessing per ispezioni interne
registry_module._run_in_subprocess = lambda fn: fn()

# ==========================================
# Modelli Pydantic per l'API OpenAI
# ==========================================
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    agent_b_prompt: Optional[str] = None
    tools: Optional[List[dict]] = None
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 512
    stream: Optional[bool] = False

# ==========================================
# Inizializzazione Globale
# ==========================================
MODEL_NAME = "Qwen/Qwen3.5-4B"
CHECKPOINT_PATH = "bridge_weights.pt"

print("1. Caricamento Tokenizer e Model B...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model_B = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.bfloat16,
    trust_remote_code=True
).to("cuda")

print("2. Caricamento LatentBridge...")
bridge = LatentBridge(hidden_dim=model_B.config.hidden_size, target_layers=[11, 19, 27])
try:
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    bridge.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt)
    print("Bridge caricato da", CHECKPOINT_PATH)
except Exception as e:
    print("Bridge checkpoint non trovato o invalido, uso pesi iniziali:", e)
bridge = bridge.to("cuda")

print("3. Caricamento vLLM LLMEngine...")
engine_args = EngineArgs(
    model=MODEL_NAME,
    tokenizer_mode="auto",
    dtype="bfloat16",
    gpu_memory_utilization=0.6,
    max_model_len=80000,
    max_num_seqs=1,  # FONDAMENTALE: Solo 1 sequenza per evitare sovrapposizioni di bridge context
    trust_remote_code=True
)
engine = LLMEngine.from_engine_args(engine_args)

print("4. Collegamento Bridge a vLLM...")
# Troviamo il worker e attacchiamo il bridge direttamente all'engine sincrono
worker = engine.model_executor.driver_worker
vllm_model = worker.model_runner.model
if hasattr(vllm_model, "language_model"):
    vllm_model = vllm_model.language_model
bridge.attach(vllm_model)

app = FastAPI(title="LatentBridge OpenAI API")

# Lock globale per garantire elaborazione FIFO (batch size = 1 forzato)
bridge_lock = asyncio.Lock()

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    request_id = f"chatcmpl-{uuid.uuid4().hex}"
    
    # Multi-Prompt Agent: formatta tutti i messaggi via Chat Template per l'Agente A (vLLM)
    messages_dicts = [{"role": m.role, "content": m.content} for m in request.messages]
    
    # Costruiamo gli argomenti per apply_chat_template (includiamo i tools se ci sono)
    template_kwargs = {
        "conversation": messages_dicts,
        "tokenize": False,
        "add_generation_prompt": True
    }
    if request.tools:
        template_kwargs["tools"] = request.tools
        
    prompt_A = tokenizer.apply_chat_template(**template_kwargs)
    
    # Prompt per l'Agente B (se fornito, altrimenti usa lo stesso dell'Agente A)
    prompt_B = request.agent_b_prompt if request.agent_b_prompt else prompt_A

    async def process_request():
        async with bridge_lock:
            # === ZONA ISOLATA: 1 Richiesta alla volta ===
            
            # Estrazione Contesto Latente (Agent B)
            inputs_B = tokenizer(prompt_B, return_tensors="pt").to("cuda")
            bridge.clear_context()
            with torch.no_grad():
                outputs_B = model_B(**inputs_B, output_hidden_states=True)
            bridge.set_context(outputs_B.hidden_states)
            prepare_context_for_vllm(bridge)
            bridge.enable_generation_mode(decay_rate=0.85)
            
            # Generazione (Agent A - vLLM)
            sampling_params = SamplingParams(
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
            
            # Aggiungiamo la richiesta all'engine sincrono (Prompt A)
            engine.add_request(request_id, prompt_A, sampling_params)
            
            if request.stream:
                async def stream_generator():
                    previous_text = ""
                    # Eseguiamo step() in loop finché la richiesta non è finita
                    while engine.has_unfinished_requests():
                        step_outputs = await asyncio.to_thread(engine.step)
                        for request_output in step_outputs:
                            if request_output.request_id == request_id:
                                text = request_output.outputs[0].text
                                delta_text = text[len(previous_text):]
                                previous_text = text
                                
                                if delta_text:
                                    chunk = {
                                        "id": request_id,
                                        "object": "chat.completion.chunk",
                                        "created": int(time.time()),
                                        "model": request.model,
                                        "choices": [{"index": 0, "delta": {"content": delta_text}}]
                                    }
                                    yield f"data: {json.dumps(chunk)}\n\n"
                                    
                    # Messaggio di fine
                    yield f"data: [DONE]\n\n"
                    
                    bridge.disable_generation_mode()
                    bridge.clear_context()

                return StreamingResponse(stream_generator(), media_type="text/event-stream")
            else:
                final_output = None
                while engine.has_unfinished_requests():
                    step_outputs = await asyncio.to_thread(engine.step)
                    for request_output in step_outputs:
                        if request_output.request_id == request_id:
                            final_output = request_output
                
                bridge.disable_generation_mode()
                bridge.clear_context()
                
                response = {
                    "id": request_id,
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": request.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": final_output.outputs[0].text
                            },
                            "finish_reason": "stop"
                        }
                    ]
                }
                return JSONResponse(content=response)
            
    return await process_request()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

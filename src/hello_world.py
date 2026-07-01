import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList
from bridge import LatentBridge

class BridgeDecayProcessor(LogitsProcessor):
    def __init__(self, bridge):
        self.bridge = bridge

    def __call__(self, input_ids, scores):
        self.bridge.step_generation()
        return scores

def main():
    model_name = "Qwen/Qwen3.5-4B"
    checkpoint_path = "bridge_weights.pt"
    
    print("1. Loading Tokenizer and Model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, attn_implementation="sdpa"
    ).to("cuda")
    
    print("2. Loading Latent Bridge...")
    bridge = LatentBridge(hidden_dim=model.config.hidden_size, target_layers=[11, 19, 27])
    # Use 'state_dict' if the checkpoint is a dict with that key, else use the checkpoint itself
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    bridge.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt)
    bridge = bridge.to("cuda")

    # Simple Hello World Prompt
    prompt = "Please say exactly: 'Hello World, LatentBridge is working!'"
    msgs = [{"role": "user", "content": prompt}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")

    print("\n3. Agent B is thinking (Latent Context Extraction)...")
    bridge.clear_context()
    with torch.no_grad():
        outputs_B = model(**inputs, output_hidden_states=True)
    bridge.set_context(outputs_B.hidden_states)
    
    print("4. Agent A is speaking (Latent Generation)...")
    bridge.enable_generation_mode(decay_rate=0.85)
    bridge.attach(model)
    processors = LogitsProcessorList([BridgeDecayProcessor(bridge)])
    
    with torch.no_grad():
        out = model.generate(
            **inputs, 
            max_new_tokens=20, 
            do_sample=False, 
            logits_processor=processors,
            pad_token_id=tokenizer.eos_token_id
        )
    
    bridge.disable_generation_mode()
    bridge.detach()

    response = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    
    print("\n" + "="*40)
    print("RESULT:")
    print(response.strip())
    print("="*40)

if __name__ == "__main__":
    main()

# /// script
# requires-python = "==3.10.*"
# dependencies = [
#     "openai",
# ]
# ///

import sys
from openai import OpenAI

def main():
    # Initialize the OpenAI client pointing to our local FastAPI server
    client = OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="empty"  # API key is not required by our local server
    )

    print("Sending request to LatentBridge API Server...")
    
    print("=== LatentBridge: Architect & Coder CLI ===")
    print("In this system, the Architect (Agent B) extracts structural requirements into the latent space,")
    print("and the Coder (Agent A) writes the requested code in streaming.")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("\nYou (enter request): ")
        if user_input.strip().lower() in ["exit", "quit"]:
            break
            
        if not user_input.strip():
            continue

        # 1. Agent B (The Thinker) deeply analyzes the request in the background
        prompt_architetto = f"""You are an Expert Analyst. 
User request: "{user_input}"
Reason deeply about this request. Explore nuances, evaluate different options, and internally structure the best strategy to answer completely and accurately. 
Your deep reasoning will be passed to your colleague, who will formulate the final answer."""

        # 2. Agent A (The Responder) formulates the answer for the user
        messages_coder = [
            {
                "role": "system", 
                "content": "You are a clear and professional AI Assistant. You are receiving the deep reasoning and analysis of the Expert Analyst via latent space."
            },
            {
                "role": "user", 
                "content": f"User request: {user_input}\n\nBased on the deep analysis you just received from the Analyst, write the final, direct answer to the user."
            }
        ]

        try:
            response = client.chat.completions.create(
                model="qwen3.5-latent",
                messages=messages_coder,
                extra_body={
                    "agent_b_prompt": prompt_architetto
                },
                stream=True,         # Streaming to see the coder typing live!
                temperature=0.7,
                max_tokens=8096
            )
            
            print("\n[Coder/vLLM]: ", end="", flush=True)
            
            for chunk in response:
                if chunk.choices[0].delta.content is not None:
                    print(chunk.choices[0].delta.content, end="", flush=True)
                    
            print("\n" + "-"*50)
            
        except Exception as e:
            print(f"\nConnection error: {e}")
            print("Make sure you started the server with: uv run latent_api_server.py")
            break

if __name__ == "__main__":
    main()

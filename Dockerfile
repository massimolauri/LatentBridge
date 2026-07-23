# Usa l'immagine ufficiale di vLLM fissata alla versione 0.25.1 (come da dipendenze del server)
FROM vllm/vllm-openai:v0.25.1-cu129-ubuntu2404

# Imposta la directory di lavoro
WORKDIR /app

# Installa eventuali dipendenze extra non presenti nell'immagine di vLLM
# (Il README menziona transformers e accelerate, aggiungiamo fastapi e uvicorn per il server)
RUN pip install transformers accelerate fastapi uvicorn

# Copia solo i file strettamente necessari per il server, evitando dataset (es. reasoning_dataset.json da 50MB) o script di training
RUN mkdir -p /app/src
COPY src/latent_api_server.py /app/src/
COPY src/bridge.py /app/src/
COPY src/vllm_plugin.py /app/src/
COPY src/bridge_weights.pt /app/src/

# Espone la porta nel caso in futuro tu decida di far girare un server API personalizzato
EXPOSE 8000

# Poiché abbiamo bisogno di istanziare vLLM tramite Python per usare il plugin vllm_plugin.py,
# sovrascriviamo l'ENTRYPOINT del base image di vLLM per lanciare il nostro server API LatentBridge.
ENTRYPOINT ["python3", "src/latent_api_server.py"]

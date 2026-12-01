FROM python:3.12-slim

# Bake weights by default. Cold-starting a scale-to-zero worker that still has to
# pull 6.67 GB from Hugging Face usually dies in the RunPod health window.
ARG PRELOAD_MODEL=1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_SYSTEM_PYTHON=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PORT=80

# torch 2.6.0 ships CUDA 12.4 user-space libs (nvidia-*-cu12). That matches
# RunPod Serverless 24 GB group A (L4 / A5000 / 3090). Do NOT switch this image
# back to vllm==0.33.0 + torch==2.14.0: those wheels require CUDA 13 / driver
# >= 580, and this GPU pool does not provide it — vLLM never becomes ready and
# /ping stays 204 until the worker is killed.
RUN apt-get update && apt-get install -y --no-install-recommends \
      curl ca-certificates libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv

WORKDIR /app

# Official Transformers pin from https://github.com/baidu/Unlimited-SVG
# (the CUDA 12.4 path). numpy/tqdm are imported by the model's remote code.
RUN uv pip install \
      "torch==2.6.0" \
      "torchvision==0.21.0" \
      "transformers==4.46.3" \
      "tokenizers==0.20.3" \
      "safetensors==0.8.0" \
      "pillow==13.0.0" \
      "einops==0.8.2" \
      "addict==2.4.0" \
      "easydict==1.14" \
      "accelerate==1.16.0" \
      "requests==2.34.2" \
      "huggingface_hub==0.36.0" \
      "numpy" \
      "tqdm" \
      "fastapi>=0.115,<1" \
      "uvicorn[standard]>=0.30,<1" \
      "httpx>=0.27,<1" \
      "python-multipart>=0.0.9,<1" \
      "hf-transfer"

RUN if [ "$PRELOAD_MODEL" = "1" ]; then \
      python3 -c "from huggingface_hub import snapshot_download; snapshot_download('baidu/Unlimited-SVG', local_dir='/opt/models/baidu/Unlimited-SVG')"; \
    fi

COPY server.py /app/server.py

EXPOSE 80 8000

CMD ["python3", "/app/server.py"]

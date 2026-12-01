FROM python:3.12-slim

ARG PRELOAD_MODEL=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_SYSTEM_PYTHON=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PORT=80

RUN apt-get update && apt-get install -y --no-install-recommends \
      curl ca-certificates libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv

WORKDIR /app

# Official pinned versions from https://github.com/baidu/Unlimited-SVG
RUN uv pip install \
      "vllm==0.33.0" \
      "torch==2.14.0" \
      "nvidia-cudnn-cu13==9.24.0.43" \
      "pillow==13.0.0" \
      "fastapi>=0.115,<1" \
      "uvicorn[standard]>=0.30,<1" \
      "httpx>=0.27,<1" \
      "python-multipart>=0.0.9,<1" \
      "huggingface_hub" \
      "hf-transfer"

COPY patch_vllm.py /app/patch_vllm.py
RUN python3 /app/patch_vllm.py

# Optional: bake the 6.67 GB BF16 weights into the image for fastest FlashBoot cold starts
# Build with: docker buildx build --platform linux/amd64 --build-arg PRELOAD_MODEL=1 ...
RUN if [ "$PRELOAD_MODEL" = "1" ]; then \
      python3 -c "from huggingface_hub import snapshot_download; snapshot_download('baidu/Unlimited-SVG', local_dir='/opt/models/baidu/Unlimited-SVG')"; \
    fi

COPY server.py /app/server.py

EXPOSE 80 8000

CMD ["python3", "/app/server.py"]

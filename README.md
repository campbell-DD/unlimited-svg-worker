# Unlimited-SVG RunPod GPU Worker

Production container for serving **`baidu/Unlimited-SVG`** (MIT license, 3.34B MoE / 0.5B active per token, 6.67 GB BF16) with the official **Transformers + torch 2.6.0 (CUDA 12.4)** recipe. vLLM 0.33 / torch 2.14 is CUDA 13 and does not boot on RunPod 24 GB group A. Runs on:
- **RunPod Serverless Load-Balancing Endpoint** (scale-to-zero, pay-per-second, native HTTP streaming)
- **RunPod GPU Pod** (always-on RTX 4090 / L4, zero cold start)
- **Any Linux NVIDIA BF16 GPU host** (Docker + NVIDIA Container Toolkit)

## 1. Build & Push Docker Image (linux/amd64)

```bash
cd sites/unlimitedsvg.org/runpod-worker

# Default image bakes the 6.67 GB weights (PRELOAD_MODEL=1) so scale-to-zero
# cold starts do not re-download them inside the health-check window.
docker buildx build --platform linux/amd64 \
  -t ghcr.io/campbell-dd/unlimited-svg-worker:latest \
  --push .

# Lightweight image, weights from a Network Volume or the HF cache:
docker buildx build --platform linux/amd64 \
  --build-arg PRELOAD_MODEL=0 \
  -t ghcr.io/campbell-dd/unlimited-svg-worker:slim \
  --push .
```

## 2. Deploy on RunPod

### Mode A: RunPod Serverless Load-Balancing Endpoint (Recommended — $0 when idle)
1. Go to **RunPod Console → Serverless → New Endpoint → Load Balancing**.
2. **Container Image**: `<your-dockerhub-user>/unlimited-svg-worker:baked` (or `:latest` + attach a 20 GB Network Volume).
3. **GPU** (CPU & RAM are bundled at the flat per-second GPU rate — no extra CPU tier needed):
   - **Cheapest (`16 GB` tier, ~$0.58/hr = $0.000161/sec)**: `RTX 4000 Ada` / `RTX A4000` / `RTX A4500` (must be Ampere/Ada with native BF16; avoid legacy Turing cards). Set env `VLLM_MAX_NUM_SEQS=1` (~11–12 GB VRAM peak).
   - **Recommended (`24 GB` tier Group A, ~$0.75/hr = $0.000208/sec)**: **NVIDIA L4** / `RTX A5000` / `RTX 3090` — guaranteed native BF16 and headroom for `VLLM_MAX_NUM_SEQS=2` (~$0.009 per 45s SVG).
   - *(Note: Pure CPU-only inference is NOT viable for `baidu/Unlimited-SVG` — 2048×2048 DeepEncoder + 10K-token decode takes 40+ min/image on CPU and times out HTTP streams.)*
4. **Workers**: Min `0` (scale to zero), Max `2–4`, Idle Timeout `30s`, FlashBoot `Enabled`.
5. **Container Disk**: `25 GB` (or `15 GB` if using a Network Volume).
6. **Health Check**: Path `/ping`, Port `80` (`204` while torch loads the weights, `200` when ready, `503` if load failed). After a new `latest` image is pushed, roll the endpoint to that release or it keeps running the previous CUDA 13 image.
7. Copy your Endpoint URL (`https://<endpoint-id>.api.runpod.ai`) and your RunPod API Key.

### Mode B: RunPod GPU Pod (Zero Cold Start)
1. Deploy an **RTX 4090 / L4 Pod** with image `<your-dockerhub-user>/unlimited-svg-worker:latest`.
2. Expose HTTP port `8000`, set env:
   - `PORT=8000`
   - `SVG_WORKER_SECRET=<random-long-secret>`
3. Endpoint URL will be `https://<pod-id>-8000.proxy.runpod.net`.

## 3. Connect to `unlimitedsvg.org` (Cloudflare Workers)

Run from `sites/unlimitedsvg.org/apps/tanstack-app/`:

```bash
# For RunPod Serverless Load-Balancing Endpoint:
npx wrangler secret put UNLIMITED_SVG_API_URL
# Enter: https://<endpoint-id>.api.runpod.ai

npx wrangler secret put UNLIMITED_SVG_API_KEY
# Enter: rpa_xxxxxxxxxxxxxxxxxxxxxxxx

# Optional: if using RunPod Pod with SVG_WORKER_SECRET instead of RunPod LB auth:
# npx wrangler secret put UNLIMITED_SVG_WORKER_SECRET
```

Then test live status:
```bash
curl https://unlimitedsvg.org/api/svg/status
```

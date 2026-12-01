"""RunPod Load-Balancing Serverless & Pod worker for baidu/Unlimited-SVG.

Supervises a local vLLM OpenAI-compatible server on 127.0.0.1:10000 and exposes:
  - GET  /ping                 RunPod LB health check (204 warming up -> 200 ready -> 503 dead)
  - GET  /api/status           Model status & capacity metadata
  - POST /api/generate         Multipart or JSON image -> streaming NDJSON SVG tokens
  - POST /v1/chat/completions  Direct OpenAI-compatible passthrough to local vLLM
"""
import asyncio
import base64
import io
import json
import os
import signal
import subprocess
import sys
import sysconfig
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL_ID = os.environ.get("SVG_MODEL_ID", "baidu/Unlimited-SVG")
LOCAL_MODEL_DIR = os.environ.get("SVG_LOCAL_MODEL_DIR", "/opt/models/baidu/Unlimited-SVG")
SERVED_MODEL = os.environ.get("SVG_MODEL_NAME", "Unlimited-SVG")
PROMPT = "<image> SVG:"
INPUT_RESOLUTION = 2048
CONTEXT = 32768
MAX_BYTES = 32 * 1024 * 1024
VLLM_PORT = int(os.environ.get("VLLM_PORT", "10000"))
VLLM_BASE = f"http://127.0.0.1:{VLLM_PORT}"
MAX_CONCURRENCY = max(1, int(os.environ.get("SVG_MAX_CONCURRENCY", "4")))
VLLM_MAX_NUM_SEQS = os.environ.get("VLLM_MAX_NUM_SEQS", "2")
VLLM_GPU_MEM_UTIL = os.environ.get("VLLM_GPU_MEM_UTIL", "0.85")
# Optional shared secret for non-RunPod-LB deployments (Pods / standalone VPS).
# On RunPod LB endpoints, RunPod validates Authorization: Bearer <RUNPOD_API_KEY> at the edge,
# so pass X-SVG-API-Key if you also want app-level auth.
WORKER_SECRET = os.environ.get("SVG_WORKER_SECRET", "").strip()

Image.MAX_IMAGE_PIXELS = 120_000_000


class WorkerState:
    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.ready: bool = False
        self.failed: bool = False
        self.inflight: int = 0
        self.lock = asyncio.Lock()
        self.client: httpx.AsyncClient | None = None
        self.poll_task: asyncio.Task | None = None


state = WorkerState()


def _resolve_model_path() -> str:
    local = Path(LOCAL_MODEL_DIR)
    if local.exists() and any(local.glob("*.safetensors")):
        return str(local)
    return MODEL_ID


def _build_vllm_env() -> dict[str, str]:
    env = os.environ.copy()
    purelib = Path(sysconfig.get_path("purelib"))
    cudnn_lib = purelib / "nvidia" / "cudnn" / "lib"
    if cudnn_lib.exists():
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{cudnn_lib}:{existing}" if existing else str(cudnn_lib)

    # Prefer RunPod Network Volume for HF cache when mounted.
    if not env.get("HF_HOME"):
        if Path("/runpod-volume").is_dir():
            env["HF_HOME"] = "/runpod-volume/huggingface"
        else:
            env["HF_HOME"] = "/tmp/huggingface"

    env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    env["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    env["TRITON_ALLOW_NON_CONSTEXPR_GLOBALS"] = "1"
    return env


def _spawn_vllm() -> subprocess.Popen:
    model_arg = _resolve_model_path()
    vllm_bin = str(Path(sys.executable).parent / "vllm")
    cmd = [
        vllm_bin,
        "serve",
        model_arg,
        "--served-model-name",
        SERVED_MODEL,
        "--trust-remote-code",
        "--no-enable-prefix-caching",
        "--mm-processor-cache-gb",
        "0",
        "--limit-mm-per-prompt",
        '{"image":1}',
        "--max-model-len",
        str(CONTEXT),
        "--max-num-seqs",
        str(VLLM_MAX_NUM_SEQS),
        "--gpu-memory-utilization",
        str(VLLM_GPU_MEM_UTIL),
        "--compilation-config",
        '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}',
        "--host",
        "127.0.0.1",
        "--port",
        str(VLLM_PORT),
    ]
    print(f"[worker] starting vLLM: {' '.join(cmd)}", flush=True)
    return subprocess.Popen(cmd, env=_build_vllm_env())


async def _wait_for_vllm() -> None:
    assert state.client is not None
    while True:
        if state.proc and state.proc.poll() is not None:
            print(f"[worker] vLLM exited unexpectedly with code {state.proc.returncode}", flush=True)
            state.ready = False
            state.failed = True
            return
        try:
            r = await state.client.get(f"{VLLM_BASE}/health", timeout=3.0)
            if r.status_code == 200:
                if not state.ready:
                    print("[worker] vLLM is healthy and ready for requests", flush=True)
                state.ready = True
        except Exception:
            state.ready = False
        await asyncio.sleep(2.0)


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0),
        limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
    )
    if os.environ.get("SKIP_LOCAL_VLLM") != "1":
        state.proc = _spawn_vllm()
    state.poll_task = asyncio.create_task(_wait_for_vllm())
    try:
        yield
    finally:
        if state.poll_task:
            state.poll_task.cancel()
        if state.proc and state.proc.poll() is None:
            state.proc.send_signal(signal.SIGTERM)
            try:
                state.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                state.proc.kill()
        if state.client:
            await state.client.aclose()


app = FastAPI(title="Unlimited-SVG RunPod Worker", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _check_secret(x_svg_api_key: str | None) -> None:
    if WORKER_SECRET and x_svg_api_key != WORKER_SECRET:
        raise HTTPException(status_code=401, detail="Invalid worker secret")


def flatten_alpha(image: Image.Image) -> Image.Image:
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare_image_bytes(data: bytes, resolution: int = INPUT_RESOLUTION) -> bytes:
    try:
        with Image.open(io.BytesIO(data)) as image:
            # Fast path: client canvas already prepared a 2048x2048 RGB PNG.
            if (
                image.format == "PNG"
                and image.mode == "RGB"
                and image.size == (resolution, resolution)
                and not getattr(image, "is_animated", False)
            ):
                return data
            image = flatten_alpha(ImageOps.exif_transpose(image))
            fitted = ImageOps.contain(image, (resolution, resolution), method=Image.Resampling.BICUBIC)
            if min(fitted.size) == 0:
                fitted = image.resize(
                    tuple(max(1, s) for s in fitted.size), Image.Resampling.BICUBIC
                )
            left = round((resolution - fitted.width) / 2)
            top = round((resolution - fitted.height) / 2)
            square = fitted
            if fitted.size != (resolution, resolution):
                square = Image.new("RGB", (resolution, resolution), (127, 127, 127))
                square.paste(fitted, (left, top))
            out = io.BytesIO()
            square.save(out, format="PNG", compress_level=3)
            return out.getvalue()
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image has too many pixels.") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(422, "Invalid image file. Upload PNG, JPEG, or WebP.") from exc


def ndjson_event(**data: object) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"


@app.get("/ping")
async def ping(response: Response):
    """RunPod Load-Balancing health probe: 204 while warming up, 200 when ready, 503 on failure."""
    if state.failed:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "failed"}
    if not state.ready:
        response.status_code = status.HTTP_204_NO_CONTENT
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    response.status_code = status.HTTP_200_OK
    return {"status": "healthy"}


@app.get("/api/status")
async def api_status():
    return {
        "online": state.ready,
        "initializing": not state.ready and not state.failed,
        "model": SERVED_MODEL,
        "context": CONTEXT,
        "prompt": PROMPT,
        "inflight": state.inflight,
        "max_concurrency": MAX_CONCURRENCY,
    }


async def _stream_from_vllm(
    image_data_url: str,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    seed: int | None,
    max_tokens: int | None,
):
    assert state.client is not None
    payload: dict = {
        "model": SERVED_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ],
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    if seed is not None:
        payload["seed"] = seed
    if max_tokens is not None:
        payload["max_completion_tokens"] = max_tokens

    finish = None
    usage: dict = {}
    reported_prompt = False
    try:
        async with state.client.stream("POST", f"{VLLM_BASE}/v1/chat/completions", json=payload) as upstream:
            if upstream.is_error:
                body = (await upstream.aread()).decode("utf-8", errors="replace")[:300]
                yield ndjson_event(error=f"vLLM error (HTTP {upstream.status_code}): {body}")
                return
            async for line in upstream.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                if not raw:
                    continue
                chunk = json.loads(raw)
                if chunk.get("error"):
                    err = chunk["error"]
                    yield ndjson_event(
                        error=err.get("message", "Generation failed.") if isinstance(err, dict) else str(err)
                    )
                    return
                usage = chunk.get("usage") or usage
                if not reported_prompt and usage.get("prompt_tokens"):
                    pt = usage["prompt_tokens"]
                    yield ndjson_event(
                        prompt_tokens=pt,
                        max_tokens=min(max_tokens or CONTEXT, max(1, CONTEXT - pt)),
                    )
                    reported_prompt = True
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta", {}).get("content")
                    if delta:
                        yield ndjson_event(text=delta, completion_tokens=usage.get("completion_tokens"))
                    finish = choice.get("finish_reason") or finish
        if finish:
            yield ndjson_event(finish=finish, usage=usage)
        else:
            yield ndjson_event(error="Stream ended before completion.")
    except httpx.TimeoutException:
        yield ndjson_event(error="Model inference timed out.")
    except Exception as exc:
        yield ndjson_event(error=f"Inference failed: {type(exc).__name__}: {exc}")
    finally:
        async with state.lock:
            state.inflight = max(0, state.inflight - 1)


@app.post("/api/generate")
async def generate(
    request: Request,
    x_svg_api_key: Annotated[str | None, Header()] = None,
):
    _check_secret(x_svg_api_key)
    if not state.ready:
        raise HTTPException(503, "Model is warming up. Please retry in a few seconds.")

    async with state.lock:
        if state.inflight >= MAX_CONCURRENCY:
            raise HTTPException(429, "Worker is at capacity. Please retry shortly.")
        state.inflight += 1

    try:
        ctype = request.headers.get("content-type", "")
        if "application/json" in ctype:
            body = await request.json()
            data_url = str(body.get("image_data_url", ""))
            if not data_url.startswith("data:image/"):
                raise HTTPException(422, "image_data_url must be a base64 data:image/* URL.")
            try:
                _, b64 = data_url.split(",", 1)
                raw_bytes = base64.b64decode(b64)
            except Exception as exc:
                raise HTTPException(422, "Malformed base64 image_data_url.") from exc
            temperature = float(body.get("temperature", 0))
            top_p = float(body.get("top_p", 1))
            top_k = int(body.get("top_k", 0))
            repetition_penalty = float(body.get("repetition_penalty", 1))
            seed = int(body["seed"]) if body.get("seed") is not None else None
            max_tokens = int(body["max_tokens"]) if body.get("max_tokens") is not None else None
        else:
            form = await request.form()
            upload = form.get("image")
            if not isinstance(upload, UploadFile):
                raise HTTPException(422, "Missing multipart image field.")
            raw_bytes = await upload.read(MAX_BYTES + 1)
            await upload.close()
            if len(raw_bytes) > MAX_BYTES:
                raise HTTPException(413, "Image exceeds 32 MB.")
            temperature = float(form.get("temperature", 0))
            top_p = float(form.get("top_p", 1))
            top_k = int(form.get("top_k", 0))
            repetition_penalty = float(form.get("repetition_penalty", 1))
            seed_raw = form.get("seed")
            seed = int(seed_raw) if seed_raw not in (None, "") else None
            max_raw = form.get("max_tokens")
            max_tokens = int(max_raw) if max_raw not in (None, "") else None

        if len(raw_bytes) > MAX_BYTES:
            raise HTTPException(413, "Image exceeds 32 MB.")

        prepared = await run_in_threadpool(prepare_image_bytes, raw_bytes, INPUT_RESOLUTION)
        url = "data:image/png;base64," + base64.b64encode(prepared).decode("ascii")
    except Exception:
        async with state.lock:
            state.inflight = max(0, state.inflight - 1)
        raise

    return StreamingResponse(
        _stream_from_vllm(
            image_data_url=url,
            temperature=max(0.0, min(2.0, temperature)),
            top_p=max(0.01, min(1.0, top_p)),
            top_k=max(-1, top_k),
            repetition_penalty=max(0.1, min(2.0, repetition_penalty)),
            seed=seed,
            max_tokens=min(CONTEXT, max(256, max_tokens)) if max_tokens else None,
        ),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
    )


@app.post("/v1/chat/completions")
async def openai_proxy(
    request: Request,
    x_svg_api_key: Annotated[str | None, Header()] = None,
):
    """Direct OpenAI-compatible passthrough for external SDK callers."""
    _check_secret(x_svg_api_key)
    if not state.ready or state.client is None:
        raise HTTPException(503, "Model is warming up.")
    payload = await request.json()
    is_stream = bool(payload.get("stream", False))
    if not is_stream:
        r = await state.client.post(f"{VLLM_BASE}/v1/chat/completions", json=payload)
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")

    async def gen():
        assert state.client is not None
        async with state.client.stream("POST", f"{VLLM_BASE}/v1/chat/completions", json=payload) as r:
            async for chunk in r.aiter_bytes():
                yield chunk

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
    )


async def _serve_dual_ports() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", "80"))
    port_health = int(os.environ.get("PORT_HEALTH", str(port)))

    main_server = uvicorn.Server(
        uvicorn.Config(app, host="0.0.0.0", port=port, log_level="info")
    )
    if port_health == port:
        print(f"[worker] serving API + /ping on :{port}", flush=True)
        await main_server.serve()
        return

    health_app = FastAPI(title="Unlimited-SVG Health")

    @health_app.get("/ping")
    async def health_ping(response: Response):
        return await ping(response)

    health_server = uvicorn.Server(
        uvicorn.Config(health_app, host="0.0.0.0", port=port_health, log_level="warning")
    )
    print(f"[worker] serving API on :{port} and /ping on PORT_HEALTH :{port_health}", flush=True)
    await asyncio.gather(main_server.serve(), health_server.serve())


if __name__ == "__main__":
    asyncio.run(_serve_dual_ports())

"""RunPod Load-Balancing worker for baidu/Unlimited-SVG.

Serves the official Transformers recipe (torch 2.6.0, CUDA 12.4, eager attention).
vLLM 0.33 / torch 2.14 needs CUDA 13, which RunPod's 24 GB group A hosts do not
have, so that stack never passes /ping.

Exposes:
  GET  /ping          RunPod LB health (204 warming -> 200 ready -> 503 dead)
  GET  /api/status    Model status
  POST /api/generate  Image -> streaming NDJSON SVG tokens
"""
import asyncio
import base64
import io
import json
import os
import queue
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Request, Response, UploadFile, status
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
# Official transformers recipe asks for 30k new tokens. Stay under the 32768
# context once the ~1k vision prefix is counted.
DEFAULT_MAX_NEW_TOKENS = int(os.environ.get("SVG_MAX_NEW_TOKENS", "30000"))
MAX_BYTES = 32 * 1024 * 1024
# One sequence at a time. A second concurrent 30k decode will OOM a 24 GB card.
MAX_CONCURRENCY = max(1, int(os.environ.get("SVG_MAX_CONCURRENCY", "1")))
WORKER_SECRET = os.environ.get("SVG_WORKER_SECRET", "").strip()
STOP_STR = "<｜end▁of▁sentence｜>"

Image.MAX_IMAGE_PIXELS = 120_000_000


class WorkerState:
    def __init__(self) -> None:
        self.ready = False
        self.failed = False
        self.error = ""
        self.inflight = 0
        self.lock = asyncio.Lock()
        self.infer_lock = threading.Lock()
        self.model = None
        self.tokenizer = None
        self.original_generate = None


state = WorkerState()


def _resolve_model_path() -> str:
    local = Path(LOCAL_MODEL_DIR)
    if local.exists() and any(local.glob("*.safetensors")):
        return str(local)
    return MODEL_ID


def _load_model() -> None:
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This worker needs an NVIDIA BF16 GPU.")

    model_ref = _resolve_model_path()
    if model_ref == MODEL_ID:
        cache = "/runpod-volume/huggingface" if Path("/runpod-volume").is_dir() else "/tmp/huggingface"
        os.environ.setdefault("HF_HOME", cache)
        print(f"[worker] downloading {MODEL_ID}", flush=True)
        model_ref = snapshot_download(MODEL_ID)

    print(f"[worker] loading {model_ref}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_ref, trust_remote_code=True)
    options: dict = {"low_cpu_mem_usage": True}
    weights = list(Path(model_ref).glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as shard:
            metadata = shard.metadata()
        if metadata is None:
            options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}

    model = AutoModel.from_pretrained(
        model_ref,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        **options,
    ).eval().cuda()

    state.model = model
    state.tokenizer = tokenizer
    state.original_generate = model.generate
    state.ready = True
    print("[worker] model ready", flush=True)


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
                fitted = image.resize(tuple(max(1, s) for s in fitted.size), Image.Resampling.BICUBIC)
            square = fitted
            if fitted.size != (resolution, resolution):
                left = round((resolution - fitted.width) / 2)
                top = round((resolution - fitted.height) / 2)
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


def _call_infer(
    image_path: str,
    streamer,
    *,
    temperature: float,
    repetition_penalty: float,
    max_new_tokens: int,
    seed: int | None,
) -> None:
    import torch

    model = state.model
    tokenizer = state.tokenizer
    original = state.original_generate
    assert model is not None and tokenizer is not None and original is not None

    def wrapped(*args, **kwargs):
        # infer() hardcodes temperature=0 and max_new_tokens=8192. The published
        # recipe overrides both: greedy or sampled, up to 30k new tokens, and
        # no_repeat_ngram_size=0 so long path data is not truncated.
        kwargs.pop("temperature", None)
        kwargs.pop("streamer", None)
        do_sample = temperature > 0
        kwargs.update(
            max_new_tokens=max_new_tokens,
            no_repeat_ngram_size=0,
            do_sample=do_sample,
            repetition_penalty=repetition_penalty,
            streamer=streamer,
            use_cache=True,
        )
        if do_sample:
            kwargs["temperature"] = temperature
        return original(*args, **kwargs)

    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    with state.infer_lock:
        model.generate = wrapped
        try:
            with tempfile.TemporaryDirectory(prefix="usvg-") as out_dir:
                # eval_mode=False is the branch that calls generate(streamer=...).
                # wrapped() replaces that stdout streamer with ours.
                model.infer(
                    tokenizer,
                    prompt=PROMPT,
                    image_file=image_path,
                    output_path=out_dir,
                    base_size=INPUT_RESOLUTION,
                    image_size=INPUT_RESOLUTION,
                    crop_mode=False,
                    eval_mode=False,
                    save_results=False,
                )
        finally:
            model.generate = original


def _produce(image_path: str, params: dict, out: queue.Queue) -> None:
    from transformers import TextIteratorStreamer

    tokenizer = state.tokenizer
    assert tokenizer is not None
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            _call_infer(image_path, streamer, **params)
        except BaseException as exc:  # noqa: BLE001 — surface any load/runtime failure to the client
            errors.append(exc)

    thread = threading.Thread(target=run, name="usvg-infer", daemon=True)
    thread.start()
    emitted = False
    try:
        while True:
            try:
                piece = streamer.text_queue.get(timeout=5)
            except queue.Empty:
                if not thread.is_alive():
                    if errors:
                        exc = errors[0]
                        out.put(("error", f"Inference failed: {type(exc).__name__}: {exc}"))
                    elif not emitted:
                        out.put(("error", "Generation ended before any SVG tokens."))
                    break
                out.put(("wait", None))
                continue
            if piece is streamer.stop_signal:
                break
            if not piece:
                continue
            text = str(piece).replace(STOP_STR, "")
            if not text:
                continue
            emitted = True
            out.put(("text", text))
    finally:
        thread.join(timeout=5)
        if errors and emitted:
            exc = errors[0]
            out.put(("error", f"Inference failed: {type(exc).__name__}: {exc}"))
        out.put(("end", None))


@asynccontextmanager
async def lifespan(_: FastAPI):
    if os.environ.get("SKIP_MODEL") == "1":
        print("[worker] SKIP_MODEL=1, not loading weights", flush=True)
    else:
        def _guarded() -> None:
            try:
                _load_model()
            except Exception as exc:
                state.failed = True
                state.ready = False
                state.error = f"{type(exc).__name__}: {exc}"
                print(f"[worker] model load failed: {state.error}", flush=True)

        asyncio.create_task(asyncio.to_thread(_guarded))
    try:
        yield
    finally:
        state.ready = False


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


@app.get("/ping")
async def ping(response: Response):
    if state.failed:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "failed", "error": state.error}
    if not state.ready:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    return {"status": "healthy"}


@app.get("/api/status")
async def api_status():
    return {
        "online": state.ready,
        "initializing": not state.ready and not state.failed,
        "failed": state.failed,
        "model": SERVED_MODEL,
        "backend": "transformers",
        "context": CONTEXT,
        "prompt": PROMPT,
        "inflight": state.inflight,
        "max_concurrency": MAX_CONCURRENCY,
    }


async def _stream_events(image_path: str, params: dict):
    out: queue.Queue = queue.Queue()
    producer = threading.Thread(target=_produce, args=(image_path, params, out), daemon=True)
    producer.start()
    try:
        while True:
            kind, payload = await asyncio.to_thread(out.get)
            if kind == "wait":
                yield ndjson_event(status="working")
                continue
            if kind == "text":
                yield ndjson_event(text=payload)
                continue
            if kind == "error":
                yield ndjson_event(error=payload)
                continue
            if kind == "end":
                yield ndjson_event(finish="stop")
                break
    finally:
        async with state.lock:
            state.inflight = max(0, state.inflight - 1)


@app.post("/api/generate")
async def generate(
    request: Request,
    x_svg_api_key: Annotated[str | None, Header()] = None,
):
    _check_secret(x_svg_api_key)
    if state.failed:
        raise HTTPException(503, state.error or "Model failed to load.")
    if not state.ready:
        raise HTTPException(503, "Model is warming up. Please retry in a few seconds.")

    async with state.lock:
        if state.inflight >= MAX_CONCURRENCY:
            raise HTTPException(429, "Worker is at capacity. Please retry shortly.")
        state.inflight += 1

    tmp = tempfile.NamedTemporaryFile(prefix="usvg-in-", suffix=".png", delete=False)
    image_path = tmp.name
    tmp.close()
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
            temperature = float(form.get("temperature", 0))
            repetition_penalty = float(form.get("repetition_penalty", 1))
            seed_raw = form.get("seed")
            seed = int(seed_raw) if seed_raw not in (None, "") else None
            max_raw = form.get("max_tokens")
            max_tokens = int(max_raw) if max_raw not in (None, "") else None

        if len(raw_bytes) > MAX_BYTES:
            raise HTTPException(413, "Image exceeds 32 MB.")
        prepared = await run_in_threadpool(prepare_image_bytes, raw_bytes, INPUT_RESOLUTION)
        Path(image_path).write_bytes(prepared)
    except Exception:
        async with state.lock:
            state.inflight = max(0, state.inflight - 1)
        Path(image_path).unlink(missing_ok=True)
        raise

    params = {
        "temperature": max(0.0, min(2.0, temperature)),
        "repetition_penalty": max(0.1, min(2.0, repetition_penalty)),
        "max_new_tokens": min(DEFAULT_MAX_NEW_TOKENS, max(256, max_tokens or DEFAULT_MAX_NEW_TOKENS)),
        "seed": seed,
    }

    async def events():
        try:
            async for chunk in _stream_events(image_path, params):
                yield chunk
        finally:
            Path(image_path).unlink(missing_ok=True)

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
    )


async def _serve_dual_ports() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", "80"))
    port_health = int(os.environ.get("PORT_HEALTH", str(port)))
    main_server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=port, log_level="info"))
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

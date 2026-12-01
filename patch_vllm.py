"""Patch vLLM's DeepSeek-OCR image processor for Unlimited-SVG 2048x2048 global inference."""
import re
import sysconfig
from pathlib import Path


def main() -> None:
    path = Path(sysconfig.get_path("purelib")) / "vllm/transformers_utils/processors/deepseek_ocr.py"
    if not path.exists():
        raise FileNotFoundError(f"Expected processor file not found: {path}")

    source = path.read_text(encoding="utf-8")
    targets = {"BASE_SIZE": 2048, "IMAGE_SIZE": 2048, "CROP_MODE": False}
    for name, value in targets.items():
        source, count = re.subn(rf"^{name}\s*=\s*.+$", f"{name} = {value}", source, flags=re.M)
        if count != 1:
            raise RuntimeError(f"Failed to patch {name} in {path} (matched {count} times)")

    tmp = path.with_suffix(".py.tmp")
    tmp.write_text(source, encoding="utf-8")
    tmp.replace(path)
    print(f"Patched {path} -> {targets}", flush=True)


if __name__ == "__main__":
    main()

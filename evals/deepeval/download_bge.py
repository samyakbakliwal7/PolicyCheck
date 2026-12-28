"""Fetch only the pinned ONNX model and the original BGE tokenizer."""
from pathlib import Path
import hashlib
import requests

MODELS = Path(__file__).parent / "datasets/models"
FILES = [
    ("arnauld-a/bge-reranker-v2-m3-onnx-quant-v2", "9c4b71a8fe0cd5e8b88df21767b81ff815949b1e",
     "model_quant.onnx", "f9262f907e8851dc22d2a592314620bffdc650143f05654b1f53aa0c731356a8"),
    ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e", "tokenizer.json", "69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15"),
]

if __name__ == "__main__":
    MODELS.mkdir(exist_ok=True, parents=True)
    for repo, rev, filename, expected in FILES:
        dest = MODELS / filename
        if not dest.exists():
            tmp = dest.with_suffix(".part")
            with requests.get(f"https://huggingface.co/{repo}/resolve/{rev}/{filename}", stream=True, timeout=90) as r:
                if not r.ok:
                    raise RuntimeError(f"{filename}: HTTP {r.status_code}")
                with tmp.open("wb") as f:
                    for block in r.iter_content(1024**2):
                        f.write(block)
            with tmp.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest != expected:
                raise ValueError("Download checksum mismatch")
            tmp.replace(dest)
        print(filename, dest.stat().st_size, flush=True)

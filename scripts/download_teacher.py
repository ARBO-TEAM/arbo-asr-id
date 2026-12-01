"""Download and verify the public whisper-tiny-id GGML teacher model."""
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

url = "https://huggingface.co/maleo-ai/whisper-tiny-id/resolve/main/ggml-tiny-id-q8_0.bin"
expected = "423455afe438ff3b0d1f23613a223d052f34a2482a8dd8ef6433f75ccbf33a17"
out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
if out.exists():
    raise SystemExit(f"Refusing overwrite: {out}")
part = out.with_suffix(out.suffix + ".part")
h = hashlib.sha256()
with urllib.request.urlopen(url, timeout=120) as source, part.open("xb") as dest:
    while chunk := source.read(1024 * 1024):
        h.update(chunk)
        dest.write(chunk)
if h.hexdigest() != expected:
    raise SystemExit("Checksum mismatch; partial file retained")
os.rename(part, out)
print(f"Verified SHA-256 {h.hexdigest()}: {out}", flush=True)

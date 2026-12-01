"""Translate mixed manifest audio paths for a new output directory."""
import json
import os
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.parent.mkdir(parents=True, exist_ok=True)
root = src.resolve().parent
rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
dst.write_text("".join(json.dumps({**r, "audio": os.path.relpath((root / r["audio"]).resolve(), dst.resolve().parent)}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
print(f"{len(rows)} -> {dst}")

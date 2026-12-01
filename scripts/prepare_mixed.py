"""Mix Indonesian train with English replay and build short-run train/eval manifests."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rebase(path, target):
    root, out = path.resolve().parent, target.resolve().parent
    return [{**row, "audio": os.path.relpath((root / row["audio"]).resolve(), out)} for row in rows(path)]


def write(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    print(f"{len(items)} -> {path}")


def main():
    out = ROOT / "data" / "pilot" / "mixed-v1"
    id_train = ROOT / "data/pilot/indonesian-v1/train.jsonl"
    en_train = ROOT / "data/pilot/english-v1/train.jsonl"
    subprocess.run([sys.executable, str(ROOT / "scripts/mix_manifests.py"), "--primary", str(id_train),
                    "--replay", str(en_train), "--ratio", "0.25", "--out", str(out / "train.jsonl")], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/mix_manifests.py"), "--primary", str(id_train),
                    "--replay", str(en_train), "--ratio", "0.5", "--out", str(out / "train-heavy-replay.jsonl")], check=True)
    write(out / "val-id.jsonl", rebase(ROOT / "data/pilot/indonesian-v1/val.jsonl", out / "val-id.jsonl"))
    write(out / "val-en.jsonl", rebase(ROOT / "data/pilot/english-v1/validation.jsonl", out / "val-en.jsonl"))
    # The trainer requires a test manifest but scores it after training; use Indonesian val, keep the sealed English test out of it.
    write(out / "dev-test.jsonl", rebase(ROOT / "data/pilot/indonesian-v1/val.jsonl", out / "dev-test.jsonl"))


if __name__ == "__main__":
    main()

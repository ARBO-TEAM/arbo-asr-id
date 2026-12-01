"""Extract speaker-disjoint English replay/evaluation audio from pinned LibriSpeech parquet."""
import argparse
import hashlib
import io
import json
import random
import wave
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf


def convert(raw):
    samples, rate = sf.read(io.BytesIO(raw), dtype="int16", always_2d=True)
    if rate != 16000 or samples.shape[1] != 1:
        raise ValueError("expected 16 kHz mono")
    frames = samples[:, 0]
    if not 0 < len(frames) <= 480000:
        return None
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(frames.tobytes())
    return out.getvalue()


def prepare(shards, out, per_split, seed):
    if per_split < 1:
        raise ValueError("per_split must be positive")
    rows = []
    for split, path in shards.items():
        rows.extend((split, row) for row in pq.read_table(path, columns=["audio", "text", "speaker_id"]).to_pylist())
    speakers = defaultdict(set)
    for split, row in rows:
        if not row["text"].strip():
            raise ValueError("empty transcript")
        speakers[row["speaker_id"]].add(split)
    shared = {s for s, splits in speakers.items() if len(splits) > 1}
    if shared:
        raise ValueError(f"speakers occur in multiple splits: {sorted(shared)[:3]}")
    rng = random.Random(seed)
    selected = []
    for split in shards:
        part = [row for s, row in rows if s == split]
        rng.shuffle(part)
        selected.extend((split, row) for row in part[:per_split])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    audio_dir = out / "audio"
    audio_dir.mkdir()
    manifests, hashes = {split: [] for split in shards}, defaultdict(set)
    for index, (split, row) in enumerate(selected):
        raw = convert(row["audio"]["bytes"])
        if raw is None:
            continue
        digest = hashlib.sha256(raw).hexdigest()
        if digest in hashes[split]:
            raise ValueError("duplicate audio within split")
        hashes[split].add(digest)
        name = f"{index:06d}-{digest[:12]}.wav"
        (audio_dir / name).write_bytes(raw)
        manifests[split].append({"audio": f"audio/{name}", "text": row["text"].strip(), "language": "en", "speaker_id": str(row["speaker_id"]), "sha256": digest})
    for split, entries in manifests.items():
        (out / f"{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in entries), encoding="utf-8")
    return {split: len(entries) for split, entries in manifests.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--per-split", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    print(prepare({"train": args.train, "validation": args.validation}, args.out, args.per_split, args.seed))


if __name__ == "__main__":
    main()

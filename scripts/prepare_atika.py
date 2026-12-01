"""Extract an Atika88 category tar into trainer manifests, speaker-disjoint by the dataset's own splits."""
import argparse
import csv
import hashlib
import io
import json
import tarfile
import wave
from pathlib import Path

import soundfile as sf
import numpy as np


def load_split(meta_path, category, split):
    with open(meta_path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == split and row["category"] == category and row["is_synthetic"] != "True":
                yield {"wav_name": row["wav_name"], "path": row["audio_path"], "text": row["transcript"].strip(),
                       "duration": float(row["duration_sec"])}


def convert(raw, rate, channels):
    if rate != 16000 or channels != 1:
        raise ValueError(f"expected 16 kHz mono, got {rate} Hz x {channels}")
    samples, _ = sf.read(io.BytesIO(raw), dtype="int16", always_2d=True)
    frames = samples[:, 0]
    if not 0 < len(frames) <= 480000:
        return None
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(frames.tobytes())
    return out.getvalue()


def extract(tar, wanted):
    out = {}
    with tarfile.open(tar) as handle:
        for info in handle:
            if info.isfile() and info.name in wanted:
                out[info.name] = handle.extractfile(info).read()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--tar", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--category", default="Imperative")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "audio").mkdir()

    manifests, seen = {}, set()
    index = 0
    for split in ("train", "val", "test"):
        rows = list(load_split(args.metadata, args.category, split))
        # ponytail: tar member names collide across speakers (01.wav everywhere), so match the full path
        audio = extract(args.tar, {r["path"] for r in rows})
        entries = []
        for row in rows:
            raw = audio.get(row["path"])
            if raw is None:
                continue
            pcm = convert(raw, 16000, 1)
            if pcm is None:
                continue
            digest = hashlib.sha256(pcm).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            name = f"{index:06d}-{digest[:12]}.wav"
            (out / "audio" / name).write_bytes(pcm)
            entries.append({"audio": f"audio/{name}", "text": row["text"], "language": "id",
                            "speaker_id": row["path"].split("/")[4], "sha256": digest})
            index += 1
        manifests[split] = entries
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in entries), encoding="utf-8")
        print(f"  {split}: {len(entries)} clips")
    print({s: len(e) for s, e in manifests.items()})


if __name__ == "__main__":
    main()

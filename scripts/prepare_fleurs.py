"""Extract FLEURS Indonesian and English audio into trainer manifests."""
import argparse
import hashlib
import io
import json
import wave
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

CHANNELS = ("id", "en")


def convert(raw):
    samples, rate = sf.read(io.BytesIO(raw), dtype="int16", always_2d=True)
    if rate != 16000 or samples.shape[1] != 1:
        raise ValueError(f"expected 16 kHz mono, got {rate} Hz x {samples.shape[1]}")
    frames = samples[:, 0]
    if not 0 < len(frames) <= 480000:
        return None
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(frames.tobytes())
    return out.getvalue()


def read(path, language):
    table = pq.read_table(path, columns=["audio", "transcription", "id"])
    return [{"raw": row["audio"]["bytes"], "text": row["transcription"].strip(), "language": language, "fleurs_id": row["id"]}
            for row in table.to_pylist() if row["transcription"] and row["transcription"].strip()]


def prepare(out, id_train, id_validation, id_test, en_validation, per_split, seed):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "audio").mkdir()
    manifests, hashes = {}, {}
    index = 0
    for split, path, language, limit in (("id-train", id_train, "id", per_split),
                                         ("id-val", id_validation, "id", per_split),
                                         ("id-test", id_test, "id", 0),
                                         ("en-val", en_validation, "en", per_split)):
        rows = read(path, language)
        if seed:
            import random
            random.Random(seed).shuffle(rows)
        entries = []
        for row in (rows if limit == 0 else rows[:limit]):
            raw = convert(row["raw"])
            if raw is None:
                continue
            digest = hashlib.sha256(raw).hexdigest()
            if digest in hashes:
                where = hashes[digest]
                print(f"  {'WARN cross-split duplicate' if where != split else 'skip duplicate'} in {split}: fleurs id {row['fleurs_id']}")
                continue
            hashes[digest] = split
            name = f"{index:06d}-{digest[:12]}.wav"
            (out / "audio" / name).write_bytes(raw)
            entries.append({"audio": f"audio/{name}", "text": row["text"], "language": language,
                            "fleurs_id": row["fleurs_id"], "sha256": digest})
            index += 1
        manifests[split] = entries
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in entries), encoding="utf-8")
    return {split: len(entries) for split, entries in manifests.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--id-train", type=Path, required=True)
    p.add_argument("--id-validation", type=Path, required=True)
    p.add_argument("--id-test", type=Path, required=True)
    p.add_argument("--en-validation", type=Path, required=True)
    p.add_argument("--per-split", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    print(prepare(args.out, args.id_train, args.id_validation, args.id_test, args.en_validation, args.per_split, args.seed))


if __name__ == "__main__":
    main()

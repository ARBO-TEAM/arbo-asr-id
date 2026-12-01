"""Extract FLEURS Indonesian audio from the official TSV + tar.gz layout into trainer manifests."""
import argparse
import csv
import hashlib
import io
import json
import random
import tarfile
import wave
from pathlib import Path

import soundfile as sf
import numpy as np

COLUMNS = ("id", "file", "raw", "clean", "words", "seconds", "gender")


def load_tsv(path, audio_dir):
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        for fields in reader:
            if len(fields) != len(COLUMNS):
                raise ValueError(f"{path}:{reader.line_num}: expected {len(COLUMNS)} fields, got {len(fields)}")
            row = dict(zip(COLUMNS, fields))
            yield {"fleurs_id": row["file"], "text": row["clean"].strip(), "audio": audio_dir / row["file"]}


def convert(samples, rate):
    if rate != 16000 or samples.ndim != 2 or samples.shape[1] != 1:
        raise ValueError(f"expected 16 kHz mono, got {rate} Hz x {samples.shape}")
    frames = samples[:, 0]
    if not 0 < len(frames) <= 480000:
        return None
    frames = np.clip(frames, -1.0, 1.0)
    pcm = (frames * 32767).astype(np.int16)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(pcm.tobytes())
    return out.getvalue()


def extract(tarball, members):
    """Return {member name: wav bytes} for requested members."""
    wanted, out = set(members), {}
    with tarfile.open(tarball, "r:gz") as tar:
        for info in tar:
            name = Path(info.name).name
            if name in wanted and info.isfile():
                handle = tar.extractfile(info)
                samples, rate = sf.read(io.BytesIO(handle.read()), dtype="float32", always_2d=True)
                out[name] = convert(samples, rate)
    return out


def prepare(out, tsvs, tars, per_split, seed):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "audio").mkdir()
    manifests, seen = {}, {}
    index = 0
    rng = random.Random(seed)
    for split, tsv, tar in zip(("id-train", "id-val", "id-test"), tsvs, tars):
        rows = list(load_tsv(tsv, Path(".")))
        if split != "id-test":
            rng.shuffle(rows)
            rows = rows[:per_split]
        audio = extract(tar, [r["fleurs_id"] for r in rows])
        entries = []
        for row in rows:
            raw = audio.get(row["fleurs_id"])
            if raw is None:
                continue
            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen:
                print(f"  skip duplicate in {split}: {row['fleurs_id']} (also {seen[digest]})")
                continue
            seen[digest] = split
            name = f"{index:06d}-{digest[:12]}.wav"
            (out / "audio" / name).write_bytes(raw)
            entries.append({"audio": f"audio/{name}", "text": row["text"], "language": "id",
                            "fleurs_id": row["fleurs_id"], "sha256": digest})
            index += 1
        manifests[split] = entries
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in entries), encoding="utf-8")
        print(f"  {split}: {len(entries)} clips ({len(rows) - len(entries)} skipped)")
    return {split: len(entries) for split, entries in manifests.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--train", type=Path, required=True, help="train.tsv")
    p.add_argument("--validation", type=Path, required=True, help="dev.tsv")
    p.add_argument("--test", type=Path, required=True, help="test.tsv")
    p.add_argument("--train-tar", type=Path, required=True)
    p.add_argument("--validation-tar", type=Path, required=True)
    p.add_argument("--test-tar", type=Path, required=True)
    p.add_argument("--per-split", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    print(prepare(args.out, [args.train, args.validation, args.test],
                  [args.train_tar, args.validation_tar, args.test_tar], args.per_split, args.seed))


if __name__ == "__main__":
    main()

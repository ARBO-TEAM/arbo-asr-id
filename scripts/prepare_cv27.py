"""Prepare CV27 Indonesian train/dev audio as 16 kHz mono WAV; never read test splits."""
import argparse
import csv
import io
import json
import math
import os
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

PREFIX = "cv-corpus-27.0-2026-09-11/id/"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "audio").mkdir()
    rows = {}
    with tarfile.open(args.archive, "r:gz") as archive:
        for split in ("train", "dev"):
            stream = archive.extractfile(PREFIX + split + ".tsv")
            with io.TextIOWrapper(stream, encoding="utf-8", newline="") as source:
                entries = list(csv.DictReader(source, delimiter="\t"))
            for row in entries:
                name = row["path"]
                if not name or Path(name).name != name or not row["sentence"].strip():
                    raise ValueError(f"Invalid input row in {split}")
                key = PREFIX + "clips/" + name
                if key in rows:
                    raise ValueError(f"Duplicate audio path: {key}")
                rows[key] = (split, row["sentence"].strip())
    expected = len(rows)
    manifests = {"train": [], "dev": []}
    with tarfile.open(args.archive, "r:gz") as archive:
        for member in archive:
            if member.name not in rows:
                continue
            if not member.isfile() or member.size > 10_000_000:
                raise ValueError(f"Invalid archive member: {member.name}")
            split, text = rows.pop(member.name)
            audio, rate = sf.read(io.BytesIO(archive.extractfile(member).read()), dtype="float32", always_2d=True)
            audio = audio.mean(axis=1)
            if rate != 16000:
                divisor = math.gcd(rate, 16000)
                audio = resample_poly(audio, 16000 // divisor, rate // divisor)
            if not 8000 <= len(audio) <= 480000 or not np.isfinite(audio).all():
                raise ValueError(f"Invalid audio: {member.name}")
            name = Path(member.name).stem + ".wav"
            dest = args.output / "audio" / name
            if dest.exists():
                raise ValueError(f"Duplicate output: {name}")
            sf.write(dest, audio, 16000, subtype="PCM_16")
            manifests[split].append({"audio": f"audio/{name}", "text": text, "language": "id"})
            if sum(map(len, manifests.values())) % 1000 == 0:
                print(f"prepared {sum(map(len, manifests.values()))}/{expected}", flush=True)
    if rows:
        raise ValueError(f"Missing {len(rows)} audio files")
    for split, entries in manifests.items():
        path = args.output / f"{split}.jsonl"
        with path.open("x", encoding="utf-8") as output:
            for row in entries:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{split}: {len(entries)}", flush=True)
    (args.output / "COMPLETE").write_text("ok\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Extract a small, speaker-disjoint Indonesian pilot without trusting tar paths."""
import argparse
import csv
import hashlib
import io
import json
import random
import tarfile
import wave
from pathlib import Path


def prepare(metadata, archive, out, per_split, seed):
    if per_split < 1:
        raise ValueError("per_split must be positive")
    with Path(metadata).open(encoding="utf-8-sig", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["category"] == "Imperative" and row["speaker_type"] == "human" and row["split"] in ("train", "val", "test")]
    speakers = {}
    for row in rows:
        if not row["speaker_id"] or not row["transcript"].strip():
            raise ValueError("missing speaker or transcript")
        previous = speakers.setdefault(row["speaker_id"], row["split"])
        if previous != row["split"]:
            raise ValueError("speaker appears in multiple splits")
    rng = random.Random(seed)
    selected = []
    for split in ("train", "val", "test"):
        candidates = [r for r in rows if r["split"] == split]
        rng.shuffle(candidates)
        selected.extend(candidates[:per_split])
    if not selected:
        raise ValueError("no matching samples")
    selected_by_path = {r["audio_path"]: r for r in selected}
    if len(selected_by_path) != len(selected):
        raise ValueError("duplicate audio path")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    audio_dir = out / "audio"
    audio_dir.mkdir()
    manifests = {s: [] for s in ("train", "val", "test")}
    seen_hashes = {}
    with tarfile.open(archive, "r") as tar:
        for member in tar:
            row = selected_by_path.get(member.name)
            if row is None:
                continue
            if not member.isfile() or member.size > 2_000_000:
                raise ValueError(f"invalid archive member: {member.name}")
            data = tar.extractfile(member).read()
            with wave.open(io.BytesIO(data), "rb") as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000) or not 0 < wav.getnframes() <= 480000:
                    raise ValueError(f"invalid WAV: {member.name}")
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen_hashes and seen_hashes[digest] != row["split"]:
                raise ValueError("duplicate audio across splits")
            seen_hashes[digest] = row["split"]
            filename = f"{len(seen_hashes):06d}-{digest[:12]}.wav"
            (audio_dir / filename).write_bytes(data)
            manifests[row["split"]].append({"audio": f"audio/{filename}", "text": row["transcript"].strip(), "language": "id", "speaker_id": row["speaker_id"], "source_path": member.name, "sha256": digest})
            del selected_by_path[member.name]
    if selected_by_path:
        raise ValueError(f"missing {len(selected_by_path)} selected archive members")
    for split, entries in manifests.items():
        (out / f"{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in entries), encoding="utf-8")
    return {split: len(entries) for split, entries in manifests.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("metadata", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--per-split", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    print(prepare(args.metadata, args.archive, args.out, args.per_split, args.seed))


if __name__ == "__main__":
    main()

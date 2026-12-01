"""Concatenate train manifests with replay repetition to hit a language ratio."""
import argparse
import json
import os
import random
from pathlib import Path


def load(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def rebase(rows, source, target):
    source_root = Path(source).resolve().parent
    target_root = Path(target).resolve().parent
    return [{**row, "audio": os.path.relpath((source_root / row["audio"]).resolve(), target_root)} for row in rows]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--primary", type=Path, required=True)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--ratio", type=float, default=0.25, help="replay share of the mixed manifest")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    primary, replay = load(args.primary), load(args.replay)
    if not primary or not replay:
        raise SystemExit("empty manifest")
    wanted = round(len(primary) * args.ratio / (1 - args.ratio))
    replay = rebase(replay, args.replay, args.out)
    drawn = [replay[i] for i in random.Random(args.seed).choices(range(len(replay)), k=wanted)]
    rows = rebase(primary, args.primary, args.out) + drawn
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(primary)} primary + {len(drawn)} replay = {len(rows)} clips -> {args.out}")


if __name__ == "__main__":
    main()

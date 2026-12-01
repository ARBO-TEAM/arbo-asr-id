"""Mix Indonesian train with unique (no-replacement) English replay, rebasing paths."""
import argparse
import json
import os
import random
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rebase(items, source, target):
    root, out = source.resolve().parent, target.resolve().parent
    return [{**r, "audio": os.path.relpath((root / r["audio"]).resolve(), out)} for r in items]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--primary", type=Path, required=True)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--ratio", type=float, required=True, help="replay share of the total, 0-1")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    primary = rows(args.primary)
    replay = [r for r in rows(args.replay) if r["audio"] not in {q["audio"] for q in primary}]
    wanted = round(len(primary) * args.ratio / (1 - args.ratio))
    if wanted > len(replay):
        raise SystemExit(f"replay pool too small: need {wanted}, have {len(replay)} unique")
    drawn = [replay[i] for i in random.Random(args.seed).sample(range(len(replay)), wanted)]

    primary = rebase(primary, args.primary, args.out)
    drawn = rebase(drawn, args.replay, args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in primary + drawn), encoding="utf-8")
    print(f"{len(primary)} primary + {wanted} unique replay ({args.ratio:.0%}) -> {args.out}")


if __name__ == "__main__":
    main()

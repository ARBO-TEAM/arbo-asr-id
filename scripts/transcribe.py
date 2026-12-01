"""Transcribe a manifest with a chosen Whisper .cact archive and write scored pairs."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--language", default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    from cactus.agent.whistle import Whistle

    model = Whistle(weights=str(args.weights))
    root = args.manifest.parent
    pairs = []
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        audio = root / row["audio"]
        result = model.transcribe(str(audio), language=args.language)
        pairs.append({"audio": row["audio"], "reference": row["text"], "hypothesis": result.get("text", ""), "detected": result.get("language", ""), "language": row["language"]})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pairs), encoding="utf-8")
    print(f"{len(pairs)} utterances -> {args.out}")


if __name__ == "__main__":
    main()

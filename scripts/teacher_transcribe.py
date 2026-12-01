"""Transcribe a development manifest with the verified whisper.cpp teacher."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("manifest", type=Path)
parser.add_argument("model", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--limit", type=int, default=0)
args = parser.parse_args()
rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
if args.limit:
    rows = rows[:args.limit]
if args.output.exists():
    sys.exit("Output exists; refusing to overwrite")
with args.output.open("x", encoding="utf-8") as output:
    for index, row in enumerate(rows, 1):
        audio = (args.manifest.parent / row["audio"]).resolve(strict=True)
        result = subprocess.run(["whisper-cli", "-m", str(args.model), "-f", str(audio), "-l", "id", "-t", "4", "-nt", "-np", "-nf", "-bs", "1", "-bo", "1"], capture_output=True, text=True, check=True, timeout=180)
        prediction = result.stdout.strip()
        output.write(json.dumps({"audio": row["audio"], "reference": row["text"], "hypothesis": prediction, "language": "id"}, ensure_ascii=False) + "\n")
        output.flush()
        if index % 25 == 0:
            print(f"transcribed {index}/{len(rows)}", flush=True)
print(f"{len(rows)} utterances -> {args.output}", flush=True)

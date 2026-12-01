"""Score paired transcriptions with corpus WER and CER."""
import argparse
import json
import sys
from pathlib import Path


def normalizer(language):
    from whisper_normalizer.basic import BasicTextNormalizer
    from whisper_normalizer.english import EnglishTextNormalizer
    return EnglishTextNormalizer() if language == "en" else BasicTextNormalizer()


def distance(reference, hypothesis):
    row = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, 1):
        diagonal, row[0] = row[0], i
        for j, hyp in enumerate(hypothesis, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (ref != hyp))
    return row[-1]


def corpus_error(pairs, normalise=True, by_character=False):
    edits, units = 0, 0
    for reference, hypothesis, language in pairs:
        if normalise:
            normalize = normalizer(language)
            reference, hypothesis = normalize(reference), normalize(hypothesis)
        ref = list(reference.replace(" ", "")) if by_character else reference.split()
        hyp = list(hypothesis.replace(" ", "")) if by_character else hypothesis.split()
        edits, units = edits + distance(ref, hyp), units + len(ref)
    return edits, units


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pairs", type=Path, help="JSONL with reference, hypothesis and language")
    p.add_argument("--cer", action="store_true")
    args = p.parse_args()
    pairs = [(r["reference"], r["hypothesis"], r["language"]) for r in map(json.loads, args.pairs.read_text(encoding="utf-8").splitlines()) if r.get("reference") is not None and r.get("hypothesis") is not None]
    if not pairs:
        sys.exit("no scored pairs")
    edits, units = corpus_error(pairs, by_character=args.cer)
    print(json.dumps({"metric": "cer" if args.cer else "wer", "edits": edits, "units": units, "rate": edits / units if units else None, "utterances": len(pairs)}))


if __name__ == "__main__":
    main()

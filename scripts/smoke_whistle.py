"""Run a synthetic compatibility check; output is not a quality measurement."""
import argparse
import json
import math
import struct
import wave
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/upstream/whistle-ad73f146/checkpoints/whistle.safetensors"
TOKENIZER = ROOT / "data/upstream/needle3-c95d25b4/tokenizer/tokenizer"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path, help="A new empty output directory")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)

    from cactus.model import tokenizer
    from cactus.model.whistle_finetune import build_main, finetune_main

    tokenizer.TOKENIZER_PREFIX = str(TOKENIZER)
    audio = out / "tone.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"".join(struct.pack("<h", int(2000 * math.sin(2 * math.pi * 440 * i / 16000))) for i in range(16000)))
    manifests = {}
    for split in ("train", "validation", "development"):
        path = out / f"{split}.jsonl"
        path.write_text("".join(json.dumps({"audio": str(audio), "text": text, "language": lang}) + "\n" for text, lang in (("selamat pagi", "id"), ("good morning", "en"))), encoding="utf-8")
        manifests[split] = str(path)
    adapter = out / "smoke.safetensors"
    finetune_main(SimpleNamespace(train=manifests["train"], validation=manifests["validation"], test=manifests["development"], language=None, tokens=None, checkpoint=str(BASE), epochs=1, batch_size=1, lr=1e-4, lora_rank=4, lora_alpha=8.0, seed=0, checkpoint_dir=str(out), out=str(adapter)))
    archive = out / "smoke.cact"
    build_main(SimpleNamespace(checkpoint=str(BASE), lora=str(adapter), out=str(archive), layers=None, platform=None, upload=False))
    from cactus.agent.whistle import Whistle, languages
    assert "id" in languages(str(archive)), "Exported archive does not list Indonesian"
    model = Whistle(weights=str(archive))
    for language in ("id", "en", None):
        result = model.transcribe(str(audio), language=language)
        assert isinstance(result.get("text"), str), result
        print(f"language={language}: {result}")
    print("Synthetic smoke test passed; this does not measure recognition quality.")


if __name__ == "__main__":
    main()

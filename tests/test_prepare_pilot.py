import csv
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_pilot import prepare


def wav_bytes(sample=0):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(sample.to_bytes(2, "little", signed=True) * 16000)
    return out.getvalue()


class PreparePilotTest(unittest.TestCase):
    def test_disjoint_speakers_and_valid_audio_are_required(self):
        import tarfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            archive = root / "audio.tar"
            with tarfile.open(archive, "w") as tar:
                for sample, name in enumerate(("a.wav", "b.wav")):
                    data = wav_bytes(sample)
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            meta = root / "metadata.csv"
            fields = ["audio_path", "split", "speaker_id", "speaker_type", "category", "transcript"]
            with meta.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows([
                    dict(audio_path="a.wav", split="train", speaker_id="A", speaker_type="human", category="Imperative", transcript="selamat"),
                    dict(audio_path="b.wav", split="val", speaker_id="B", speaker_type="human", category="Imperative", transcript="pagi"),
                ])
            prepare(meta, archive, root / "output", 10, 3)
            train = json.loads((root / "output/train.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(train["language"], "id")
            self.assertEqual(train["text"], "selamat")
            self.assertTrue((root / "output" / train["audio"]).is_file())
            with meta.open("a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fields).writerow(dict(audio_path="b.wav", split="val", speaker_id="A", speaker_type="human", category="Imperative", transcript="pagi"))
            with self.assertRaisesRegex(ValueError, "speaker"):
                prepare(meta, archive, root / "other", 10, 3)


if __name__ == "__main__":
    unittest.main()

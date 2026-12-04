import array
import io
import math
import random
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.vad_trim import (
    trim_silence_samples,
    trim_silence_wav_bytes,
    trim_silence_wav_file,
)
from web_demo.server import ServerState, TranscribeRequest, run_transcription

SR = 16000


def _make_sine(duration_sec: float, amp: float = 0.5, freq: float = 440.0, sr: int = SR) -> list[float]:
    n = int(sr * duration_sec)
    return [amp * math.sin(2.0 * math.pi * freq * i / sr) for i in range(n)]


def _make_silence(duration_sec: float, sr: int = SR) -> list[float]:
    return [0.0] * int(sr * duration_sec)


def _float_to_wav_bytes(samples: list[float], sr: int = SR, nchannels: int = 1) -> bytes:
    pcm = array.array(
        "h",
        (max(-32768, min(32767, int(round(s * 32767.0)))) for s in samples),
    )
    if sys.byteorder != "little":
        pcm.byteswap()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(nchannels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _wav_duration_sec(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return wf.getnframes() / wf.getframerate()


class _FailIfCalledModel:
    def __init__(self) -> None:
        self.called = False

    def transcribe(self, *args, **kwargs):
        self.called = True
        raise AssertionError("model.transcribe must not be called for empty speech")


class VadTrimTest(unittest.TestCase):
    def test_pure_silence_returns_no_speech(self):
        silence = _make_silence(2.0)
        trimmed_samples, has_speech_samples = trim_silence_samples(silence, sr=SR)
        self.assertFalse(has_speech_samples)
        self.assertEqual(len(trimmed_samples), 0)

        wav_bytes = _float_to_wav_bytes(silence)
        trimmed_wav, has_speech_wav = trim_silence_wav_bytes(wav_bytes)
        self.assertFalse(has_speech_wav)
        self.assertEqual(trimmed_wav, b"")

    def test_low_level_white_noise_returns_no_speech(self):
        rng = random.Random(42)
        noise = [rng.gauss(0.0, 0.001) for _ in range(SR * 2)]
        trimmed, has_speech = trim_silence_samples(noise, sr=SR)
        self.assertFalse(has_speech)
        self.assertEqual(len(trimmed), 0)

        trimmed_wav, has_speech_wav = trim_silence_wav_bytes(_float_to_wav_bytes(noise))
        self.assertFalse(has_speech_wav)
        self.assertEqual(trimmed_wav, b"")

    def test_single_click_does_not_trigger_speech(self):
        samples = _make_silence(1.0)
        samples[SR // 2] = 0.8
        trimmed, has_speech = trim_silence_samples(samples, sr=SR)
        self.assertFalse(has_speech)
        self.assertEqual(len(trimmed), 0)

    def test_short_speech_with_leading_and_trailing_silence(self):
        samples = _make_silence(1.5) + _make_sine(0.5, amp=0.5) + _make_silence(1.5)
        trimmed, has_speech = trim_silence_samples(samples, sr=SR, pad_ms=200)
        self.assertTrue(has_speech)
        dur = len(trimmed) / SR
        self.assertGreaterEqual(dur, 0.85)
        self.assertLess(dur, 1.2)

        trimmed_wav, has_speech_wav = trim_silence_wav_bytes(_float_to_wav_bytes(samples), pad_ms=200)
        self.assertTrue(has_speech_wav)
        wav_dur = _wav_duration_sec(trimmed_wav)
        self.assertGreaterEqual(wav_dur, 0.85)
        self.assertLess(wav_dur, 1.2)

    def test_quiet_minus_26db_speech_preserved(self):
        samples = _make_silence(1.0) + _make_sine(0.5, amp=0.05) + _make_silence(1.0)
        trimmed, has_speech = trim_silence_samples(samples, sr=SR, pad_ms=200)
        self.assertTrue(has_speech)
        dur = len(trimmed) / SR
        self.assertGreaterEqual(dur, 0.85)
        self.assertLess(dur, 1.2)
        self.assertGreater(max(abs(s) for s in trimmed), 0.04)

        trimmed_wav, has_speech_wav = trim_silence_wav_bytes(_float_to_wav_bytes(samples), pad_ms=200)
        self.assertTrue(has_speech_wav)
        self.assertGreaterEqual(_wav_duration_sec(trimmed_wav), 0.85)

    def test_wav_file_helper_and_non_16bit_passthrough(self):
        samples = _make_silence(1.0) + _make_sine(0.4, amp=0.4) + _make_silence(1.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "in.wav"
            dst = Path(tmpdir) / "out.wav"
            src.write_bytes(_float_to_wav_bytes(samples))
            self.assertTrue(trim_silence_wav_file(src, dst, pad_ms=200))
            self.assertTrue(dst.is_file())
            self.assertLess(_wav_duration_sec(dst.read_bytes()), 1.0)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(1)
            wf.setframerate(SR)
            wf.writeframes(bytes([128] * 1600))
        raw_8bit = buf.getvalue()
        out_bytes, has_speech = trim_silence_wav_bytes(raw_8bit)
        self.assertTrue(has_speech)
        self.assertEqual(out_bytes, raw_8bit)

    def test_server_run_transcription_skips_model_on_pure_silence(self):
        model = _FailIfCalledModel()
        state = ServerState(
            model=model,
            model_name="dummy.cact",
            model_size_mb=1.0,
            default_keywords=(),
        )
        req = TranscribeRequest(
            wav_bytes=_float_to_wav_bytes(_make_silence(1.5)),
            language="id",
            itn=True,
            keywords=None,
        )
        resp = run_transcription(state, req)
        self.assertFalse(model.called)
        self.assertEqual(resp["text"], "")
        self.assertEqual(resp["raw_text"], "")
        self.assertEqual(resp["language"], "id")
        self.assertEqual(resp["ttft_ms"], 0.0)
        self.assertEqual(resp["decode_tps"], 0.0)
        self.assertGreaterEqual(resp["elapsed_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()

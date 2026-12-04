from __future__ import annotations

import array
import io
import math
import sys
import wave
from pathlib import Path
from typing import Any, Sequence

FRAME_MS = 20
DEFAULT_PAD_MS = 250
MIN_SPEECH_RMS = 0.0035
NOISE_FLOOR_PERCENTILE = 0.15
NOISE_FLOOR_MULTIPLIER = 2.5
PEAK_RMS_RATIO = 0.08
MIN_CONSECUTIVE_FRAMES = 2


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    pos = (n - 1) * q
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _find_speech_bounds(
    frame_rms: list[float],
    frame_len: int,
    total_frames: int,
    sr: int,
    pad_ms: int,
) -> tuple[int, int] | None:
    if not frame_rms or total_frames <= 0:
        return None

    peak_rms = max(frame_rms)
    if peak_rms < MIN_SPEECH_RMS:
        return None

    noise_floor = _percentile(frame_rms, NOISE_FLOOR_PERCENTILE)
    thresh = max(
        MIN_SPEECH_RMS,
        noise_floor * NOISE_FLOOR_MULTIPLIER,
        peak_rms * PEAK_RMS_RATIO,
    )

    first_speech: int | None = None
    last_speech: int | None = None
    run_start: int | None = None

    for idx, rms in enumerate(frame_rms):
        if rms >= thresh:
            if run_start is None:
                run_start = idx
        elif run_start is not None:
            if idx - run_start >= MIN_CONSECUTIVE_FRAMES:
                if first_speech is None:
                    first_speech = run_start
                last_speech = idx - 1
            run_start = None

    if run_start is not None and len(frame_rms) - run_start >= MIN_CONSECUTIVE_FRAMES:
        if first_speech is None:
            first_speech = run_start
        last_speech = len(frame_rms) - 1

    if first_speech is None or last_speech is None:
        return None

    pad_frames = max(0, int(sr * pad_ms / 1000))
    start = max(0, first_speech * frame_len - pad_frames)
    end = min(total_frames, (last_speech + 1) * frame_len + pad_frames)
    return start, end


def trim_silence_samples(
    samples: Sequence[float] | Any,
    sr: int = 16000,
    pad_ms: int = DEFAULT_PAD_MS,
) -> tuple[Any, bool]:
    total = len(samples)
    if total == 0:
        return samples[:0], False

    frame_len = max(1, int(sr * (FRAME_MS / 1000.0)))
    frame_rms: list[float] = []
    for start in range(0, total, frame_len):
        chunk = samples[start : min(start + frame_len, total)]
        count = len(chunk)
        sum_sq = sum(float(s) * float(s) for s in chunk)
        frame_rms.append(math.sqrt(sum_sq / count))

    bounds = _find_speech_bounds(frame_rms, frame_len, total, sr, pad_ms)
    if bounds is None:
        return samples[:0], False

    trim_start, trim_end = bounds
    return samples[trim_start:trim_end], True


def trim_silence_wav_bytes(
    wav_bytes: bytes,
    pad_ms: int = DEFAULT_PAD_MS,
) -> tuple[bytes, bool]:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf_in:
            if wf_in.getsampwidth() != 2 or wf_in.getcomptype() != "NONE":
                return wav_bytes, True
            nchannels = wf_in.getnchannels()
            framerate = wf_in.getframerate()
            raw_frames = wf_in.readframes(wf_in.getnframes())
    except (wave.Error, EOFError, ValueError):
        return wav_bytes, True

    if nchannels <= 0 or framerate <= 0:
        return wav_bytes, True

    if not raw_frames:
        return b"", False

    if len(raw_frames) % (2 * nchannels) != 0:
        return wav_bytes, True

    samples = array.array("h")
    samples.frombytes(raw_frames)
    if sys.byteorder != "little":
        samples.byteswap()

    total_frames = len(samples) // nchannels
    if total_frames == 0:
        return b"", False

    frame_len = max(1, int(framerate * (FRAME_MS / 1000.0)))
    frame_rms: list[float] = []
    for start in range(0, total_frames, frame_len):
        end = min(start + frame_len, total_frames)
        chunk = samples[start * nchannels : end * nchannels]
        sum_sq = sum(s * s for s in chunk)
        frame_rms.append(math.sqrt(sum_sq / len(chunk)) / 32768.0)

    bounds = _find_speech_bounds(frame_rms, frame_len, total_frames, framerate, pad_ms)
    if bounds is None:
        return b"", False

    trim_start, trim_end = bounds
    trimmed = samples[trim_start * nchannels : trim_end * nchannels]
    if sys.byteorder != "little":
        trimmed.byteswap()

    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as wf_out:
        wf_out.setnchannels(nchannels)
        wf_out.setsampwidth(2)
        wf_out.setframerate(framerate)
        wf_out.writeframes(trimmed.tobytes())
    return out_buf.getvalue(), True


def trim_silence_wav_file(
    src_path: str | Path,
    dst_path: str | Path,
    pad_ms: int = DEFAULT_PAD_MS,
) -> bool:
    raw_bytes = Path(src_path).read_bytes()
    trimmed_bytes, has_speech = trim_silence_wav_bytes(raw_bytes, pad_ms=pad_ms)
    if not has_speech:
        return False
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(trimmed_bytes)
    return True

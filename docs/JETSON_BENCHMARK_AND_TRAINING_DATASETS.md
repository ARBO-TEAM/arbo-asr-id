# Jetson Orin Nano Benchmark Analysis & Next-Stage Training Datasets

## 1. Is Cactus (`whistle-id-v4-distill.cact`) Worth Improving Further?

**Yes — especially for ultra-low-latency, CPU-only, or power-constrained edge targets.**

Measured on NVIDIA Jetson Orin Nano (4 Dec 2026, 100 samples per split, `braillify-daemon.service` stopped during runs):

| Model | Size | GigaSpeech 2 dev (id) WER (RTF) | GigaSpeech 2 test (id) WER (RTF) | Common Voice dev (id) WER (RTF) | Common Voice test (id) WER (RTF) | LibriSpeech val (en) WER (RTF) | LibriSpeech test (en) WER (RTF) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `whistle-id-v4-distill.cact` | 29.4 MB | 20.27% (**0.028**) | 65.36% (**0.027**) | 22.74% (**0.023**) | 19.67% (**0.020**) | 6.21% (**0.022**) | 7.33% (**0.020**) |
| Whisper `tiny` (`id` / `en`) | 75 MB | 41.64% (0.040) | 76.56% (0.082) | 57.50% (0.045) | 56.17% (0.068) | 5.44% (0.032) | 5.67% (0.027) |
| Whisper `tiny` fine-tuned `id` (`q5_0`) | 29 MB | 19.04% (0.033) | 50.36% (0.036) | 27.86% (0.029) | 31.17% (0.026) | — | — |
| Whisper `small` | 466 MB | 20.59% (0.087) | 52.40% (0.145) | 23.10% (0.081) | 19.17% (0.073) | 3.55% (0.089) | 3.80% (0.075) |
| Whisper `medium` (`q5_0`) | 515 MB | 17.95% (0.141) | 42.50% (0.251) | 17.62% (0.152) | 9.67% (0.147) | 3.37% (0.162) | 2.99% (0.132) |
| Whisper `large-v3-turbo` (`q5_0`) | 548 MB | **15.82%** (0.126) | 40.03% (0.266) | 10.00% (0.162) | 6.83% (0.171) | **2.96%** (0.165) | **2.99%** (0.130) |
| Whisper `maleo-id turbo` (`q5_0`) | 548 MB | 16.46% (0.127) | **39.30%** (0.262) | **9.05%** (0.162) | **5.67%** (0.171) | — | — |

*(Whisper rows were measured through `braillify-core`'s resident `libwhisper.so` + Silero VAD `ggml-silero-v6.2.0.bin` CUDA pipeline; `whistle-id-v4-distill.cact` ran through `cactus-compute==4.3.1` / `libcactus.so` on CPU.)*

### Key Takeaways

1. **Speed advantage is massive:** `whistle-id-v4-distill.cact` runs at **RTF 0.020–0.028** (35.7x–50x real time) — **4.5x–9.9x faster** than `large-v3-turbo q5_0` (78%–90% shorter processing time) and **15%–25% faster** than `whisper tiny fine-tuned` while running on CPU without consuming GPU memory.
2. **Already competitive with `small` on clean read speech:** On Common Voice ID (`22.74%` dev / `19.67%` test), `v4-distill` beats `whisper tiny fine-tuned` (`27.86%` / `31.17%`) and matches `whisper small` (`23.10%` / `19.17%`) at 1/16th the disk size.
3. **Clear room to improve on conversational & noisy Indonesian:**
   - GigaSpeech 2 dev (`20.27%` vs `15.82%` on `large-v3-turbo`) and GigaSpeech 2 test (`65.36%` vs `40.03%`) show the main remaining gap.
   - Common Voice ID still has ~10–13 WER points of headroom compared to `large-v3-turbo` / `maleo-id` (`5.67%–6.83%`).
   - LibriSpeech EN (`6.21%` / `7.33%` vs `2.96%` / `2.99%`) can also be tightened without hurting Indonesian if English anchor shards are kept in the mix.

---

## 2. Datasets Available to Train Next

To close the gap on conversational Indonesian, diverse accents, and English code-switching without leaking evaluation splits:

| Dataset | Repo / Source | Training Splits to Use | Held-Out Splits (DO NOT TRAIN ON) | Purpose |
| --- | --- | --- | --- | --- |
| **GigaSpeech 2 (Indonesian)** | [`speechcolab/gigaspeech2`](https://huggingface.co/datasets/speechcolab/gigaspeech2) | `data/id/train_refined.tsv` + `data/id/train/0.tar.gz` .. `4.tar.gz` | `data/id/dev.*`, `data/id/test.*` | Spontaneous / conversational YouTube Indonesian speech (`train_refined` is high-confidence filtered). Not in `v4-distill` yet. |
| **Common Voice 26.0 (Indonesian)** | Mozilla Data Collective (`cv-corpus-26.0-2026-06-12/id`) | `train.tsv` (and deduplicated `validated.tsv` minus `dev`/`test`) | `dev.tsv`, `test.tsv` | Clean read Indonesian across diverse speakers and microphones. |
| **LibriSpeech ASR (English)** | [`openslr/librispeech_asr`](https://huggingface.co/datasets/openslr/librispeech_asr) | `clean/train.100/*.parquet`, `clean/train.360/*.parquet` | `clean/validation/*.parquet`, `clean/test/*.parquet` | English anchor to reduce EN WER toward ~3% and preserve ID–EN code-switching. |
| **Pseudo-Labeled Teacher Corpus (`large-v3-turbo` / `maleo-id`)** | Self-generated from raw Indonesian audio (e.g. GigaSpeech 2 raw or YODAS2) | Unlabeled / noisy Indonesian segments transcribed by `large-v3-turbo` | Any dev/test audio | Distills `large-v3-turbo` accuracy into the 29 MB `.cact` architecture. |

---

## 3. How to Fetch Each Dataset

### A. GigaSpeech 2 Indonesian (`speechcolab/gigaspeech2`)

Requires a Hugging Face account with dataset terms accepted and `HF_TOKEN` exported.

```bash
export HF_TOKEN="hf_your_token_here"
pip install huggingface_hub
```

```python
import os
from huggingface_hub import hf_hub_download

token = os.environ["HF_TOKEN"]
repo = "speechcolab/gigaspeech2"
dest = "data/raw/gigaspeech2-id"

files = [
    "data/id/train_refined.tsv",
    "data/id/train/0.tar.gz",
    "data/id/train/1.tar.gz",
    "data/id/train/2.tar.gz",
    "data/id/train/3.tar.gz",
    "data/id/train/4.tar.gz",
    # Optional: download dev/test only for local evaluation
    "data/id/dev.tsv",
    "data/id/dev.tar.gz",
    "data/id/test.tsv",
    "data/id/test.tar.gz",
]

os.makedirs(dest, exist_ok=True)
for f in files:
    print(f"Downloading {f}...")
    hf_hub_download(repo, f, repo_type="dataset", token=token, local_dir=dest)
```

Each `train/*.tar.gz` contains `.wav` clips keyed by segment ID matching column 0 of `data/id/train_refined.tsv` (column 1 is the refined transcript).

### B. Common Voice 26.0 Indonesian (`cv-corpus-26.0-2026-06-12`)

Mozilla Common Voice moved distribution to Mozilla Data Collective:

1. Visit Mozilla Data Collective (`https://datacollective.mozillafoundation.org/`) and sign in.
2. Search for **Common Voice Corpus 26.0** and select **Indonesian (`id`)**.
3. Download the archive (`cv-corpus-26.0-2026-06-12-id.tar.gz`, ~1.7 GB) and extract:

```bash
mkdir -p data/raw
tar -xzf cv-corpus-26.0-2026-06-12-id.tar.gz -C data/raw/
```

Expected layout:
- `data/raw/cv-corpus-26.0-2026-06-12/id/train.tsv` (training split — `path` and `sentence` columns)
- `data/raw/cv-corpus-26.0-2026-06-12/id/clips/*.mp3` (48 kHz MP3; resample to 16 kHz mono PCM/WAV during manifest prep)
- Keep `dev.tsv` and `test.tsv` excluded from training.

### C. LibriSpeech English Anchor (`openslr/librispeech_asr`)

Public CC-BY-4.0 dataset on Hugging Face (no gated token required for read access):

```python
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="openslr/librispeech_asr",
    repo_type="dataset",
    allow_patterns=[
        "clean/train.100/*.parquet",
        # Optional larger anchor:
        # "clean/train.360/*.parquet",
        "clean/validation/*.parquet",
        "clean/test/*.parquet",
    ],
    local_dir="data/raw/librispeech-en",
)
```

Each Parquet row contains `audio.bytes` (FLAC/WAV bytes) and `text` (reference transcript). Resample to 16 kHz mono WAV when generating JSONL training manifests.

---

## 4. Recommended Next Fine-Tuning Recipe

1. **Resume from `whistle-id-v4-distill` full checkpoint** (`safetensors`), not from scratch, using a lower learning rate (`1e-5` to `3e-5` cosine decay) so existing Indonesian + English knowledge is preserved.
2. **Balanced sampling mix:**
   - 50% GigaSpeech 2 ID (`train_refined`) — targets spontaneous/YouTube Indonesian.
   - 30% Common Voice 26.0 ID (`train.tsv`) + existing LEMAS / FLEURS train splits — preserves clean read Indonesian.
   - 20% LibriSpeech `clean/train.100` — tightens English WER toward `~3%` and prevents catastrophic forgetting on English loanwords.
3. **Strict leakage check:** Before training, filter out any clip whose audio SHA-256 or speaker ID overlaps with `gigaspeech2 dev/test`, `cv-corpus-26.0 dev/test`, `librispeech validation/test`, or `fleurs val`.
4. **Re-export `.cact` and benchmark on Jetson Orin Nano** against the exact same 6 splits (100 samples/split) to verify WER drops without sacrificing the `0.020–0.028` RTF.

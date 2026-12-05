# Whistle-ID v6 Improvement Plan

Engineering roadmap for training and evaluating `whistle-id-v6` (~55.15M parameters, 29.4 MB W4A8 `.cact`), grounded in Jetson Orin Nano benchmarks and per-sample error analysis from `v4-distill` and `v5`.

---

## 1. Current Baseline & Gap Analysis (Jetson Orin Nano, Dec 2026)

All runs below were measured on NVIDIA Jetson Orin Nano (100 samples per split, `braillify-daemon.service` stopped). Whisper `large-v3-turbo q5_0` (548 MB, CUDA) ran through `braillify-core`'s resident `libwhisper.so` + Silero VAD (`ggml-silero-v6.2.0.bin`); Cactus `.cact` models (29.4 MB, CPU) ran through `cactus-compute==4.3.1` (`libcactus.so`).

### 1.1 WER and RTF Across 6 Splits

| Model | GigaSpeech 2 dev (id) | GigaSpeech 2 test (id) | Common Voice dev (id) | Common Voice test (id) | LibriSpeech val (en) | LibriSpeech test (en) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `whistle-id-v4-distill.cact` | 20.27% (0.028) | 65.36% (0.027) | 22.74% (0.023) | 19.67% (0.020) | 6.21% (0.022) | 7.33% (0.020) |
| `whistle-id-v5-from-v4.cact` | **16.40%** (0.031) | **64.92%** (0.028) | 25.12% (0.025) | 22.50% (0.021) | **4.26%** (0.023) | **6.42%** (0.022) |
| `whistle-id-v5-gs2.cact` | 17.62% (0.031) | 65.07% (0.028) | 23.45% (0.025) | 20.17% (0.021) | 5.02% (0.023) | 7.11% (0.022) |
| `whistle-id-v5-v4soup50.cact` | 17.62% (0.030) | 65.07% (0.027) | 23.45% (0.024) | 20.17% (0.020) | 5.02% (0.022) | 7.11% (0.021) |
| Whisper `large-v3-turbo q5_0` (ref) | 15.82% (0.126) | 40.03% (0.266) | 10.00% (0.162) | 6.83% (0.171) | 2.96% (0.165) | 2.99% (0.130) |

### 1.2 Error Breakdown (`v5-from-v4` vs `large-v3-turbo q5_0`)

From `data/results/jetson_orin_nano/cact_v5_error_report.json`:

| Split | Model | WER | CER | Exact Match | Substitutions | Deletions | Insertions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gigaspeech_dev` | `whistle-id-v5-from-v4` | 16.40% | 4.17% | 16 / 100 | 203 | 41 | 10 |
| `gigaspeech_dev` | `large-v3-turbo q5_0` | 15.82% | 6.45% | 25 / 100 | 137 | 103 | 5 |
| `gigaspeech_test` | `whistle-id-v5-from-v4` | 64.92% | 30.51% | 5 / 100 | 302 | 129 | 15 |
| `gigaspeech_test` | `large-v3-turbo q5_0` | 40.03% | 18.74% | 11 / 100 | 182 | 86 | 7 |
| `commonvoice_test` | `whistle-id-v5-from-v4` | 22.50% | 9.49% | 44 / 100 | 95 | 9 | **31** |
| `commonvoice_test` | `large-v3-turbo q5_0` | 6.83% | 2.91% | 77 / 100 | 27 | 8 | **6** |

### 1.3 Root Causes Observed in Per-Sample Transcripts

1. **Short-clip and silence hallucinations (Common Voice regression: 19.67% -> 22.50%, 31 insertions):**
   - `v5-from-v4` hallucinates prefix/suffix words during leading or trailing silence on short clips:
     - `"Makasih."` -> `"makassa ini udah itu"` (+3 insertions)
     - `"Sialan!"` -> `"yang siang siang"` (+2 insertions)
     - `"Pekerjaanku telah selesai."` -> `"dalam apa yang mau terjangku telah selesai"` (+4 insertions)
     - `"Menurutku itu bukan ide yang bagus."` -> `"kalau kalau menurutku itu bukan ide yang bagusnya dekat"` (+3 insertions)
   - Two causes compound here: (a) inference ran without VAD silence trimming (whereas `large-v3-turbo` in `braillify-core` uses Silero VAD and had only 6 insertions), and (b) `v5` shifted heavily toward long YouTube GigaSpeech 2 segments without enough short-clip and silence-padded replay.

2. **Fast colloquial / slang speech dropouts (`gigaspeech_test`: 64.92%, 129 deletions):**
   - `gigaspeech_test` is dominated by fast soap-opera / informal dialogue with Javanese/Jakarta slang and abrupt cuts (`"MAS AL MBAK ANDIN KIKI BOLEH IKUT TIDAK"`, `"LIRIKANE JUDES BANGET SIH"`, `"MENDINGAN SAYA MANDI DEH DARIPADA TELAT NGANTOR"`).
   - `v5` swallows syllables and merges fast words (`"HANDPHONE DOANG"` -> `"henvalono"`, `"DEG DEGAN"` -> `"derdekan"`, `"MAS AL"` -> `"masal"`/`"masalah"`).

3. **Word boundary drift and foreign proper-noun OOVs (`gigaspeech_dev`: 203 substitutions):**
   - On clean/narration Indonesian (`gigaspeech_dev`), `v5-from-v4` already sits within **0.58 WER points** of `large-v3-turbo` (`16.40%` vs `15.82%`) and has a **lower CER** (`4.17%` vs `6.45%`).
   - Most remaining errors are foreign names/loanwords spelled phonetically (`"ASHIGARU JEPANG"` -> `"asih gak wujib pang"`, `"RATU SEON DEOK"` -> `"ratusondo"`, `"HYUNDAI K POP DAN K DRAMA"` -> `"yundik gipok dan gidrama"`, `"KIMCHI"` -> `"kimqi"`) and occasional word merges (`"Tom bersalah"` -> `"tombersalah"`, `"Dimanakah Rumah Sakit terdekat?"` -> `"di mana karumasa kita dekat"`).

---

## 2. Realistic Capacity Ceiling vs Achievable v6 Targets

`whistle-id` (55.15M, 29.4 MB W4A8) has ~15x fewer parameters than `large-v3-turbo` (809M, 548 MB) while running **4.5x–9.9x faster** on CPU (RTF `0.020–0.031` vs `0.126–0.266` on GPU). Matching `large-v3-turbo` on rare open-world foreign proper nouns is not realistic at 55M parameters, **but closing most of the Common Voice and conversational Indonesian gap is realistic.**

| Split | `v5-from-v4` | `v6` Target | Primary Lever |
| --- | ---: | ---: | --- |
| `gigaspeech_dev` (id) | 16.40% | **15.0% – 16.0%** | Keep GigaSpeech 2 `train_refined` + clean replay |
| `commonvoice_test` (id) | 22.50% | **12.0% – 15.0%** (insertions <= 10) | Inference VAD + short-clip/silence training + CV replay |
| `commonvoice_dev` (id) | 25.12% | **14.0% – 17.0%** | Same as above |
| `gigaspeech_test` (id) | 64.92% | **48.0% – 55.0%** | Fast colloquial distillation + speed perturbation + noise aug |
| `librispeech_val` / `test` (en) | 4.26% / 6.42% | **<= 4.0% / <= 5.5%** | Retain 10–15% LibriSpeech `train.100` anchor |
| RTF on Jetson Orin Nano | 0.021 – 0.031 | **<= 0.032** | Unchanged 29.4 MB W4A8 architecture |

---

## 3. Five-Pillar v6 Improvement Plan

### Pillar 1: Inference VAD + Short-Clip / Silence Hygiene (Highest ROI)

1. **Always trim leading/trailing silence before `Whistle.transcribe()`:**
   - Integrate Silero VAD (`ggml-silero-v6.2.0.bin` or lightweight ONNX Silero VAD, ~1–2 ms overhead) or energy-based VAD with 150–250 ms speech padding before passing audio to Cactus.
   - If VAD detects no speech above threshold, return `""` immediately instead of invoking the decoder.
2. **Add short-clip and silence-padded examples during training:**
   - Include **5–8%** short utterances (0.8–3.0s) randomly padded with 0.3–1.5s of low-level room noise/silence on either side, keeping the exact short ground-truth transcript.
   - Include **2–3%** pure silence / background-noise-only clips mapped to empty transcript `""` (if the training pipeline supports empty targets) to explicitly penalize hallucinations on non-speech frames.

### Pillar 2: Balanced Multi-Domain Replay Mix (Fix Common Voice Forgetting)

Do not fine-tune solely on GigaSpeech 2. Use a unified mixed manifest per epoch with explicit domain quotas:

| Domain Bucket | Suggested Share | Sources | Purpose |
| --- | ---: | --- | --- |
| **Conversational / YouTube ID** | **35%** | GigaSpeech 2 ID (`train_refined.tsv` + `train/0..4.tar.gz`) | Preserves the 16.40% GigaSpeech 2 dev gain |
| **Clean Read & Diverse-Speaker ID** | **25%** | Common Voice 26.0 ID (`train.tsv`, deduped) + FLEURS ID train + LEMAS | Eliminates the Common Voice regression and stabilizes word spacing |
| **Fast Colloquial / Slang ID (Distilled)** | **20%** | Indonesian podcasts, vlogs, talkshows, spontaneous dialogues pseudo-labeled by `large-v3-turbo` or `maleo-id` | Directly targets the 129 deletions on `gigaspeech_test` |
| **English Anchor** | **12%** | LibriSpeech `clean/train.100` (and optional `train.360` subset) | Keeps EN WER <= 5% and preserves ID–EN code-switching |
| **Short-Clip / Padded Silence / Hard Negatives** | **8%** | Short CV/LEMAS utterances (1–3s) + silence/noise padding | Eliminates prefix/suffix insertions |

### Pillar 3: Sequence-Level Knowledge Distillation + Acoustic Augmentation

To teach a 55M model to handle fast informal Indonesian without dropping syllables:

1. **Teacher pseudo-labeling (`large-v3-turbo` / `maleo-id`):**
   - Run `ggml-large-v3-turbo-q5_0.bin` (or FP16 `whisper-large-v3-turbo` on Colab/A100) with Silero VAD on raw Indonesian conversational audio (podcasts, interviews, YouTube vlogs, YODAS2 `id`).
   - Filter out bad teacher transcripts before training:
     - Drop clips with excessive token repetition (hallucination loops).
     - Drop clips where `chars_per_second < 3` or `> 28` (misaligned or truncated audio).
     - Optionally cross-check with `maleo-ai/whisper-large-v3-turbo-id` and keep segments where agreement is high (or keep `large-v3-turbo` transcripts for casing/punctuation consistency).
2. **Targeted acoustic augmentations:**
   - **Speed perturbation (`0.90x`, `1.00x`, `1.10x`, `1.20x`):** Critical for closing the fast-speech deletion gap on `gigaspeech_test`.
   - **Random gain (`-15 dB` to `+6 dB`)** and **additive background noise / music (SNR 5–20 dB)** to mimic TV/sinetron background audio.
   - **SpecAugment** (light frequency & time masking) to prevent overfitting on 2–3 epoch runs.
   - **Codec / resampling degradation** (8 kHz / 16 kHz MP3/Opus round-trip on 15% of clips) for microphone robustness.

### Pillar 4: Training Schedule, Composite Early Stopping & Model Soup

1. **Initialization:** Resume from the best balanced `.safetensors` checkpoint (`whistle-id-v4-distill` or `whistle-id-v5-v4soup50`), NOT from a single-domain overfitted checkpoint.
2. **Optimizer & LR:**
   - Lower peak learning rate: `1.5e-5` to `2.5e-5` with 5% linear warmup and cosine decay to `1e-6`.
   - Effective batch size 32–48, gradient clipping `1.0`, weight decay `0.01`.
   - Train 2–3 epochs over the balanced mix; evaluate every 0.25–0.5 epoch.
3. **Composite Validation Score (avoid optimizing one split at the expense of another):**
   - Select checkpoints by minimizing a weighted validation WER:
     ```text
     composite_wer = 0.35 * gigaspeech_dev_wer
                   + 0.35 * commonvoice_dev_wer
                   + 0.20 * fleurs_val_wer
                   + 0.10 * librispeech_val_wer
     ```
   - Track **insertion count** separately on `commonvoice_dev`: reject any checkpoint whose Common Voice insertions exceed 12 per 100 samples.
4. **Post-training Model Soup:**
   - After training finishes, sweep linear weight interpolation (`alpha in {0.3, 0.5, 0.7}`) between the best `v6` checkpoint and `v4-distill` (or top-2 `v6` checkpoints) on the composite validation score before final W4A8 `.cact` export.

### Pillar 5: Runtime Keyword Biasing & Text Post-Processing

Do not try to force a 55M model to memorize every rare proper noun or numeric formatting rule:

- Use Cactus's native runtime `keywords=[...]` biasing for domain-specific vocabulary (product names, UMKM terms, device commands, local names).
- Keep written-form normalization (`Rp 15.500`, units, percentages) in `scripts/postprocess_id.py` (`normalize_id_itn`) rather than training inconsistent written vs spoken targets into the acoustic model.

---

## 4. Strict Data Hygiene & Leakage Prevention

Before launching v6 training, verify zero overlap with all held-out evaluation splits:

- **Held-out splits (NEVER include in training):**
  - `gigaspeech2-id/data/id/dev.*` and `test.*`
  - `cv-corpus-26.0-2026-06-12/id/dev.tsv` and `test.tsv` (and any `validated.tsv` rows sharing `client_id` or `sentence` audio hash with `dev`/`test`)
  - `librispeech-en/clean/validation/*` and `clean/test/*`
  - `fleurs` `id_id` validation/test splits
- **Deduplication checks:**
  - Filter by audio SHA-256 checksum across all manifests.
  - Filter Common Voice `validated.tsv` by `client_id` so speakers in `dev.tsv` / `test.tsv` never appear in training.
  - Normalize all audio to 16 kHz mono PCM16 WAV (and verify duration `0.5s <= dur <= 30.0s`).

---

## 5. v6 Verification Protocol on Jetson Orin Nano

After exporting `whistle-id-v6.cact`, run two passes on the exact same 6 splits (100 samples/split, `braillify-daemon.service` stopped):

1. **Raw pass (apples-to-apples with v4/v5):** Measure WER, CER, RTF, TTFT, and `S / D / I` counts directly on `Whistle.transcribe()`.
2. **VAD-assisted pass (apples-to-apples with `braillify-core`):** Trim leading/trailing silence with Silero VAD before `Whistle.transcribe()` and log total end-to-end RTF (VAD + Whistle) and insertion reduction on Common Voice.
3. **Pass gate to promote v6 over v5:**
   - `gigaspeech_dev` WER `<= 16.5%`
   - `commonvoice_test` WER `<= 15.0%` (strictly better than `v4-distill` 19.67% and `v5-from-v4` 22.50%)
   - `gigaspeech_test` WER `< 58.0%`
   - `librispeech_test` WER `<= 6.0%`
   - RTF `<= 0.032` across all 6 splits

---

## 6. Actual v6 Jetson Benchmark Results (5 Dec 2026)

Measured on NVIDIA Jetson Orin Nano (`cactus-compute==4.3.1`, 100 samples per split, `braillify-daemon.service` stopped during runs). Raw JSON receipts are saved in `data/results/jetson_orin_nano/`.

| Model & Mode | GigaSpeech 2 dev (id) | GigaSpeech 2 test (id) | Common Voice dev (id) | Common Voice test (id) | LibriSpeech val (en) | LibriSpeech test (en) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `whistle-id-v6.cact` (raw) | **16.33%** (0.029) | **63.90%** (0.027) | 23.69% (0.024) | 23.50% (0.021) | **4.43%** (0.022) | **6.68%** (0.021) |
| `whistle-id-v6.cact` (`vad_trim.py`) | **15.75%** (0.033) | 67.69% (0.030) | 22.98% (0.027) | 23.50% (0.023) | **4.31%** (0.026) | 6.63% (0.025) |
| `whistle-id-v6-soup50.cact` (raw) | 17.62% (0.029) | 65.07% (0.027) | **22.86%** (0.024) | **19.50%** (0.020) | 5.02% (0.023) | 6.74% (0.021) |
| `whistle-id-v6-soup50.cact` (`vad_trim.py`) | 17.04% (0.033) | 66.52% (0.030) | 23.45% (0.027) | 21.17% (0.023) | 4.67% (0.026) | 7.11% (0.025) |

### Key Conclusions from v6 Evaluation

- **`whistle-id-v6-soup50` (raw) is the best balanced checkpoint:** achieves **19.50%** on `commonvoice_test` (48/100 exact match, insertions down from 31 in `v5-from-v4` to 19, beating `v4-distill`'s 19.67%) while keeping `gigaspeech_dev` at **17.62%**.
- **`whistle-id-v6` (raw) leads GigaSpeech 2:** reaches **16.33%** on `gigaspeech_dev` and **63.90%** on `gigaspeech_test` (deletions 126 vs 129 in `v5-from-v4`), and **15.75%** on `gigaspeech_dev` when paired with `vad_trim.py`.
- **`scripts/vad_trim.py` (energy RMS gate) is too aggressive on noisy/quiet speech:** on `gigaspeech_test`, it skipped 2 quiet utterances completely and raised deletions from 126 to 160 (`63.90% -> 67.69%` on `v6`), and degraded `v6-soup50` on `commonvoice_test` (`19.50% -> 21.17%`). Next iteration should replace the RMS threshold gate with neural Silero VAD.

---
language:
- id
license: apache-2.0
base_model: Cactus-Compute/whistle
library_name: cactus-compute
pipeline_tag: automatic-speech-recognition
tags:
- automatic-speech-recognition
- asr
- speech-to-text
- indonesian
- bahasa-indonesia
- whistle
- cactus-compute
- edge-ai
- cpu-inference
- on-device
- w4a8
datasets:
- LEMAS-Project/LEMAS-Dataset-train
- google/fleurs
model-index:
- name: arbo-asr-id (Whistle Indonesian v1)
  results:
  - task:
      type: automatic-speech-recognition
    dataset:
      name: FLEURS Indonesian (dev, 350 clips)
      type: google/fleurs
      config: id_id
      split: validation
    metrics:
    - type: wer
      value: 26.09
      name: WER (v1-polish)
    - type: cer
      value: 8.96
      name: CER (v1-polish)
  - task:
      type: automatic-speech-recognition
    dataset:
      name: Common Voice 27 Indonesian (dev-350)
      type: common_voice_27
      split: dev
    metrics:
    - type: wer
      value: 29.92
      name: WER (v1-polish)
    - type: cer
      value: 9.47
      name: CER (v1-polish)
---

# ARBO ASR ID — Ultra-Lightweight Indonesian ASR (29 MB W4A8 CPU)

**ARBO ASR ID** is an Indonesian-first adaptation of [Cactus-Compute/whistle](https://huggingface.co/Cactus-Compute/whistle), trained end-to-end across all 55.15M parameters with W4A8 quantization-aware training (QAT) for fast, offline CPU and edge speech recognition.

- **Source code, training scripts, ITN post-processor, and LAN web demo**: [github.com/ARBO-TEAM/arbo-asr-id](https://github.com/ARBO-TEAM/arbo-asr-id)
- **Model footprint**: 29.35 MB `.cact` archive (W4A8 quantized)
- **CPU latency**: ~39 ms average TTFT, ~478–490 decode tokens/sec on desktop CPU; runs cleanly on low-power 4-core Intel Celeron J4105 mini PCs

## Included Model Files

| File | Description | CV27 Dev (350) WER / CER | FLEURS Val (350) WER / CER | UMKM TTS (50) + Keywords + ITN WER / CER |
| --- | --- | --- | --- | --- |
| `whistle-id-v6-soup50.cact` | **Recommended balanced champion (v6).** 50/50 fp32 weight soup of `v4-distill` + `v6`. Best all-round Indonesian + English balance: **19.50% WER** on Jetson Common Voice test (beating v4 & v5), **17.62%** on GigaSpeech 2 dev, and **6.92% / 3.05%** on EN Val 200. | 22.46% / 7.46% | **21.91% / 8.19%** | — (EN Val: **6.92% / 3.05%**) |
| `whistle-id-v6.cact` | **Best conversational & English model (v6).** Resumed from `v5-gs2` on 105.5k clips (GigaSpeech 2 shards 0..7 + Clean ID + LibriSpeech EN + short-clip silence padding + pure-silence negatives) with speed perturbation (0.9x–1.2x) and SNR 5–22 dB aug. Achieves **16.33%** on Jetson GigaSpeech 2 dev. | 22.85% / 7.71% | 22.64% / 8.66% | — (EN Val: **6.56% / 2.88%**) |
| `whistle-id-v5-gs2.cact` | Previous v5 balanced soup (`v4-distill` + `v5-from-v4`) on 105.3k clips (GigaSpeech 2 `train_refined`, Clean ID, LibriSpeech EN). | 22.20% / 7.43% | 22.01% / 8.27% | — (EN Val: 6.89% / 3.06%) |
| `whistle-id-v4-distill.cact` | Previous v4 model. Resumed from v3-scale on 258.5k clips (365h/ep including YODAS2 id000 pseudo-labeled by `whisper-large-v3-turbo`, CV22, LEMAS, Shunya, TITML-IDN, FLEURS) with telephone/mu-law/noise augmentation. | **21.98% / 7.43%** | **21.51% / 7.46%** | — (EN Val: 8.39% / 3.77%) |
| `whistle-id-v3-scale.cact` | Previous v3 model. Resumed from v2-accent on 212.3k clips (200h fresh LEMAS id001+id002 incl. <3s + Common Voice 22 ID + Shunya + TITML-IDN + FLEURS ID + EN anchor). | 22.90% / 7.70% | 22.20% / 7.52% | — (EN Val: 8.42% / 3.78%) |
| `whistle-id-v2-accent.cact` | Previous v2 model. Resumed from v1-polish on 113.5k multi-speaker clips (120h LEMAS + Shunya Labs + TITML-IDN + FLEURS ID + EN anchor) with gain augmentation. | 28.35% / 9.14% | 24.99% / 8.61% | — |
| `whistle-id-v1-polish.cact` | Previous v1 general Indonesian model. Resumed from 200h LEMAS checkpoint with multi-domain + numeric polish. | 29.92% / 9.47% | 26.09% / 8.78% | 27.27% / 14.35% (Promo VO: **21.47%**) |
| `whistle-id-optB-200h.cact` | **Recommended for cashier/pricing ITN pipelines.** 200h high-confidence LEMAS Indonesian full fine-tune; produces consistent spoken-word numbers that pair cleanly with Indonesian ITN. | 30.44% / **9.35%** | 27.67% / 10.42% | **23.34% / 9.99%** (Cashier: **18.27%**, Promo VO CER: **7.09%**) |
| `umkm_keywords.txt` | Optional 39-term Indonesian–English UMKM keyword list for runtime Aho-Corasick biasing. | — | — | — |

All development metrics were measured through the compiled `.cact` C++ runtime on CPU with `whisper_normalizer.basic.BasicTextNormalizer`.

## Quickstart

Install the Cactus runtime:

```bash
pip install cactus-compute
```

Run offline Indonesian transcription on CPU:

```python
from cactus.agent.whistle import Whistle

model = Whistle(weights="whistle-id-v6-soup50.cact")
result = model.transcribe("sample.wav", language="id")
print(result["text"])
print(f"TTFT: {result['ttft_ms']} ms | Speed: {result['decode_tps']} tok/s")
```

With optional runtime keyword biasing for Indonesian–English UMKM terms:

```python
from pathlib import Path
from cactus.agent.whistle import Whistle

model = Whistle(weights="whistle-id-v6-soup50.cact")
keywords = [k.strip() for k in Path("umkm_keywords.txt").read_text(encoding="utf-8").splitlines() if k.strip()]

result = model.transcribe("sample.wav", language="id", keywords=keywords)
print(result["text"])
```

For converting spoken Indonesian numbers, currency (`lima belas ribu lima ratus rupiah` -> `Rp 15.500`), units (`500gr`, `250ml`, `20cm`), percentages (`20%`), and acronyms (`COD`, `WA`, `PO`, `DP`), use `scripts/postprocess_id.py` from [ARBO-TEAM/arbo-asr-id](https://github.com/ARBO-TEAM/arbo-asr-id).

## Training Summary

- **Base checkpoint**: `Cactus-Compute/whistle` (7 European languages, 8,192 subword pieces + added `id` language tag).
- **Stage 1 (Option A — 66.7h)**: Full end-to-end QAT fine-tuning (all 116 tensors, 55.15M params) on 50h high-confidence (`>= 0.90` word alignment) LEMAS Indonesian + 16.7h Common Voice 27 & FLEURS Indonesian.
- **Stage 2 (Option B — 200h)**: Resumed full-parameter QAT fine-tuning on 200h high-confidence LEMAS Indonesian (160,263 clips, batch size 16, lr `1e-4`) on NVIDIA A100.
- **Stage 3 (v1 Polish)**: Multi-domain polish (15k LEMAS + 7.57k CV27/FLEURS + 1.5k LibriSpeech English anchor, lr `3e-5`, best validation epoch selected).

## Limitations

- **Indonesian-first**: This checkpoint prioritizes Indonesian speech recognition. Use the original [Cactus-Compute/whistle](https://huggingface.co/Cactus-Compute/whistle) archive (16.9 MB) for pure English transcription.
- **Domain code-switching**: Heavy English loanwords inside Indonesian sentences benefit from passing domain terms via `keywords=[...]`.
- **Evaluation scope**: Reported scores are on held-out development sets; sealed test splits and domain-specific production benchmarks should be verified for your target use case.

## Credits

- Base architecture and C++ edge engine: [Cactus Compute](https://huggingface.co/Cactus-Compute/whistle)
- Training & Indonesian adaptation: [ARBO-TEAM](https://github.com/ARBO-TEAM/arbo-asr-id)

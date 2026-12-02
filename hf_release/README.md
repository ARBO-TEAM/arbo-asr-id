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
      value: 26.46
      name: WER (v1-polish)
    - type: cer
      value: 9.38
      name: CER (v1-polish)
  - task:
      type: automatic-speech-recognition
    dataset:
      name: Common Voice 27 Indonesian (dev-350)
      type: common_voice_27
      split: dev
    metrics:
    - type: wer
      value: 30.18
      name: WER (v1-polish)
    - type: cer
      value: 9.44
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
| `whistle-id-v1-polish.cact` | **Recommended general Indonesian model.** Resumed from 200h LEMAS checkpoint with multi-domain polish (LEMAS + CV27 + FLEURS + EN code-switching anchor). | **30.18% / 9.44%** | **26.46% / 9.38%** | 27.27% / 14.35% (Promo VO: **21.47%**) |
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

model = Whistle(weights="whistle-id-v1-polish.cact")
result = model.transcribe("sample.wav", language="id")
print(result["text"])
print(f"TTFT: {result['ttft_ms']} ms | Speed: {result['decode_tps']} tok/s")
```

With optional runtime keyword biasing for Indonesian–English UMKM terms:

```python
from pathlib import Path
from cactus.agent.whistle import Whistle

model = Whistle(weights="whistle-id-v1-polish.cact")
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

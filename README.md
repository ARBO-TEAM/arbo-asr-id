# ARBO ASR ID (Cactus Whistle Indonesian)

Indonesian-first adaptation of [Cactus-Compute/whistle](https://huggingface.co/Cactus-Compute/whistle), an ultra-lightweight (~29 MB W4A8 quantized) on-device speech recognition model designed for low-latency CPU and edge inference.

**Live Browser Demo (100% Client-Side WebAssembly, 0% Server Cost)**: https://arbo-team.github.io/arbo-asr-id-demo/
**Pretrained Weights (Hugging Face)**: https://huggingface.co/arbo-team/arbo-asr-id

## Highlights

- **Edge-ready footprint**: 29.35 MB `.cact` archive (W4A8 quantized), ~39 ms average TTFT and ~478 decode tokens/sec on CPU.
- **Full end-to-end QAT adaptation**: Unlocks all 116 tensors (55.15M parameters, including Engram lookup tables, Conformer pointwise convolutions, Hadamard MLPs, and embeddings) with streaming audio loading for 50–200+ hour corpora.
- **Indonesian-first design**: Preserves the original `whistle.cact` (16.9 MB) unchanged for pure English while specializing a dedicated Indonesian checkpoint for general Indonesian speech and Indonesian–English UMKM code-switching via runtime keyword biasing.

## Benchmark Progression

All runtime metrics were measured through the compiled `.cact` C++ engine on CPU using `whisper_normalizer.basic.BasicTextNormalizer` ([scripts/evaluate.py](scripts/evaluate.py)) on held-out development sets (final test splits remain sealed).

| Model | Training Setup | CV27 Dev (350) WER / CER | FLEURS Val (350) WER / CER | UMKM TTS (50) WER | UMKM + 39 Keywords WER |
| --- | --- | --- | --- | --- | --- |
| Baseline (`cv27-id-stage4`) | 16.7h, LoRA r8, lr 3e-5, 1 ep/stage | 64.33% / — | 60.46% / — | 70.64% | — |
| Exp 1 (`whistle-id-exp1-r64`) | 16.7h (CV27 + FLEURS), LoRA r64, lr 5e-4, 6 ep | 46.62% / 15.11% | 40.72% / 13.98% | 62.65% | 60.07% |
| Exp 3 (`whistle-id-exp3-fullft`) | 16.7h, Full-FT 55.15M, lr 1e-4, best ep4 | 48.80% / 14.71% | 44.21% / 13.18% | 64.00% | 58.72% |
| Option A (`whistle-id-optA-67h`) | 66.7h (50h LEMAS + 16.7h CV27/FLEURS), Full-FT, best ep2 | 33.10% / 10.37% | 31.21% / 10.52% | 61.43% | 57.25% |
| Option B (`whistle-id-optB-200h`) | 200h LEMAS (A100, resumed from Opt A), Full-FT, 2 ep | 30.44% / **9.35%** | 27.67% / 10.42% | 60.20% | 56.88% (raw) / **23.34%** + ITN (CER **9.99%**) |
| v1 Polish (`whistle-id-v1-polish`) | Multi-domain + numeric polish (LEMAS + CV27 + FLEURS + EN + numeric focus), lr 3e-5 -> 1.5e-5 | 29.92% / 9.47% | 26.09% / 8.78% | 60.81% | 54.30% (raw) / 27.27% + ITN (VO 21.47%) |
| v2 Accent (`whistle-id-v2-accent`) | 113.5k clips (120h LEMAS + Shunya Labs + TITML-IDN + FLEURS ID + EN anchor) + gain aug (-12..+4 dB), A100 Full-FT | 28.35% / 9.14% | 24.99% / 8.61% | — | EN Val 200: 8.74% / 3.88% |
| v3 Scale (`whistle-id-v3-scale`) | 212.3k clips (200h fresh LEMAS id001+id002 incl. <3s + CV22 train/other + Shunya x2 + TITML x2 + FLEURS x3 + 2.6k EN), A100 Batch 48 | 22.90% / 7.70% | 22.20% / 7.52% | — | EN Val 200: 8.42% / 3.78% |
| v4 Distill (`whistle-id-v4-distill`) | 258.5k clips (365h/ep incl. 24h YODAS2 id000 pseudo-labeled by `large-v3-turbo` x2 + CV22 + LEMAS + codec/noise aug), A100 Batch 48 | **21.98% / 7.43%** | **21.51% / 7.46%** | — | EN Val 200: 8.39% / 3.77% |
| v5 GS2 (`whistle-id-v5-gs2`) | 50/50 fp32 soup of v4-distill + v5-from-v4 (105.3k clips: 53.6k GigaSpeech 2 ID `train_refined` + 27.3k CV22/TITML/FLEURS + 24.5k LibriSpeech EN + ID number-to-words norm + codec/noise aug), L4 Batch 24 | 22.20% / 7.43% | 22.01% / 8.27% | — | EN Val 200: 6.89% / 3.06% |
| v6 Raw (`whistle-id-v6`) | Resumed from v5-gs2 on 105.5k clips (45k GS2 shards 0..7 + 33.4k Clean ID + 16k LibriSpeech EN + 8.4k short-pad + 2.6k silence negatives) + speed perturbation (0.9x..1.2x) + SNR 5..22 dB, best @ 0.5 ep | 22.85% / 7.71% | 22.64% / 8.66% | — | Best GS2 dev (16.33% Jetson) & EN Val 200 (**6.56% / 2.88%**) |
| **v6 Balanced (`whistle-id-v6-soup50`)** | **50/50 fp32 soup of v4-distill + v6** | **22.46% / 7.46%** | **21.91% / 8.19%** | — | **Recommended balanced champion: Jetson CV test 19.50%, GS2 dev 17.62%, EN Val 200 6.92% / 3.05%** |

> Note on UMKM TTS (50) WER: Reference transcripts use written symbols (`Rp 15.500`, `500gr`, `20%`) while the audio speaks full Indonesian words (`lima belas ribu lima ratus rupiah`, `lima ratus gram`, `dua puluh persen`). Spoken-word accuracy on cashier and pricing prompts is substantially higher than raw written-form WER reflects.

## Quickstart (CPU Inference)

Install the Cactus runtime:

```bash
pip install cactus-compute
```

Transcribe an Indonesian WAV file on CPU, optionally passing domain keywords from [configs/umkm_keywords.txt](configs/umkm_keywords.txt):

```python
from pathlib import Path
from cactus.agent.whistle import Whistle
from scripts.postprocess_id import normalize_id_itn

model = Whistle(weights="whistle-id-optB-200h.cact")
keywords = [k.strip() for k in Path("configs/umkm_keywords.txt").read_text(encoding="utf-8").splitlines() if k.strip()]

result = model.transcribe("sample.wav", language="id", keywords=keywords)
print(normalize_id_itn(result["text"]))
print(f"TTFT: {result['ttft_ms']} ms | Speed: {result['decode_tps']} tok/s")
```

## Training & Reproduction

### Local GPU (Streaming Full Fine-Tuning)

Tested on RTX 5060 Ti 16 GB (WSL2 Ubuntu, Python 3.12, JAX 0.12, Flax 0.12.12, CUDA 13):

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python scripts/train_whistle_streaming.py \
  --train data/pilot/lemas-50h/train.jsonl data/pilot/cv27-id/mixed-id-fleurs-corrected.jsonl \
  --val data/pilot/cv27-id/dev-350.jsonl \
  --out-weights data/results/whistle-id-fullft.safetensors \
  --out-cact data/results/whistle-id-fullft.cact \
  --epochs 3 \
  --batch-size 8 \
  --lr 1.5e-4
```

### Google Colab (A100 / L4 — 200h Scale)

Use [whistle_optB_200h_colab.ipynb](whistle_optB_200h_colab.ipynb) to stream 200 hours of word-aligned Indonesian speech (`LEMAS-Project/LEMAS-Dataset-train`, confidence >= 0.90), resume from an existing full `.safetensors` checkpoint, and export both `.safetensors` and `.cact` directly to Google Drive.

### Evaluation & Tests

Run unit tests:

```bash
python -m unittest discover -s tests -v
```

Score a JSONL prediction file:

```bash
python scripts/evaluate.py path/to/predictions.jsonl
python scripts/evaluate.py path/to/predictions.jsonl --cer
```

## Repository Layout

- `scripts/`: Data preparation, streaming full fine-tuning (`train_whistle_streaming.py`), Indonesian ITN post-processing (`postprocess_id.py`), transcription (`transcribe.py`), and WER/CER evaluation (`evaluate.py`).
- `web_demo/`: Zero-dependency LAN server web demo (`server.py`, `index.html`) running inference on the host CPU.
- `wasm_demo/`: 100% client-side WebAssembly ASR demo (`index.html`, `worker.js`, `itn_id.js`, `cactus.js`, `cactus.wasm`) running directly in the browser with Cache API caching and zero server compute cost.
- `configs/`: Runtime keyword lists (`umkm_keywords.txt`) for Aho-Corasick domain biasing.
- `docs/`: Architecture plan ([docs/PLAN.md](docs/PLAN.md)), Indonesian-first strategy ([docs/INDONESIAN_FIRST.md](docs/INDONESIAN_FIRST.md)), dataset notes ([docs/DATASETS.md](docs/DATASETS.md)), and experiment logs ([docs/TRAINING_RESULTS.md](docs/TRAINING_RESULTS.md)).
- `tests/`: Unit tests for corpus scoring and speaker-disjoint manifest preparation.
- `whistle_optB_200h_colab.ipynb`: End-to-end 200-hour Colab training notebook.

## Known Limitations & Roadmap

- **Pure English**: This checkpoint is Indonesian-first. Use the base `Cactus-Compute/whistle` archive for pure English transcription.
- **Number formatting (ITN)**: Spoken numbers are transcribed as Indonesian words; apply lightweight inverse text normalization in your application if structured currency/unit strings (`Rp 15.500`) are required.
- **Next steps before Hugging Face release**: Add targeted Indonesian–English UMKM code-switching clips (1,000–3,000 utterances), run final sealed test-set evaluation, and publish the `.cact` and `.safetensors` weights with a complete Hugging Face Model Card.

# Whistle status

## Environment (2026-11-10)

- GPU: NVIDIA GeForce RTX 5060 Ti, 16,311 MiB reported, Windows driver 610.88. WSL Ubuntu-2 also sees the GPU via `nvidia-smi`.
- Windows Python 3.11.15: JAX, Flax, Optax and Cactus are not installed in the default interpreter.
- WSL Ubuntu-2: Python 3.12.3. Isolated `.venv-whistle` contains Cactus 4.1.0, JAX 0.12.0.1, Flax 0.12.12 and CUDA 13 packages; `pip check` passes. JAX detects `CudaDevice(id=0)` and GPU matrix multiplication returned the expected result. Default JAX preallocation produced allocation errors on this display GPU; a small GPU calculation completed cleanly with `XLA_PYTHON_CLIENT_PREALLOCATE=false`. Actual training memory capacity and performance remain unverified.
- Hugging Face CLI: `hf` 1.33.0. `Cactus-Compute/whistle` revision observed: `ad73f1468dd5203791e0cc81d31544c553563645`. Model metadata lists only en, de, fr, es, it, nl and pl.
- Upstream Cactus source reviewed at `bafcf7348607c89f30ff9fde8e59d20b76baa86f`. `cactus/model/whistle_finetune.py` extends its language tuple using training examples, writes language information into the adapter, and the build path uses it when exporting. The Python agent reads languages from an archive and forwards the requested language to the C runtime; actual runtime compatibility still needs an end-to-end test.
- `cactus whistle finetune` requires train, validation and test JSONL manifests, and supports `--batch-size`; reserve a development-only manifest for its test argument and never pass the final test set during tuning.

- User approved WSL2 for both training and primary evaluation; Windows-native deployment remains unverified.
- Baseline downloaded to `data/upstream/whistle-ad73f146/`: `checkpoints/whistle.safetensors` SHA-256 `5fd58c246f522ecee2b568b306598a3befdc274c225e3a7376abce277ab3d107`; `whistle.cact` SHA-256 `b6e02f048568ac5d01a2042556c658061e699acbc0aa2a1439f52f3d461dffeb`.
- Trainer tokenizer downloaded from `Cactus-Compute/needle3` revision `c95d25b4efa1e9601e785d92438e4ade0dbddbf8`: `tokenizer.model` SHA-256 `97dfd5666620b19875deba9e55953d312364e7763bd08bee428b94f1b9491b25`, `tokenizer.vocab` SHA-256 `7c87aa0da9f19b5d5a97824ec94555d6e73766f2a60e51e7ebe0b7c61ded3b33`.
- Mozilla's Common Voice 17 card states that downloads moved to Mozilla Data Collective in October 2025; do not assume the older Hugging Face repository still hosts the dataset.
- FLEURS Hugging Face revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd` is ungated and marked CC-BY-4.0. Its Indonesian split contains 2,579 train, 350 validation and 687 test entries; English contains 2,602, 394 and 647. Dataset metadata does not list a speaker ID, so speaker disjointness must not be assumed. Whistle's published benchmarks include a FLEURS average; inspect overlap before choosing independent evaluation data.

## Outstanding

- Evaluation runtime (Cactus C++ engine via `.cact`) runs on **CPU**; JAX training/benchmarks run on **GPU** in WSL2. Do not attribute transcription latency to the GPU.
- The published `.cact` engine rejects `language="id"` with `RuntimeError: unknown language id`; Indonesian baseline must use detection. This is a different runtime condition from the trained archive, where `id` can be explicitly selected.
- A synthetic compatibility smoke test completed two JAX GPU training steps, exported a 29.35 MB `.cact` containing `id`, loaded it and invoked the runtime with `id`, `en` and automatic detection. The artificial tone produced empty transcripts; this verifies the calls do not fail, not speech quality, correct language selection or detection. Actual trained size differs from the published 16.9 MB. The trainer downloaded an upstream base archive from the network in addition to the pinned checkpoint; pin the runtime/build dependency before reproducibility claims. A 0.91 GB Indonesian speech shard and metadata were downloaded; its SHA-256 matches the published checksum. No real-speech training, batch benchmark or bilingual accuracy result has been produced. Begin with a short pilot before increasing training duration based on validation results.

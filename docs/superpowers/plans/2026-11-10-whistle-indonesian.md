# Whistle Indonesian Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Adapt Whistle for Indonesian while preserving measured English accuracy, and only accept the exported model if both quality gates pass.

**Architecture:** Pin upstream Cactus and Hugging Face revisions, use its Whistle LoRA trainer and exporter, and keep data, checkpoints, and evaluation results separate. Establish compatibility and infrastructure before downloading datasets or attempting expensive training.

**Tech Stack:** Python, JAX, upstream Cactus Whistle, Hugging Face CLI, NVIDIA RTX 5060 Ti 16 GB.

## Global Constraints

- Use the baseline and acceptance criteria in `docs/superpowers/specs/2026-11-10-whistle-indonesian-design.md`.
- Record provenance and use speaker-disjoint, licensed datasets; do not tune against final test sets.
- Benchmark batch sizes 8, 16, and 32 on the actual GPU before the main training run.
- Do not claim quality, reproducibility, runtime compatibility, or performance without measured evidence.
- Do not commit unless explicitly requested; this directory is not currently a Git repository.

---

### Task 1: Verify the official trainer and local GPU

**Files:**
- Create: `docs/WHISTLE_STATUS.md` — observations, exact revisions, commands, outcomes and blockers.

**Interfaces:**
- Consumes: HF model `Cactus-Compute/whistle`; upstream Cactus.
- Produces: recorded versions, selected GPU environment, verified trainer and engine commands.

- [ ] Run `nvidia-smi`, `python --version`, `wsl --status`, and `hf models info Cactus-Compute/whistle`. Record actual output summaries and the model revision.
- [ ] Inspect the pinned upstream Cactus `cactus/model/whistle_finetune.py`, `cactus/cli/parser.py`, `cactus/agent/whistle.py`, and `pyproject.toml`. Check whether added language tags are honored by the exact inference engine, what audio formats are accepted, and whether its validation/test usage can avoid exposing the final test set. Record upstream revision and actual supported arguments.
- [ ] Check whether JAX, CUDA-capable JAX, Cactus and audio dependencies already exist. Verify the JAX device with `python -c "import jax; print(jax.devices())"`; GPU detection in `nvidia-smi` alone is not proof JAX can use it. If Windows is CPU-only, check available WSL distributions and other existing supported GPU environments. Do not modify WSL installation or silently install system components; report a blocker if no workable GPU environment exists.
- [ ] Select an isolated environment for external packages; keep the original checkpoint and downloaded untrusted files in dedicated directories. Use the Hugging Face CLI with the pinned revision to obtain the upstream model artifacts only when compatible trainer/runtime and available storage have been established. Verify file names and record hashes.
- [ ] Verify the official trainer can add `id` and export a model without aliasing `pl`. Run a minimal 16 kHz WAV fixture through training, export and actual engine inference; use synthetic data only as a compatibility smoke test, never as an accuracy test. If unsupported, stop rather than reporting support.

### Task 2: Prepare and validate held-out data

**Files:**
- Create: `scripts/prepare_data.py` if an existing upstream data converter is insufficient.
- Test: `tests/test_prepare_data.py` if a converter is implemented.
- Create: `docs/DATASETS.md` — exact dataset sources, licenses, revisions and splits.

**Interfaces:**
- Consumes: licensed local audio and transcripts from permitted datasets.
- Produces: upstream JSONL manifests with `audio`, `text`, and `language`, and 16 kHz mono WAV files; train, validation and final test remain separate.

- [ ] Inspect dataset availability, terms, dataset identifiers and speaker metadata before downloading. Choose representative Indonesian and English datasets and document versions, license and provenance. Do not claim exact durations until measured.
- [ ] If conversion code is needed, first write a runnable stdlib `unittest` checking rejection of invalid or missing transcript/audio, correct `id`/`en` labels and preservation of disjoint speakers; run and observe the test fail. Implement only the conversion needed for the chosen dataset, then rerun until it passes.
- [ ] Verify sample counts, durations, unique speakers and duplicate audio hashes across splits; exclude contamination and document pretraining overlap where known. Keep final test manifests out of training and model selection. Evaluate tokenization on Indonesian text and record unrepresentable content or unusual fragmentation.

### Task 3: Benchmark and train

**Files:**
- Create: `docs/TRAINING_RESULTS.md` — hardware, batch measurements, configuration and candidate history.
- Create: `scripts/benchmark_batches.py` only if upstream output cannot provide valid timing.

**Interfaces:**
- Consumes: verified GPU environment, baseline checkpoint and prepared train/validation manifests.
- Produces: a recorded selected batch size and candidate adapter checkpoints; untouched original weights.

- [ ] Verify the installed upstream CLI using `cactus whistle finetune --help`. Use representative fixed data and fixed model settings. Run warmed-up batch-size 8, 16 and 32 trials separately; synchronize GPU work before timing, exclude compilation, collect elapsed seconds, processed audio seconds, and peak GPU memory, and record OOM failures. If the unmodified trainer cannot provide valid measurements, implement a small benchmark against its actual batch-step functions and test its duration/throughput calculation with `unittest` before using it.
- [ ] Select the fastest stable configuration by audio seconds per wall-clock second, not steps per second. Record any memory ceiling and measurement uncertainty.
- [ ] Establish original Indonesian and English baselines with fixed decode settings. Start with one short training run on a small representative subset, mixing Indonesian and English replay at an initial 75:25 ratio. Use upstream CLI flags verified above; pass a separate development manifest as the trainer's required test argument so the final test set remains sealed. Compare Indonesian and English validation WER to baseline. Only continue with longer training or more data if Indonesian is improving and English behavior remains acceptable; adjust replay and other settings using validation results, stop if training stagnates, and preserve the best candidate and original files. Keep exact training durations, data and metrics for every experiment.

### Task 4: Export and quality gate

**Files:**
- Create: `scripts/evaluate.py` only if upstream evaluation cannot compare paired utterance results on the real runtime.
- Test: `tests/test_evaluate.py` if evaluation code is added.
- Create: `docs/EVALUATION.md` — reproducible commands and measured results.

**Interfaces:**
- Consumes: original `.cact`, candidate adapter and held-out fixed reference manifests.
- Produces: per-utterance outputs, English/Indonesian WER and CER, explicit pass/fail and hardware measurements.

- [ ] Export with the verified `cactus whistle build --help` options and verify runtime loads the added `id` token. Check explicitly forced `id`, automatic detection, silence and long audio; if runtime rejects the language or produces incorrect metadata, reject the candidate.
- [ ] If a paired scorer is required, first test WER edit counts including empty references, insertion, deletion and substitution, and ensure a language-specific failure makes the entire acceptance gate fail. Observe failure, implement a minimal scorer and rerun tests.
- [ ] Run original and exported candidate on identical final Indonesian and English audio, with identical normalization and decoding; record all counts, utterance transcripts, scores and confidence intervals. Require Indonesian corpus WER below 12% and candidate English WER no greater than original on each independent test set. Report uncertainty and limitations, including dataset contamination and model pretraining overlap. A failure means no accepted bilingual model.
- [ ] Measure actual memory and latency on available deployment hardware. Record unavailable targets as untested. Preserve original baseline and report only verified results.

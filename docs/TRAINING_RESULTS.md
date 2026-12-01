# Training results

## Status

One real-speech candidate has been trained. Servable numbers are pending export and runtime scoring.

## Run 1 — short pilot (incremental start)

Configuration: 5 epochs, batch 8, fp32 JAX on RTX 5060 Ti under WSL2 with W4 STE / A8 deployment numerics, LoRA rank 16 / alpha 32, AdamW peak lr 1e-4 with warm-up 5 steps and cosine decay, global-norm clip 1.0, seed 0. Data: 128 Indonesian pilot train clips + 43 sampled English replay clips (75:25 by count, seed 0), 171 steps ≈ 16 min of audio per epoch; validation 128 Indonesian held-out-speaker clips. The trainer's required `test` manifest was pointed at the Indonesian validation split (development only); the sealed English test set was not touched.

| Epoch | Val loss (weighted cross-entropy) |
| --- | --- |
| 1 | 3.5261 |
| 2 | 3.3922 |
| 3 | 3.2813 |
| 4 | 3.2330 |
| 5 | 3.2273 |

Internal greedy-decode score on the 128-clip Indonesian development set: **115.3% WER** (W4 weights), versus the published model's 123.6% under auto-detection. That is a real but small improvement, and both numbers are too high to call usable Indonesian ASR; the pilot's 19 unique sentences limit what this can show. The internal score uses the trainer's in-memory tokenizer and new-language row layout, so it must be confirmed through the exported `.cact` runtime — that is the next measurement.

### Run 1 through the exported runtime

Exported `data/results/candidate-1.cact`, 29.35 MB, W4A8, 681 tensors, languages en…pl + id.

| Set | Utterances | Baseline (published `.cact`) | Candidate 1 | Delta |
| --- | --- | --- | --- | --- |
| Indonesian pilot val (held-out speakers) | 128 | 123.6% (auto-detect) | **104.7%** (`language=id`) | −18.9 pp |
| Indonesian pilot test (held-out speakers, unused in training) | 128 | — | **104.4%** (`language=id`) | — |
| English LibriSpeech validation subset | 128 | 4.09% | **4.49%** | +0.40 pp |

English edit breakdown on that fixed set: 22 utterances got worse (+31 edits), 12 got better (−21 edits) — a net +10 edits. The perturbation is real but small; error examples are near-miss substitutions ("hail storm" → "hailstorm", "plebeian" → "plebian"), not broken English. Still, the non-regression gate is not met with this run.

## Data notes (affects run 2 onwards)

- The Hugging Face **parquet mirror** of `google/fleurs` at revision `70bb2e84…` is unusable: 57–88% of audio bytes decode to pure silence in every shard checked. Use the original `data/id_id/audio/*.tar.gz` + TSV instead. Those tarballs contain **32-bit float WAV**; reading them with `dtype="int16"` silently yields all zeros, so conversion must read float32 and convert to 16-bit PCM explicitly.
- After correct conversion, `data/pilot/fleurs-v1` holds 2,041 Indonesian train clips, 350 validation and 684 test clips (~3 s each, varied sentences). The English evaluation set stays the same 128-clip LibriSpeech subset so run 1 and run 2 English numbers are comparable. A 700-clip LibriSpeech train slice (`data/pilot/english-v1-train`) supplies replay.

## Run 2 — FLEURS + larger English replay

Configuration: 6 epochs, batch 8, LoRA rank 16 / alpha 32, lr 1e-4, warm-up 102 / cosine over 2,040 steps, clip 1.0; 2,041 Indonesian FLEURS train clips + 680 LibriSpeech replay clips (75:25); validation on 350 FLEURS Indonesian clips; trainer `test` argument pointed at the 128-clip English evaluation set (development only). Sealed FLEURS Indonesian test (684 clips) held back for the final gate.

| Epoch | Val loss (Indonesian) |
| --- | --- |
| 1 | 2.0984 |
| 2 | 1.6826 |
| 3 | 1.5092 |
| 4 | 1.4369 |
| 5 | 1.4128 |
| 6 | 1.4097 |

Validation loss plateaued at epochs 5–6 (−0.024, −0.003) while training loss fell to 0.56: adding epochs at this recipe would not help.

Through the exported `candidate-2.cact` (29.35 MB, W4A8, languages en…pl + id):

| Set | Utterances | Baseline (published `.cact`) | Candidate 2 | Delta |
| --- | --- | --- | --- | --- |
| FLEURS Indonesian validation | 350 | 128.5% (auto-detect; detected es 195, en 64, it 59, fr 24, de 5, pl 3 — never `id`) | **74.4%** (`language=id`) | −54.1 pp |
| FLEURS Indonesian test (sealed, speaker overlap not verifiable) | 684 | — | **77.0%** (`language=id`) | — |
| English LibriSpeech evaluation subset | 128 | 4.09% | **25.07%** ❌ | +21.0 pp |

**Run 2 fails the English non-regression gate.** Language detection stayed correct (`en` for all 128 utterances) but orthography collapsed: "evidence" → "EVADENCE", "reincarnation" → "REANKARNATION", "pulse" → "palce". This is decoder drift from over-aggressive adaptation, not a language-tagging bug: train loss 0.56 versus val 1.41 at the end.

The Indonesian baseline row is a weak reference: the published model cannot select `id` and misclassifies every clip, so 128.5% mostly measures wrong-language output. The useful comparisons are candidate-to-candidate, and the absolute Indonesian numbers.

## Run 3 — conservative recipe (hypothesis test)

Goal: test whether the English damage is caused by the aggressive recipe, not by Indonesian learning itself. 2 epochs, lr 3e-5, LoRA rank 8 / alpha 16, 50% English replay (2,041 Indonesian + 2,041 English), same data and evaluation sets. If English recovers while Indonesian still improves, this recipe scales up; if not, the problem is architectural (shared decoder competing between languages) and needs a different approach.

| Epoch | Train loss | Val loss (Indonesian) |
| --- | --- | --- |
| 1 | — | 2.9357 |
| 2 | 0.4154 | 2.8159 |

Internal greedy-decode score on the 128-clip English evaluation set: **4.9% WER** (W4 weights) versus 4.09% baseline and 25.07% for run 2.

Through the exported `candidate-3.cact` (29.35 MB, W4A8, 681 tensors, languages en…pl + id):

| Set | Utterances | Baseline | Candidate 1 | Candidate 2 | Candidate 3 |
| --- | --- | --- | --- | --- | --- |
| English LibriSpeech evaluation subset | 128 | 4.09% | 4.49% | 25.07% ❌ | **4.45%** ✅ |
| FLEURS Indonesian validation | 350 | 128.5% (auto) | 104.7% (pilot set) | 74.4% | **103.7%** |
| FLEURS Indonesian test (sealed) | 684 | — | 104.4% (pilot set) | 77.0% | **102.9%** |

**The hypothesis is confirmed:** lr 3e-5 with 50% English replay holds English at 4.45% (+0.36 pp over baseline, the same perturbation run 1 showed), against 25.07% for the aggressive recipe. English is not the constraint.

**Indonesian is undertrained, not broken.** Two epochs at 3e-5 left val loss at 2.82 on a still-steep descent (2.94 → 2.82); run 2 reached 1.41 only after six epochs at a 3.3× higher rate. Detection stays correct (`id` for all 350 and 684 clips) and the output is recognisably Indonesian-shaped ("pasokan", "militer", "komputer", "menggunakan"), but the decoder has not converged — hence WER slightly above 100%.

Note that val loss is not comparable across recipes: run 2's 1.41 came from six epochs at lr 1e-4, run 3's 2.82 from two epochs at 3e-5. The point of run 3 is the English side, not the Indonesian loss level.

**Implication for scaling:** the conservative recipe is the right one and should be continued, not replaced — more epochs at lr 3e-5 with 50% replay, stopping on Indonesian validation loss, while watching the English gate at every checkpoint. Run 2 already showed the aggressive recipe plateaus at val 1.41 *and* destroys English, so there is no reason to go back to it.

## Run 4 — conservative recipe, 6 epochs (duration test)

Same recipe as run 3 (lr 3e-5, rank 8 / alpha 16, 50% replay, batch 8), only duration changed: 2 → 6 epochs, 3,066 steps.

| Epoch | Train loss (last batch) | Val loss (Indonesian) |
| --- | --- | --- |
| 1 | 3.7091 | 2.8727 |
| 2 | 0.3200 | 2.4956 |
| 3 | 1.3905 | 2.3179 |
| 4 | 0.9545 | 2.2314 |
| 5 | 1.5036 | 2.1992 |
| 6 | 0.4486 | 2.1940 |

Validation plateaus at epoch 5–6 (−0.03, −0.005). Through the exported `candidate-4.cact`:

| Set | Utterances | Candidate 3 (2 ep) | Candidate 4 (6 ep) |
| --- | --- | --- | --- |
| English LibriSpeech evaluation subset | 128 | **4.45%** ✅ | **15.62%** ❌ |
| FLEURS Indonesian validation | 350 | 103.7% | **95.0%** |

**Run 4 fails the English gate. This falsifies the "lr is the problem" reading of run 3.** Run 4 reached the same English damage as run 2 (25.5% internal) at a third of the learning rate. The variable that actually tracks English damage is **cumulative steps on Indonesian data**: run 3 (511 steps) holds, run 2 (2,040 steps at lr 1e-4) and run 4 (3,066 steps at lr 3e-5) collapse. The failure mode is progressive — 63/128 English hypotheses drift to ALL-CAPS, with near-miss spellings ("BLUD", "THERE", "EVADENCE") — orthography erosion accumulating with exposure, not a threshold effect.

**Second finding: the replay set was mostly duplicates.** `mix_manifests.py` sampled English replay *with replacement* from a 700-clip pool: run 4's 2,041 replay slots contain only **675 unique clips (33%), max repeat 10×**. The 50% replay in run 3 and 4 is effectively 16.5% unique-English exposure. Larger replay ratio claims in run 2/3 comparisons are therefore partly confounded, and heavy duplication lets the model memorize replay audio while still drifting on held-out English.

## Run 7 — encoder-only scaled up (more data + 12 epochs)

Run 6's curve was still descending at its plateau, so the same recipe ran longer on more Indonesian data: FLEURS full train (2,571 clips vs 2,041) + 2,571 unique-English replay (50%), **12 epochs** (6,426 → 7,716 steps; 7716 total), lr 3e-5, rank 8 / alpha 16, encoder-only LoRA (`WHISTLE_LORA_SCOPE=encoder`, 5 weight groups).

| Epoch | Val loss (FLEURS ID) |
| --- | --- |
| 1 | 3.1214 |
| 2 | 2.7204 |
| 3 | 2.4953 |
| 4 | 2.3373 |
| 5 | 2.2413 |
| 6 | 2.1770 |
| 7 | 2.1312 |
| 8 | 2.1031 |
| 9 | 2.0868 |
| 10 | 2.0789 |
| 11 | 2.0761 |
| 12 | 2.0763 |

Through the exported `candidate-7.cact`:

| Set | Utterances | Run 6 (encoder-only, 6 ep) | Run 7 |
| --- | --- | --- | --- |
| English LibriSpeech evaluation subset | 128 | **5.19%** | **11.45%** ❌ |
| FLEURS Indonesian validation | 350 | 103.0% | **93.3%** |
| Atika88 Imperative validation (held-out speakers) | 1,422 | — | **94.7%** |

Indonesian improved (loss plateau 2.076 vs 2.585; FLEURS val 93.3% — best so far) and the frozen decoder still can't drift. **But English degraded to 11.45%**: the encoder is shared, and 12 epochs at 25–50% replay pull its features away from English enough to hurt even with the decoder untouched. Encoder-only is not a free pass; replay proportion must scale with training length. For comparison, run 6 (same scope, half the steps) held English at 5.19%.

Conclusion for the staged pipeline: English preservation is governed by the replay-to-steps balance regardless of scope; decoder freeze adds a hard floor (orthography can't change) but the encoder still needs proportionally more English exposure as training grows. The mini-Akshar pilot must therefore keep replay at 50% through all stages, or measure English at every stage and stop when it drifts.

## Mini-Akshar — 3-stage pipeline validation

Goal: prove the AksharSTT recipe works end-to-end at pilot scale, not to reach Akshar quality. Stage 1: Atika88 Imperative 6,608 clips (332 min, 14 speakers, speaker-disjoint verified) + 2,203 unique-English replay (25% — replay pool exhausted at 2,739), lr 8e-4, 2 epochs. Stage 2: resumed via `--resume-from` (new trainer flag), lr 4e-4, 1 epoch. Stage 3: FLEURS verbatim 2,571 + 857 replay (25%), lr 1e-4, 1 epoch. Encoder-only LoRA throughout. ~3,735 steps total, ~25 min GPU.

| Stage | Val loss (Atika/FLEURS) | Internal EN WER | Runtime EN WER | Runtime FLEURS ID WER |
| --- | --- | --- | --- | --- |
| 1 (lr 8e-4) | 0.2596 | 25.6% | 18.1% | 106.6% |
| 2 (lr 4e-4) | 0.2309 | 27.4% | 18.3% | 105.7% |
| 3 (lr 1e-4) | 2.3174 (FLEURS val) | 23.0% | **16.1%** | **98.1%** |

Findings:

- **The pipeline works end to end.** Adapter→adapter resume, staged lr decay, per-stage evaluation, and export all functioned. Stage 3 improved both sides (EN 18.3% → 16.1%, ID 105.7% → 98.1%) — the verbatim-FLEURS final stage at low lr recovers ground, matching Akshar's reported purpose for its stage 3.
- **Stage 1's lr 8e-4 was too hot for a 3,735-step run.** Internal EN hit 25.6% within 2,204 steps — the same damage run 2 caused at 1e-4. English erosion scales with lr × steps; Akshar gets away with 8e-4 only because stage 1 runs 56,000 steps against 364 hours, where per-step damage is diluted by the sheer ratio of new-language data.
- **Val loss 0.26 on Atika is memorisation, not learning**: the split repeats 209 sentences across speakers. FLEURS (never-repeated sentences) is the honest Indonesian number; stage 3's 2.3174 val and 98.1% WER confirm the model never learned general Indonesian from Atika memorisation — 98.1% is roughly the same level as run 4/5 despite triple the (memorised) data.
- **Net lesson for the full recipe**: raise replay ratio above 50% (Akshar-style), and spend the step budget on diverse never-repeated Indonesian data, not on repeated-sentence corpora. Atika88 has only 209 unique sentences across all categories — it cannot teach general Indonesian beyond speaker robustness; FLEURS and future datasets carry the actual language learning.

### Mini-fix — same 3 stages, moderated lr (4e-4 → 2e-4 → 1e-4)

Identical data and schedule to mini-Akshar except stage lr: 4e-4 / 2e-4 / 1e-4 instead of 8e-4 / 4e-4 / 1e-4.

| Stage | Val loss | Internal EN WER | Runtime EN WER | Runtime FLEURS ID WER |
| --- | --- | --- | --- | --- |
| 1 (lr 4e-4) | 0.4990 | 23.0% | — | — |
| 2 (lr 2e-4) | 0.4634 | 25.1% | — | — |
| 3 (lr 1e-4) | 2.2817 (FLEURS) | 21.9% | **14.05%** | **96.1%** |

Final state vs mini-Akshar's stage 3: EN 16.1% → **14.05%**, ID 98.1% → **96.1%** — both better, confirming the lr moderation helps. But the gain is small relative to what remains broken: even at 3,735 gentle steps, encoder-only English sits ~10 pp above baseline. The binding constraint at pilot scale is not the schedule; it is total English exposure. Every pilot-scale recipe that spends most steps on Indonesian will need a replay budget that scales with steps, or the full-scale run needs the Akshar property (massive Indonesian data makes each step's damage negligible). Both point to the same decision: scale the data, not the schedule.

| Run | Steps | lr | Replay (drawn / unique) | ID val loss | EN WER (runtime) |
| --- | --- | --- | --- | --- | --- |
| 2 | 2,040 | 1e-4 | 25% / 25% (680/680) | 1.41 | 25.07% ❌ |
| 3 | 511 | 3e-5 | 50% / 16.5% | 2.82 | 4.45% ✅ |
| 4 | 3,066 | 3e-5 | 50% / 16.5% | 2.19 | 15.62% ❌ |

Two candidate explanations remain and one cheap experiment separates them:

1. **Total steps on the shared decoder** cause English erosion regardless of lr → fix with a larger, deduplicated English replay pool so the model re-sees real English more often (LibriSpeech has 29 h more available; currently using 43 min).
2. **Replay ratio** (effective unique-English share is only 16.5%) → fix the same way.

Next: expand the English replay pool to several thousand **unique** LibriSpeech train clips (no replacement sampling), keep lr 3e-5 / rank 8 / batch 8, and re-test the 6-epoch schedule. If English still degrades with a properly-sized unique replay, the limit is architectural (shared decoder capacity) and needs a different approach (e.g. freezing decoder LoRA targets, training encoder-only).

## Run 5 — unique replay pool (hypothesis test)

Same recipe as run 4 (lr 3e-5, rank 8 / alpha 16, batch 8, 6 epochs), with the replay set rebuilt: 2,041 clips sampled **without replacement** from a merged 2,739-clip unique pool (LibriSpeech shard 0001: 2,039 clips / 447.5 min, plus the 700-clip v1 pool; zero overlap between pools). Verified 2,041/2,041 unique audio paths.

| Epoch | Val loss (Indonesian) |
| --- | --- |
| 1 | 2.8733 |
| 2 | 2.4935 |
| 3 | 2.3152 |
| 4 | 2.2292 |
| 5 | 2.1979 |
| 6 | 2.1945 |

The Indonesian validation curve is indistinguishable from run 4's (final: 2.1945 vs 2.1940) — replay uniqueness does not affect Indonesian learning, as expected. Internal English score: **24.0%** (run 4: 25.5%, run 3: 4.9%).

**The unique-replay hypothesis is refuted.** Fixing the replay duplication did not preserve English. Through the exported `candidate-5.cact`: English **15.07%** (run 4: 15.62%), Indonesian val **95.7%** (run 4: 95.0%) — statistically the same result as duplicated replay. Combined with runs 2–5, the evidence points at the shared decoder: LoRA updates on Indonesian batches erode English orthography in proportion to total steps, and no replay arrangement tested (25% duplicated, 50% duplicated, 50% unique) prevents it.

## Run 6 — encoder-only LoRA (structural fix)

Motive: runs 2–5 show English damage is caused by gradient updates to the decoder's attention kernels (`stack/layers/...`), which English transcription also uses. The LoRA target list (`LORA_TARGETS` in `finetune.py`) matches 15 kernels: 10 in the decoder, 5 in the encoder. Restricting LoRA to the encoder's 5 kernels leaves the decoder — and with it English orthography — mathematically unchanged. Implemented as a `WHISTLE_LORA_SCOPE=encoder` environment filter in `lora_target_paths` (site-packages patch, trainer reported `5 weight groups`).

| Epoch | Val loss (Indonesian) |
| --- | --- |
| 1 | 3.1580 |
| 2 | 2.8527 |
| 3 | 2.6943 |
| 4 | 2.6180 |
| 5 | 2.5898 |
| 6 | 2.5846 |

Through the exported `candidate-6.cact`:

| Set | Utterances | Candidate 4/5 (decoder LoRA) | Candidate 6 (encoder-only) |
| --- | --- | --- | --- |
| English LibriSpeech evaluation subset | 128 | 15.6% / 15.1% ❌ | **5.19%** (baseline 4.09%) |
| FLEURS Indonesian validation | 350 | 95.0% / 95.7% | **103.0%** |

**The structural fix works for English and confirms the diagnosis.** With the decoder frozen, English lands within ~1.1 pp of baseline (5.19% vs 4.09%) after the same 3,066 steps that drove decoder-LoRA runs to 15–25%. The failure mechanism was never the learning rate, the replay, or the language token — it was decoder weight sharing.

**But encoder-only cannot yet deliver usable Indonesian** (val plateau 2.58, WER 103.0% vs the decoder-LoRA runs' ~95%). Six epochs on 68 minutes of Indonesian audio is not enough adaptation through the encoder alone. Two directions remain, in order of cost:

1. **More epochs + more Indonesian data on the encoder-only recipe.** The run 6 curve was still descending when it plateaued early; FLEURS train has far more than 2,041 clips available. Encoder learning is slower but its plateau is not yet known at scale.
2. **Hybrid scope**: encoder + the decoder's `cross_attn`/`cross_gate` kernels only — letting Indonesian audio map into the frozen English decoder's output space rather than rewriting that space. This touches the decoder but leaves the self-attention stack that produces English orthography untouched; it is the middle rung between run 5 and run 6 if run 6 scaled up stalls.

## Where this leaves the recipe search

## Cross-run summary (all through the `.cact` runtime, FLEURS ID val 350)

| Run | Steps | LoRA scope | lr | ID val WER | EN WER | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | — | — | — | 128.5% (auto-detect, never picks id) | 4.09% | — |
| 1 | 85 | dec+enc | 1e-4 | 104.7% (pilot set) | 4.49% | EN pass |
| 2 | 2,040 | dec+enc | 1e-4 | 74.4% | 25.07% | fail |
| 3 | 511 | dec+enc | 3e-5 | 103.7% | 4.45% | pass |
| 4 | 3,066 | dec+enc | 3e-5 | 95.0% | 15.62% | fail |
| 5 | 3,066 | dec+enc (unique replay) | 3e-5 | 95.7% | 15.07% | fail |
| 6 | 3,066 | **encoder-only** | 3e-5 | 103.0% | **5.19%** | EN pass, ID weak |

## Batch benchmark

Measured 2026-11-10 on the RTX 5060 Ti 16 GB under WSL2 (driver 610.88, JAX 0.12.0.1, CUDA 13), fp32 JAX with the deploy quantisation paths active (W4 STE weights, A8 activations, KV 8), LoRA rank 4 / alpha 8, AdamW at 1e-4 with global-norm clip 1.0. Data was the Indonesian pilot train manifest (128 clips), first *N* clips padded to 30 s each. Each size ran two warm-up steps, then five timed steps; reported time is the median step. Throughput is audio seconds processed per wall-clock second — higher is better.

| Batch | Median s/step | Audio s / wall s | Peak GPU (MiB) | Status |
| --- | --- | --- | --- | --- |
| 8 | 0.227 | **118.4** | not reported by WSL `nvidia-smi` | ok |
| 16 | 0.447 | 114.3 | not reported by WSL `nvidia-smi` | ok |
| 32 | 0.909 | 109.2 | not reported by WSL `nvidia-smi` | ok |

No size ran out of memory. Throughput falls slightly as batch grows (118 → 109 audio s/s), so **batch 8 is the fastest stable choice** and is used for the pilot experiments. `nvidia-smi` reported ~5.9 GiB of 16.3 GiB used and ~94% GPU utilisation during the run, but its per-process compute-apps query returns nothing in this WSL2 setup, so per-size peak memory could not be attributed — host RSS peaks (4.5, 5.6, 6.5 GiB) are recorded in `data/results/batch-benchmark.json` as a proxy.

JAX prints failed large-allocation attempts at startup when preallocation is disabled; those messages are not step failures — every recorded step status was `ok`.

## Baseline measurements

| Split | Model | Language setting | Utterances | WER | Notes |
| --- | --- | --- | --- | --- | --- |
| Indonesian pilot `val` (Imperative category, 3 speakers) | Published `whistle.cact` | auto-detect (`language=id` is rejected) | 128 | 123.6% (939 edits / 760 reference words) | Only 19 unique sentences repeated across three held-out speakers; not representative natural speech. |
| English pilot `validation` (LibriSpeech `validation` shard, first 128) | Published `whistle.cact` | `en` | 128 | 4.09% (104 edits / 2,541 reference words) | Fixed subset of the LibriSpeech `validation` split; the official `test-clean`/`test-other` sets remain sealed for the final gate. |

Baseline and candidate must use identical normalization, decode settings and runtime. The Indonesian baseline uses detection while a trained candidate may use explicit `id`; report this difference rather than treating it as equivalent.

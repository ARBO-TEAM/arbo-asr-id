# Whistle Indonesian and English ASR

## Goal

Adapt `Cactus-Compute/whistle` for Indonesian and English using the upstream Whistle training and export path. A candidate is accepted only after measured Indonesian quality meets the target and English quality does not regress against the original model. Training cannot guarantee these outcomes; a failed gate means the candidate is not released.

## Approach

Pin and record the Hugging Face model revision and Cactus source version. Use the official Whistle trainer's support for adding the `id` language rather than repurposing an existing language token. First verify the upstream trainer, tokenizer, export and runtime support the added token end to end; do not assume that checkpoint, engine and platform versions are compatible. Verify JAX GPU support on the actual Windows environment or use a supported environment such as WSL2 if necessary.

Prepare consented, appropriately licensed Indonesian and English audio with transcripts. Use 16 kHz mono and clips no longer than the upstream 30-second limit. Use speaker-disjoint train, validation and test partitions where speaker identifiers are available, and check for duplicate audio across partitions and against known evaluation data. Record dataset versions, licenses, splits and preprocessing. Exclude any evaluation set with known pretraining or fine-tuning overlap from the primary quality gate, and clearly disclose unknown overlap. Include Indonesian-English code-switching in an independently held-out representative set if it is a deployment requirement.

Mix English replay into Indonesian fine-tuning, starting with the existing plan's 75:25 sampling ratio as a hypothesis rather than a guarantee. Start with a short run on a representative subset and compare Indonesian and English validation scores to baseline before adding training time or data incrementally. Keep the best candidate and stop or adjust replay if quality stagnates or English deteriorates. Use the upstream training options that actually exist, validate tokenization coverage for Indonesian, and select candidates using validation data only. On the RTX 5060 Ti 16 GB, briefly benchmark batch sizes 8, 16 and 32 using the same representative data, precision, model settings and warmed-up measurement window. Measure audio seconds processed per wall-clock second and peak GPU memory, recording out-of-memory failures. Select the fastest stable batch that fits while maintaining equivalent training settings; rerun or note uncertainty if measurements are noisy. These experiments concern Whistle, not the separate PiVo training rule. Do not assume the proposed two-stage schedule, training time, batch size, or quantized model size is achievable. Preserve the original model unchanged for baseline and fallback.

## Evaluation and acceptance

Run the original and adapted models with identical audio, text normalization, runtime, decode settings, and evaluation procedure. Record model revisions and all settings. Evaluate both the training checkpoint where feasible and the actual exported `.cact` using its deployment runtime. Record WER and CER separately for Indonesian and English, per dataset and overall, and assess code-switching separately when present. A fixed and representative held-out Indonesian test set must have WER below 12%; this is an aspirational acceptance threshold, not an established prediction.

For English, the adapted `.cact` must have WER no greater than the original `.cact` on each fixed, uncontaminated English test set. Use the same reference utterances and corpus-level WER calculation for both, retain raw counts and transcripts, and report confidence intervals to expose sampling uncertainty. Matching finite test-set scores is evidence for the measured sets, not proof that no possible English utterance regresses. Never tune on the final test set. If either language fails, reject the candidate; adjust training using validation data and evaluate a new candidate on a fresh held-out test set, or keep the original model for English. Do not claim bilingual deployment or unchanged English capability without passing results.

Benchmark latency, memory and output quality separately on the actual target runtime and hardware; figures published for other devices are not acceptance guarantees. Confirm correct `id` language selection and detection, silence handling, long-audio behavior, and English transcription after `.cact` export. Keyword biasing is optional and must not be described as guaranteeing accuracy.

## Deliverables

A reproducible minimal data preparation, training and evaluation procedure; the adapted exported model only if the gates pass; and a report of dataset provenance, baseline and candidate results, runtime settings, limitations, and hardware measurements. Preserve checkpoint and export artifacts separately and never overwrite the original baseline.

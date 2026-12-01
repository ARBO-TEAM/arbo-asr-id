# Indonesian-first training and future bilingual work

## Decision — 2026-11-15

Prioritize Indonesian ASR quality in a separate fine-tuned adapter/model. Keep the original Whistle weights unchanged for English use. Select the original model for English and the Indonesian candidate for Indonesian; language selection, switching overhead, auto-detection, and code-switching must be tested before claiming this works in an application. An Indonesian-focused adapter is not assumed to preserve English.

Continue incremental training and runtime evaluation using development splits. Do not use the sealed final test sets for training, checkpoint selection, or tuning. Before using Common Voice 27 Indonesian, verify the applicable dataset-specific access conditions and provenance, check split overlap and audio paths, and exclude evaluation/test material from training. Do not use `evanarlian/common_voice_11_0_id_filtered` until its licensing, provenance, and consent have been verified.

## Development reference

The most recent reported exported `ses2-bal` runtime results were 21.63% WER on English (128 clips), 67.92% on FLEURS Indonesian validation (350), and 36.38% on Atika Indonesian validation (1,422). The Indonesian candidate used explicit `language=id`; baseline auto-detection is not a directly equivalent comparison. These are development measurements, not final-test scores or evidence of production quality. Atika has many repeated sentences, so its score alone is not a reliable measure of general Indonesian recognition.

An earlier English reference in `TRAINING_RESULTS.md` is 4.09% for the published model on a 128-clip LibriSpeech evaluation subset. Before quoting a degradation relative to it, verify the audio, transcription normalization, scoring implementation, and inference settings match. The 14.05% figure previously described as an original-model baseline was actually the mini-fix adapter's English WER, not the original model's baseline.

## Future bilingual path

1. Preserve the Indonesian-first adapter and original English weights as separate checkpoints; branch any bilingual experiment into a new adapter so neither is overwritten.
2. Establish a reproducible original-model English baseline and compare the bilingual adapter on the exact same development clips with identical normalization, runtime, and language settings. Evaluate Indonesian development sets independently and record explicit-language versus auto-detection settings.
3. Mix diverse Indonesian training data with a sufficiently large, deduplicated English replay pool. Experiment with replay ratio, learning rate, and training steps in short stages, checking both languages after each checkpoint. Earlier results show a trade-off, but no specific ratio or schedule is proven to guarantee English preservation.
4. Consider alternatives if shared-adapter replay fails: separate language-specific adapters with a tested language selector, or distillation/other continual-learning methods. Mixed-language utterances and automatic language selection need their own evaluation.
5. Select a candidate using development data only. Once fixed, run the held-out final Indonesian and English test sets under the same settings and apply the original English non-regression quality gate; report failures rather than releasing as bilingual-ready.

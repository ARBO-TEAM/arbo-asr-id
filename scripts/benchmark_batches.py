"""Measure Whistle batch training throughput on the same real audio for each batch size."""
import argparse
import json
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path


def peak_gpu_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True).stdout
        return max((int(x) for x in out.split() if x.strip().isdigit()), default=None)
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    import jax
    import jax.numpy as jnp
    import optax
    from dataclasses import replace
    from cactus.model.quantize import WEIGHT_BITS, configure_deploy, cq_ste_params
    from cactus.model.whistle import Whistle
    from cactus.model.whistle_finetune import SAMPLE_RATE, WhistleTokenizer, _arrays, initial_rows, load_base, read_clips, tuned_params
    from cactus.model.finetune import init_lora, lora_target_paths
    import numpy as np

    params, cfg = load_base(str(args.checkpoint))
    params = jax.tree.map(lambda a: np.asarray(a).astype(np.float32), params)
    clips, _ = read_clips(str(args.train), None)
    if not clips:
        sys.exit("no clips")
    languages = tuple(cfg.languages) + tuple(sorted({lang for *_, lang in clips} - set(cfg.languages)))
    tokenizer_model = WhistleTokenizer((), languages)
    tuned = replace(cfg, text=tokenizer_model.text, languages=languages)
    model = Whistle(tuned)
    configure_deploy(act_bits=8, kv_bits=8)
    encoded = [(samples, [cfg.bos, tuned.tag(lang), *tokenizer_model.encode(text), cfg.eos], text) for samples, text, lang in clips]
    encoded = [x for x in encoded if len(x[1]) <= cfg.max_tokens + 1]
    paths = lora_target_paths(params)
    lora = init_lora(params, paths, 4, jax.random.PRNGKey(0))
    rows = jnp.asarray(initial_rows(params["embedding"]["embedding"], cfg, tokenizer_model))
    scale = 2.0

    def loss_fn(train, wav, lengths, tokens):
        merged = cq_ste_params(tuned_params(params, cfg, tokenizer_model, train["lora"], scale, train["rows"]), WEIGHT_BITS)
        logits = model.apply({"params": merged}, wav, lengths, tokens[:, :-1], quant=True)
        targets = tokens[:, 1:]
        mask = targets != cfg.pad
        ce = optax.softmax_cross_entropy_with_integer_labels(logits, targets)
        return (ce * mask).sum() / jnp.maximum(mask.sum(), 1.0)

    @jax.jit
    def train_step(train, opt_state, wav, lengths, tokens):
        loss, grads = jax.value_and_grad(loss_fn)(train, wav, lengths, tokens)
        updates, opt_state = optimizer.update(grads, opt_state, train)
        return optax.apply_updates(train, updates), opt_state, loss

    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-4))
    results = []
    for size in args.sizes:
        if len(encoded) < size:
            results.append({"batch": size, "status": "insufficient_clips"})
            continue
        train = {"lora": lora, "rows": rows}
        state = optimizer.init(train)
        wav, lengths, tokens = _arrays(encoded, range(size), tuned)
        try:
            for _ in range(2):
                train, state, loss = train_step(train, state, wav, lengths, tokens)
            jax.block_until_ready(train)
            audio_seconds = float(np.sum([len(encoded[i][0]) for i in range(size)]) / SAMPLE_RATE)
            times = []
            for _ in range(args.steps):
                started = time.perf_counter()
                train, state, loss = train_step(train, state, wav, lengths, tokens)
                jax.block_until_ready(train)
                times.append(time.perf_counter() - started)
            results.append({"batch": size, "status": "ok", "audio_seconds": audio_seconds, "seconds_per_step": statistics.median(times), "audio_seconds_per_second": audio_seconds / statistics.median(times), "peak_gpu_mib": peak_gpu_mib(), "host_peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024})
        except Exception as error:
            results.append({"batch": size, "status": "failed", "error": f"{type(error).__name__}: {error}"})
        print(json.dumps(results[-1]), flush=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Streaming full end-to-end QAT fine-tuning of Whistle for large (50-200h) Indonesian datasets."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.traverse_util import flatten_dict, unflatten_dict
from safetensors.numpy import load_file, save_file

from cactus.model.finetune import _training_rng
from cactus.model.quantize import WEIGHT_BITS, configure_deploy, cq_ste_params
from cactus.model.whistle import Whistle
from cactus.model.whistle_finetune import (
    DEFAULT_BASE,
    SAMPLE_RATE,
    SECONDS,
    WhistleTokenizer,
    _arrays,
    build,
    initial_rows,
    load_base,
    read_audio,
    read_clips,
)

MAX_SAMPLES = SECONDS * SAMPLE_RATE


def load_manifest_meta(paths, tokenizer, cfg, tuned):
    items = []
    skipped = 0
    for path in paths:
        root = Path(path).resolve().parent
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                text = (row.get("text") or "").strip()
                if not text:
                    skipped += 1
                    continue
                audio = row["audio"]
                if not os.path.isabs(audio):
                    audio = str(root / audio)
                if not os.path.isfile(audio):
                    skipped += 1
                    continue
                ids = [cfg.bos, tuned.tag(row.get("language") or "id"), *tokenizer.encode(text), cfg.eos]
                if len(ids) > cfg.max_tokens + 1:
                    skipped += 1
                    continue
                items.append((audio, ids))
    return items, skipped


def decode_one(item):
    audio_path, ids = item
    try:
        samples = read_audio(audio_path)
    except Exception:
        return None
    if not len(samples) or len(samples) > MAX_SAMPLES:
        return None
    return samples, ids


def make_batch(executor, batch_items, cfg, gain_rng=None):
    decoded = [r for r in executor.map(decode_one, batch_items) if r is not None]
    if not decoded:
        return None
    n = len(batch_items)
    wav = np.zeros((n, MAX_SAMPLES), np.float32)
    lengths = np.zeros((n,), np.int32)
    tokens = np.full((n, cfg.max_tokens + 1), cfg.pad, np.int32)
    for row, (samples, ids) in enumerate(decoded):
        if gain_rng is not None:
            gain = float(10.0 ** (gain_rng.uniform(-12.0, 4.0) / 20.0))
            samples = np.clip(samples * gain, -0.98, 0.98)
        wav[row, : len(samples)] = samples
        lengths[row] = len(samples)
        tokens[row, : len(ids)] = ids
    return wav, lengths, tokens


def save_full_params(params_np, out_path):
    flat = {"/".join(k): np.asarray(v, dtype=np.float32) for k, v in flatten_dict(params_np).items()}
    save_file(flat, out_path)


def load_full_params(path):
    flat = load_file(path)
    return unflatten_dict({tuple(k.split("/")): np.asarray(v, dtype=np.float32) for k, v in flat.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--init-weights", default=None)
    p.add_argument("--out-weights", required=True)
    p.add_argument("--out-cact", required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=27)
    p.add_argument("--gain-aug", action="store_true")
    args = p.parse_args()

    os.chdir("/root/asr")
    base_params, cfg = load_base(DEFAULT_BASE)
    languages = tuple(cfg.languages) + ("id",)
    tokenizer = WhistleTokenizer((), languages)
    tuned = replace(cfg, text=tokenizer.text, languages=languages)

    if args.init_weights:
        print(f"Resuming full weights from {args.init_weights}", flush=True)
        params = load_full_params(args.init_weights)
    else:
        params = jax.tree.map(lambda a: np.asarray(a, dtype=np.float32), base_params)
        new_row = initial_rows(params["embedding"]["embedding"], cfg, tokenizer)
        emb = np.concatenate([params["embedding"]["embedding"], new_row], axis=0)
        params = {**params, "embedding": {"embedding": emb}}
    params = jax.device_put(params)

    train_items, skipped = load_manifest_meta(args.train, tokenizer, cfg, tuned)
    val_clips, _ = read_clips(args.val, "id")
    validation = []
    for samples, text, lang in val_clips:
        ids = [cfg.bos, tuned.tag(lang), *tokenizer.encode(text), cfg.eos]
        if len(ids) <= cfg.max_tokens + 1:
            validation.append((samples, ids, text))

    total_params = sum(x.size for x in jax.tree.leaves(params))
    print(f"Streaming Full-FT | {len(train_items)} train (skipped {skipped}) | {len(validation)} val | {total_params/1e6:.2f}M params", flush=True)

    configure_deploy(act_bits=8, kv_bits=8)
    model = Whistle(tuned)

    def loss_fn(p_tree, wav, lengths, tokens):
        q_params = cq_ste_params(p_tree, WEIGHT_BITS)
        logits = model.apply({"params": q_params}, wav, lengths, tokens[:, :-1], quant=True)
        targets = tokens[:, 1:]
        mask = targets != cfg.pad
        ce = optax.softmax_cross_entropy_with_integer_labels(logits, targets)
        return (ce * mask).sum() / jnp.maximum(mask.sum(), 1.0)

    batch, count = args.batch_size, len(train_items)
    steps_per_epoch = count // batch
    total_steps = args.epochs * steps_per_epoch
    warmup = min(max(1, total_steps // 20), total_steps - 1)

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0, peak_value=args.lr, warmup_steps=warmup, decay_steps=total_steps
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(schedule, weight_decay=args.weight_decay),
    )
    opt_state = optimizer.init(params)
    print(f"Schedule | {total_steps} steps ({steps_per_epoch}/ep) | warmup {warmup} | lr {args.lr} | batch {batch} (compiling...)", flush=True)

    @jax.jit
    def train_step(p_tree, opt_s, wav, lengths, tokens):
        loss, grads = jax.value_and_grad(loss_fn)(p_tree, wav, lengths, tokens)
        updates, opt_s = optimizer.update(grads, opt_s, p_tree)
        return optax.apply_updates(p_tree, updates), opt_s, loss

    eval_step = jax.jit(loss_fn)

    rng = _training_rng(args.seed)
    every = max(1, steps_per_epoch // 10)
    step_i = 0
    best_val = float("inf")
    best_params = None
    t0 = time.time()

    gain_rng = np.random.default_rng(args.seed + 1000) if args.gain_aug else None
    with ThreadPoolExecutor(max_workers=args.workers) as decode_pool, ThreadPoolExecutor(max_workers=1) as prefetch_pool:
        for epoch in range(args.epochs):
            order = rng.permutation(count)
            starts = list(range(0, steps_per_epoch * batch, batch))
            last = 0.0
            fut = prefetch_pool.submit(make_batch, decode_pool, [train_items[i] for i in order[starts[0]:starts[0] + batch]], cfg, gain_rng)
            for idx_s, s in enumerate(starts):
                batch_data = fut.result()
                if idx_s + 1 < len(starts):
                    ns = starts[idx_s + 1]
                    fut = prefetch_pool.submit(make_batch, decode_pool, [train_items[i] for i in order[ns:ns + batch]], cfg, gain_rng)
                if batch_data is None:
                    continue
                params, opt_state, loss = train_step(params, opt_state, *batch_data)
                last = float(loss)
                step_i += 1
                if step_i % every == 0:
                    print(f"  step {step_i}/{total_steps} loss {last:.4f} ({time.time()-t0:.0f}s)", flush=True)
            val = float(np.mean([
                float(eval_step(params, *_arrays(validation, range(i, min(i + batch, len(validation))), cfg)))
                for i in range(0, len(validation), batch)
            ]))
            marker = ""
            if val < best_val:
                best_val = val
                best_params = jax.tree.map(lambda a: np.asarray(a), params)
                save_full_params(best_params, args.out_weights)
                marker = " *BEST*"
            print(f"  epoch {epoch + 1}/{args.epochs} loss {last:.4f} val {val:.4f}{marker} ({time.time()-t0:.0f}s)", flush=True)

    print(f"Building best checkpoint (val {best_val:.4f}) -> {args.out_cact}", flush=True)
    build(best_params, cfg, tokenizer, args.out_cact)
    print(f"BUILT_OK {os.path.getsize(args.out_cact)} bytes", flush=True)


if __name__ == "__main__":
    main()

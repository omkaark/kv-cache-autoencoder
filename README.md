# KV Cache Autoencoder Experiment

This is a minimal training script for learning a 3-channel bottleneck over Qwen2.5-0.5B KV caches on TinyStories.

## What it does

- Loads `Qwen/Qwen2.5-0.5B` as a frozen teacher model.
- Runs TinyStories text through the model with `use_cache=True`.
- Packs all key/value cache tensors into a single tensor of shape `[batch, channels, seq_len, head_dim]`.
- Trains an autoencoder with latent shape `[batch, 3, 128, 128]`.
- Uses plain MSE reconstruction loss.

The packed channel count is:

`channels = num_layers * 2 * num_kv_heads`

## Install

```bash
uv sync
```

## Run

```bash
uv run train_kv_autoencoder.py \
  --output-dir artifacts/kv_ae \
  --seq-len 64 \
  --batch-size 2 \
  --epochs 1 \
  --max-train-steps 1000
```

Artifacts are written to `artifacts/kv_ae/`.

To resume from a checkpoint, pass either a checkpoint file or a directory containing `step_*.pt` files:

```bash
uv run train_kv_autoencoder.py \
  --output-dir artifacts/kv_ae \
  --resume-from artifacts/kv_ae/step_000005.pt
```

```bash
uv run train_kv_autoencoder.py \
  --output-dir artifacts/kv_ae \
  --resume-from artifacts/kv_ae
```

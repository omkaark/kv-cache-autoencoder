from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
import wandb
from datasets import load_dataset
from torch import nn
from torch.amp import autocast
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import build_layout_from_config, collate_batch, extract_kv_cache
from src.model import KvCacheAutoencoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="no-name")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--dataset-name", default="roneneldan/TinyStories")
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-channels", type=int, default=128)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--resume-from",
        default=None,
        help="Checkpoint file or directory containing step_*.pt checkpoints.",
    )
    return parser.parse_args()


def unwrap_compiled(model: nn.Module) -> nn.Module:
    return getattr(model, "_orig_mod", model)


def strip_compiled_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if any(key.startswith("_orig_mod.") for key in state_dict):
        return {re.sub(r"^_orig_mod\.", "", key): value for key, value in state_dict.items()}
    return state_dict


def resolve_resume_checkpoint(resume_from: str | None) -> Path | None:
    if resume_from is None:
        return None
    path = Path(resume_from)
    if path.is_file():
        return path
    if path.is_dir():
        checkpoints = sorted(path.glob("step_*.pt"))
        if not checkpoints:
            raise FileNotFoundError(f"No step_*.pt checkpoints found in {path}")
        return checkpoints[-1]
    raise FileNotFoundError(f"Checkpoint path does not exist: {path}")


def save_checkpoint(
    output_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    args: argparse.Namespace,
) -> None:
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"step_{step:06d}.pt"
    raw = unwrap_compiled(model)
    torch.save(
        {
            "step": step,
            "model": raw.state_dict(),
            "optimizer": optimizer.state_dict(),
            "layout": asdict(raw.layout),
            "args": vars(args),
        },
        ckpt_path,
    )
    print(f"saved -> {ckpt_path}", flush=True)


def variance_loss(latent: torch.Tensor, eps: float = 1e-6, return_std: bool = False) -> torch.Tensor:
    std = latent.std(dim=0).clamp_min(eps)
    if return_std:
        return F.relu(1.0 - std).mean(), std
    return F.relu(1.0 - std).mean()


def main() -> None:
    args = parse_args()
    output_dir = Path(f"{args.output_dir}/{args.run_name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_ckpt_path = resolve_resume_checkpoint(args.resume_from)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lm = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device)
    
    lm.eval()
    for param in lm.parameters():
        param.requires_grad_(False)

    dataset = load_dataset(args.dataset_name, split=args.dataset_split)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        collate_fn=lambda batch: collate_batch(batch, tokenizer, args.text_column, args.seq_len),
    )

    layout = build_layout_from_config(lm, args.seq_len)

    autoencoder = KvCacheAutoencoder(
        layout=layout,
        hidden_channels=args.hidden_channels,
    ).to(device)

    autoencoder = torch.compile(autoencoder)

    optimizer = torch.optim.AdamW(
        autoencoder.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        fused=device.type == "cuda",
    )

    step = 0
    if resume_ckpt_path is not None:
        ckpt = torch.load(resume_ckpt_path, map_location=device)
        autoencoder.load_state_dict(strip_compiled_prefix(ckpt["model"]))
        optimizer.load_state_dict(ckpt["optimizer"])
        step = int(ckpt["step"])
        print(f"resumed from {resume_ckpt_path} at step={step}", flush=True)

    metadata = {
        "model_name": args.model_name,
        "dataset_name": args.dataset_name,
        "layout": asdict(layout),
    }
    (output_dir / "run_config.json").write_text(json.dumps(metadata, indent=2))

    wandb.login()
    wandb.init(
        project="kv-cache-viz",
        name=args.run_name,
        config={**vars(args), **metadata},
        resume="allow",
    )

    last_saved_step = step
    for epoch in range(args.epochs):
        for batch in loader:
            if batch["input_ids"].numel() == 0:
                continue

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            cache = extract_kv_cache(lm, input_ids, attention_mask)

            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type="cuda" if device.type == "cuda" else "cpu", enabled=device.type == "cuda"):
                recon_norm, cache_norm, latent = autoencoder(cache)
                mse = F.mse_loss(recon_norm, cache_norm)
                var_loss, latent_std = variance_loss(latent, return_std=True)
                loss = mse + 0.01 * var_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(autoencoder.parameters(), max_norm=1.0)
            optimizer.step()

            step += 1

            wandb.log({
                    "train/loss": loss.item(),
                    "train/mse": mse.item(),
                    "train/var_loss": var_loss.item(),
                    "train/latent_std": latent_std.mean().item(),
                },
                step=step,
            )

            if step == 1 or step % 10 == 0:
                print(
                    f"epoch={epoch}  step={step}  loss={loss.item():.6f}  "
                    f"cache={tuple(cache.shape)}  latent={tuple(latent.shape)}",
                    flush=True,
                )

            if step % args.save_every == 0 or (
                args.max_train_steps is not None and step == args.max_train_steps
            ):
                save_checkpoint(output_dir, autoencoder, optimizer, step, args)
                last_saved_step = step

            if args.max_train_steps is not None and step >= args.max_train_steps:
                break

        if args.max_train_steps is not None and step >= args.max_train_steps:
            break

    if step > 0 and step != last_saved_step:
        save_checkpoint(output_dir, autoencoder, optimizer, step, args)

    wandb.finish()


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import random
import string
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import CacheLayout, build_layout_from_config, extract_kv_cache
from src.model import KvCacheAutoencoder
from src.train import strip_compiled_prefix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ae-path", required=True)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--dataset-name", default="roneneldan/TinyStories")
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--num-samples", type=int, default=20)
    return parser.parse_args()


def random_output_dir(root: Path, length: int = 8) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    while True:
        name = "".join(random.choices(string.ascii_lowercase + string.digits, k=length))
        path = root / name
        if not path.exists():
            path.mkdir(parents=True)
            return path


def load_autoencoder(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[KvCacheAutoencoder, dict]:
    ckpt = torch.load(ckpt_path, map_location=device)
    layout_data = ckpt["layout"]
    layout = CacheLayout(**layout_data)
    hidden_channels = ckpt["args"]["hidden_channels"]
    model = KvCacheAutoencoder(layout=layout, hidden_channels=hidden_channels).to(device)
    model.load_state_dict(strip_compiled_prefix(ckpt["model"]))
    model.eval()
    return model, ckpt


def load_teacher_model(
    model_name: str,
    device: torch.device,
) -> tuple[AutoTokenizer, AutoModelForCausalLM]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lm = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device)
    lm.eval()
    for param in lm.parameters():
        param.requires_grad_(False)
    return tokenizer, lm


def collect_dataset_prompts(
    tokenizer: AutoTokenizer,
    dataset_name: str,
    dataset_split: str,
    text_column: str,
    seq_len: int,
    num_samples: int,
) -> list[str]:
    dataset = load_dataset(dataset_name, split=dataset_split)
    prompts: list[str] = []
    for example in dataset:
        text = example[text_column]
        token_ids = tokenizer(
            text,
            max_length=seq_len,
            truncation=True,
            padding=False,
            add_special_tokens=False,
        )["input_ids"]
        if len(token_ids) < seq_len:
            continue
        prompts.append(tokenizer.decode(token_ids[:seq_len]))
        if len(prompts) == num_samples:
            break
    if len(prompts) < num_samples:
        raise ValueError(f"Only found {len(prompts)} samples with at least {seq_len} tokens.")
    return prompts


def encode_prompt(
    tokenizer: AutoTokenizer,
    prompt: str,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    token_ids = tokenizer(
        prompt,
        max_length=seq_len,
        truncation=True,
        padding=False,
        add_special_tokens=False,
    )["input_ids"]
    if len(token_ids) < seq_len:
        raise ValueError(f"Prompt produced {len(token_ids)} tokens, need at least {seq_len}.")
    trimmed_ids = token_ids[:seq_len]
    text = tokenizer.decode(trimmed_ids)
    input_ids = torch.tensor([trimmed_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    return input_ids, attention_mask, text


def tensor_to_rgb_array(image: torch.Tensor):
    image = image.detach().float().cpu()
    image = image.permute(1, 2, 0)
    min_value = image.min()
    max_value = image.max()
    if torch.isclose(max_value, min_value):
        image = torch.zeros_like(image)
    else:
        image = (image - min_value) / (max_value - min_value)
    return (image.clamp(0, 1) * 255).to(torch.uint8).numpy()


def save_jpg(image: torch.Tensor, path: Path) -> None:
    Image.fromarray(tensor_to_rgb_array(image)).save(path, format="JPEG", quality=95)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ae_path)
    output_dir = random_output_dir(Path(args.output_dir))

    autoencoder, ckpt = load_autoencoder(ckpt_path, device)
    model_name = ckpt["args"].get("model_name", "Qwen/Qwen2.5-0.5B")
    tokenizer, lm = load_teacher_model(model_name, device)

    layout = build_layout_from_config(lm, args.seq_len)
    if layout != autoencoder.layout:
        raise ValueError(
            f"Checkpoint layout {autoencoder.layout} does not match model layout {layout}."
        )

    if args.prompt is not None:
        prompts = [args.prompt]
    else:
        prompts = collect_dataset_prompts(
            tokenizer=tokenizer,
            dataset_name=args.dataset_name,
            dataset_split=args.dataset_split,
            text_column=args.text_column,
            seq_len=args.seq_len,
            num_samples=args.num_samples,
        )

    manifest: list[dict[str, str | float]] = []
    for index, prompt in enumerate(prompts):
        input_ids, attention_mask, normalized_prompt = encode_prompt(
            tokenizer=tokenizer,
            prompt=prompt,
            seq_len=args.seq_len,
            device=device,
        )
        cache = extract_kv_cache(lm, input_ids, attention_mask)
        with torch.no_grad():
            recon_norm, cache_norm, latent = autoencoder(cache)
            mse = F.mse_loss(recon_norm, cache_norm).item()
            mae = torch.mean(torch.abs(recon_norm - cache_norm)).item()
            baseline = torch.zeros_like(cache_norm)
            baseline_mse = F.mse_loss(baseline, cache_norm).item()
            baseline_mae = torch.mean(torch.abs(cache_norm)).item()
            latent_std = latent.std(unbiased=False).item()
            latent_l2 = latent.square().mean().item()
            recon_target_cos = F.cosine_similarity(
                recon_norm.flatten(1),
                cache_norm.flatten(1),
            ).item()

        image_path = output_dir / f"{index:03d}.jpg"
        save_jpg(latent[0], image_path)
        manifest.append(
            {
                "prompt": normalized_prompt,
                "image_path": str(image_path),
                "mse": mse,
                "mae": mae,
                "baseline_mse": baseline_mse,
                "baseline_mae": baseline_mae,
                "latent_std": latent_std,
                "latent_l2": latent_l2,
                "recon_target_cos": recon_target_cos,
            }
        )

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"saved {len(manifest)} images to {output_dir}", flush=True)
    print(f"manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

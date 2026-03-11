from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class CacheLayout:
    num_layers: int
    num_kv_heads: int
    seq_len: int
    head_dim: int

    @property
    def channels(self) -> int:
        return self.num_layers * 2 * self.num_kv_heads


def collate_batch(
    batch: list[dict[str, str]],
    tokenizer: AutoTokenizer,
    text_column: str,
    seq_len: int,
) -> dict[str, torch.Tensor]:
    texts = [example[text_column] for example in batch]
    tokenized = tokenizer(
        texts,
        max_length=seq_len,
        truncation=True,
        padding=False,
        add_special_tokens=False,
    )["input_ids"]
    dense = [tokens[:seq_len] for tokens in tokenized if len(tokens) >= seq_len]
    if not dense:
        empty = torch.empty((0, seq_len), dtype=torch.long)
        return {"input_ids": empty, "attention_mask": empty}
    input_ids = torch.tensor(dense, dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}


def extract_kv_cache(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )

    raw = outputs.past_key_values
    if hasattr(raw, "layers"):
        layer_caches = raw.layers
        get_kv = lambda layer: (layer.keys, layer.values)
    else:
        layer_caches = raw
        get_kv = lambda layer: (layer[0], layer[1])

    return torch.cat(
        [tensor for layer in layer_caches for tensor in get_kv(layer)],
        dim=1,
    ).float().contiguous()


def build_layout_from_config(model: AutoModelForCausalLM, seq_len: int) -> CacheLayout:
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    return CacheLayout(
        num_layers=cfg.num_hidden_layers,
        num_kv_heads=cfg.num_key_value_heads,
        seq_len=seq_len,
        head_dim=head_dim,
    )

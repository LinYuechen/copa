"""Backbone and LoRA construction for COPA training."""

from __future__ import annotations

from typing import Iterable

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _linear_module_names(model: torch.nn.Module) -> list[str]:
    """Return leaf names of linear modules except the language-model head."""
    names = {
        name.rsplit(".", 1)[-1]
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and "lm_head" not in name
    }
    return sorted(names)


def load_backbone(
    model_name_or_path: str,
    *,
    device: str = "cuda",
    dtype: str = "bfloat16",
):
    """Load a causal language model and ensure that it has a padding token."""
    if dtype not in DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(DTYPES)}")

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=DTYPES[dtype],
    )

    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    if len(tokenizer) != model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))

    model.to(device)
    return model, tokenizer


def add_lora_adapter(
    model: torch.nn.Module,
    *,
    target_modules: Iterable[str],
    rank: int,
    alpha: float,
    dropout: float,
    modules_to_save: list[str] | None = None,
):
    """Attach the trainable LoRA adapter used in the paper."""
    targets = list(target_modules)
    if targets == ["all"]:
        targets = _linear_module_names(model)

    if not targets:
        raise ValueError("At least one LoRA target module is required.")

    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=targets,
        modules_to_save=modules_to_save,
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def build_copa_model(args):
    """Build the causal backbone and its COPA LoRA adapter."""
    model, tokenizer = load_backbone(
        args.model_name_or_path,
        device=args.device,
        dtype=args.model_dtype,
    )
    targets = [item.strip() for item in args.lora_targets.split(",") if item.strip()]
    model = add_lora_adapter(
        model,
        target_modules=targets,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        modules_to_save=args.additional_target,
    )
    return model, tokenizer

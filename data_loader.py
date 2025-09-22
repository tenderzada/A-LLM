from __future__ import annotations

import re
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorWithPadding


LLAMA3_TOKENIZER = "meta-llama/Llama-3.1-8B-Instruct"


def get_complexity_level(answer: str, *, k_levels: int = 4) -> int:
    """Heuristically estimate solution complexity from a GSM8K answer string.

    Strategy: count either number of result markers `<<...>>` or arithmetic
    operators. Map counts to 4 levels: 0,1,2,3.
    """
    if not isinstance(answer, str) or len(answer) == 0:
        return 0

    # Count occurrences of calculation/result markers like <<123>>
    marker_steps = len(re.findall(r"<<[^<>]+>>", answer))
    # Fallback: count arithmetic operators; avoid double-counting signs in numbers
    # Consider +, -, *, / occurrences surrounded by digits/spaces
    op_steps = len(re.findall(r"(?<!e)([\+\-\*/])", answer))

    steps = max(marker_steps, op_steps)

    # Map number of steps to complexity level
    if steps <= 2:
        level = 0
    elif steps <= 4:
        level = 1
    elif steps <= 6:
        level = 2
    else:
        level = 3

    # Clamp to K levels
    return max(0, min(k_levels - 1, level))


def preprocess_function(batch: Dict[str, List[str]], tokenizer: Optional[AutoTokenizer] = None) -> Dict:
    """Tokenize GSM8K batch and attach complexity labels.

    Returns a dict with tokenized fields and `complexity_label`.
    """
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(LLAMA3_TOKENIZER, use_fast=True)
        # LLaMA requires a pad token; set to eos if missing
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

    questions = batch["question"]
    answers = batch["answer"]

    # Simple format: concatenate question and answer for conditioning; you may
    # choose to separate them depending on training objective.
    model_inputs = tokenizer(
        questions,
        padding=False,
        truncation=True,
        return_tensors=None,
    )

    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            answers,
            padding=False,
            truncation=True,
            return_tensors=None,
        )

    complexities = [get_complexity_level(ans) for ans in answers]

    model_inputs["labels"] = labels["input_ids"]
    model_inputs["complexity_label"] = complexities
    model_inputs["raw_answer"] = answers  # Preserve original answers for evaluation
    return model_inputs


def get_gsm8k_loader(
    split: str = "train",
    batch_size: int = 4,
    num_workers: int = 0,
    shuffle: bool = True,
    tokenizer_name_or_path: Optional[str] = None,
) -> DataLoader:
    """Return a PyTorch DataLoader for GSM8K with complexity labels.

    Loads the `gsm8k` dataset (config `main`), tokenizes question/answer pairs,
    and attaches a `complexity_label` per example.
    """
    raw_ds = load_dataset("gsm8k", "main")
    ds = raw_ds[split]
    # 如果需要小数据集测试，取消下面这行的注释：
    # ds = raw_ds[split].shuffle(seed=42).select(range(max(32, int(0.01 * len(raw_ds[split])))))

    tok_name = tokenizer_name_or_path or LLAMA3_TOKENIZER
    tokenizer = AutoTokenizer.from_pretrained(tok_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _preprocess(batch):
        return preprocess_function(batch, tokenizer)

    processed = ds.map(
        _preprocess,
        batched=True,
        remove_columns=ds.column_names,  # Remove all original columns
        desc="Tokenizing GSM8K",
    )

    # Data collator to pad inputs and labels; ensure labels use -100 for padding
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding=True)

    def _collate(batch_examples: List[Dict]):
        # Preserve raw answer strings for heuristic evaluation downstream
        raw_answers = [ex.get("raw_answer", "") for ex in batch_examples]
        
        # Separate input_ids and labels for proper padding
        input_ids_list = [ex.get("input_ids", []) for ex in batch_examples]
        labels_list = [ex.get("labels", []) for ex in batch_examples]
        
        # Pad input_ids
        padded_inputs = tokenizer.pad(
            {"input_ids": input_ids_list},
            padding=True,
            return_tensors="pt",
        )
        
        # Pad labels with -100 for padding tokens
        padded_labels = tokenizer.pad(
            {"input_ids": labels_list},
            padding=True,
            return_tensors="pt",
        )
        labels = padded_labels["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        
        # Create batch dict
        batch = {
            "input_ids": padded_inputs["input_ids"],
            "attention_mask": padded_inputs["attention_mask"],
            "labels": labels,
        }
        
        # Complexity labels to tensor
        if "complexity_label" in batch_examples[0]:
            comp = torch.tensor([ex["complexity_label"] for ex in batch_examples], dtype=torch.long)
            batch["complexity_label"] = comp
            
        # Attach raw answers (list of strings)
        batch["raw_answer"] = raw_answers
        return batch

    loader = DataLoader(
        processed,
        batch_size=batch_size,
        shuffle=shuffle if split == "train" else False,
        num_workers=num_workers,
        collate_fn=_collate,
        pin_memory=True,
    )

    return loader



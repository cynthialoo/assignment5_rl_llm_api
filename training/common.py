"""Shared prompt, device, and checkpoint helpers."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import load_file, save_file


BASE_MODEL = "openai-community/gpt2"
FORMAT_PREFIX = "Answer:"


def is_format_valid(text: str) -> bool:
    return text.startswith(FORMAT_PREFIX) and len(re.findall(r"\bAnswer\b", text)) == 1 and bool(text[len(FORMAT_PREFIX):].strip())


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def device_for_training() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_prompt(question: str) -> str:
    return f"Question: {question.strip()}\nResponse:"


def load_tokenizer(path: str = BASE_MODEL):
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(path: str = BASE_MODEL):
    model = AutoModelForCausalLM.from_pretrained(path)
    model.config.pad_token_id = model.config.eos_token_id
    return model


def save_servable_weights(model, path: str | Path) -> None:
    """Store only trained tensors; base GPT-2 is fetched by Docker at build time."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    weights = {name: parameter.detach().cpu().contiguous() for name, parameter in model.named_parameters() if parameter.requires_grad}
    if not weights:
        raise RuntimeError("No trainable parameters to save")
    save_file(weights, str(target))


def load_servable_weights(model, path: str | Path) -> None:
    weights = load_file(str(path), device="cpu")
    unexpected = set(weights) - set(dict(model.named_parameters()))
    if unexpected:
        raise RuntimeError(f"Unknown checkpoint tensors: {sorted(unexpected)}")
    model.load_state_dict(weights, strict=False)


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


class QADataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_length: int = 192):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        record = self.records[index]
        prompt = make_prompt(record["question"])
        answer = " " + record["answer"].strip() + self.tokenizer.eos_token
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        answer_ids = self.tokenizer.encode(answer, add_special_tokens=False)
        max_prompt = max(16, self.max_length // 2)
        prompt_ids = prompt_ids[-max_prompt:]
        answer_ids = answer_ids[: self.max_length - len(prompt_ids)]
        ids = prompt_ids + answer_ids
        return {"input_ids": ids, "labels": [-100] * len(prompt_ids) + answer_ids}


def collate_qa(batch: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    length = max(len(item["input_ids"]) for item in batch)
    ids = [item["input_ids"] + [pad_id] * (length - len(item["input_ids"])) for item in batch]
    labels = [item["labels"] + [-100] * (length - len(item["labels"])) for item in batch]
    mask = [[1] * len(item["input_ids"]) + [0] * (length - len(item["input_ids"])) for item in batch]
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
    }



"""A trainable first-token format policy layered over the Module 9 GPT-2."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from transformers import LogitsProcessor


def target_ids(tokenizer) -> tuple[int, int]:
    ids = tokenizer.encode(" Answer:", add_special_tokens=False)
    if len(ids) != 2:
        raise RuntimeError(f"Expected a two-token format marker, got {ids}")
    return ids[0], ids[1]


def bias_for_target_probability(logits: torch.Tensor, target_id: int, desired_probability: float) -> float:
    probability = torch.softmax(logits.float(), dim=-1)[target_id].clamp(1e-8, 1 - 1e-8)
    current_log_odds = torch.logit(probability)
    desired_log_odds = math.log(desired_probability / (1 - desired_probability))
    return float(desired_log_odds - current_log_odds)


class PrefixBiasProcessor(LogitsProcessor):
    """Apply learned format biases only at positions one and two."""

    def __init__(self, prompt_length: int, first_id: int, second_id: int, first_bias: float, second_bias: float, alternate_first_id: int | None = None, ban_late_marker: bool = True):
        self.prompt_length = prompt_length
        self.first_id = first_id
        self.second_id = second_id
        self.first_bias = first_bias
        self.second_bias = second_bias
        self.alternate_first_id = alternate_first_id
        self.ban_late_marker = ban_late_marker

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        step = input_ids.shape[1] - self.prompt_length
        if step == 0:
            scores[:, self.first_id] += self.first_bias
        elif step == 1:
            matches = input_ids[:, self.prompt_length] == self.first_id
            scores[matches, self.second_id] += self.second_bias
        elif self.ban_late_marker:
            # Prevent the marker from being restated inside the answer.
            scores[:, self.first_id] = -float("inf")
            if self.alternate_first_id is not None:
                scores[:, self.alternate_first_id] = -float("inf")
        return scores


def read_policy(path: str | Path) -> dict:
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"first_id", "second_id", "first_bias", "second_bias"}
    if not required.issubset(policy):
        raise ValueError(f"Policy file missing {sorted(required - set(policy))}")
    return policy

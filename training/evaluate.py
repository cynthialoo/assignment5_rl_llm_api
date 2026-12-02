"""Held-out comparison of the Module 9 model and its learned RL policy."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import LogitsProcessorList

from training.common import FORMAT_PREFIX, is_format_valid, load_model, load_tokenizer, make_prompt, read_jsonl, set_seed
from training.policy import PrefixBiasProcessor, read_policy


def bigram_diversity(answer: str) -> float:
    words = re.findall(r"[a-z]+", answer.lower())
    bigrams = list(zip(words, words[1:]))
    return len(set(bigrams)) / len(bigrams) if bigrams else 0.0


def evaluate_stage(model, tokenizer, prompts: list[str], max_new_tokens: int, seed: int, policy: dict | None = None) -> list[dict]:
    examples = []
    for i, question in enumerate(prompts):
        set_seed(seed + i)
        encoded = tokenizer(make_prompt(question), return_tensors="pt", truncation=True, max_length=128)
        options = {}
        if policy is not None:
            processor = PrefixBiasProcessor(
                prompt_length=encoded["input_ids"].shape[1],
                first_id=policy["first_id"], second_id=policy["second_id"],
                first_bias=policy["first_bias"], second_bias=policy["second_bias"],
                alternate_first_id=policy.get("alternate_first_id"),
            )
            options["logits_processor"] = LogitsProcessorList([processor])
        with torch.inference_mode():
            output = model.generate(
                **encoded, max_new_tokens=max_new_tokens, do_sample=True,
                temperature=0.8, top_p=0.95, no_repeat_ngram_size=2,
                pad_token_id=tokenizer.eos_token_id, **options,
            )
        answer = tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).lstrip()
        examples.append({"question": question, "answer": answer, "format_valid": is_format_valid(answer)})
    return examples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--sft", type=Path, default=Path("models/sft"))
    parser.add_argument("--rl", type=Path, default=Path("models/rl/format_policy.json"))
    parser.add_argument("--output", type=Path, default=Path("results/evaluation.json"))
    parser.add_argument("--examples", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    prompts = [r["question"] for r in read_jsonl(args.val)[:args.examples]]
    if not prompts:
        raise RuntimeError("Validation file contains no prompts")
    model = load_model(str(args.sft)).to("cpu").eval()
    tokenizer = load_tokenizer(str(args.sft))
    policy = read_policy(args.rl)
    initial_policy = {**policy, "first_bias": policy["initial_first_bias"], "second_bias": policy["initial_second_bias"]}
    stages = {
        "sft": evaluate_stage(model, tokenizer, prompts, args.max_new_tokens, args.seed),
        "calibrated": evaluate_stage(model, tokenizer, prompts, args.max_new_tokens, args.seed, initial_policy),
        "rl": evaluate_stage(model, tokenizer, prompts, args.max_new_tokens, args.seed, policy),
    }
    summary = {
        kind: {
            "format_rate": sum(row["format_valid"] for row in rows) / len(rows),
            "repeated_prefix_rate": sum(len(re.findall(r"\bAnswer\b", row["answer"])) > 1 for row in rows) / len(rows),
            "mean_bigram_diversity": sum(bigram_diversity(row["answer"]) for row in rows) / len(rows),
            "n": len(rows),
        }
        for kind, rows in stages.items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "examples": stages}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

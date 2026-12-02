"""Serve Module 9 GPT-2 with and without the learned RL format policy."""

from __future__ import annotations

import os
from contextlib import nullcontext
from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import LogitsProcessorList

from training.common import BASE_MODEL, FORMAT_PREFIX, is_format_valid, load_model, load_servable_weights, load_tokenizer, make_prompt
from training.policy import PrefixBiasProcessor, read_policy


ROOT = Path(__file__).resolve().parents[1]
SFT_PATH = Path(os.environ.get("SFT_MODEL_PATH", ROOT / "models" / "servable" / "sft.safetensors"))
RL_PATH = Path(os.environ.get("RL_MODEL_PATH", ROOT / "models" / "servable" / "rl_policy.json"))
app = FastAPI(title="Assignment 5: RL-Formatted Text Generation", version="1.0.0")
_models: dict[str, tuple] = {}
_lock = Lock()
_generation_lock = Lock()


class TextGenerationRequest(BaseModel):
    start_word: str = Field(min_length=1, max_length=1000)
    length: int = Field(default=32, ge=1, le=128)
    temperature: float = Field(default=0.8, gt=0, le=2)
    seed: int | None = None


def get_model(kind: str):
    if not SFT_PATH.exists():
        raise HTTPException(status_code=503, detail=f"SFT checkpoint missing at {SFT_PATH}")
    if kind == "rl" and not RL_PATH.exists():
        raise HTTPException(status_code=503, detail=f"RL policy missing at {RL_PATH}")
    with _lock:
        if "sft" not in _models:
            try:
                model = load_model(BASE_MODEL).to("cpu").eval()
                load_servable_weights(model, SFT_PATH)
                tokenizer = load_tokenizer(BASE_MODEL)
                _models["sft"] = (model, tokenizer)
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"Cannot load SFT checkpoint: {exc}") from exc
        if kind == "rl" and "rl_policy" not in _models:
            try:
                _models["rl_policy"] = read_policy(RL_PATH)
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"Cannot load RL policy: {exc}") from exc
    model, tokenizer = _models["sft"]
    return model, tokenizer, _models.get("rl_policy") if kind == "rl" else None


def generate(kind: str, request: TextGenerationRequest) -> dict:
    model, tokenizer, policy = get_model(kind)
    encoded = tokenizer(make_prompt(request.start_word), return_tensors="pt", truncation=True, max_length=128)
    generation_options = {}
    if policy is not None:
        processor = PrefixBiasProcessor(
            prompt_length=encoded["input_ids"].shape[1],
            first_id=policy["first_id"], second_id=policy["second_id"],
            first_bias=policy["first_bias"], second_bias=policy["second_bias"],
            alternate_first_id=policy.get("alternate_first_id"),
        )
        generation_options["logits_processor"] = LogitsProcessorList([processor])
    seed_context = torch.random.fork_rng(devices=[]) if request.seed is not None else nullcontext()
    with _generation_lock, seed_context, torch.inference_mode():
        if request.seed is not None:
            torch.manual_seed(request.seed)
        output = model.generate(
            **encoded, max_new_tokens=request.length, do_sample=True,
            temperature=request.temperature, top_p=0.95, no_repeat_ngram_size=2,
            pad_token_id=tokenizer.eos_token_id, **generation_options,
        )
    completion = tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).lstrip()
    return {
        "generated_text": completion,
        "model_stage": kind,
        "format_prefix": FORMAT_PREFIX,
        "format_valid": is_format_valid(completion),
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "sft_checkpoint_available": SFT_PATH.exists(),
        "rl_checkpoint_available": RL_PATH.exists(),
        "format_prefix": FORMAT_PREFIX,
    }


@app.post("/generate_with_llm")
def generate_with_llm(request: TextGenerationRequest) -> dict:
    return generate("sft", request)


@app.post("/generate_with_rl")
def generate_with_rl(request: TextGenerationRequest) -> dict:
    return generate("rl", request)

"""Module 9 supervised GPT-2 question-answer fine-tuning stage."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from scripts.model_parts import split_checkpoint
from training.common import BASE_MODEL, QADataset, collate_qa, device_for_training, load_model, load_tokenizer, read_jsonl, save_servable_weights, set_seed


def train(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = device_for_training()
    tokenizer = load_tokenizer(BASE_MODEL)
    model = load_model(BASE_MODEL).to(device)
    # Updating two transformer blocks keeps this laptop-sized exercise tractable.
    if args.last_blocks > 0:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for block in model.transformer.h[-args.last_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad_(True)
        for parameter in model.transformer.ln_f.parameters():
            parameter.requires_grad_(True)
    train_data = QADataset(read_jsonl(args.train), tokenizer, args.max_length)
    val_data = QADataset(read_jsonl(args.val), tokenizer, args.max_length)
    collate = partial(collate_qa, pad_id=tokenizer.pad_token_id)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    history = []
    for epoch in range(args.epochs):
        model.train()
        total, count = 0.0, 0
        for step, batch in enumerate(train_loader):
            if args.max_steps and step >= args.max_steps:
                break
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            optimizer.step()
            total += float(loss.detach().cpu())
            count += 1
            if (step + 1) % 10 == 0:
                print(f"SFT epoch {epoch + 1} step {step + 1}: loss={total / count:.4f}", flush=True)
        model.eval()
        val_total, val_count = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                val_total += float(model(**batch).loss.cpu())
                val_count += 1
        row = {"epoch": epoch + 1, "train_loss": total / max(1, count), "val_loss": val_total / max(1, val_count), "steps": count}
        history.append(row)
        print(row, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)
    tokenizer.save_pretrained(args.output)
    deploy_path = args.output.parent / "servable" / "sft.safetensors"
    save_servable_weights(model, deploy_path)
    split_checkpoint(deploy_path)
    (args.output / "training_metadata.json").write_text(json.dumps({"base_model": BASE_MODEL, "seed": args.seed, "history": history, "train_records": len(train_data), "val_records": len(val_data)}, indent=2), encoding="utf-8")
    return history[-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("models/sft"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--last-blocks", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())


if __name__ == "__main__":
    main()

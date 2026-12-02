"""Stream a small, reproducible single-turn Nectar question-answer sample."""

from __future__ import annotations

import argparse
import json
import random
from numbers import Real
from pathlib import Path

import requests


def extract_qa(row: dict) -> dict | None:
    if row.get("turns") != 1 or row.get("good_natured") is False:
        return None
    prompt = row.get("prompt") or ""
    if "Human:" not in prompt:
        return None
    question = prompt.rsplit("Human:", 1)[-1].split("Assistant:", 1)[0].strip()
    answers = row.get("answers") or []
    ranked = [a for a in answers if isinstance(a, dict) and a.get("answer") and isinstance(a.get("rank"), Real)]
    if not question or not ranked:
        return None
    best = min(ranked, key=lambda a: a["rank"])
    answer = best["answer"].strip()
    if not answer:
        return None
    return {"question": question[:1000], "answer": answer[:2000], "source_rank": best["rank"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    def rows():
        offset = 0
        while True:
            response = requests.get(
                "https://datasets-server.huggingface.co/rows",
                params={"dataset": "berkeley-nest/Nectar", "config": "default", "split": "train", "offset": offset, "length": 100},
                timeout=60,
            )
            response.raise_for_status()
            batch = response.json()["rows"]
            if not batch:
                break
            for item in batch:
                yield item["row"]
            offset += len(batch)
    dataset = rows()
    records = []
    for row in dataset:
        item = extract_qa(row)
        if item:
            records.append(item)
        if len(records) >= args.records:
            break
    if len(records) < args.records:
        raise RuntimeError(f"Only found {len(records)} suitable records")
    random.Random(args.seed).shuffle(records)
    train, val = [], []
    for i, record in enumerate(records):
        (val if i % 5 == 0 else train).append(record)
    for name, items in (("train", train), ("val", val)):
        with (args.output / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for item in items:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved {len(train)} train and {len(val)} held-out Nectar records")


if __name__ == "__main__":
    main()

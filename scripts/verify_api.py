"""Query all deployed endpoints and save an auditable smoke-test result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


def get_json(url: str, payload: dict | None = None) -> dict:
    body = json.dumps(payload).encode() if payload is not None else None
    request = Request(url, data=body, headers={"Content-Type": "application/json"} if body else {})
    with urlopen(request, timeout=120) as response:
        if response.status != 200:
            raise RuntimeError(f"{url} returned HTTP {response.status}")
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=Path("results/docker_smoke.json"))
    args = parser.parse_args()
    health = get_json(args.base_url + "/health")
    if not health["sft_checkpoint_available"] or not health["rl_checkpoint_available"]:
        raise RuntimeError(f"Both checkpoints must be available: {health}")
    request = {"start_word": "What is reinforcement learning?", "length": 32, "seed": 42}
    baseline = get_json(args.base_url + "/generate_with_llm", request)
    rl = get_json(args.base_url + "/generate_with_rl", request)
    if baseline.get("model_stage") != "sft" or rl.get("model_stage") != "rl":
        raise RuntimeError("The two routes did not return their expected model stages")
    if not baseline.get("generated_text") or not rl.get("generated_text"):
        raise RuntimeError("An inference route returned empty text")
    if not rl.get("format_valid") or not rl["generated_text"].startswith("Answer:"):
        raise RuntimeError("The RL route did not return the required exact format")
    result = {"health": health, "request": request, "sft_response": baseline, "rl_response": rl}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"health": health, "sft_format_valid": baseline["format_valid"], "rl_format_valid": rl["format_valid"]}, indent=2))


if __name__ == "__main__":
    main()

"""REINFORCE post-training of a format policy for the Module 9 GPT-2 model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from training.common import device_for_training, load_model, load_tokenizer, make_prompt, read_jsonl, set_seed
from training.policy import bias_for_target_probability, target_ids


def sample_first_action(logits: torch.Tensor, target_id: int, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    adjusted = logits.detach().clone()
    adjusted[target_id] = adjusted[target_id] + bias
    distribution = torch.distributions.Categorical(logits=adjusted)
    action = distribution.sample()
    return action, distribution.log_prob(action)


def train(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = device_for_training()
    model = load_model(str(args.sft)).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    tokenizer = load_tokenizer(str(args.sft))
    first_id, second_id = target_ids(tokenizer)
    alternate_first_id = tokenizer.encode("Answer", add_special_tokens=False)[0]
    records = read_jsonl(args.train)
    if not records:
        raise RuntimeError("Training data is empty")

    # Put the target actions within reach of sampling before RL begins.
    calibration_prompt = tokenizer(make_prompt(records[0]["question"]), return_tensors="pt", truncation=True, max_length=128).to(device)["input_ids"]
    with torch.no_grad():
        first_logits = model(calibration_prompt).logits[0, -1]
        second_input = torch.cat((calibration_prompt, torch.tensor([[first_id]], device=device)), dim=1)
        second_logits = model(second_input).logits[0, -1]
    initial_first = bias_for_target_probability(first_logits, first_id, args.initial_first_probability)
    initial_second = bias_for_target_probability(second_logits, second_id, args.initial_second_probability)
    first_bias = torch.nn.Parameter(torch.tensor(initial_first, device=device))
    second_bias = torch.nn.Parameter(torch.tensor(initial_second, device=device))
    optimizer = torch.optim.Adam([first_bias, second_bias], lr=args.learning_rate)

    history = []
    baseline = args.initial_first_probability * args.initial_second_probability
    for update in range(args.updates):
        rewards = []
        log_probs = []
        for j in range(args.batch_size):
            record = records[(update * args.batch_size + j) % len(records)]
            input_ids = tokenizer(make_prompt(record["question"]), return_tensors="pt", truncation=True, max_length=128).to(device)["input_ids"]
            with torch.no_grad():
                logits = model(input_ids).logits[0, -1]
            first_action, first_logp = sample_first_action(logits, first_id, first_bias)
            if int(first_action) == first_id:
                next_ids = torch.cat((input_ids, first_action.view(1, 1)), dim=1)
                with torch.no_grad():
                    logits = model(next_ids).logits[0, -1]
                second_action, second_logp = sample_first_action(logits, second_id, second_bias)
                reward = float(int(second_action) == second_id)
                logp = first_logp + second_logp
            else:
                reward = 0.0
                logp = first_logp
            rewards.append(reward)
            log_probs.append(logp)
        advantages = torch.tensor([reward - baseline for reward in rewards], device=device)
        loss = -(torch.stack(log_probs) * advantages).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        mean_reward = sum(rewards) / len(rewards)
        baseline = 0.9 * baseline + 0.1 * mean_reward
        row = {"update": update + 1, "format_reward_rate": mean_reward, "first_bias": float(first_bias.detach().cpu()), "second_bias": float(second_bias.detach().cpu())}
        history.append(row)
        if update == 0 or (update + 1) % 20 == 0:
            print(row, flush=True)

    policy = {
        "source_checkpoint": str(args.sft),
        "algorithm": "on-policy REINFORCE over the first two GPT-2 token actions",
        "format": "one Answer: prefix followed by nonempty answer text",
        "first_id": first_id,
        "second_id": second_id,
        "alternate_first_id": alternate_first_id,
        "initial_first_bias": initial_first,
        "initial_second_bias": initial_second,
        "first_bias": float(first_bias.detach().cpu()),
        "second_bias": float(second_bias.detach().cpu()),
        "seed": args.seed,
        "updates": args.updates,
        "batch_size": args.batch_size,
        "history": history,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "format_policy.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    deploy_path = args.output.parent / "servable" / "rl_policy.json"
    deploy_path.parent.mkdir(parents=True, exist_ok=True)
    deploy_path.write_text(json.dumps({key: policy[key] for key in ("format", "first_id", "second_id", "alternate_first_id", "first_bias", "second_bias", "algorithm")}, indent=2), encoding="utf-8")
    return policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--sft", type=Path, default=Path("models/sft"))
    parser.add_argument("--output", type=Path, default=Path("models/rl"))
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--initial-first-probability", type=float, default=0.25)
    parser.add_argument("--initial-second-probability", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())


if __name__ == "__main__":
    main()

"""Create a runnable notebook describing the complete Assignment 5 workflow."""

from __future__ import annotations

import json
from pathlib import Path


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


cells = [
    markdown("""# Assignment 5: From Generation to Reasoning

In this notebook I first fine-tune the Module 9 GPT-2 question-answer model,
then learn a two-token response
format policy with REINFORCE. The generated answer should begin with exactly
one `Answer:` marker. The remaining text comes from the Module 9 model.
"""),
    code("""import json
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
assert (ROOT / 'training' / 'sft.py').exists(), 'Open this notebook from the repository root.'
PYTHON = str(ROOT / '.venv' / 'bin' / 'python') if (ROOT / '.venv' / 'bin' / 'python').exists() else sys.executable
print('Working from repository root; Python environment is ready.')
"""),
    markdown("""## 1. Prepare Nectar data

Keep good-natured single-turn prompts, select the lowest-ranked answer, and
reserve every fifth row for validation. The SFT script uses PyTorch
`DataLoader` objects for both splits.
"""),
    code("""if not Path('data/train.jsonl').exists() or not Path('data/val.jsonl').exists():
    subprocess.run([PYTHON, '-m', 'training.prepare_data', '--records', '120', '--seed', '42'], check=True)
train_rows = [json.loads(line) for line in Path('data/train.jsonl').read_text().splitlines()]
val_rows = [json.loads(line) for line in Path('data/val.jsonl').read_text().splitlines()]
print('Training rows:', len(train_rows), 'Held-out rows:', len(val_rows))
print('Nectar train/validation split is ready.')
"""),
    markdown("""## 2. Module 9 GPT-2 question-answer model

The answer-only language-model loss updates the last two GPT-2 transformer
blocks and final layer normalization. This stage starts from public GPT-2 and
uses Nectar question-answer pairs.
"""),
    code("""if not Path('models/sft/training_metadata.json').exists():
    subprocess.run([PYTHON, '-m', 'training.sft', '--epochs', '1', '--batch-size', '2', '--max-length', '128'], check=True)
print(json.loads(Path('models/sft/training_metadata.json').read_text())['history'])
"""),
    markdown("""## 3. RL post-training of the format policy

The Module 9 generator is frozen. The RL agent samples its first two tokens.
It receives reward 1 when they produce ` Answer:` and 0 otherwise.
REINFORCE updates two policy-bias parameters, using a running reward baseline.
The initial biases give the rare target actions a reasonable exploration
chance. They are learned further from sampled actions; no text is prepended
after generation.
"""),
    code("""if not Path('models/rl/format_policy.json').exists():
    subprocess.run([PYTHON, '-m', 'training.rl', '--updates', '300', '--batch-size', '8'], check=True)
policy = json.loads(Path('models/rl/format_policy.json').read_text())
print('Initial biases:', policy['initial_first_bias'], policy['initial_second_bias'])
print('Trained biases:', policy['first_bias'], policy['second_bias'])
print('First update:', policy['history'][0])
print('Last update:', policy['history'][-1])
"""),
    markdown("""## 4. Held-out comparison

The unmodified model, calibrated but untrained format policy, and trained RL
policy generate on the same validation questions with the same seeds and
decoding settings. `format_valid` requires one marker and nonempty body text.
Read examples as well as format, repetition, and diversity metrics; these do
not establish factual correctness.
"""),
    code("""if not Path('results/evaluation.json').exists():
    subprocess.run([PYTHON, '-m', 'training.evaluate', '--examples', '20'], check=True)
evaluation = json.loads(Path('results/evaluation.json').read_text())
print(evaluation['summary'])
print('Full generated examples are saved in results/evaluation.json.')
"""),
    markdown("""## 5. API and Docker

Build after the checkpoint parts and `models/servable/rl_policy.json` exist.
Docker verifies and reassembles the checkpoint automatically:

```bash
docker build -t assignment5-rl-api .
docker run --rm -p 8000:8000 assignment5-rl-api
python scripts/verify_api.py
```

The API exposes `/health`, `/generate_with_llm`, and `/generate_with_rl`.
The theory answers are in `theory/Assignment5_Theory_Answers.pdf` and `.tex`.
"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for index, cell in enumerate(cells):
    cell["id"] = f"assignment5-cell-{index:02d}"
Path("Assignment5_Workflow.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("Wrote Assignment5_Workflow.ipynb")

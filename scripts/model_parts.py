"""Split the deployable checkpoint for browser upload and reassemble it for use."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path


DEFAULT_MODEL = Path("models/servable/sft.safetensors")
PART_SIZE = 20 * 1024 * 1024  # Below GitHub's 25 MiB browser limit.


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_checkpoint(source: Path = DEFAULT_MODEL, part_size: int = PART_SIZE) -> Path:
    source = Path(source)
    if part_size <= 0 or part_size >= 25 * 1024 * 1024:
        raise ValueError("Part size must be positive and below 25 MiB")
    if not source.is_file():
        raise FileNotFoundError(source)
    parts = []
    whole_digest = hashlib.sha256()
    with source.open("rb") as original:
        for index, block in enumerate(iter(lambda: original.read(part_size), b"")):
            name = f"{source.name}.part-{index:03d}"
            path = source.with_name(name)
            path.write_bytes(block)
            whole_digest.update(block)
            parts.append({"name": name, "size": len(block), "sha256": hashlib.sha256(block).hexdigest()})
    if not parts:
        raise ValueError("Checkpoint is empty")
    manifest = {
        "model": source.name,
        "size": source.stat().st_size,
        "sha256": whole_digest.hexdigest(),
        "parts": parts,
    }
    manifest_path = source.with_name(f"{source.name}.parts.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    active = {item["name"] for item in parts}
    for stale in source.parent.glob(f"{source.name}.part-*"):
        if stale.name not in active:
            stale.unlink()
    return manifest_path


def assemble_checkpoint(manifest_path: Path = DEFAULT_MODEL.with_name("sft.safetensors.parts.json")) -> Path:
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    name = manifest["model"]
    if Path(name).name != name or not name.endswith(".safetensors"):
        raise ValueError("Invalid model name in manifest")
    target = manifest_path.with_name(name)
    if target.is_file() and target.stat().st_size == manifest["size"] and file_sha256(target) == manifest["sha256"]:
        return target
    fd, temporary_name = tempfile.mkstemp(prefix=f".{name}.", dir=manifest_path.parent)
    digest = hashlib.sha256()
    total = 0
    try:
        with os.fdopen(fd, "wb") as output:
            for part in manifest["parts"]:
                part_name = part["name"]
                if Path(part_name).name != part_name:
                    raise ValueError("Invalid part name in manifest")
                path = manifest_path.with_name(part_name)
                if not path.is_file() or path.stat().st_size != part["size"] or file_sha256(path) != part["sha256"]:
                    raise ValueError(f"Missing or corrupt checkpoint part: {part_name}")
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        output.write(block)
                        digest.update(block)
                        total += len(block)
        if total != manifest["size"] or digest.hexdigest() != manifest["sha256"]:
            raise ValueError("Reassembled checkpoint hash does not match manifest")
        os.replace(temporary_name, target)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("split", "assemble"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    if args.action == "split":
        print(f"Created {split_checkpoint(args.model)}")
    else:
        print(f"Verified {assemble_checkpoint(args.model.with_name(f'{args.model.name}.parts.json'))}")


if __name__ == "__main__":
    main()

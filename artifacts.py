"""Shared checkpoint I/O and run paths."""

import hashlib
import json
from pathlib import Path
import re

import torch

PROJECT = Path(__file__).resolve().parent


def run_path(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Use a single run name containing letters, digits, dots, underscores or hyphens")
    root = PROJECT / "outputs"
    path = root / name
    if root.is_symlink() or path.is_symlink():
        raise ValueError("Run artifacts must stay inside the project outputs directory")
    return path


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_verified(path, expected):
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return content


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def save_checkpoint(path, payload):
    with Path(path).open("xb") as stream:
        torch.save(payload, stream)


def restore_weights(model, weights):
    expected = model.state_dict()
    if (expected.keys() != weights.keys()
            or any(tensor.shape != weights[name].shape or tensor.dtype != weights[name].dtype
                   or not torch.isfinite(weights[name]).all() for name, tensor in expected.items())):
        raise ValueError("Checkpoint tensors differ from the expected finite model state")
    model.load_state_dict(weights)

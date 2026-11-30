"""Resolve repo + scratch paths for BTC artifacts."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Prefer explicit env; else PACE scratch if present; else local .scratch.
_PACE_SCRATCH = Path("/storage/scratch1/3/lseiders3/GuitarBot")
_DEFAULT_SCRATCH = _PACE_SCRATCH if _PACE_SCRATCH.exists() else (REPO_ROOT / ".scratch")
SCRATCH_ROOT = Path(os.environ.get("GUITARBOT_SCRATCH", str(_DEFAULT_SCRATCH)))


def _resolve(name: str) -> Path:
    """Home-repo symlink first, then scratch, then repo-relative."""
    local = REPO_ROOT / name
    if local.exists():
        return local.resolve()
    scratch = SCRATCH_ROOT / name
    if scratch.exists():
        return scratch
    return local


VENDOR_DIR = _resolve("vendor")
WEIGHTS_DIR = _resolve("weights")
RECORDINGS_DIR = _resolve("recordings")
BTC_DIR = VENDOR_DIR / "BTC-ISMIR19"


def weight_path(large_voca: bool = True) -> Path:
    name = "btc_model_large_voca.pt" if large_voca else "btc_model.pt"
    # Prefer flat weights/; fall back to upstream test/ layout.
    candidates = [
        WEIGHTS_DIR / name,
        BTC_DIR / "test" / name,
    ]
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0]

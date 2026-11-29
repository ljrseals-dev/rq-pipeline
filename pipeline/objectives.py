"""D4: registered objective + per-point cache.

acc_per_gb_score = gsm8k_accuracy_after / (compressed_model_size_gb + llmlingua_overhead_gb + 1e-6)

Definitions (documented as required):
  gsm8k_accuracy_after     exact-match on the quantized checkpoint, prompts compressed at the candidate rate/model
  compressed_model_size_gb on-disk size of the quantized checkpoint (from D3), 1 GB = 1e9 bytes
  llmlingua_overhead_gb    on-disk size of the chosen LLMLingua-2 model weights (not its RAM/VRAM footprint)
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from .common import (CheckpointLoadError, RESULTS, param_hash, read_json,
                     record_failure, write_json)

EPS = 1e-6
OBJECTIVES: dict[str, Callable[[dict], float]] = {}


def register(name: str):
    def deco(fn):
        OBJECTIVES[name] = fn
        return fn
    return deco


@register("acc_per_gb_score")
def acc_per_gb_score(p: dict) -> float:
    return p["gsm8k_accuracy_after"] / (p["compressed_model_size_gb"] + p["llmlingua_overhead_gb"] + EPS)


def evaluate_point(params: dict, measure: Callable[[dict], dict],
                   results_dir: Path = RESULTS, objective: str = "acc_per_gb_score") -> dict:
    """Score one grid point. `measure(params)` must return a dict with the three
    scored fields plus any logged extras, or raise CheckpointLoadError.
    Cached by parameter hash. Load failures are logged and re-raised."""
    h = param_hash(params)
    path = Path(results_dir) / f"point_{h}.json"
    cached = read_json(path)
    if cached is not None:
        return cached
    try:
        m = measure(params)
    except CheckpointLoadError as e:
        record_failure({"point_hash": h, "params": params, "error": str(e)}, results_dir)
        raise
    point = {"hash": h, "params": params, **m, "score": OBJECTIVES[objective](m), "objective": objective}
    write_json(path, point)
    return point

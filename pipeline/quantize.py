"""D3: Realm-Quant wrapper (adapter stub).

The Realm-Quant API has NOT been read yet. `_realmquant_quantize` raises
BlockedError until D0.2 records the real entry point in
results/realmquant_capabilities.json and this function is implemented against it.
Caching, hashing, size accounting and reuse are real and tested.
"""
from __future__ import annotations

import time
from pathlib import Path

from .common import (BlockedError, CHECKPOINTS, RESULTS, dir_size_gb, param_hash,
                     read_json, write_json)


def checkpoint_hash(model: str, rq_params: dict, repo_commit: str) -> str:
    """Hash covers model, every Realm-Quant parameter and the repo commit."""
    return param_hash({"model": model, "rq": rq_params, "commit": repo_commit})


def _realmquant_quantize(model: str, rq_params: dict, out_dir: Path) -> None:
    raise BlockedError(
        "Realm-Quant entry point unknown. Complete D0.2 (read README/source), record the "
        "signature in results/realmquant_capabilities.json, then implement this function."
    )


def quantize(model: str, rq_params: dict, repo_commit: str,
             checkpoints_dir: Path = CHECKPOINTS, results_dir: Path = RESULTS,
             backend=_realmquant_quantize) -> dict:
    h = checkpoint_hash(model, rq_params, repo_commit)
    out_dir = Path(checkpoints_dir) / h
    meta_path = Path(results_dir) / f"quant_{h}.json"
    cached = read_json(meta_path)
    if cached and out_dir.exists():
        return {**cached, "reused": True}

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    backend(model, rq_params, out_dir)  # raises on failure; no fallback
    wall = time.time() - t0

    meta = {
        "hash": h,
        "model": model,
        "params": rq_params,
        "repo_commit": repo_commit,
        "checkpoint_dir": str(out_dir),
        "size_gb": dir_size_gb(out_dir),
        "quantization_wall_time_s": wall,
        "load_test": read_json(Path(results_dir) / "load_test.json"),
    }
    write_json(meta_path, meta)
    return {**meta, "reused": False}

"""Shared helpers: param hashing, JSON IO, failure log, blocked-step error."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"


class BlockedError(RuntimeError):
    """Raised when a step needs a D0 finding that has not been recorded yet.

    Never caught and swallowed: the caller must write BLOCKERS.md or stop.
    """


class CheckpointLoadError(RuntimeError):
    """A checkpoint could not be loaded. Always logged to results/failures.json."""


def param_hash(params: dict, length: int = 16) -> str:
    """Stable hash of a parameter dict (key order and float repr independent)."""
    canon = json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode()).hexdigest()[:length]


def read_json(path: Path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text())


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str))
    tmp.replace(path)


def record_failure(entry: dict, results_dir: Path | None = None) -> None:
    """Append a failure to results/failures.json. Never silent."""
    results_dir = Path(results_dir) if results_dir else RESULTS
    path = results_dir / "failures.json"
    failures = read_json(path, default=[])
    failures.append({**entry, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    write_json(path, failures)


def dir_size_gb(path: Path) -> float:
    """On-disk size of a file or directory tree in GB (1e9 bytes)."""
    path = Path(path)
    if path.is_file():
        return path.stat().st_size / 1e9
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e9

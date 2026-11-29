"""D6: search driver.

Real: space expansion, cap checks, ranking, Pareto frontier, dry-run, partial-failure report.
Stubbed (BlockedError): the Brute Genius MCP client. D0.1 must record the transport and
tool schemas in results/brute_genius_tools.json before `BruteGeniusClient` is implemented.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

from .common import (BlockedError, CheckpointLoadError, RESULTS, read_json,
                     write_json)
from .objectives import evaluate_point

MAX_COMBINATIONS = 10**9  # Brute Genius cap; re-verify in D0.1
MAX_NODES = 64            # cap applies to shard count, NOT grid points (unconfirmed; see D0.1)


def expand_space(space: dict) -> list[dict]:
    keys = sorted(space)
    for k in keys:
        if not isinstance(space[k], list) or not space[k]:
            raise ValueError(f"axis {k!r} must be a non-empty list")
        if any(isinstance(v, str) and v.startswith("<") for v in space[k]):
            raise BlockedError(f"axis {k!r} still has a template placeholder; fill it from D0.2")
    points = [dict(zip(keys, vals)) for vals in itertools.product(*(space[k] for k in keys))]
    if len(points) > MAX_COMBINATIONS:
        raise ValueError(f"{len(points)} points exceeds the {MAX_COMBINATIONS} combination cap")
    return points


def pareto_frontier(points: list[dict]) -> list[dict]:
    """Maximize accuracy, minimize total size (model + LLMLingua overhead)."""
    def size(p): return p["compressed_model_size_gb"] + p["llmlingua_overhead_gb"]
    frontier = []
    for p in points:
        dominated = any(
            q is not p
            and q["gsm8k_accuracy_after"] >= p["gsm8k_accuracy_after"] and size(q) <= size(p)
            and (q["gsm8k_accuracy_after"] > p["gsm8k_accuracy_after"] or size(q) < size(p))
            for q in points
        )
        if not dominated:
            frontier.append(p)
    return sorted(frontier, key=size)


def build_ranking(scored: list[dict]) -> dict:
    ranked = sorted(scored, key=lambda p: p["score"], reverse=True)
    return {"ranked_by_score": ranked, "pareto_frontier": pareto_frontier(scored)}


def run_local(space: dict, measure, results_dir: Path = RESULTS) -> dict:
    """Evaluate every point locally (no Brute Genius). Failures are logged and listed."""
    scored, missing = [], []
    for params in expand_space(space):
        try:
            scored.append(evaluate_point(params, measure, results_dir))
        except CheckpointLoadError as e:
            missing.append({"params": params, "error": str(e)})
    if missing:
        write_json(Path(results_dir) / "ranking_partial.json", {"missing": missing, "n_scored": len(scored)})
    ranking = build_ranking(scored)
    write_json(Path(results_dir) / "ranking.json", ranking)
    return ranking


class BruteGeniusClient:
    """brute_genius_plan / launch / status / results / kill via MCP. Not implemented."""
    def __init__(self, *a, **k):
        raise BlockedError("Brute Genius transport unknown. Complete D0.1 first.")


def dry_run(measure, space: dict, bad_params: dict, results_dir: Path = RESULTS) -> dict:
    """Score one corner of the space, then prove a bad checkpoint raises (not swallowed)."""
    corner = {k: v[0] for k, v in space.items()}
    ok = evaluate_point(corner, measure, results_dir)
    try:
        evaluate_point(bad_params, measure, results_dir)
    except CheckpointLoadError as e:
        return {"corner_point": ok, "bad_checkpoint_error_raised": True, "error": str(e)}
    raise AssertionError("bad checkpoint did not raise; the load-error path is broken")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default="space.json")
    ap.add_argument("--max-cost", type=float, default=0.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    space = read_json(Path(args.space))
    if space is None:
        raise SystemExit(f"{args.space} not found; build it from D0.2 (see space.template.json)")
    points = expand_space(space)  # raises BlockedError on placeholders
    print(f"{len(points)} grid points; max-cost ${args.max_cost}")
    BruteGeniusClient()  # raises BlockedError until D0.1 is done


if __name__ == "__main__":
    main()

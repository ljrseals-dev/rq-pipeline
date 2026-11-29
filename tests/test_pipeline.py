"""Unit tests on SYNTHETIC data only. These check the logic, not any model result."""
import numpy as np
import pytest

from pipeline.common import BlockedError, CheckpointLoadError, param_hash, read_json
from pipeline.evalutil import exact_match, gold_answer, predicted_answer
from pipeline.objectives import acc_per_gb_score, evaluate_point
from pipeline.prompt_compress import build_prompt, token_reduction_ratio
from pipeline.quantize import quantize
from pipeline.run_search import (build_ranking, dry_run, expand_space,
                                 pareto_frontier, run_local)
from pipeline.ternary_histogram import histogram


def test_hash_stable_and_order_independent():
    assert param_hash({"a": 1, "b": 2}) == param_hash({"b": 2, "a": 1})
    assert param_hash({"a": 1}) != param_hash({"a": 2})


def test_score_formula():
    p = {"gsm8k_accuracy_after": 0.5, "compressed_model_size_gb": 1.0, "llmlingua_overhead_gb": 1.0}
    assert acc_per_gb_score(p) == pytest.approx(0.5 / (2.0 + 1e-6))


def test_expand_space_counts_and_placeholder_block():
    space = {"x": [1, 2, 3], "rate": [0.3, 0.5], "m": ["a", "b"]}
    assert len(expand_space(space)) == 12
    with pytest.raises(BlockedError):
        expand_space({"x": ["<fill me>"], "rate": [0.5]})
    with pytest.raises(ValueError):
        expand_space({"x": []})


def test_pareto_and_ranking():
    def pt(acc, size, score):
        return {"gsm8k_accuracy_after": acc, "compressed_model_size_gb": size,
                "llmlingua_overhead_gb": 0.0, "score": score}
    a, b, c = pt(0.6, 3.0, 0.2), pt(0.48, 1.5, 0.32), pt(0.4, 3.5, 0.11)  # c dominated by a
    front = pareto_frontier([a, b, c])
    assert c not in front and a in front and b in front
    r = build_ranking([a, b, c])
    assert [p["score"] for p in r["ranked_by_score"]] == [0.32, 0.2, 0.11]


def test_load_failure_is_logged_and_raised(tmp_path):
    def measure(params):
        raise CheckpointLoadError("bad checkpoint path")
    with pytest.raises(CheckpointLoadError):
        evaluate_point({"ckpt": "/nope"}, measure, tmp_path)
    failures = read_json(tmp_path / "failures.json")
    assert len(failures) == 1 and "bad checkpoint path" in failures[0]["error"]


def test_point_cache(tmp_path):
    calls = []
    def measure(params):
        calls.append(1)
        return {"gsm8k_accuracy_after": 0.4, "compressed_model_size_gb": 1.0, "llmlingua_overhead_gb": 0.2}
    p1 = evaluate_point({"k": 1}, measure, tmp_path)
    p2 = evaluate_point({"k": 1}, measure, tmp_path)
    assert p1 == p2 and len(calls) == 1


def test_dry_run_proves_error_path(tmp_path):
    def measure(params):
        if params.get("ckpt") == "bad":
            raise CheckpointLoadError("cannot load")
        return {"gsm8k_accuracy_after": 0.3, "compressed_model_size_gb": 1.0, "llmlingua_overhead_gb": 0.2}
    out = dry_run(measure, {"ckpt": ["good"], "rate": [0.5]}, {"ckpt": "bad", "rate": 0.5}, tmp_path)
    assert out["bad_checkpoint_error_raised"] is True


def test_run_local_partial(tmp_path):
    def measure(params):
        if params["q"] == 2:
            raise CheckpointLoadError("q=2 fails")
        return {"gsm8k_accuracy_after": 0.1 * params["q"], "compressed_model_size_gb": float(params["q"]),
                "llmlingua_overhead_gb": 0.1}
    r = run_local({"q": [1, 2, 3]}, measure, tmp_path)
    assert len(r["ranked_by_score"]) == 2
    assert read_json(tmp_path / "ranking_partial.json")["missing"][0]["params"] == {"q": 2}


def test_quantize_blocked_without_backend(tmp_path):
    with pytest.raises(BlockedError):
        quantize("m", {"p": 1}, "abc123", tmp_path / "ck", tmp_path / "res")


def test_quantize_cache_and_reuse(tmp_path):
    def fake_backend(model, params, out_dir):
        (out_dir / "w.bin").write_bytes(b"\x00" * 1000)
    a = quantize("m", {"p": 1}, "c1", tmp_path / "ck", tmp_path / "res", backend=fake_backend)
    b = quantize("m", {"p": 1}, "c1", tmp_path / "ck", tmp_path / "res", backend=fake_backend)
    assert a["reused"] is False and b["reused"] is True and a["size_gb"] == pytest.approx(1000 / 1e9)
    c = quantize("m", {"p": 1}, "c2", tmp_path / "ck", tmp_path / "res", backend=fake_backend)
    assert c["hash"] != a["hash"]  # repo commit changes the hash


def test_ternary_histogram_flags_non_ternary():
    ok = np.array([-1, 0, 0, 1, 1, 0, -1, 0])
    bad = np.array([-1, 0, 2, 1])
    h = histogram({"ok": ok, "bad": bad}, on_disk_bytes=3)
    assert h["layers"]["ok"]["zero"] == 4 and h["layers"]["ok"]["outside_ternary"] == 0
    assert h["layers"]["bad"]["outside_ternary"] == 1 and h["all_values_ternary"] is False
    assert h["on_disk_bits_per_weight"] == pytest.approx(3 * 8 / 12)
    uniform = histogram({"u": np.array([-1, 0, 1])})
    assert uniform["empirical_entropy_bits_per_weight"] == pytest.approx(np.log2(3))


def test_reference_bits():
    from pipeline.ternary_histogram import reference_bits
    r = reference_bits()
    assert r["base3_5_trits_per_byte"] == 1.6
    assert r["two_bit_block256_fp16_scale"] == pytest.approx(2.0625)
    assert r["log2_3"] == pytest.approx(1.58496, abs=1e-4)


def test_gsm8k_scoring():
    assert gold_answer("blah\n#### 1,234") == "1234"
    assert predicted_answer("so it is 12.0 apples") == "12"
    assert predicted_answer("The answer is #### 18") == "18"
    assert exact_match(["#### 5", "7"], ["x #### 5", "x #### 8"]) == 0.5


def test_prompt_helpers():
    assert token_reduction_ratio(100, 50) == 0.5
    assert "Question: Q?" in build_prompt("demos", "Q?")

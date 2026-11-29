# rq-pipeline

Scaffold for a ternary-weight (-1, 0, +1) compression experiment: compress LLM weights, compress prompts with LLMLingua-2, and rank a small explicit grid by a registered objective.

**Status: scaffold. No real model has been quantized or evaluated.** Tests use synthetic data only. See `docs/MASTER_PROMPT_v4.md` for the full spec (gates D0-D7) and `docs/RESEARCH_NOTES.md` for the published background.

## Quick start
```bash
pip install -e ".[dev]"
pytest -q          # synthetic-data tests only
```

## What is here
| Piece | File | State |
|---|---|---|
| Hashing, failure log, errors | `pipeline/common.py` | Done, tested |
| Objective `acc_per_gb_score` + per-point cache | `pipeline/objectives.py` | Done, tested |
| Reference ternary codec (quantize, pack, save, inflate) | `pipeline/ternary_codec.py` | Done, tested on synthetic data; NOT Realm-Quant's format |
| Ternary histogram (D0.3) + reference packing sizes | `pipeline/ternary_histogram.py` | Done, tested; needs real tensors |
| Quantize wrapper (D3) | `pipeline/quantize.py` | Caching/size/hash done; backend raises `BlockedError` until Realm-Quant's API is read (D0.2) |
| LLMLingua-2 wrapper | `pipeline/prompt_compress.py` | Written from memory of the upstream API; unverified, untested |
| GSM8K scoring | `pipeline/evalutil.py` | Done, tested |
| Search driver (D6) | `pipeline/run_search.py` | Expansion, ranking, Pareto, dry-run done; Brute Genius client raises `BlockedError` until D0.1 |
| Search space | `space.template.json` | Placeholder axis; fill from D0.2 |

## Not built yet
`baseline.py`, `bench_tps.py`, `setup.sh`, and the D0 verification scripts. They need hardware details and the D0 findings (Realm-Quant API, Brute Genius MCP transport).

## Codec example
```python
import numpy as np
from pipeline import ternary_codec as tc
tc.save("model.rqt", {"layer": np.random.randn(512, 1024).astype("float32")}, scheme="base3")
dense = tc.inflate("model.rqt")   # dense arrays in memory; the file stays ~1.6 bits/weight
```

## Licence
No licence has been chosen yet. Add a `LICENSE` file before publishing. Until one is added, the default is all rights reserved. Upstream licences (LLMLingua-2, Brute Genius, Realm-Quant, vLLM) must be recorded by D0 in `results/licences.json`, not assumed.

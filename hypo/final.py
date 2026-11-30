"""Test-period evaluation with FAgent's protocol (LightGBM on CSRankNorm features, train 2016-2020, early stop on
2021, top-50 TopkDropout on 2022-01 .. 2025-12), for the library of a hypothesis run against FAgent's libraries.

    python -m hypo.final --run runs/csi1000_1d --seeds 42 0 1 2 3

Writes <run>/test_results.json. The clean period (2026-07 onwards) is never unlocked.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ._fagent import config
from fagent.factor_sets import alpha158_full  # noqa: E402
from fagent.model import evaluate_prediction, lgb_predict  # noqa: E402
from fagent.workspace import make_workspace  # noqa: E402

COMPARE = ("Alpha158", "Alpha158 + LLM", "Alpha158 + LLM (marginal)", "Alpha158 + LLM (marginal, strict)")


def one_per_card(st: dict) -> dict[str, str]:
    """Best realization of each accepted card, by mean |residual IC| on the screening years (no test data)."""
    score = {}
    for rnd in st["rounds"]:
        for c in rnd["cards"]:
            for r in c["realizations"]:
                if r.get("consistent"):
                    score[(f"R{rnd['round']}.{c['id']}", r["expression"])] = abs(np.mean(list(r["residual_ic"].values())))
    best = {}
    for k, v in st["library"].items():
        sc = score.get((v["card"], v["expression"]), 0.0)
        if v["card"] not in best or sc > best[v["card"]][2]:
            best[v["card"]] = (k, v["expression"], sc)
    return {k: e for k, e, _ in best.values()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m hypo.final")
    ap.add_argument("--run", required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 0, 1, 2, 3])
    ap.add_argument("--one-per-card", action="store_true",
                    help="keep only the realization with the largest mean residual IC of each accepted card")
    ap.add_argument("--fagent-runs", default=str(Path(config.__file__).resolve().parents[1] / "runs"))
    args = ap.parse_args(argv)
    run = Path(args.run)
    st = json.loads((run / "state.json").read_text())
    hz = config.HORIZONS[st["horizon"]]
    ws = make_workspace(st["pool"], hz, cache=config.cache_dir(st["pool"], config.POOL_START[st["pool"]]))
    ws.unlock("test")
    a158 = alpha158_full()
    lib = {k: v["expression"] for k, v in st["library"].items()}
    name = "Alpha158 + Hypothesis cards"
    if args.one_per_card:
        lib, name = one_per_card(st), name + " (one per card)"
    libs = {name: a158 | lib}
    out_path = run / "test_results.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    for name, lib in libs.items():
        for seed in args.seeds:
            key = f"{name}|seed{seed}"
            if key in out:
                continue
            pred, it = lgb_predict(ws, lib, params=dict(seed=seed))
            m = evaluate_prediction(ws, pred, "test", "open", every=hz.every, n_drop=hz.n_drop)
            out[key] = {"n_factors": len(lib), "best_iteration": it, "valid": ws.ic(pred, "valid"), "test": m}
            out_path.write_text(json.dumps(out, indent=1, default=float))
            print(f"{key}  factors={len(lib)}  test Rank IC {m['RankIC']:.4f}  excess {m['ARR']:.2%}/yr", flush=True)
    # FAgent's libraries were evaluated with the same protocol and seeds: read them from its metrics file
    fm = json.loads((Path(args.fagent_runs).parent / "results" / "metrics.json").read_text())
    for name in COMPARE:
        for seed in args.seeds:
            k = f"local|{st['pool']}|{st['horizon']}|{name}|lgb|seed{seed}"
            if k in fm:
                out[f"{name}|seed{seed}"] = fm[k] | {"source": "FAgent results/metrics.json"}
    out_path.write_text(json.dumps(out, indent=1, default=float))
    for name in [n for n in ("Alpha158 + Hypothesis cards", "Alpha158 + Hypothesis cards (one per card)")
                 if any(k.startswith(n + "|") for k in out)] + list(COMPARE):
        v = [out[f"{name}|seed{s}"]["test"] for s in args.seeds if f"{name}|seed{s}" in out]
        print(f"{name:40s} {np.mean([x['ARR'] for x in v]):.2%} ± {np.std([x['ARR'] for x in v]):.2%}  "
              f"Rank IC {np.mean([x['RankIC'] for x in v]):.4f}  (n={len(v)})")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()

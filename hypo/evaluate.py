"""Hypothesis-level evaluation on the screening years 2019-2021 only.

For every realization of a card:
  * residual IC: correlation with the ranked label of the part of the formula that Alpha158's principal components
    (and the factors accepted so far) cannot reproduce, per year (fagent.marginal.Basis);
  * conditional IC: the single-factor IC (formula vs ranked label, NOT the residual) within the low and the high
    tercile of each split variable of the card. Conditions test the mechanism ("where is the effect stronger"), so
    they use the raw effect; the residual measures novelty, and the share of an effect Alpha158 already captures
    differs across terciles (e.g. Alpha158's volatility features absorb more of idiosyncratic volatility among
    illiquid stocks), which would otherwise be mistaken for the mechanism.

A card is ACCEPTED when
  1. consistency: at least 2 realizations have yearly residual ICs of one common sign in all three years, and their
     average magnitude is >= MIN_RESIDUAL_IC;
  2. conditions: for every condition, among those consistent realizations the residual IC is larger (in the
     predicted sign) in the predicted tercile than in the other one, in at least 2 of the 3 years, for a majority of
     them;
otherwise REJECTED with the reason. Accepted cards contribute their consistent realizations to the library.

Nothing after 2021 is read, so the test period stays usable for comparisons with FAgent, and the clean period
(2026-07 onwards) stays locked.
"""
from __future__ import annotations

import numpy as np

from ._fagent import Basis
from .card import SPLITS, Card

MIN_RESIDUAL_IC = 0.005


def _ic(r: np.ndarray, y: np.ndarray) -> float:
    d = np.sqrt(max(float(r @ r) * float(y @ y), 1e-12))
    return float(r @ y) / d


def conditional_ic(basis: Basis, vals: list[np.ndarray], split_expr: str) -> dict[str, dict[int, float]]:
    """Yearly IC of per-day vectors ``vals`` with the ranked label, within the low and the high tercile of a split
    variable."""
    z = basis.zcol(split_expr)
    out = {"low": [], "high": []}
    for s, r, y in zip(basis.slices, vals, basis.y):
        q = z[s]
        lo, hi = np.quantile(q, [1 / 3, 2 / 3])
        for name, m in (("low", q <= lo), ("high", q >= hi)):
            rr, yy = r[m] - r[m].mean(), y[m] - y[m].mean()
            out[name].append(_ic(rr, yy) if m.sum() > 20 else np.nan)
    return {k: {int(yr): round(float(np.nanmean(np.array(v)[basis.year == yr])), 4) for yr in np.unique(basis.year)}
            for k, v in out.items()}


def evaluate_card(basis: Basis, card: Card, min_ic: float = MIN_RESIDUAL_IC) -> dict:
    reals = []
    for r in card.realizations:
        try:
            z = basis.zcol(r.expression)
        except Exception as e:                                         # unparsable or uncomputable formula
            reals.append({"name": r.name, "expression": r.expression, "error": f"{type(e).__name__}: {e}"})
            continue
        res = basis.residual(z)
        ic = basis.residual_ic(res)
        vals = np.array(list(ic.values()))
        sign = float(np.sign(vals.mean())) or 1.0
        consistent = bool(np.all(vals * sign > 0) and abs(vals.mean()) >= min_ic)
        raw = [z[s] for s in basis.slices]
        cond = {c.split: conditional_ic(basis, raw, SPLITS[c.split]) for c in card.conditions} if consistent else {}
        reals.append({"name": r.name, "expression": r.expression, "residual_ic": ic, "sign": sign,
                      "consistent": consistent, "conditional": cond, "_res": res})
    ok = [x for x in reals if x.get("consistent")]
    out = {"id": card.id, "realizations": [{k: v for k, v in x.items() if k != "_res"} for x in reals]}
    if len(ok) < 2:
        return out | {"verdict": "rejected", "reason": f"only {len(ok)} of {len(reals)} realizations consistent"}
    signs = {x["sign"] for x in ok}
    if len(signs) > 1:
        return out | {"verdict": "rejected", "reason": "consistent realizations disagree on the sign"}
    for c in card.conditions:
        other = "high" if c.stronger_in == "low" else "low"
        hits = 0
        for x in ok:
            d = x["conditional"][c.split]
            wins = sum((d[c.stronger_in][y] - d[other][y]) * x["sign"] > 0 for y in d[c.stronger_in])
            hits += wins >= 2
        if hits * 2 <= len(ok):
            return out | {"verdict": "rejected",
                          "reason": f"condition failed: not stronger in the {c.stronger_in} tercile of {c.split}"}
    out["verdict"] = "accepted"
    out["accept"] = [x["name"] for x in ok]
    out["_residuals"] = [x["_res"] for x in ok]                       # for adding to the basis
    return out

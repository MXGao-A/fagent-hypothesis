"""Data-grounded clues for the researcher: where do returns move in ways Alpha158 does not explain?

On the screening years (2019-2021) the ranked label of each day is projected off Alpha158's principal components
(and off the factors accepted so far); what is left is the "unexplained return". For a handful of simple, generic
descriptors we report the yearly correlation of the descriptor with the unexplained return, overall and within the
low and high liquidity terciles. The researcher sees these numbers, not any formula that was tested, and not any
period after 2021.
"""
from __future__ import annotations

import numpy as np

from .card import SPLITS

DESCRIPTORS = {
    "overnight gap size, 20d mean |open/prev close - 1|": "ts_mean(abs(open / delay(close, 1) - 1), 20)",
    "intraday return, 20d mean log(close/open)": "ts_mean(log(close / open), 20)",
    "range, 20d mean log(high/low)": "ts_mean(log(high / low), 20)",
    "volume surge, volume / 60d mean volume": "volume / ts_mean(volume, 60)",
    "return relative to universe, 20d sum": "ts_sum(returns - mkt_ret, 20)",
    "close location in day range, 10d mean": "ts_mean((close - low) / (high - low + 1e-12), 10)",
    "distance to 120d high": "close / ts_max(close, 120) - 1",
    "idiosyncratic volatility, 20d std of returns - mkt_ret": "ts_std(returns - mkt_ret, 20)",
}


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt(max((a @ a) * (b @ b), 1e-12)))


def unexplained_return(basis) -> list[np.ndarray]:
    return [y - Q @ (Q.T @ y) for y, Q in zip(basis.y, basis.Q)]


def table(basis) -> list[dict]:
    """One row per descriptor: yearly correlation with the unexplained return, overall / low / high liquidity."""
    u = unexplained_return(basis)
    liq = basis.zcol(SPLITS["liquidity"])
    rows = []
    for label, expr in DESCRIPTORS.items():
        z = basis.zcol(expr)
        per = {"all": [], "low liquidity": [], "high liquidity": []}
        for s, uu in zip(basis.slices, u):
            zz, q = z[s], liq[s]
            lo, hi = np.quantile(q, [1 / 3, 2 / 3])
            per["all"].append(_corr(zz, uu))
            per["low liquidity"].append(_corr(zz[q <= lo], uu[q <= lo]))
            per["high liquidity"].append(_corr(zz[q >= hi], uu[q >= hi]))
        years = np.unique(basis.year)
        rows.append({"descriptor": label, **{k: {int(y): round(float(np.mean(np.array(v)[basis.year == y])), 4)
                                                  for y in years} for k, v in per.items()}})
    return rows


def render(rows: list[dict]) -> str:
    out = ["Unexplained-return diagnostics (screening years Y1-Y3; correlation of each descriptor with the part of",
           "next-period returns that the 158 standard features cannot explain; |0.01| is already notable; each cell group",
           "shows Y1 Y2 Y3):",
           f"{'descriptor':58s} {'all':>20s} {'low liquidity':>20s} {'high liquidity':>20s}"]
    for r in rows:
        cell = lambda d: " ".join(f"{v:+.3f}" for v in d.values())  # noqa: E731
        out.append(f"{r['descriptor']:58s} {cell(r['all']):>20s} {cell(r['low liquidity']):>20s} "
                   f"{cell(r['high liquidity']):>20s}")
    out.append("These are clues about where the standard features fall short, not factors to copy.")
    return "\n".join(out)

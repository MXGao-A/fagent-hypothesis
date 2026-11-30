"""Hypothesis cards: a falsifiable research hypothesis and the formulas that express it.

FAgent asked the LLM for "a hypothesis and three formulas" and accepted a formula as soon as one of the three passed,
so the hypothesis was never tested. A card makes the hypothesis checkable:

    mechanism      who makes which mistake, or bears which risk, and why prices should correct
    direction      which stocks should outperform (stated in words; the sign is read from the realizations)
    conditions     where the effect should be STRONGER, e.g. {"split": "liquidity", "stronger_in": "low"}
    realizations   2-3 formulas in FAgent's DSL that express the same mechanism in different ways

A card is accepted or rejected as a whole by ``hypo.evaluate``.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

# Split variables a condition may refer to: a DSL formula ranked within each day into terciles.
SPLITS = {
    "liquidity": "ts_mean(dollar_volume, 20)",         # size proxy (market cap is not in the data)
    "volatility": "ts_std(returns, 20)",
    "momentum": "ts_sum(returns, 120)",
    "reversal": "ts_sum(returns, 5)",
}


@dataclass
class Realization:
    name: str
    expression: str
    how: str = ""                                      # how the formula tests the mechanism (one sentence)


@dataclass
class Condition:
    split: str                                         # a key of SPLITS
    stronger_in: str                                   # "low" or "high" tercile

    def __post_init__(self):
        if self.split not in SPLITS:
            raise ValueError(f"unknown split {self.split!r}; choose from {sorted(SPLITS)}")
        if self.stronger_in not in ("low", "high"):
            raise ValueError("stronger_in must be 'low' or 'high'")


@dataclass
class Card:
    id: str
    mechanism: str
    direction: str
    conditions: list[Condition] = field(default_factory=list)
    realizations: list[Realization] = field(default_factory=list)

    def validate(self, min_real: int = 2, max_real: int = 3) -> None:
        if not (min_real <= len(self.realizations) <= max_real):
            raise ValueError(f"card {self.id}: needs {min_real}-{max_real} realizations, got {len(self.realizations)}")
        if not self.conditions:
            raise ValueError(f"card {self.id}: needs at least one condition (where the effect should be stronger)")
        if len({r.expression for r in self.realizations}) < len(self.realizations):
            raise ValueError(f"card {self.id}: duplicate realizations")

    @classmethod
    def from_dict(cls, d: dict) -> "Card":
        c = cls(id=str(d["id"]), mechanism=d["mechanism"], direction=d.get("direction", ""),
                conditions=[Condition(**x) for x in d.get("conditions", [])],
                realizations=[Realization(**x) for x in d.get("realizations", [])])
        c.validate()
        return c


def parse_cards(text: str) -> list[Card]:
    """Cards from an LLM reply: a JSON object {"cards": [...]} anywhere in the text. Invalid cards are skipped
    and reported in the returned list's ``errors`` attribute."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    out, errors = [], []
    for d in json.loads(m.group(0)).get("cards", []):
        try:
            out.append(Card.from_dict(d))
        except (KeyError, TypeError, ValueError) as e:
            errors.append(f"{d.get('id', '?')}: {e}")
    out = _CardList(out)
    out.errors = errors
    return out


class _CardList(list):
    errors: list[str]

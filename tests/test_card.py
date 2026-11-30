import json

import pytest

from hypo.card import Card, parse_cards

CARD = {"id": "H1", "mechanism": "Retail investors over-react to overnight news.", "direction": "small overnight gaps",
        "conditions": [{"split": "liquidity", "stronger_in": "low"}],
        "realizations": [{"name": "A", "expression": "-ts_std(open / delay(close, 1) - 1, 20)"},
                         {"name": "B", "expression": "-ts_mean(abs(open / delay(close, 1) - 1), 60)"}]}


def test_valid_card():
    c = Card.from_dict(CARD)
    assert c.id == "H1" and len(c.realizations) == 2 and c.conditions[0].split == "liquidity"


def test_needs_two_realizations():
    bad = dict(CARD, realizations=CARD["realizations"][:1])
    with pytest.raises(ValueError):
        Card.from_dict(bad)


def test_unknown_split():
    bad = dict(CARD, conditions=[{"split": "sector", "stronger_in": "low"}])
    with pytest.raises(ValueError):
        Card.from_dict(bad)


def test_parse_reply_skips_invalid():
    reply = "notes...\n" + json.dumps({"cards": [CARD, dict(CARD, id="H2", conditions=[])]})
    cards = parse_cards(reply)
    assert [c.id for c in cards] == ["H1"] and len(cards.errors) == 1

"""The search loop: prompt -> cards -> blind review -> card-level evaluation -> per-card feedback.

A run is a folder:

    state.json            settings, accepted library (name -> expression, with its card), every card's result
    prompts/round_NN.txt  researcher prompt;  replies/round_NN.txt  researcher reply
    review/round_NN.txt   reviewer prompt;    review/round_NN_reply.txt  reviewer reply (one verdict per formula)
    results/round_NN.json card-level results

    python -m hypo init    --run runs/csi1000_1d --pool csi1000 --horizon 1d
    python -m hypo prompt  --run runs/csi1000_1d                 # writes prompts/round_NN.txt
    python -m hypo review  --run runs/csi1000_1d --file reply.txt   # parses the cards, writes review/round_NN.txt
    python -m hypo respond --run runs/csi1000_1d --review review_reply.txt   # evaluates, updates the library
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from . import diagnostics, prompts
from ._fagent import Basis, config, dsl, make_workspace
from .card import SPLITS, Card, parse_cards
from .evaluate import evaluate_card

CARDS_PER_ROUND = 6
def dsl_help() -> str:
    """FAgent's expression-language reference, with the board names that would reveal the market removed."""
    return dsl.reference().replace("10%, 20% for ChiNext / STAR", "10%, 20% on growth boards") + \
        "\nLimits: at most 40 nodes, depth 8."


# --------------------------------------------------------------------------- state
def load(run: Path) -> dict:
    return json.loads((run / "state.json").read_text())


def save(run: Path, st: dict) -> None:
    (run / "state.json").write_text(json.dumps(st, indent=1, default=float))


def workspace_and_basis(st: dict):
    hz = config.HORIZONS[st["horizon"]]
    ws = make_workspace(st["pool"], hz, cache=config.cache_dir(st["pool"], config.POOL_START[st["pool"]]))
    basis = Basis(ws)
    for expr in st["library"].values():                     # accepted factors join the regression in order
        basis.add(basis.residual(basis.zcol(expr["expression"])))
    return ws, basis


# --------------------------------------------------------------------------- feedback text
def feedback(st: dict, last: int = 2) -> str:
    if not st["rounds"]:
        return "This is round 1: no earlier results."
    lines = ["Results of earlier cards (residual IC per year Y1/Y2/Y3; conditions as single-factor IC in the low/high tercile):"]
    for rnd in st["rounds"][-last:]:
        for c in rnd["cards"]:
            lines.append(f"- {c['id']} [{c['verdict'].upper()}] {c.get('reason', '')} :: {c['mechanism'][:160]}")
            for r in c["realizations"]:
                if "error" in r:
                    lines.append(f"    {r['name']}: invalid ({r['error'][:80]})")
                    continue
                if r.get("review") == "MISMATCH":
                    lines.append(f"    {r['name']}: reviewer says the formula does not express the mechanism")
                    continue
                ic = "/".join(f"{v:+.4f}" for v in r["residual_ic"].values())
                cond = "; ".join(f"{k}: low {'/'.join(f'{v:+.3f}' for v in d['low'].values())} high "
                                 f"{'/'.join(f'{v:+.3f}' for v in d['high'].values())}"
                                 for k, d in r.get("conditional", {}).items())
                lines.append(f"    {r['name']}: residual IC {ic}{' consistent' if r['consistent'] else ''}"
                             f"{'; ' + cond if cond else ''}")
    lines.append("Most rejections come from a residual IC that is too small or changes sign: think about what the "
                 "standard 5-60 day price-volume features cannot represent (other time scales, event flags such as "
                 "limit hits, suspensions or listing age, market-relative behaviour, interactions), and use the measured "
                 "low/high tercile numbers to refine where a mechanism is stronger.")
    lib = st["library"]
    lines.append(f"Accepted so far: {len(lib)} factors from {len({v['card'] for v in lib.values()})} cards: "
                 + ", ".join(f"{k} ({v['card']})" for k, v in lib.items()))
    return "\n".join(lines)


# --------------------------------------------------------------------------- commands
def cmd_init(args) -> None:
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    st = {"pool": args.pool, "horizon": args.horizon, "library": {}, "rounds": [], "diagnostics": None}
    ws, basis = workspace_and_basis(st)
    st["diagnostics"] = diagnostics.table(basis)
    save(run, st)
    print(diagnostics.render(st["diagnostics"]))


def cmd_prompt(args) -> None:
    run = Path(args.run)
    st = load(run)
    n = len(st["rounds"]) + 1
    text = prompts.RESEARCHER.format(
        market=prompts.MARKET.format(n=1000 if st["pool"] == "csi1000" else 300,
                                      size="mid- and small-cap" if st["pool"] == "csi1000" else "large-cap"), k=CARDS_PER_ROUND,
        splits=sorted(SPLITS), diagnostics=diagnostics.render(st["diagnostics"]), feedback=feedback(st),
        dsl=dsl_help())
    p = run / "prompts" / f"round_{n:02d}.txt"
    p.parent.mkdir(exist_ok=True)
    p.write_text(text)
    print(p)


def cmd_review(args) -> None:
    run = Path(args.run)
    st = load(run)
    n = len(st["rounds"]) + 1
    reply = Path(args.file).read_text()
    (run / "replies").mkdir(exist_ok=True)
    (run / "replies" / f"round_{n:02d}.txt").write_text(reply)
    cards = parse_cards(reply)
    items = [(c, r) for c in cards for r in c.realizations]
    text = ("For each numbered formula below, follow the instructions; reply with one line per formula in the form\n"
            "\"<number>: MATCH\" or \"<number>: MISMATCH\" after your two-sentence description.\n\n" +
            "\n\n".join(f"[{i}] " + prompts.REVIEWER.format(expression=r.expression, mechanism=c.mechanism,
                                                             direction=c.direction)
                        for i, (c, r) in enumerate(items, 1)))
    (run / "review").mkdir(exist_ok=True)
    (run / "review" / f"round_{n:02d}.txt").write_text(text)
    print(f"{len(cards)} cards, {len(items)} formulas; invalid cards: {cards.errors}")
    print(run / "review" / f"round_{n:02d}.txt")


def cmd_respond(args) -> None:
    run = Path(args.run)
    st = load(run)
    n = len(st["rounds"]) + 1
    cards = parse_cards((run / "replies" / f"round_{n:02d}.txt").read_text())
    verdicts = {}
    if args.review:
        rv = Path(args.review).read_text()
        (run / "review" / f"round_{n:02d}_reply.txt").write_text(rv)
        verdicts = {int(a): b for a, b in re.findall(r"^\s*\[?(\d+)\]?\s*:\s*(MATCH|MISMATCH)\b", rv, flags=re.M)}
    ws, basis = workspace_and_basis(st)
    results, i = [], 0
    for c in cards:
        flags = {}
        for r in c.realizations:
            i += 1
            flags[r.name] = verdicts.get(i, "UNREVIEWED")
        kept = [r for r in c.realizations if flags[r.name] != "MISMATCH"]
        dropped = [r for r in c.realizations if flags[r.name] == "MISMATCH"]
        if len(kept) >= 2:
            res = evaluate_card(basis, Card(c.id, c.mechanism, c.direction, c.conditions, kept))
        else:
            res = {"id": c.id, "verdict": "rejected", "reason": "fewer than 2 realizations match the mechanism",
                   "realizations": []}
        res["realizations"] += [{"name": r.name, "expression": r.expression, "review": "MISMATCH"} for r in dropped]
        for r in res["realizations"]:
            r.setdefault("review", flags.get(r["name"], "UNREVIEWED"))
        res["mechanism"], res["direction"] = c.mechanism, c.direction
        res["conditions"] = [vars(x) for x in c.conditions]
        if res["verdict"] == "accepted":
            for name, resid in zip(res["accept"], res.pop("_residuals")):
                expr = next(r.expression for r in kept if r.name == name)
                key = re.sub(r"\W", "_", f"{c.id}_{name}").upper()
                st["library"][key] = {"expression": expr, "card": f"R{n}.{c.id}"}
                basis.add(resid)
        results.append(res)
    rnd = {"round": n, "cards": results, "accepted_cards": sum(r["verdict"] == "accepted" for r in results)}
    st["rounds"].append(rnd)
    (run / "results").mkdir(exist_ok=True)
    (run / "results" / f"round_{n:02d}.json").write_text(json.dumps(rnd, indent=1, default=float))
    save(run, st)
    for r in results:
        print(f"{r['id']}: {r['verdict']} {r.get('reason', '')} {r.get('accept', '')}")
    print(f"library: {len(st['library'])} factors")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m hypo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init"); a.add_argument("--run", required=True)
    a.add_argument("--pool", default="csi1000"); a.add_argument("--horizon", default="1d")
    a = sub.add_parser("prompt"); a.add_argument("--run", required=True)
    a = sub.add_parser("review"); a.add_argument("--run", required=True); a.add_argument("--file", required=True)
    a = sub.add_parser("respond"); a.add_argument("--run", required=True); a.add_argument("--review", default=None)
    args = ap.parse_args(argv)
    {"init": cmd_init, "prompt": cmd_prompt, "review": cmd_review, "respond": cmd_respond}[args.cmd](args)

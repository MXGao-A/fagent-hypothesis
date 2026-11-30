# fagent-hypothesis

Exploration repo, a follow-up to [FAgent](https://github.com/MXGao-A/FAgent). Question: can an LLM do factor research
the way a researcher does — state a falsifiable hypothesis, express it with operators, and let the data accept or
reject the *hypothesis* — instead of producing formulas whose hypothesis is decoration?

## Why

FAgent's LLM wrote "a hypothesis and three formulas" per direction, and a formula joined the library as soon as one
of the three passed the screen. Findings that motivate this repo:

- Screened against Alpha158's principal components, only 3-9 of the LLM's 49-185 accepted factors carry information
  Alpha158 does not have, but those few carry most of the gain (CSI 1000: +3 to +4 pp of annual excess return).
- The hypotheses were never tested, nobody checked that a formula expresses its hypothesis, and the feedback was
  per formula ("IC too low"), not per hypothesis ("holds in small caps, fails in 2020").
- The ideas came largely from the model's memory of published anomalies, which leaves room for look-ahead: a model
  trained after the test period may favour what it has read worked in it.

## Design

| Step | FAgent | Here |
|---|---|---|
| Proposal | hypothesis sentence + 3 formulas | **hypothesis card**: mechanism, direction, conditions where the effect should be stronger, 2-3 realizations |
| Test | each formula on its own (single-factor IC, correlation < 0.7) | the **card**: residual IC vs Alpha158 consistent across realizations, and the predicted conditional pattern holds |
| Alignment | none | **reviewer** (separate model call): describes each formula first, then compares it with the claim; mismatches are dropped |
| Feedback | per formula status | per card: which realizations held, which conditions held, per year |
| Grounding | model memory | unexplained-return diagnostics on 2019-2021 (descriptors vs the return Alpha158 cannot explain) |
| Leakage guards | prompt says data stops in 2021 | market described without its name, no later years mentioned |

## Protocol

- Screening and every decision: 2019-2021 only (as in FAgent).
- Comparisons with FAgent: test period 2022-01 to 2025-12, same LightGBM protocol (this period has been used many
  times; results are exploratory).
- **The clean period (2026-07 onwards) stays locked.** It is not used here.

## Status

- [x] hypothesis cards (`hypo/card.py`), card-level evaluation (`hypo/evaluate.py`), prompts (`hypo/prompts.py`)
- [x] search loop (`python -m hypo init|prompt|review|respond`), reviewer step, per-card feedback
- [x] unexplained-return diagnostics as prompt input (`hypo/diagnostics.py`)
- [ ] LLM call / cost estimate before any run; then CSI 1000 1d and 5d against FAgent's libraries

## Setup

Clone FAgent next to this repository (or set `FAGENT_PATH`); data and factor caches are FAgent's.

```bash
git clone https://github.com/MXGao-A/FAgent ../FAgent
python -m pytest -q tests
```

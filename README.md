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
- [x] CSI 1000 1d run (10 rounds) and its test-period comparison with FAgent
- [x] one realization per accepted card
- [ ] CSI 1000 5d; more rounds

## First run: CSI 1000, 1-day label

10 rounds x 6 cards, each round written by a fresh model instance with no memory of this project and reviewed by
another; 60 cards / 180 formulas (FAgent's LLM arm: 900 formulas).

- 6 cards accepted (10%), 15 factors: idiosyncratic volatility, proximity to the 180-250 day high, persistent
  overnight strength, persistent intraday weakness, closes below VWAP, frequency of limit-up closes.
- Rejections: 42 because no two realizations had a consistent residual IC, 11 because a predicted condition failed
  (the effect was real but stronger elsewhere than the card said), 1 for reviewer mismatches.
- The researcher learned from the feedback: rounds 1-2 accepted nothing; later cards moved to 120-250 day windows,
  which the 5-60 day standard features do not cover.

Test period 2022-01 .. 2025-12, LightGBM, mean ± std over seeds 42, 0, 1, 2, 3 (FAgent rows from FAgent's
`results/metrics.json`, same protocol and seeds):

| Library | Factors | Annual excess | Rank IC |
|---|---|---|---|
| Alpha158 | 158 | 13.9% ± 1.2% | 0.059 |
| **Alpha158 + hypothesis cards** | 173 | **14.7% ± 1.6%** | 0.063 |
| Alpha158 + hypothesis cards, one realization per card | 164 | 14.8% ± 0.8% | 0.062 |
| Alpha158 + FAgent LLM (original rule) | 293 | 15.3% ± 0.7% | 0.065 |
| Alpha158 + FAgent LLM (marginal) | 171 | 15.1% ± 1.2% | 0.062 |
| Alpha158 + FAgent LLM (marginal, strict) | 161 | 17.0% ± 0.9% | 0.063 |

Reading: the cards add about +0.8 pp over Alpha158 from a sixth of FAgent's candidates, but do not beat FAgent's
libraries, whose strict version was chosen from 900 candidates by a post-hoc filter. Accepted cards keep all their
consistent realizations, so the library holds near-duplicates (e.g. three idiosyncratic-volatility formulas); keeping
the best realization of each card (chosen on 2019-2021 residual IC) gives the same mean with half the seed spread. The
test period has been used many times; these numbers are exploratory.

## Setup

Clone FAgent next to this repository (or set `FAGENT_PATH`); data and factor caches are FAgent's.

```bash
git clone https://github.com/MXGao-A/FAgent ../FAgent
python -m pytest -q tests
```

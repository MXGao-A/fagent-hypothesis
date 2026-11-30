"""Prompts: the researcher who writes hypothesis cards, and the reviewer who checks formulas against hypotheses.

Two leakage guards, both on by default:
  * the market is described without its name ("an emerging equity market with daily price limits"), and no calendar
    year after the screening period is mentioned;
  * the reviewer must first describe what a formula measures and only then compare it with the claim, so the
    description is not anchored on the author's intent. It is a separate model call from the researcher.
"""

MARKET = ("an emerging-market equity universe of {n} {size} stocks with daily price limits of +-10%, "
          "T+1 settlement and a large share of retail trading")

RESEARCHER = """You are a quantitative researcher. Universe: {market}. Daily bars only: open, high, low, close,
volume, vwap, dollar_volume, returns and a few flags and market series (see the language reference).
A gradient-boosted model already uses 158 standard price-volume features (momentum, reversal, volatility, volume
ratios, price position, correlations of price and volume over 5-60 days). Your factor must add information BEYOND
them: it is tested on the part of the factor those features cannot reproduce.

Write {k} hypothesis cards. Each card:
- mechanism: who makes which mistake or bears which risk, and why prices should later correct (2-3 sentences);
- direction: which stocks should outperform;
- conditions: 1-2 places where the effect should be STRONGER, each as {{"split": one of {splits},
  "stronger_in": "low" or "high"}}. Choose them from the mechanism (e.g. a retail over-reaction should be stronger
  in low-liquidity stocks), not from memory of past results;
- realizations: 2-3 formulas in the expression language below that express the SAME mechanism in DIFFERENT ways
  (different fields or time scales), each with one sentence "how".

{diagnostics}
{feedback}
Expression language:
{dsl}

Reply with one JSON object: {{"cards": [{{"id": "H1", "mechanism": "...", "direction": "...",
"conditions": [{{"split": "...", "stronger_in": "..."}}], "realizations": [{{"name": "...", "expression": "...",
"how": "..."}}]}}]}}"""

REVIEWER = """Here is a formula in a time-series expression language over daily stock data:

    {expression}

In two sentences: what does it measure, and which stocks get the highest values? Do not guess the author's intent.
Then, on a new line, answer "MATCH" or "MISMATCH": does that description agree with this claim:
"{mechanism} Stocks that should outperform: {direction}" """

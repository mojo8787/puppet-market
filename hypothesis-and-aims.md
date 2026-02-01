# Hypothesis, Aims & Expectations

## 1. Hypothesis (what we’re testing)

**Core idea (narrative):**  
Price moves behave as if a small number of latent “players” take turns pulling the strings. The chart is the puppet; we want to see who’s pulling and where the figure goes next.

**Testable form:**

- **H1:** Price dynamics can be usefully described by a **small number of regimes** (e.g. 2–4) that switch over time.
- **H2:** At each time, one regime is **dominant** enough that we can assign a “who’s in control” label with better-than-random accuracy.
- **H3:** Knowing the **current regime** improves **next-step forecasts** (direction, magnitude, or range) over a naive or single-model baseline.

If H1–H3 hold, the “puppet + few players” story is a **useful lens** (not proof of real people). If they don’t, we refine or drop the story.

---

## 2. The four players (names & character traits)

We define **four latent players** as archetypes. Each is a regime: when that player is “in control,” price tends to behave in a characteristic way. Names and traits are fixed so we can test whether the data supports these roles.

| Player | Name | Character traits (when in control) | Typical “decision” / next-shape |
|--------|------|-----------------------------------|----------------------------------|
| **A** | **Trend Pusher** | Keeps pushing the same direction; consecutive bars in one direction; momentum persists. | “Push up/down continuation.” |
| **B** | **Mean Reverter** | Pulls price back toward a moving anchor (e.g. MA, VWAP); reversals after extremes; fade the move. | “Reject highs/lows; snapback to anchor.” |
| **C** | **Volatility Spiker** | Sudden jumps; wide candles; gaps; high realized vol; often follow-through or sharp snapback. | “Expand volatility; breakout or whipsaw.” |
| **D** | **Range Keeper** | Pins price inside a band; rejects breakouts; narrow range; mean-reverting within the band. | “Compress / pin range; no breakout.” |

**How we use them in the hypothesis**

- **H1/H2:** The 2–4 regimes we detect should be **interpretable** as (subsets of) these four: we label states/clusters by which player they resemble.
- **H3:** Each player implies a different **next-step** behavior; the gating/regime model chooses which player is dominant, and we forecast “where the figure goes next” from that.
- **Validation:** We check that when we assign “Player A in control,” the ensuing bars actually look more like Trend Pusher behavior (e.g. continuation) than random; same for B, C, D.

**Optional aliases** (same four, different naming): Puppet Master A–D, or Latent Actor A–D. The traits above define who they are; the names are for narrative and visualization.

---

## 3. Aims (what we’re trying to do)

| # | Aim | One-line |
|---|-----|----------|
| 1 | **Regime detection** | Identify 2–4 distinct “modes” of market behavior (e.g. trend, mean-revert, volatility spike, range) from data. |
| 2 | **Attribution over time** | At each bar, estimate which regime is dominant (“who’s pulling the strings”). |
| 3 | **Forecast where it goes next** | Predict next move (direction and/or size) using regime + features, not just raw price. |
| 4 | **Visualize the story** | Show price + regime (colored bands) + regime weights so the “puppet and strings” are visible. |
| 5 | **Validate, not assume** | Test whether regime-based forecasting actually beats baselines and survives sanity checks. |

---

## 4. Questions (clear and straightforward)

**Conceptual**

- Q1: Can we split market behavior into 2–4 interpretable regimes (e.g. Trend Pusher, Mean Reverter, Volatility Spiker, Range Keeper)?
- Q2: Does “who’s in control” change in a way we can detect (e.g. change-points, HMM states, or MoE gates)?
- Q3: Is the “puppet” metaphor just a narrative, or does it add **predictive value**?

**Empirical**

- Q4: How many regimes are justified by the data (2, 3, or 4)? (e.g. via BIC, cross-validation, or stability checks.)
- Q5: Does a regime-aware model **out-of-sample** beat (a) last value / random walk, (b) a single model with no regimes?
- Q6: If we **shuffle time**, do regime labels and weights become meaningless? (Placebo test.)

**Practical**

- Q7: Which **market** and **timeframe** are we using? (e.g. gold 1h, S&P 5m.)
- Q8: What **data** do we have? (OHLC only, or volume, order book, etc.)
- Q9: What exactly are we **predicting**? (e.g. sign of next return, next return size, next bar range.)

---

## 5. What we’re expecting (success vs. failure)

### If the hypothesis is **supported**

- **Regimes:** 2–4 states/clusters are stable and interpretable (e.g. “trend up”, “mean revert”, “vol spike”, “range”).
- **Attribution:** We get a sensible “who’s in control” over time (e.g. gating weights or state probabilities that aren’t random).
- **Forecasts:** Regime-aware model has better **direction accuracy** and/or **lower MAE/RMSE** (or better quantile score) than baseline, **out-of-sample**.
- **Placebo:** Shuffling time breaks the signal (weights/regimes look random).
- **Visual:** The “puppet + 4 strings” chart tells a coherent story: regimes align with visible chart phases.

### If the hypothesis is **not supported**

- Regimes are unstable (e.g. change a lot with seed or sample).
- Regime-aware model **does not** beat baseline out-of-sample.
- Placebo test **fails**: shuffled data still “finds” regimes (suggesting overfitting / storytelling).
- We then **refine**: try different K, features, or markets—or conclude the metaphor doesn’t add value for this data.

### What we are **not** claiming

- We are **not** identifying real individuals or proving “manipulation.”
- We are **not** guaranteeing profitable trading; we’re testing whether a regime/puppet view **helps prediction**.
- We **are** treating “players” as **latent, hypothetical** drivers—useful only if they improve forecasts and pass checks.

---

## 6. Next step: lock the setup

To implement and test this, we need three choices written down:

1. **Market & timeframe** (e.g. Gold 1h, S&P 500 5m).
2. **Data** (OHLC only vs. OHLC + volume, etc.).
3. **Target** (e.g. “sign of next 1-bar return” or “next 1-bar return” or “next bar range”).

Once those are set, we can define the exact feature set, model (e.g. MoE or HMM), and evaluation metrics (direction accuracy, MAE, calibration, placebo).

---

## 7. Simulation (sanity check)

A **synthetic** run exists to test the pipeline with *known* players:

- **Script:** `simulate_puppet_market.py`
- **What it does:** Generates price from 4 Markov-switching regimes (A–D) with the character traits in §2, then recovers regimes via rolling features + K-means and compares to ground truth.
- **How to run:**  
  `python -m venv .venv && source .venv/bin/activate` (or `.venv\Scripts\activate` on Windows), then  
  `pip install -r requirements.txt && python simulate_puppet_market.py`
- **Output:** Console metrics (regime recovery accuracy, MAE of next-return forecast) and `simulation_output.png` (price, returns by regime, true vs recovered state).

**Animation (4 players + puppet):**

- **Script:** `animate_puppet_market.py`
- **What it does:** Builds the same synthetic market, then renders a **GIF** that shows the 4 players (cards at top: Trend Pusher, Mean Reverter, Vol Spiker, Range Keeper) and the price line (the puppet) growing over time. At each moment the **active player** is highlighted and a **“string”** (thick vertical line in that player’s color) runs from the top of the chart down to the current price — so you see who’s pulling and where the figure is.
- **Run:** `python animate_puppet_market.py` (after `pip install -r requirements.txt`; needs Pillow for GIF).
- **Output:** `puppet_market_animation.gif` — use it to explain or present the “4 players, 1 market” idea.

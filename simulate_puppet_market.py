#!/usr/bin/env python3
"""
Simulation: puppet market with 4 latent players.

We *define* the true regimes (A–D) and generate price from them.
Then we try to recover "who's in control" and test if regime-aware
forecasting beats a naive baseline. This checks H1–H3 in a controlled setting.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# --- 1) Configuration ---
np.random.seed(42)
N_BARS = 2000
PLAYERS = ["A_TrendPusher", "B_MeanReverter", "C_VolSpiker", "D_RangeKeeper"]
N_PLAYERS = 4

# Markov: who takes over next? (rows = current state, cols = next state)
# Slightly sticky so regimes persist for a few bars.
P_TRANSITION = np.array([
    [0.85, 0.05, 0.05, 0.05],  # A stays A often
    [0.05, 0.85, 0.05, 0.05],  # B stays B
    [0.05, 0.05, 0.85, 0.05],  # C stays C
    [0.05, 0.05, 0.05, 0.85],  # D stays D
])

# --- 2) Player character (return distribution when in control) ---
# Each row: (mean_return_per_bar, vol_per_bar, autocorr_with_prev_return)
# Trend Pusher: positive autocorr (momentum), small drift
# Mean Reverter: negative autocorr (fade)
# Vol Spiker: high vol, zero mean
# Range Keeper: low vol, negative autocorr
PLAYER_PARAMS = np.array([
    [0.0002, 0.004,  0.25],   # A: Trend Pusher (slight drift, momentum)
    [0.0,    0.003, -0.30],   # B: Mean Reverter (revert)
    [0.0,    0.012,  0.0],    # C: Vol Spiker (high vol)
    [0.0,    0.0015,-0.20],   # D: Range Keeper (tight, revert)
])


def simulate_state_sequence(n_bars: int, p_trans: np.ndarray) -> np.ndarray:
    """Generate sequence of regime indices 0..K-1 from Markov chain."""
    states = np.zeros(n_bars, dtype=int)
    states[0] = np.random.randint(0, N_PLAYERS)
    for t in range(1, n_bars):
        states[t] = np.random.choice(N_PLAYERS, p=p_trans[states[t - 1]])
    return states


def simulate_returns(states: np.ndarray, params: np.ndarray, n_bars: int) -> np.ndarray:
    """Generate returns with regime-conditional mean, vol, and autocorrelation."""
    returns = np.zeros(n_bars)
    returns[0] = np.random.normal(params[states[0], 0], params[states[0], 1])
    for t in range(1, n_bars):
        k = states[t]
        mu, sigma, rho = params[k, 0], params[k, 1], params[k, 2]
        # AR(1)-like: E[r_t] = mu + rho * r_{t-1}, then add noise
        mean_t = mu + rho * returns[t - 1]
        # Scale noise so unconditional vol is ~ sigma (approx)
        noise_vol = sigma * np.sqrt(1 - rho**2) if abs(rho) < 1 else sigma * 0.5
        returns[t] = mean_t + np.random.normal(0, noise_vol)
    return returns


def returns_to_price(returns: np.ndarray, p0: float = 100.0) -> np.ndarray:
    """Convert log-return series to price (multiplicative)."""
    return p0 * np.exp(np.cumsum(returns))


def build_features(returns: np.ndarray, window: int = 20) -> np.ndarray:
    """Rolling features: mean return, vol, autocorr (lag 1)."""
    n = len(returns)
    feat = np.full((n, 3), np.nan)
    for t in range(window, n):
        r = returns[t - window : t]
        feat[t, 0] = np.mean(r)
        feat[t, 1] = np.std(r)
        if np.std(r) > 1e-10:
            feat[t, 2] = np.corrcoef(r[:-1], r[1:])[0, 1]
        else:
            feat[t, 2] = 0
    return feat


def recover_regimes(features: np.ndarray, n_clusters: int = 4) -> np.ndarray:
    """Cluster rolling features into K regimes (no HMM, just K-means)."""
    valid = ~np.any(np.isnan(features), axis=1)
    X = features[valid].copy()
    X = np.nan_to_num(X, nan=0.0)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(Xs)
    # Map back to full length
    out = np.full(features.shape[0], -1, dtype=int)
    out[valid] = labels
    return out


def regime_accuracy(true_states: np.ndarray, recovered: np.ndarray) -> float:
    """Fraction of bars where recovered regime matches true (up to permutation)."""
    valid = (recovered >= 0) & (true_states >= 0)
    if valid.sum() == 0:
        return 0.0
    t, r = true_states[valid], recovered[valid]
    K = max(t.max() + 1, r.max() + 1)
    # Hungarian: find best permutation of recovered labels to match true
    from scipy.optimize import linear_sum_assignment
    cost = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            cost[i, j] = np.sum((t == i) & (r != j)) + np.sum((t != i) & (r == j))
    row_ind, col_ind = linear_sum_assignment(cost)
    perm = np.full(K, -1)
    for i, j in zip(row_ind, col_ind):
        perm[j] = i
    r_mapped = np.where(r >= 0, perm[np.minimum(r, K - 1)], -1)
    return np.mean(t == r_mapped)


def main():
    print("Simulating puppet market (4 players, Markov switching)...")
    states = simulate_state_sequence(N_BARS, P_TRANSITION)
    returns = simulate_returns(states, PLAYER_PARAMS, N_BARS)
    price = returns_to_price(returns)

    df = pd.DataFrame({
        "price": price,
        "return": returns,
        "state": states,
    }, index=pd.RangeIndex(N_BARS))

    # Rolling features and regime recovery
    window = 24
    feat = build_features(returns, window=window)
    df["feat_mean"], df["feat_vol"], df["feat_autocorr"] = feat[:, 0], feat[:, 1], feat[:, 2]
    recovered = recover_regimes(feat, n_clusters=N_PLAYERS)
    df["recovered_state"] = recovered

    acc = regime_accuracy(states, recovered)
    print(f"Regime recovery accuracy (best permutation): {acc:.2%}")

    # Naive vs regime-aware next-return forecast (use true state as oracle for "ideal")
    # Baseline: predict 0. Regime-aware: predict regime-conditional mean (from same bar's state).
    df["pred_naive"] = 0.0
    df["pred_regime"] = 0.0
    for k in range(N_PLAYERS):
        mask = df["state"] == k
        df.loc[mask, "pred_regime"] = PLAYER_PARAMS[k, 0]  # regime mean
    # Shift so we're predicting *next* return
    df["next_return"] = df["return"].shift(-1)
    valid = df["next_return"].notna() & (df["recovered_state"] >= 0)
    mae_naive = np.abs(df.loc[valid, "next_return"] - df.loc[valid, "pred_naive"]).mean()
    mae_regime = np.abs(df.loc[valid, "next_return"] - df.loc[valid, "pred_regime"]).mean()
    print(f"MAE next-return forecast — naive: {mae_naive:.6f}, regime (true state): {mae_regime:.6f}")

    # Plot: price + true regime bands + recovered (optional)
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1]})

    ax = axes[0]
    ax.plot(df.index, df["price"], color="black", linewidth=0.8, label="Price (puppet)")
    # True regime background
    colors = ["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c"]
    for k in range(N_PLAYERS):
        mask = df["state"] == k
        for start, end in _runs(mask):
            ax.axvspan(start, end, alpha=0.25, color=colors[k])
    ax.set_ylabel("Price")
    ax.legend(loc="upper left")
    ax.set_title("Puppet market simulation — colored by true regime (A=blue, B=orange, C=red, D=green)")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for k in range(N_PLAYERS):
        mask = df["state"] == k
        ax.scatter(df.index[mask], df["return"].values[mask], s=4, alpha=0.6, c=colors[k], label=PLAYERS[k])
    ax.axhline(0, color="gray", linestyle="--")
    ax.set_ylabel("Return")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(df.index, df["state"], color="gray", alpha=0.7, label="True state")
    ax.plot(df.index, df["recovered_state"], alpha=0.7, linestyle="--", label="Recovered (K-means)")
    ax.set_ylabel("Regime")
    ax.set_xlabel("Bar")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylim(-0.5, N_PLAYERS - 0.5)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = "simulation_output.png"
    plt.savefig(out_path, dpi=120)
    print(f"Saved plot to {out_path}")
    plt.close()


def _runs(mask: np.ndarray) -> list:
    """Start/end indices of contiguous True runs."""
    pad = np.concatenate([[False], mask, [False]])
    diff = np.diff(pad.astype(int))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return list(zip(starts, ends))


if __name__ == "__main__":
    main()

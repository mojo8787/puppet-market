#!/usr/bin/env python3
"""
Animation: the 4 players and how they affect the market.

Shows the "puppet" (price) and who's pulling the string at each moment —
one playhead moving through time, active player highlighted, string to price.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch

# Reuse simulation logic (inline minimal version so we don't depend on sklearn here)
np.random.seed(42)
N_BARS = 450
N_PLAYERS = 4
PLAYER_NAMES = ["Trend Pusher", "Mean Reverter", "Vol Spiker", "Range Keeper"]
PLAYER_SHORT = ["A", "B", "C", "D"]
COLORS = ["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c"]

P_TRANSITION = np.array([
    [0.88, 0.04, 0.04, 0.04],
    [0.04, 0.88, 0.04, 0.04],
    [0.04, 0.04, 0.88, 0.04],
    [0.04, 0.04, 0.04, 0.88],
])
PLAYER_PARAMS = np.array([
    [0.0002, 0.004, 0.25],
    [0.0, 0.003, -0.30],
    [0.0, 0.012, 0.0],
    [0.0, 0.0015, -0.20],
])


def run_simulation():
    states = np.zeros(N_BARS, dtype=int)
    states[0] = np.random.randint(0, N_PLAYERS)
    for t in range(1, N_BARS):
        states[t] = np.random.choice(N_PLAYERS, p=P_TRANSITION[states[t - 1]])
    returns = np.zeros(N_BARS)
    returns[0] = np.random.normal(PLAYER_PARAMS[states[0], 0], PLAYER_PARAMS[states[0], 1])
    for t in range(1, N_BARS):
        k = states[t]
        mu, sigma, rho = PLAYER_PARAMS[k, 0], PLAYER_PARAMS[k, 1], PLAYER_PARAMS[k, 2]
        mean_t = mu + rho * returns[t - 1]
        noise_vol = sigma * np.sqrt(1 - rho**2) if abs(rho) < 1 else sigma * 0.5
        returns[t] = mean_t + np.random.normal(0, noise_vol)
    price = 100.0 * np.exp(np.cumsum(returns))
    return price, states, returns


def main():
    print("Generating simulation data...")
    price, states, returns = run_simulation()
    y_min, y_max = price.min() * 0.98, price.max() * 1.02

    # Animation: show up to frame 't', highlight active player, draw "string" to price
    n_frames = 120
    step = max(1, (N_BARS - 80) // n_frames)
    t_values = list(range(80, min(80 + n_frames * step, N_BARS), step))[:n_frames]
    if t_values[-1] != N_BARS - 1:
        t_values.append(N_BARS - 1)

    fig = plt.figure(figsize=(12, 7))
    # Top: 4 player cards
    ax_players = fig.add_axes([0.08, 0.72, 0.84, 0.22])
    ax_players.set_xlim(0, 4)
    ax_players.set_ylim(0, 1.5)
    ax_players.axis("off")

    # Player boxes (drawn once, we'll update fill/alpha)
    boxes = []
    for i in range(4):
        bx = FancyBboxPatch((i + 0.1, 0.2), 0.8, 1.0, boxstyle="round,pad=0.02",
                            facecolor=COLORS[i], edgecolor="black", linewidth=1.5, alpha=0.4)
        ax_players.add_patch(bx)
        boxes.append(bx)
        ax_players.text(i + 0.5, 0.95, PLAYER_SHORT[i], ha="center", fontsize=14, fontweight="bold")
        ax_players.text(i + 0.5, 0.65, PLAYER_NAMES[i], ha="center", fontsize=9)
        # "Now pulling" could be updated per frame; for now the highlighted box shows who's on

    # Bottom: price chart
    ax_price = fig.add_axes([0.08, 0.06, 0.84, 0.62])
    ax_price.set_xlim(0, N_BARS)
    ax_price.set_ylim(y_min, y_max)
    ax_price.set_ylabel("Price (the puppet)")
    ax_price.set_xlabel("Time")
    ax_price.grid(True, alpha=0.3)
    ax_price.set_title("Who's pulling the string? — 4 players, 1 market")

    # Elements we'll update each frame
    line_price = ax_price.plot([], [], color="black", linewidth=1.2, zorder=2)[0]
    playhead = ax_price.axvline(0, color="gray", linestyle="--", alpha=0.7)
    string_line = ax_price.plot([], [], linewidth=5, alpha=0.85, zorder=1)[0]
    dot_now = ax_price.scatter([], [], s=100, zorder=3, edgecolors="black", linewidths=2)

    def init():
        line_price.set_data([], [])
        string_line.set_data([], [])
        dot_now.set_offsets(np.empty((0, 2)))
        return [line_price, string_line, dot_now]

    def update(frame_idx):
        t = t_values[min(frame_idx, len(t_values) - 1)]
        start = max(0, t - 220)
        x_vis = np.arange(start, t + 1)
        p_vis = price[start : t + 1]

        line_price.set_data(x_vis, p_vis)
        playhead.set_xdata([t, t])

        k_active = int(states[t])
        string_line.set_data([t, t], [y_max, price[t]])
        string_line.set_color(COLORS[k_active])

        dot_now.set_offsets([[t, price[t]]])
        dot_now.set_facecolors([COLORS[k_active]])

        for i, bx in enumerate(boxes):
            if i == k_active:
                bx.set_alpha(0.95)
                bx.set_facecolor(COLORS[i])
                bx.set_linewidth(2.5)
            else:
                bx.set_alpha(0.35)
                bx.set_facecolor("lightgray")
                bx.set_linewidth(1)

        return [line_price, string_line, dot_now, playhead] + boxes

    anim = FuncAnimation(
        fig, update, init_func=init, frames=len(t_values), interval=80, blit=False
    )

    out_path = "puppet_market_animation.gif"
    print(f"Rendering GIF ({len(t_values)} frames)...")
    writer = PillowWriter(fps=12)
    anim.save(out_path, writer=writer, dpi=100)
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

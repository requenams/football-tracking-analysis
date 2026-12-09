"""Run every analysis on Metrica sample games 1 and 2 and save tables and figures."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import Pitch

sys.path.insert(0, str(Path(__file__).parent / "src"))
from load import FPS, load_game  # noqa: E402
from marking import assign_pairs, marking_report, pair_stability  # noqa: E402
from physical import physical_report  # noqa: E402
from pressure import pressure_on_passes, pressure_summary  # noqa: E402

OUT = Path(__file__).parent / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

COLORS = {"home": "#257de0", "away": "#f47230"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def completion_by_distance(passes):
    bands = [0, 2, 3, 5, 8, 40]
    labels = ["0-2 m", "2-3 m", "3-5 m", "5-8 m", "8 m +"]
    passes = passes.assign(band=pd.cut(passes.nearest_defender_m, bands, labels=labels))
    tab = passes.groupby("band", observed=True).completed.agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.arange(len(tab))
    p, n = tab["mean"].values, tab["size"].values
    # 95% Wilson interval for each band
    z = 1.96
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    ax.errorbar(x, centre * 100, yerr=half * 100, fmt="none", ecolor=MUTED, elinewidth=1, capsize=3)
    ax.plot(x, p * 100, color=COLORS["home"], lw=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=2, zorder=3)
    for i in x:
        ax.text(i, (centre[i] + half[i]) * 100 + 0.5, f"{p[i]:.0%}", ha="center", va="bottom",
                fontsize=9, color=TEXT)
    ax.set_xticks(x, [f"{b}\nn={k}" for b, k in zip(tab.index.astype(str), n)])
    ax.set_ylim(75, 95)
    ax.set_ylabel("Pass completion (%)")
    ax.set_xlabel("Distance from passer to nearest defender (bars: 95% interval)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "completion_by_pressure.png", dpi=160)
    plt.close(fig)
    return tab


def marking_scatter(teams):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for _, r in teams.iterrows():
        ax.scatter(r.pair_stability, r.follow_score, s=90, color=COLORS[r.defending_team],
                   edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"Game {r.game}, {r.defending_team}", (r.pair_stability, r.follow_score),
                    xytext=(8, -3), textcoords="offset points", fontsize=9, color=TEXT)
    control = teams.control_follow_score.mean()
    ax.axhline(control, color=MUTED, linestyle="--", linewidth=1)
    ax.text(teams.pair_stability.min() - 0.02, control + 0.02,
            "control: random attacker", fontsize=8, color=MUTED)
    ax.set_xlabel("Pair stability (share of time with the same man)")
    ax.set_ylabel("Follow score (copies his man's runs)")
    ax.set_xlim(teams.pair_stability.min() - 0.04, teams.pair_stability.max() + 0.08)
    ax.set_ylim(-0.3, 1.0)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=8, label=t)
               for t, c in COLORS.items()]
    ax.legend(handles=handles, title="Defending team", frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "marking_index.png", dpi=160)
    plt.close(fig)


def marking_example(df, defending_team, game):
    """One moment of a long opponent possession, with each defender linked to his man."""
    attacking_team = "away" if defending_team == "home" else "home"
    pairs = assign_pairs(df, defending_team)
    stab = pair_stability(pairs)
    spell_len = pairs.groupby("spell").row.nunique()
    long_spells = spell_len[spell_len >= 60].index
    best = stab[stab.spell.isin(long_spells)].groupby("spell").stability.mean().idxmax()
    rows = pairs[pairs.spell == best].row.unique()
    row = rows[len(rows) // 2]
    snap = pairs[pairs.row == row]
    trail = slice(max(row - 3 * FPS, 0), row + 1)

    pitch = Pitch(pitch_type="skillcorner", pitch_length=105, pitch_width=68,
                  line_color="#9c9c9c", linewidth=1)
    fig, ax = pitch.draw(figsize=(8, 5.4))
    for d, a in zip(snap.defender, snap.attacker):
        pitch.lines(df[f"{d}_x"].iloc[row], df[f"{d}_y"].iloc[row],
                    df[f"{a}_x"].iloc[row], df[f"{a}_y"].iloc[row],
                    ax=ax, color=MUTED, lw=1, linestyle="--", zorder=2)
    for team, who in ((defending_team, snap.defender), (attacking_team, snap.attacker)):
        for p in who:
            ax.plot(df[f"{p}_x"].iloc[trail], df[f"{p}_y"].iloc[trail],
                    color=COLORS[team], lw=1.5, alpha=0.5, zorder=3)
            pitch.scatter(df[f"{p}_x"].iloc[row], df[f"{p}_y"].iloc[row], ax=ax, s=110,
                          color=COLORS[team], edgecolors="white", linewidth=2, zorder=4)
    pitch.scatter(df.ball_x.iloc[row], df.ball_y.iloc[row], ax=ax, s=18, color=TEXT, zorder=5)
    minute = df.time.iloc[row] / 60
    ax.set_title(f"Game {game}: {defending_team} defending (blue), {attacking_team} in possession, "
                 f"min {minute:.0f}\nlines show each defender's matched opponent, tails show the last 3 s",
                 fontsize=10, color=TEXT)
    fig.savefig(FIG / "marking_example.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    phys, passes, teams, defenders = [], [], [], []
    games = {}
    for game in (1, 2):
        df, events = load_game(game)
        games[game] = df
        phys.append(physical_report(df, game))
        passes.append(pressure_on_passes(df, events, game))
        t, p = marking_report(df, game)
        teams.append(t)
        defenders.append(p)

    phys = pd.concat(phys)
    passes = pd.concat(passes)
    teams = pd.concat(teams)
    defenders = pd.concat(defenders)

    phys.to_csv(OUT / "physical_report.csv", index=False)
    passes.to_csv(OUT / "passes_with_pressure.csv", index=False)
    pressure_summary(passes).to_csv(OUT / "pressure_summary.csv", index=False)
    teams.to_csv(OUT / "marking_teams.csv", index=False)
    defenders.to_csv(OUT / "marking_players.csv", index=False)

    tab = completion_by_distance(passes)
    marking_scatter(teams)
    top = teams.sort_values("pair_stability").iloc[-1]
    marking_example(games[top.game], top.defending_team, top.game)

    pd.set_option("display.width", 200)
    print(pressure_summary(passes).to_string(index=False))
    print(tab.round(3).to_string())
    print(teams.to_string(index=False))


if __name__ == "__main__":
    main()

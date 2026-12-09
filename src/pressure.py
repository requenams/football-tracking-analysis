"""Pressure on the passer, measured from tracking data at the moment of each pass."""
import numpy as np
import pandas as pd

from load import players

PRESSURE_DISTANCE = 3.0  # m, nearest defender within this distance means pressure


def pass_attempts(events):
    """Open play passes, completed or intercepted."""
    done = events[(events.type == "PASS") & ~events.subtype.fillna("").str.contains("GOAL KICK")]
    lost = events[(events.type == "BALL LOST")
                  & events.subtype.fillna("").str.contains("INTERCEPTION")
                  & ~events.subtype.fillna("").str.contains("GOAL KICK")]
    out = pd.concat([done.assign(completed=True), lost.assign(completed=False)])
    return out.sort_values("start_frame")


def attacking_x(x, team):
    """x in the direction the team attacks (home attacks positive x)."""
    return x if team == "home" else -x


def third(ax):
    if ax < -17.5:
        return "own third"
    if ax > 17.5:
        return "final third"
    return "middle third"


def pressure_on_passes(df, events, game):
    rows = []
    for _, e in pass_attempts(events).iterrows():
        frame = e.start_frame
        if frame not in df.index:
            continue
        row = df.loc[frame]
        passer = f"{e.team}_{e['from']}"
        px, py = row.get(f"{passer}_x"), row.get(f"{passer}_y")
        if pd.isna(px):
            continue
        opp = "away" if e.team == "home" else "home"
        best, closing = np.inf, np.nan
        n_close = 0
        for d in players(df, opp):
            dx, dy = px - row[f"{d}_x"], py - row[f"{d}_y"]
            dist = np.hypot(dx, dy)
            if np.isnan(dist):
                continue
            n_close += dist < 10
            if dist < best:
                best = dist
                # speed of the defender towards the passer
                closing = (row[f"{d}_vx"] * dx + row[f"{d}_vy"] * dy) / max(dist, 0.1)
        ax = attacking_x(px, e.team)
        rows.append({
            "game": game, "team": e.team, "frame": frame, "passer": e["from"],
            "completed": e.completed, "x_att": ax, "third": third(ax),
            "nearest_defender_m": best, "closing_speed": closing,
            "defenders_within_10m": n_close,
            "under_pressure": best < PRESSURE_DISTANCE,
        })
    return pd.DataFrame(rows)


def pressure_summary(passes):
    """How often each team was pressed, and how it affected pass completion."""
    g = passes.groupby(["game", "team"])
    summary = pd.DataFrame({
        "passes": g.size(),
        "share_under_pressure": g.under_pressure.mean().round(3),
        "completion_pressed": passes[passes.under_pressure].groupby(["game", "team"]).completed.mean().round(3),
        "completion_free": passes[~passes.under_pressure].groupby(["game", "team"]).completed.mean().round(3),
    })
    by_third = (passes.pivot_table(index=["game", "team"], columns="third",
                                   values="under_pressure", aggfunc="mean").round(3))
    by_third.columns = [f"pressed_{c.replace(' ', '_')}" for c in by_third.columns]
    return summary.join(by_third).reset_index()

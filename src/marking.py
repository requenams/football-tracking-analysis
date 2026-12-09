"""How much does a team defend man to man?

For every sampled frame where a team is defending, outfield defenders are
matched one to one with outfield attackers by minimising the total distance
(Hungarian algorithm). Two things are then measured inside each opponent
possession:

* pair stability: how often each defender stays matched with the same
  attacker. Man markers keep their man; zonal defenders hand runners over.
* follow score: when an attacker runs, how closely his usual marker copies
  the run (cosine similarity of their velocity vectors).

Both numbers are descriptive. A compact zonal block can also look stable
when the opponent barely moves, which is why the follow score only uses
frames where the attacker is running.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from load import FPS, goalkeeper, players

SAMPLE_EVERY = 5                 # frames, so 5 Hz
MIN_SPELL_SECONDS = 8            # ignore very short possessions
RUN_SPEED = 4.0                  # m/s, attacker's own run (relative to his team)


def possession_spells(df, attacking_team):
    """Contiguous frame ranges where attacking_team has the ball in play."""
    has_ball = (df.possession == attacking_team).values
    edges = np.diff(np.concatenate([[0], has_ball.astype(int), [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    min_len = MIN_SPELL_SECONDS * FPS
    return [(s, e) for s, e in zip(starts, ends) if e - s >= min_len]


def _outfield(df, team):
    gk = goalkeeper(df, team)
    return [p for p in players(df, team) if p != gk]


def assign_pairs(df, defending_team):
    """One row per sampled frame and defender with his matched attacker."""
    attacking_team = "away" if defending_team == "home" else "home"
    defs, atts = _outfield(df, defending_team), _outfield(df, attacking_team)
    dx = df[[f"{p}_x" for p in defs]].values
    dy = df[[f"{p}_y" for p in defs]].values
    ax = df[[f"{p}_x" for p in atts]].values
    ay = df[[f"{p}_y" for p in atts]].values
    rows = []
    for spell_id, (s, e) in enumerate(possession_spells(df, attacking_team)):
        for i in range(s, e, SAMPLE_EVERY):
            d_on = ~np.isnan(dx[i])
            a_on = ~np.isnan(ax[i])
            if d_on.sum() < 5 or a_on.sum() < 5:
                continue
            cost = np.hypot(dx[i, d_on][:, None] - ax[i, a_on][None, :],
                            dy[i, d_on][:, None] - ay[i, a_on][None, :])
            r, c = linear_sum_assignment(cost)
            d_idx, a_idx = np.where(d_on)[0][r], np.where(a_on)[0][c]
            for di, ai, dist in zip(d_idx, a_idx, cost[r, c]):
                rows.append((spell_id, i, defs[di], atts[ai], dist))
    return pd.DataFrame(rows, columns=["spell", "row", "defender", "attacker", "distance"])


def pair_stability(pairs):
    """Share of frames each defender spends with his most common attacker, per spell."""
    counts = pairs.groupby(["spell", "defender", "attacker"]).size()
    top = counts.groupby(level=[0, 1]).max()
    total = counts.groupby(level=[0, 1]).sum()
    return (top / total).rename("stability").reset_index()


def _team_velocity(df, team):
    outfield = _outfield(df, team)
    vx = df[[f"{p}_vx" for p in outfield]].mean(axis=1).values
    vy = df[[f"{p}_vy" for p in outfield]].mean(axis=1).values
    return vx, vy


def follow_score(df, pairs, defending_team):
    """How closely a defender copies the runs of his usual man.

    Both velocities are taken relative to their own team's average velocity,
    so the whole block shifting across the pitch does not count as following.
    Only frames where the attacker's own movement (relative to his team)
    is faster than RUN_SPEED are used.
    """
    attacking_team = "away" if defending_team == "home" else "home"
    tvx_d, tvy_d = _team_velocity(df, defending_team)
    tvx_a, tvy_a = _team_velocity(df, attacking_team)
    usual = (pairs.groupby(["spell", "defender"]).attacker
             .agg(lambda s: s.value_counts().index[0]).rename("usual_attacker"))
    p = pairs.join(usual, on=["spell", "defender"])
    p = p[p.attacker == p.usual_attacker]
    scores = []
    for (defender, attacker), grp in p.groupby(["defender", "attacker"]):
        rows = grp.row.values
        avx = df[f"{attacker}_vx"].values[rows] - tvx_a[rows]
        avy = df[f"{attacker}_vy"].values[rows] - tvy_a[rows]
        dvx = df[f"{defender}_vx"].values[rows] - tvx_d[rows]
        dvy = df[f"{defender}_vy"].values[rows] - tvy_d[rows]
        a_speed, d_speed = np.hypot(avx, avy), np.hypot(dvx, dvy)
        run = a_speed > RUN_SPEED
        cos = (avx * dvx + avy * dvy) / np.maximum(a_speed * d_speed, 1e-6)
        for r, c in zip(rows[run], cos[run]):
            scores.append((defender, attacker, r, c))
    return pd.DataFrame(scores, columns=["defender", "attacker", "row", "cosine"])


def control_follow_score(df, pairs, defending_team, n=20000, seed=0):
    """Same score, but against a random attacker who is not the defender's man.

    If the method works, this should sit around zero.
    """
    attacking_team = "away" if defending_team == "home" else "home"
    atts = _outfield(df, attacking_team)
    tvx_d, tvy_d = _team_velocity(df, defending_team)
    tvx_a, tvy_a = _team_velocity(df, attacking_team)
    rng = np.random.default_rng(seed)
    sample = pairs.sample(min(n, len(pairs)), random_state=seed)
    out = []
    for d, a, i in zip(sample.defender, sample.attacker, sample.row):
        other = rng.choice([x for x in atts if x != a])
        avx = df[f"{other}_vx"].values[i] - tvx_a[i]
        avy = df[f"{other}_vy"].values[i] - tvy_a[i]
        dvx = df[f"{d}_vx"].values[i] - tvx_d[i]
        dvy = df[f"{d}_vy"].values[i] - tvy_d[i]
        a_speed, d_speed = np.hypot(avx, avy), np.hypot(dvx, dvy)
        if a_speed > RUN_SPEED:
            out.append((avx * dvx + avy * dvy) / max(a_speed * d_speed, 1e-6))
    return float(np.nanmean(out)) if out else np.nan


def marking_report(df, game):
    team_rows, player_rows = [], []
    for team in ("home", "away"):
        pairs = assign_pairs(df, team)
        stab = pair_stability(pairs)
        fol = follow_score(df, pairs, team)
        spell_len = pairs.groupby("spell").row.nunique()
        stab["weight"] = stab.spell.map(spell_len)
        team_rows.append({
            "game": game,
            "defending_team": team,
            "spells": int(pairs.spell.nunique()),
            "pair_stability": round(np.average(stab.stability, weights=stab.weight), 3),
            "follow_score": round(fol.cosine.mean(), 3),
            "share_runs_followed": round((fol.cosine > 0.7).mean(), 3),
            "control_follow_score": round(control_follow_score(df, pairs, team), 3),
            "mean_distance_to_man_m": round(pairs.distance.mean(), 2),
        })
        per_def = stab.groupby("defender").apply(
            lambda g: np.average(g.stability, weights=g.weight), include_groups=False)
        for d, s in per_def.items():
            f = fol[fol.defender == d].cosine
            player_rows.append({"game": game, "team": team, "player": d.split("_")[1],
                                "pair_stability": round(s, 3),
                                "follow_score": round(f.mean(), 3) if len(f) else np.nan,
                                "runs": len(f)})
    return pd.DataFrame(team_rows), pd.DataFrame(player_rows)

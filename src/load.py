"""Load Metrica Sports sample data (games 1 and 2) into tidy pandas frames.

Coordinates are converted from Metrica's normalised units (0 to 1, origin at
the top left) to metres with the origin at the centre spot. Both teams are
flipped so that each team attacks the same direction in both halves:
home always attacks towards positive x.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "metrica" / "data"
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
FPS = 25


def _read_team_tracking(path, team):
    # the first two rows hold team and shirt numbers, the third holds column names
    header = pd.read_csv(path, nrows=3, header=None)
    names = header.iloc[2].tolist()
    cols = []
    for i, name in enumerate(names):
        if isinstance(name, str) and (name.startswith("Player") or name == "Ball"):
            prefix = "ball" if name == "Ball" else f"{team}_{name[6:]}"
            cols.append(f"{prefix}_x")
        elif i > 0 and cols and cols[-1].endswith("_x") and not isinstance(name, str):
            cols.append(cols[-1][:-2] + "_y")
        else:
            cols.append({"Period": "period", "Frame": "frame", "Time [s]": "time"}[name])
    df = pd.read_csv(path, skiprows=3, header=None, names=cols)
    return df.set_index("frame")


def _to_metres(df):
    xcols = [c for c in df.columns if c.endswith("_x")]
    ycols = [c for c in df.columns if c.endswith("_y")]
    df[xcols] = (df[xcols] - 0.5) * PITCH_LENGTH
    df[ycols] = -(df[ycols] - 0.5) * PITCH_WIDTH
    return df


def _home_attacks_positive_x(df, period):
    # the home goalkeeper sits in the half the home team defends
    gk = goalkeeper(df, "home")
    return df.loc[df.period == period, f"{gk}_x"].mean() < 0


def goalkeeper(df, team):
    """The player closest to his own goal at kick off."""
    first = df.iloc[0]
    xs = {c[:-2]: first[c] for c in df.columns
          if c.startswith(team) and c.endswith("_x") and not np.isnan(first[c])}
    return max(xs, key=lambda k: abs(xs[k]))


def _flip_direction(df, events):
    for period in (1, 2):
        if not _home_attacks_positive_x(df, period):
            mask = df.period == period
            xy = [c for c in df.columns if c.endswith("_x") or c.endswith("_y")]
            df.loc[mask, xy] = -df.loc[mask, xy]
            emask = events.period == period
            for c in ("start_x", "start_y", "end_x", "end_y"):
                events.loc[emask, c] = -events.loc[emask, c]
    return df, events


def add_velocities(df, window=7, polyorder=1, max_speed=12.0):
    """Velocities in m/s from positions, smoothed with a Savitzky Golay filter.

    Speeds above max_speed are treated as tracking errors and set to NaN
    before smoothing. Each half is smoothed separately.
    """
    players = sorted({c[:-2] for c in df.columns
                      if c.endswith("_x") and not c.startswith("ball")})
    dt = df.time.diff()
    new_cols = {}
    for p in players:
        vx = df[f"{p}_x"].diff() / dt
        vy = df[f"{p}_y"].diff() / dt
        raw = np.hypot(vx, vy)
        vx[raw > max_speed] = np.nan
        vy[raw > max_speed] = np.nan
        for period in (1, 2):
            m = (df.period == period).values
            for v in (vx, vy):
                seg = v[m]
                ok = seg.notna().values
                if ok.sum() > window:
                    vals = seg.values.copy()
                    vals[ok] = savgol_filter(vals[ok], window, polyorder)
                    v[m] = vals
        new_cols[f"{p}_vx"] = vx
        new_cols[f"{p}_vy"] = vy
        new_cols[f"{p}_speed"] = np.hypot(vx, vy)
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def load_events(game):
    path = DATA_DIR / f"Sample_Game_{game}" / f"Sample_Game_{game}_RawEventsData.csv"
    ev = pd.read_csv(path)
    ev.columns = ["team", "type", "subtype", "period", "start_frame", "start_time",
                  "end_frame", "end_time", "from", "to",
                  "start_x", "start_y", "end_x", "end_y"]
    ev["team"] = ev.team.str.lower()
    for c in ("start_x", "end_x"):
        ev[c] = (ev[c] - 0.5) * PITCH_LENGTH
    for c in ("start_y", "end_y"):
        ev[c] = -(ev[c] - 0.5) * PITCH_WIDTH
    for c in ("from", "to"):
        ev[c] = ev[c].str.replace("Player", "", regex=False)
    return ev


def load_game(game, velocities=True):
    """Return (tracking, events) for Metrica sample game 1 or 2."""
    folder = DATA_DIR / f"Sample_Game_{game}"
    home = _read_team_tracking(folder / f"Sample_Game_{game}_RawTrackingData_Home_Team.csv", "home")
    away = _read_team_tracking(folder / f"Sample_Game_{game}_RawTrackingData_Away_Team.csv", "away")
    away = away.drop(columns=["period", "time", "ball_x", "ball_y"])
    df = _to_metres(home.join(away))
    events = load_events(game)
    df, events = _flip_direction(df, events)
    df = add_possession(df, events)
    if velocities:
        df = add_velocities(df)
    return df, events


def add_possession(df, events):
    """Team in possession at each frame, from the event data.

    Possession changes at passes, set pieces, recoveries and shots. Frames
    between a ball out event and the next set piece are marked as dead ball.
    """
    starts = events[events.type.isin(["PASS", "SET PIECE", "RECOVERY", "SHOT"])]
    poss = pd.Series(np.nan, index=df.index, dtype=object)
    poss.loc[starts.start_frame.values] = starts.team.values
    poss = poss.ffill()
    dead = pd.Series(False, index=df.index)
    for _, out in events[events.type == "BALL OUT"].iterrows():
        nxt = events[(events.start_frame > out.start_frame) & (events.type == "SET PIECE")]
        if len(nxt):
            dead.loc[out.start_frame:nxt.start_frame.iloc[0] - 1] = True
    poss[dead | df.ball_x.isna()] = None
    df["possession"] = poss
    return df


def players(df, team):
    return sorted({c[:-2] for c in df.columns if c.startswith(team) and c.endswith("_x")},
                  key=lambda p: int(p.split("_")[1]))

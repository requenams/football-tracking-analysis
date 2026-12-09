"""Physical output per player: distance, high speed running, sprints, top speed."""
import numpy as np
import pandas as pd

from load import FPS, players

HSR_SPEED = 5.5      # m/s, about 19.8 km/h
SPRINT_SPEED = 7.0   # m/s, about 25.2 km/h
MIN_SPRINT_FRAMES = FPS  # a sprint has to last at least one second


def count_efforts(speed, threshold, min_frames):
    above = (speed > threshold).astype(int).values
    edges = np.diff(np.concatenate([[0], above, [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    return int(((ends - starts) >= min_frames).sum())


def physical_report(df, game):
    rows = []
    dt = 1 / FPS
    for team in ("home", "away"):
        for p in players(df, team):
            speed = df[f"{p}_speed"]
            on_pitch = df[f"{p}_x"].notna()
            minutes = on_pitch.sum() / FPS / 60
            if minutes < 1:
                continue
            s = speed.fillna(0)
            rows.append({
                "game": game,
                "team": team,
                "player": p.split("_")[1],
                "minutes": round(minutes, 1),
                "distance_km": round((s * dt).sum() / 1000, 2),
                "hsr_m": round((s[s > HSR_SPEED] * dt).sum()),
                "sprints": count_efforts(s, SPRINT_SPEED, MIN_SPRINT_FRAMES),
                # top speed over a full second, so single noisy frames don't count
                "top_speed_kmh": round(s.rolling(FPS).min().max() * 3.6, 1),
            })
    rep = pd.DataFrame(rows)
    rep["distance_per90_km"] = (rep.distance_km / rep.minutes * 90).round(2)
    return rep

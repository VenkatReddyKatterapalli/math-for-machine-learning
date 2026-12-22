"""Recreate the three practice datasets, replacing the local CSV files."""
from pathlib import Path

import numpy as np
import pandas as pd


def latency_data(rng):
    items = rng.integers(1, 45, 160)
    payload = rng.integers(10, 300, 160)
    noise = rng.normal(0, 3, 160)
    response = 5 + 1.7 * items + .085 * payload + noise
    return pd.DataFrame({
        "request_id": np.arange(160),
        "items": items,
        "payload_kb": payload,
        "latency_ms": response.round(2),
    })


def search_data(rng):
    history = rng.integers(3000, 12000, 240)
    current = rng.integers(140, 1700, 240)
    probability = rng.uniform(.025, .2, 240)
    drop = rng.random(240) < .15
    past_clicks = rng.binomial(history, probability)
    # Change the click probability only in windows selected for a drop.
    factors = np.where(drop, rng.uniform(.2, .68, 240), 1)
    new_clicks = rng.binomial(current, probability * factors)
    return pd.DataFrame({
        "query_id": [f"Q{i:03}" for i in range(240)],
        "history_views": history,
        "history_clicks": past_clicks,
        "current_views": current,
        "current_clicks": new_clicks,
        "injected_drop": drop.astype(int),
    })


def session_data(rng):
    minutes = rng.uniform(3, 65, 160)
    browsing = rng.uniform(1, 20, 160)
    actions = 4 * minutes + rng.normal(0, 6, 160)
    scrolls = 5 * browsing + .2 * minutes + rng.normal(0, 4, 160)
    return pd.DataFrame({
        "session_id": np.arange(160),
        "minutes": minutes.round(2),
        "actions": np.rint(actions).clip(0).astype(int),
        "pages": np.rint(browsing).astype(int),
        "scrolls": np.rint(scrolls).clip(0).astype(int),
    })


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "data"
    folder.mkdir(exist_ok=True)
    generator = np.random.default_rng(125)
    latency_data(generator).to_csv(folder / "latency.csv", index=False)
    search_data(generator).to_csv(folder / "search_windows.csv", index=False)
    session_data(generator).to_csv(folder / "sessions.csv", index=False)

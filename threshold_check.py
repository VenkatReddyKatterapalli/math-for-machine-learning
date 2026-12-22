"""Reproduce the search experiment in the README with the bundled CSV."""
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parent / "data" / "search_windows.csv"


def shortfall(frame):
    """Score the observed counts using the historical rate, without labels."""
    rate = (frame["history_clicks"] + 1) / (frame["history_views"] + 2)
    expected = frame["current_views"] * rate
    spread = np.sqrt(expected * (1 - rate))
    if not (spread > 0).all():
        raise ValueError("Each query needs positive exposure and a valid click rate.")
    return (expected - frame["current_clicks"]) / spread


def compare(frame, cutoffs=(3.5, 3.0, 2.5, 2.0)):
    """Count outcomes at each cutoff. Undefined ratios stay missing."""
    score = shortfall(frame)
    drop = frame["injected_drop"].eq(1)
    rows = []
    for threshold in cutoffs:
        flagged = score >= threshold
        hits = int((flagged & drop).sum())
        false_alarms = int((flagged & ~drop).sum())
        misses = int((~flagged & drop).sum())
        reviews = hits + false_alarms
        rows.append({
            "cutoff": threshold,
            "reviews": reviews,
            "caught": hits,
            "missed": misses,
            "false_alarms": false_alarms,
            "precision": hits / reviews if reviews else np.nan,
            "recall": hits / (hits + misses) if hits + misses else np.nan,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    queries = pd.read_csv(SOURCE)
    print(compare(queries).round(4).to_string(index=False))
    queries["score"] = shortfall(queries)
    missed = queries["injected_drop"].eq(1) & queries["score"].lt(3)
    columns = ["query_id", "current_views", "current_clicks", "score"]
    print("\nMissed drops at the original cutoff of 3")
    print(queries.loc[missed, columns].sort_values("score").round(3).to_string(index=False))

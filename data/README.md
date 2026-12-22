# Dataset guide

The files contain 560 simulated observations in total. The row types differ, so keep the files separate. The generator uses NumPy's default random generator with seed 125. Run `python generate_data.py` from the repository root to regenerate the three files. This replaces the CSVs, so save any experimental edits elsewhere first. The embedded notebook fallback remains fixed.

## latency.csv

One row per request. Use the first 120 requests to fit the model and the last 40 to evaluate it.

| Field | Meaning |
| --- | --- |
| request_id | Sequential identifier, excluded from fitting |
| items | Number of items in the request |
| payload_kb | Payload size in kilobytes |
| latency_ms | Response time in milliseconds, the target |

The underlying relation is 5 + 1.7 times items + 0.085 times payload, plus Gaussian noise with a standard deviation of 3 ms. Values are rounded to two decimals. The fitted coefficients differ from the simulation inputs because the sample is finite and noisy.

## search_windows.csv

One row per query with historical and current count windows.

| Field | Meaning |
| --- | --- |
| query_id | Synthetic key such as Q003 |
| history_views | Historical impressions |
| history_clicks | Historical clicks across those impressions |
| current_views | Impressions in the evaluation window |
| current_clicks | Observed clicks in the evaluation window |
| injected_drop | 1 if the generating probability was reduced, 0 otherwise. Use only to score the detector. |

Click counts are binomial draws. Historical probabilities vary by query. A random subset has its probability multiplied by a factor between 0.20 and 0.68 in the new window. Random variation can hide a drop. The standardized shortfall is a screening score, not a calibrated probability.

## sessions.csv

One row per session. Fit scaling and PCA on rows 0–119 and evaluate on rows 120–159.

| Field | Meaning |
| --- | --- |
| session_id | Sequential identifier, excluded from PCA |
| minutes | Session duration in minutes |
| actions | Simulated interaction count related to duration |
| pages | Number of visited pages |
| scrolls | Scroll count related to page count and duration |

The relationships deliberately create correlated columns. An eigenvector may change sign across numerical libraries. Compare explained variance and reconstructed rows when checking reproducibility.

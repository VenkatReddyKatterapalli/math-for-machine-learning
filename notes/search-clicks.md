# The query that just missed the cutoff

[Project overview](../README.md) · [Notebook](../ML_Math_Labs.ipynb) · [Python script](../threshold_check.py) · [CSV](../data/search_windows.csv)

Start with row **Q096**. This query received 526 clicks from 8,613 impressions in the historical window. In the current window it received 51 clicks from 1,230 impressions. Comparing the raw click counts would be misleading because the windows had very different traffic.

## 1. Work out what to expect

An impression is one opportunity for a click. Estimate the historical click probability by adding one click and one non-click. This smoothing keeps a query with no historical clicks from getting an estimated probability of zero.

$$
p = \frac{526+1}{8613+2} \approx 0.06117
$$

At that rate, 1,230 new impressions would produce about **75.24 expected clicks**. The query received 51, a shortfall of 24.24.

## 2. Ask how unusual the gap is

A gap of 24 clicks means different things for different traffic volumes. As a first approximation, suppose the new impressions are independent trials with the same click probability. The binomial model gives an expected count of $np$ and a standard deviation of $\sqrt{np(1-p)}$.

For Q096, that standard deviation is about 8.40 clicks. Divide the shortfall by the standard deviation to get a score. A larger positive number means a bigger drop relative to the expected variation.

```python
from math import sqrt

rate = (526 + 1) / (8613 + 2)
expected = 1230 * rate
spread = sqrt(expected * (1 - rate))
score = (expected - 51) / spread
print(round(score, 3))  # 2.884
```

The rule flags a query when its score reaches 3. Q096 falls just short. At 2.5 it joins the queue, along with Q142, which scored 2.827. Run `python threshold_check.py` from the repository root to find the other six misses.

## 3. Count what the rule missed

Only now do we open the answer key. The column `injected_drop` records whether the simulation lowered the underlying click probability. The scoring function never reads it.

| Original cutoff of 3 | Simulated drop | Ordinary query |
| --- | ---: | ---: |
| Flagged | 27 | 0 |
| Skipped | 8 | 205 |

**Precision** answers “If I investigate a flag, how often is it a real drop?” Here that's 27 out of 27. **Recall** answers “Of all the drops, how many did I find?” Here that's 27 out of 35.

The distinction matters when a team only sees the flagged rows. If nobody reviews a sample of skipped queries, it can be difficult to discover those eight misses in the first place.

## 4. Decide what to try next

Suppose one missed drop costs an hour of investigation later and reviewing a flag takes five minutes now. At 3 the total time is 27 × 5 + 8 × 60 = 615 minutes. At 2.5 it's 29 × 5 + 6 × 60 = 505 minutes. These times are hypothetical. Change them to match your own review costs.

This is a screening rule. The historical probability is estimated, users may return repeatedly, and search traffic can shift by day or season. A score of 3 is not a guaranteed false-alarm probability. The cutoff comparison uses the same sample throughout. For a real deployment, select the cutoff on earlier validation windows and measure it once on a later, untouched period.

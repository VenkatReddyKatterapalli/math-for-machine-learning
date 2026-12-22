# Working through regression and PCA

[Back to the overview](../README.md) · [Open the notebook](../ML_Math_Labs.ipynb) · [Data dictionary](../data/README.md)

## Request latency

**Question.** If you know the number of items in a request and its payload size, how closely can you estimate the response time?

Start with a cheap baseline. Predict the same value for every test request, using the mean response time of the first 120 rows. Set aside the last 40 rows for evaluation. The baseline's mean absolute error is 20.160 ms.

Now give each request three numbers. The first is always 1, the second is the item count and the third is the payload size in KB. The constant column lets the model learn a fixed setup cost.

```python
import numpy as np
import pandas as pd

data = pd.read_csv("data/latency.csv")
train = data.iloc[:120]
features = train[["items", "payload_kb"]]
X = np.column_stack([np.ones(len(train)), features])
beta = np.linalg.lstsq(X, train["latency_ms"], rcond=None)[0]
print(beta.round(3))  # [5.798 1.681 0.085]
```

The fitted line predicts a base cost of about 5.8 ms. At fixed payload size, adding an item adds about 1.68 ms. At fixed item count, adding 10 KB adds about 0.85 ms. These are relationships built into the simulated data.

Least squares fits the coefficients by minimizing squared errors. To report performance, the notebook averages the absolute misses in milliseconds. On the same 40 test requests, this gives 2.391 ms. The fitting criterion and the reporting metric answer different questions.

![Observed minus predicted response time versus predicted response time](../results/project_1.png)

A dot above zero means the request took longer than predicted. Look for a curve or a widening band. These would suggest a missing pattern or changing error spread. To test the value of the payload column, fit two models on the first 90 rows and compare them on the next 30 before using the final 40.

## Session compression

**Question.** Can you summarize time, actions, pages and scrolls with two numbers per session?

1. Remove the session ID. It tells us which row we have, and its numerical size has no behavioral meaning.
2. Calculate means and sample standard deviations on the first 120 sessions. Use those same values to standardize the final 40. This prevents test information from influencing the representation.
3. Form the covariance matrix from the standardized training data. It has four rows and four columns, one per feature.
4. Use `np.linalg.eigh` because the covariance matrix is symmetric. The function returns eigenvalues in ascending order. Keep the two directions with the largest eigenvalues.
5. Multiply the standardized test rows by the two directions. The result has shape (40, 2). Multiply by the transpose to reconstruct all four features.

![Two principal component scores for each of forty held-out sessions](../results/project_3.png)

The retained directions explain 99.64% of the training variance. The test reconstruction error is 0.0595 in standardized units. These are distinct checks. One describes the training sample, while the other measures reconstruction on new sessions.

To inspect the lost detail, run this immediately after Project 3 in the notebook.

```python
restored_units = restored * sd + mu
errors = np.abs(restored_units - test).mean(axis=0)
names = sessions.drop(columns="session_id").columns
print(pd.Series(errors, index=names))
```

Read the first error in minutes and the others in counts. A large variance share alone cannot tell you whether a low-variance feature would help predict a particular outcome. That would require labels and a separate evaluation.

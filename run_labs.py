# %pip install numpy pandas matplotlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
(Path(__file__).parent / "results").mkdir(exist_ok=True)
np.set_printoptions(precision=5, suppress=True)
plt.rcParams.update({"figure.figsize": (7, 3.4), "figure.dpi": 110})

# 01. Functions and predictions
items = np.array([0, 1, 4, 10])
def predict(counts, slope, setup):
    return slope * counts + setup
baseline = predict(items, 2, 3)
print(baseline)
print(predict(items, 2, 5) - baseline)
print(predict(items, 3, 3) - baseline)
assert baseline[2] == 11

# 02. Linear algebra for datasets
queries = pd.DataFrame({
    "impressions": [100, 250, 80, 150],
    "clicks": [4, 15, 2, 9],
    "position": [8, 3, 10, 4]
})
X = queries[["impressions", "position"]].to_numpy()
y = queries["clicks"].to_numpy()
print(X.shape, y.shape, X[1], y[1])
assert X.shape == (4, 2) and y[1] == 15

# 03. Vectors and similarity
docs = np.array([[2, 0], [6, 8], [0, 2]])
query = np.array([1, 0])
dots = docs @ query
lengths = np.linalg.norm(docs, axis=1)
assert np.all(lengths > 0) and np.linalg.norm(query) > 0
scores = dots / (lengths * np.linalg.norm(query))
print(dots, scores, scores.argmax())
assert np.allclose(scores, [1, .6, 0])

# 04. Matrix operations
A = np.arange(1, 7).reshape(2, 3)
B = np.arange(7, 13).reshape(3, 2)
product = A @ B
print(product)
print((B @ A).shape)
print(A[0] @ B[:, 0])
assert product[0, 0] == 58
assert np.array_equal(product.T, B.T @ A.T)

# 05. Linear systems and regression
A = np.array([[2, 3], [1, -1]])
print(np.linalg.solve(A, [7, 1]))
X = np.column_stack([np.ones(3), [1, 2, 3]])
y = np.array([2, 3, 5])
beta = np.linalg.lstsq(X, y, rcond=None)[0]
errors = X @ beta - y
print(beta, errors.round(3))
assert np.allclose(X.T @ errors, 0)

# 06. Probability and events
faces = np.arange(1, 7)
low = faces < 4
even = faces % 2 == 0
both = low & even
either = low | even
print(faces[both], faces[either])
print(either.mean())
assert np.isclose(either.mean(), 5/6)

# 07. Conditional probability and Bayes
def precision(prior, recall, false_rate):
    hits = prior * recall
    false_flags = (1 - prior) * false_rate
    return hits / (hits + false_flags)
for prior in [.01, .05, .10]:
    print(prior, round(precision(prior, .99, .05), 4))
assert np.isclose(precision(.01, .99, .05), 1/6)

# 08. Statistics and uncertainty
values = np.array([2, 4, 6, 8, 10])
print(values.mean(), np.median(values))
print(values.var(ddof=0), values.var(ddof=1))
times = np.array([1, 2, 4, 6, 8, 10, 12])
q1, q3 = np.quantile(times, [.25, .75])
print(q1, q3, q3-q1)
assert np.isclose(values.var(ddof=1), 10)

# 09. Probability distributions
from math import comb
rng = np.random.default_rng(42)
counts = rng.binomial(5, .5, size=20000)
exact = comb(5, 2) * .5**5
estimate = (counts == 2).mean()
print(exact, estimate)
assert np.isclose(exact, .3125)
assert abs(estimate - exact) < .02

# 10. Covariance and correlation
x = np.arange(1, 6)
y = np.array([2, 4, 5, 4, 5])
cov = np.cov(x, y, ddof=0)[0, 1]
r = np.corrcoef(x, y)[0, 1]
u = np.arange(-2, 3)
print(cov, r, np.corrcoef(u, u**2)[0, 1])
assert np.isclose(cov, 1.2)
assert np.isclose(r, np.sqrt(.6))

# 11. Calculus for model training
def loss(w):
    return (3*w - 7)**2
w, h = 2., 1e-5
numeric = (loss(w+h) - loss(w-h)) / (2*h)
analytic = 6 * (3*w - 7)
print(numeric, analytic)
assert np.isclose(numeric, analytic)

# 12. Partial derivatives and gradients
def surface(point):
    x, y = point
    return x*x*y + 3*x*y + y*y
point = np.array([1., 2.])
h = 1e-5
grad = [(surface(point+h*d) - surface(point-h*d))
        / (2*h) for d in np.eye(2)]
print(np.round(grad, 5))
assert np.allclose(grad, [10, 8])

# 13. Optimization and training
x = np.array([1., 2., 3.])
y = 2*x
w = 0.
for step in range(10):
    error = w*x - y
    gradient = 2 * np.mean(error*x)
    w -= .05 * gradient
print(round(w, 4), np.mean((w*x-y)**2))
assert abs(w-2) < .005

# 14. Eigenvectors and PCA
X = np.array([[0, 0], [1, 1], [0, -1], [-1, 0]])
C = X - X.mean(axis=0)
S = C.T @ C / (len(C)-1)
values, vectors = np.linalg.eigh(S)
axis = vectors[:, -1:]
restored = (C @ axis) @ axis.T + X.mean(axis=0)
print(values, values[-1]/values.sum())
print(restored.round(3))
assert np.allclose(values, [1/3, 1])

# 15. Revision and model evaluation
def softmax(scores):
    weights = np.exp(scores - scores.max())
    return weights / weights.sum()
p = softmax(np.array([1000., 999., 998.]))
print(p.round(4), p.sum())
print("Loss for class A", -np.log(p[0]))
assert np.allclose(p, softmax(np.array([2., 1., 0.])))
assert np.isclose(p.sum(), 1)

def dataset(name):
    return pd.read_csv(Path(__file__).parent / "data" / (name + ".csv"))

# Predict request latency
latency = dataset("latency")
print(latency.head(3))
train, test = latency.iloc[:120], latency.iloc[120:]
features = ["items", "payload_kb"]
design = np.column_stack([np.ones(len(train)), train[features]])
beta = np.linalg.lstsq(design, train["latency_ms"], rcond=None)[0]
print("Intercept, item and KB coefficients", beta.round(3))
actual = test["latency_ms"].to_numpy()
predicted = beta[0] + test[features].to_numpy() @ beta[1:]
baseline = np.abs(actual - train["latency_ms"].mean()).mean()
mae = np.abs(actual - predicted).mean()
print(f"Baseline MAE {baseline:.3f} ms. Model MAE {mae:.3f} ms.")
assert mae < baseline
plt.scatter(predicted, actual - predicted, color="#007f79")
plt.axhline(0, color="#e4683b")
plt.xlabel("Predicted latency (ms)")
plt.ylabel("Observed minus predicted (ms)")
plt.tight_layout()
plt.savefig(Path(__file__).parent / "results" / "project_1.png", dpi=160)
plt.close()

# Flag unusual search queries
queries = dataset("search_windows")
print(queries.head(3))
rate = (queries.history_clicks + 1) / (queries.history_views + 2)
expected = queries.current_views * rate
spread = np.sqrt(queries.current_views * rate * (1 - rate))
score = (expected - queries.current_clicks) / spread
labels = queries.injected_drop.astype(bool).to_numpy()
print("Largest shortfalls", queries.query_id[score.nlargest(5).index].tolist())
flags = (score >= 3).to_numpy()
tp, fp = (flags & labels).sum(), (flags & ~labels).sum()
fn, tn = (~flags & labels).sum(), (~flags & ~labels).sum()
print("TP, FP, FN, TN", tp, fp, fn, tn)
assert tp+fp+fn+tn == len(queries)
print(f"Precision {tp/max(1,tp+fp):.3f}, recall {tp/max(1,tp+fn):.3f}")
plt.hist([score[~labels], score[labels]], bins=np.arange(-5, 16),
         label=["Ordinary", "Injected drop"], color=["#007f79", "#e4683b"])
plt.axvline(3, color="#203755", linestyle="--")
plt.xlabel("Standardized shortfall")
plt.ylabel("Query windows")
plt.legend()
plt.tight_layout()
plt.savefig(Path(__file__).parent / "results" / "project_2.png", dpi=160)
plt.close()

# Compress session features
sessions = dataset("sessions")
print(sessions.head(3))
features = sessions.drop(columns="session_id").to_numpy()
train, test = features[:120], features[120:]
mu, sd = train.mean(axis=0), train.std(axis=0, ddof=1)
C = (train - mu) / sd
eigenvalues, V = np.linalg.eigh(C.T @ C / (len(C)-1))
W = V[:, ::-1][:, :2]
print("Retained training variance", eigenvalues[-2:].sum()/eigenvalues.sum())
held = (test - mu) / sd
scores = held @ W
restored = scores @ W.T
rmse = np.sqrt(np.mean((held-restored)**2))
print(f"Standardized test RMSE {rmse:.4f}")
assert np.allclose(W.T @ W, np.eye(2))
assert scores.shape == (40, 2)
plt.scatter(*scores.T, color="#007f79")
plt.xlabel("PC1 score")
plt.ylabel("PC2 score")
plt.tight_layout()
plt.savefig(Path(__file__).parent / "results" / "project_3.png", dpi=160)
plt.close()

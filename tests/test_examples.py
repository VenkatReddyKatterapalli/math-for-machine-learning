"""Run with python -m unittest discover -s tests -v from the project root."""
import contextlib
from io import StringIO
from pathlib import Path
import runpy
import unittest

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with contextlib.redirect_stdout(StringIO()):
            cls.out = runpy.run_path(str(ROOT / "run_labs.py"))

    def test_csv_shapes_and_ids(self):
        for key, count in [("latency", 160), ("sessions", 160), ("search_windows", 240)]:
            frame = pd.read_csv(ROOT / "data" / (key + ".csv"))
            self.assertEqual(len(frame), count)
            self.assertTrue(frame.iloc[:, 0].is_unique)
            self.assertFalse(frame.isna().any().any())

    def test_latency(self):
        self.assertAlmostEqual(self.out["mae"], 2.391, places=3)
        self.assertAlmostEqual(self.out["baseline"], 20.160, places=3)

    def test_alert_counts(self):
        counts = [int(self.out[k]) for k in ("tp", "fp", "fn", "tn")]
        self.assertEqual(counts, [27, 0, 8, 205])
        q = self.out["queries"]
        for window in ("history", "current"):
            self.assertTrue((q[window + "_clicks"] <= q[window + "_views"]).all())

    def test_pca(self):
        values = self.out["eigenvalues"]
        self.assertAlmostEqual(values[-2:].sum() / values.sum(), .996434, places=6)
        self.assertAlmostEqual(self.out["rmse"], .0595, places=4)
        W = self.out["W"]
        np.testing.assert_allclose(W.T @ W, np.eye(2), atol=1e-10)

    def test_plots(self):
        for j in range(1, 4):
            path = ROOT / "results" / f"project_{j}.png"
            self.assertGreater(path.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()

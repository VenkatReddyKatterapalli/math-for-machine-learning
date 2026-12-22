"""Checks for the worked example and threshold comparison."""
import unittest

import pandas as pd

from threshold_check import SOURCE, compare, shortfall


class ThresholdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(SOURCE)

    def test_label_is_not_an_input(self):
        without_label = self.data.drop(columns="injected_drop")
        pd.testing.assert_series_equal(shortfall(self.data), shortfall(without_label))

    def test_readme_counts(self):
        result = compare(self.data)
        self.assertEqual(result.caught.tolist(), [24, 27, 29, 29])
        self.assertEqual(result.false_alarms.tolist(), [0, 0, 0, 3])
        self.assertEqual(result.missed.tolist(), [11, 8, 6, 6])

    def test_no_alerts(self):
        result = compare(self.data, cutoffs=[float("inf")])
        self.assertTrue(pd.isna(result.precision.iloc[0]))
        self.assertEqual(result.recall.iloc[0], 0)

    def test_borderline_case(self):
        score = shortfall(self.data[self.data.query_id == "Q096"]).item()
        self.assertAlmostEqual(score, 2.8843, places=4)

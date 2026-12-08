import unittest

import numpy as np

try:
    import lightgbm as lgb
except ImportError:  # the map jobs don't install LightGBM
    lgb = None

from ml.train import export, predict_exported


@unittest.skipIf(lgb is None, "LightGBM not installed")
class ExportTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = np.column_stack([rng.normal(0, 10, 2000), rng.integers(0, 6, 2000).astype(float), rng.uniform(0, 20, 2000)])
        self.X[rng.random(2000) < 0.2, 2] = 0.0
        self.y = self.X[:, 0] + (self.X[:, 1] % 2) * 3 + np.where(self.X[:, 2] == 0, 5, 0) + rng.normal(0, 0.3, 2000)
        self.params = {"objective": "regression", "verbose": -1, "num_leaves": 8, "min_data_in_leaf": 5, "seed": 1, "deterministic": True}

    def test_numeric_trees_match_native(self):
        b = lgb.train(self.params, lgb.Dataset(self.X, self.y), 15)
        X = self.X[:300].copy()
        X[::7, 0] = np.nan
        diff = np.max(np.abs(predict_exported(export(b), X) - b.predict(X)))
        self.assertLess(diff, 1e-3)

    def test_category_split_is_refused(self):
        b = lgb.train(self.params, lgb.Dataset(self.X, self.y, categorical_feature=[1]), 15)
        with self.assertRaisesRegex(ValueError, "split type"):
            export(b)

    def test_zero_as_missing_is_refused(self):
        b = lgb.train({**self.params, "zero_as_missing": True}, lgb.Dataset(self.X, self.y), 15)
        with self.assertRaisesRegex(ValueError, "zero_as_missing"):
            export(b)


if __name__ == "__main__":
    unittest.main()

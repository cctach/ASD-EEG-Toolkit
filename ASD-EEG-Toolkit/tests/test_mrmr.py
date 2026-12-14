from unittest import TestCase

import numpy as np

from asd_eeg.feature_selection import MRMRSelector


class SelectionTests(TestCase):
    def test_signal_first_and_transform_order(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(80, 5))
        y = np.arange(80) % 2
        X[:, 3] = y + 0.01 * X[:, 3]
        selector = MRMRSelector(n_features=3).fit(X, y)
        indices = selector.get_support(indices=True)
        self.assertEqual(indices[0], 3)
        self.assertEqual(len(set(indices)), 3)
        self.assertEqual(selector.get_support().sum(), 3)
        np.testing.assert_array_equal(selector.transform(X[:8]), X[:8, indices])

    def test_caps_feature_count(self):
        X = np.random.default_rng(3).normal(size=(20, 2))
        result = MRMRSelector(n_features=50).fit_transform(X, np.arange(20) % 2)
        self.assertEqual(result.shape, X.shape)

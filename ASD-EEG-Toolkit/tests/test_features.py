from unittest import TestCase

import numpy as np

from asd_eeg.feature_extraction import extract_epoch_features, permutation_entropy


class FeatureTests(TestCase):
    def test_alpha_and_beta_peaks(self):
        t = np.arange(1024) / 256
        epoch = np.array([np.sin(2 * np.pi * f * t) for f in [10, 20]]) * 1e-5
        row = extract_epoch_features(epoch, 256, ["C3", "C4"])
        self.assertEqual(len(row), 64)
        self.assertTrue(np.isfinite(list(row.values())).all())
        self.assertGreater(row["C3_alpha_relative_power"], 0.95)
        self.assertGreater(row["C4_beta_relative_power"], 0.95)

    def test_permutation_entropy(self):
        self.assertAlmostEqual(permutation_entropy(np.arange(32)), 0.0)
        self.assertTrue(np.isnan(permutation_entropy(np.arange(2))))

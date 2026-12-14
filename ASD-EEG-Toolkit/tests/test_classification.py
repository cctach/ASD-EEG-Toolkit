from unittest import TestCase

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from asd_eeg.evaluation import aggregate_subject_scores, subject_auc
from asd_eeg.granular_ball import GranularBallClassifier, KernelGranularBallFeatureSelector
from asd_eeg.svm_classifier import build_pipeline


class ClassificationTests(TestCase):
    def setUp(self):
        self.groups = np.repeat(np.arange(24), 3)
        self.y = self.groups % 2
        self.X = np.random.default_rng(18).normal(size=(len(self.y), 5))
        self.X[:, :2] = 0.05 * self.X[:, :2] + self.y[:, None]

    def test_grouped_svm(self):
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
        scores = np.full(len(self.y), np.nan)
        for train, test in cv.split(self.X, self.y, self.groups):
            self.assertTrue(set(self.groups[train]).isdisjoint(self.groups[test]))
            model = build_pipeline(2, 42).fit(self.X[train], self.y[train])
            scores[test] = model.decision_function(self.X[test])
        self.assertGreater(subject_auc(self.y, scores, self.groups), 0.95)

    def test_subject_means(self):
        result = aggregate_subject_scores([0, 0, 1], [-3, 1, 2], ["a", "a", "b"])
        self.assertEqual(result["score"].tolist(), [-1, 2])

    def test_granular_ball(self):
        X = self.X[:, :2]
        model = GranularBallClassifier().fit(X, self.y)
        np.testing.assert_array_equal(model.predict([[0, 0], [1, 1]]), [0, 1])

    def test_kernel_selector(self):
        selector = KernelGranularBallFeatureSelector(n_features=2)
        selector.fit(self.X, self.y, groups=self.groups)
        indices = selector.get_support(indices=True)
        self.assertTrue(1 <= len(set(indices)) <= 2)
        np.testing.assert_array_equal(selector.transform(self.X), self.X[:, indices])

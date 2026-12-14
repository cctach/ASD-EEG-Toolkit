"""Run an in-memory demo using synthetic signals. No recordings are needed."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from asd_eeg.evaluation import subject_auc
from asd_eeg.feature_extraction import extract_epoch_features
from asd_eeg.svm_classifier import build_pipeline


def main():
    rng = np.random.default_rng(42)
    t = np.arange(4 * 256) / 256
    groups = np.repeat(np.arange(24), 3)
    y = groups % 2
    rows = []
    for label in y:
        frequency = 10 + 8 * label + rng.normal(0, 0.5)
        signal = 8 * np.sin(2 * np.pi * frequency * t) + rng.normal(0, 3, len(t))
        rows.append(extract_epoch_features(signal[None, :] * 1e-6, 256, ["C3"]))
    X = pd.DataFrame(rows).to_numpy()
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    scores = cross_val_predict(
        build_pipeline(n_features=6, random_state=42),
        X, y, groups=groups, cv=cv, method="decision_function",
    )
    print(f"Synthetic EEG only: {len(np.unique(groups))} subjects, {len(y)} epochs, {X.shape[1]} features")
    print(f"Subject AUC: {subject_auc(y, scores, groups):.3f} (demo only, no clinical interpretation)")


if __name__ == "__main__":
    main()

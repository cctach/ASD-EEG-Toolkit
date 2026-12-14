"""Grouped validation, subject aggregation and confusion matrices."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)


def effective_group_splits(y, groups, requested):
    table = pd.DataFrame({"label": y, "subject": groups}).drop_duplicates("subject")
    minimum = int(table.groupby("label")["subject"].nunique().min())
    return min(int(requested), minimum)


def metrics_row(y_true, y_pred, score, fold, level):
    auc = roc_auc_score(y_true, score) if len(np.unique(y_true)) == 2 else np.nan
    return {
        "fold": fold,
        "level": level,
        "n_samples": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": auc,
    }


def aggregate_subject_scores(y, scores, groups):
    frame = pd.DataFrame({
        "subject": np.asarray(groups, dtype=str),
        "true_label": np.asarray(y, dtype=int),
        "score": np.asarray(scores, dtype=float),
    })
    consistency = frame.groupby("subject")["true_label"].nunique()
    if (consistency > 1).any():
        raise ValueError("A subject has inconsistent labels.")
    return frame.groupby("subject", as_index=False).agg(
        true_label=("true_label", "first"),
        score=("score", "mean"),
    )


def subject_auc(y, scores, groups):
    subjects = aggregate_subject_scores(y, scores, groups)
    if subjects["true_label"].nunique() != 2:
        return np.nan
    return float(roc_auc_score(subjects["true_label"], subjects["score"]))


def save_confusion(y_true, y_pred, output_dir, level, title="mRMR + SVM"):
    from matplotlib.figure import Figure

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    pd.DataFrame(
        matrix, index=["true_TD", "true_ASD"], columns=["pred_TD", "pred_ASD"]
    ).to_csv(output_dir / f"confusion_matrix_{level}.csv")
    fig = Figure(figsize=(4.5, 4))
    axis = fig.subplots()
    image = axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["TD", "ASD"],
             yticklabels=["TD", "ASD"], xlabel="Predicted", ylabel="True",
             title=f"{title} ({level})")
    fig.colorbar(image, ax=axis, fraction=0.046)
    fig.tight_layout()
    fig.savefig(output_dir / f"confusion_matrix_{level}.png", dpi=180)

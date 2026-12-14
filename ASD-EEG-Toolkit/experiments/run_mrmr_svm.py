#!/usr/bin/env python
"""Leakage-safe subject-level mRMR + SVM classification for ASD EEG."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from asd_eeg.data_loader import load_feature_table
from asd_eeg.evaluation import effective_group_splits, metrics_row, save_confusion
from asd_eeg.svm_classifier import build_pipeline


def main():
    parser = argparse.ArgumentParser(description="Subject-wise mRMR + SVM ASD/TD classification.")
    parser.add_argument("--features", required=True, help="epoch_features.csv from preprocessing.")
    parser.add_argument("--output", default="./classification_output_A")
    parser.add_argument("--label-column", default="group")
    parser.add_argument("--subject-column", default="subject")
    parser.add_argument("--n-features", type=int, default=50)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=42)
    # Keep the default single-process on Windows.  joblib/loky attempts to
    # encode its temporary resource-tracker path as ASCII when it starts
    # worker processes, which fails if the user or project path contains
    # non-ASCII characters.  It also avoids duplicating the large feature
    # matrix across multiple workers.  Users with ASCII-only temp paths can
    # still opt in to parallelism explicitly.
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    X, y, groups, feature_names = load_feature_table(
        args.features, args.label_column, args.subject_column
    )
    outer_splits = effective_group_splits(y, groups, args.outer_folds)
    if outer_splits < 2:
        raise ValueError("At least two ASD and two TD subjects are required.")
    outer_cv = StratifiedGroupKFold(
        n_splits=outer_splits, shuffle=True, random_state=args.random_state
    )

    epoch_predictions = []
    subject_predictions = []
    fold_metrics = []
    selected_features = []
    best_parameters = []

    for fold, (train_index, test_index) in enumerate(
        outer_cv.split(X, y, groups), start=1
    ):
        train_subjects = set(groups[train_index])
        test_subjects = set(groups[test_index])
        if train_subjects & test_subjects:
            raise RuntimeError("Subject leakage detected in outer split.")

        # 本折训练管道；mRMR 只会在当前训练集上拟合，避免测试集泄漏。
        pipeline = build_pipeline(args.n_features, args.random_state + fold)
        inner_splits = effective_group_splits(
            y[train_index], groups[train_index], args.inner_folds
        )
        if inner_splits >= 2:
            inner_cv = StratifiedGroupKFold(
                n_splits=inner_splits, shuffle=True,
                random_state=args.random_state + 100 + fold,
            )
            # SVM 参数搜索部分：在训练集内部交叉验证 C 和 gamma。
            search = GridSearchCV(
                pipeline,
                {"classifier__C": [0.1, 1.0, 10.0],
                 "classifier__gamma": ["scale", 0.01, 0.1]},
                scoring="roc_auc", cv=inner_cv, n_jobs=args.n_jobs,
                refit=True, error_score="raise",
            )
            # 拟合包含 mRMR 和 SVM 的完整管道，并取得最佳 SVM 参数。
            search.fit(
                X[train_index], y[train_index],
                groups=groups[train_index],
            )
            model = search.best_estimator_
            parameters = search.best_params_
        else:
            model = pipeline.set_params(classifier__C=1.0, classifier__gamma="scale")
            model.fit(X[train_index], y[train_index])
            parameters = {"classifier__C": 1.0, "classifier__gamma": "scale"}
        best_parameters.append({"fold": fold, **parameters})

        # SVM 测试部分：只对本折从未参与训练的被试产生决策分数和预测。
        scores = model.decision_function(X[test_index])
        predictions = (scores >= 0.0).astype(int)
        for row_index, truth, prediction, score in zip(
            test_index, y[test_index], predictions, scores
        ):
            epoch_predictions.append({
                "fold": fold, "row_index": int(row_index),
                "subject": groups[row_index], "true_label": int(truth),
                "predicted_label": int(prediction), "score": float(score),
            })
        fold_metrics.append(metrics_row(
            y[test_index], predictions, scores, fold, "epoch"
        ))

        fold_epoch = pd.DataFrame(epoch_predictions)
        fold_epoch = fold_epoch[fold_epoch["fold"] == fold]
        aggregated = fold_epoch.groupby("subject", as_index=False).agg(
            true_label=("true_label", "first"), score=("score", "mean"),
            n_epochs=("row_index", "size"),
        )
        aggregated["predicted_label"] = (aggregated["score"] >= 0.0).astype(int)
        aggregated.insert(0, "fold", fold)
        subject_predictions.extend(aggregated.to_dict("records"))
        fold_metrics.append(metrics_row(
            aggregated["true_label"], aggregated["predicted_label"],
            aggregated["score"], fold, "subject",
        ))

        selector = model.named_steps["mrmr"]
        for rank, feature_index in enumerate(selector.get_support(indices=True), start=1):
            selected_features.append({
                "fold": fold, "rank": rank, "feature": feature_names[feature_index],
                "relevance": float(selector.relevance_[feature_index]),
            })
        print(
            f"Fold {fold}/{outer_splits}: train subjects={len(train_subjects)}, "
            f"test subjects={len(test_subjects)}, selected features={len(selector.selected_indices_)}"
        )

    epoch_frame = pd.DataFrame(epoch_predictions)
    subject_frame = pd.DataFrame(subject_predictions)
    epoch_frame.to_csv(output_dir / "epoch_predictions.csv", index=False)
    subject_frame.to_csv(output_dir / "subject_predictions.csv", index=False)
    pd.DataFrame(fold_metrics).to_csv(output_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(selected_features).to_csv(output_dir / "selected_features.csv", index=False)
    pd.DataFrame(best_parameters).to_csv(output_dir / "best_svm_parameters.csv", index=False)

    overall = pd.DataFrame([
        metrics_row(epoch_frame["true_label"], epoch_frame["predicted_label"],
                    epoch_frame["score"], "pooled", "epoch"),
        metrics_row(subject_frame["true_label"], subject_frame["predicted_label"],
                    subject_frame["score"], "pooled", "subject"),
    ])
    overall.to_csv(output_dir / "overall_metrics.csv", index=False)
    save_confusion(epoch_frame["true_label"], epoch_frame["predicted_label"], output_dir, "epoch")
    save_confusion(subject_frame["true_label"], subject_frame["predicted_label"], output_dir, "subject")
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as stream:
        json.dump(vars(args), stream, ensure_ascii=False, indent=2)
    print("\nPooled results (subject level is the primary research result):")
    print(overall.to_string(index=False))
    print(f"\nSaved results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Subject-grouped mRMR and adaptive granular-ball classification."""

import argparse
import json
import os
from pathlib import Path

for variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(variable, "1")

import numpy as np
import pandas as pd
from joblib import Memory, Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold

from asd_eeg.data_loader import load_feature_table
from asd_eeg.evaluation import (
    aggregate_subject_scores, effective_group_splits, metrics_row, save_confusion,
)
from asd_eeg.granular_ball import build_pipeline


def evaluate_parameter_set(pipeline, parameters, splits, X, y, groups):
    """Evaluate one parameter set using subject-level inner-fold AUC only."""
    fold_scores = []
    try:
        for inner_train, inner_valid in splits:
            train_subjects = set(groups[inner_train])
            valid_subjects = set(groups[inner_valid])
            if train_subjects & valid_subjects:
                raise RuntimeError("Subject leakage detected in inner split.")
            candidate = clone(pipeline).set_params(**parameters)
            candidate.fit(X[inner_train], y[inner_train])
            epoch_scores = candidate.decision_function(X[inner_valid])
            subjects = aggregate_subject_scores(
                y[inner_valid], epoch_scores, groups[inner_valid]
            )
            if subjects["true_label"].nunique() != 2:
                raise ValueError(
                    "An inner validation fold does not contain both classes."
                )
            fold_scores.append(roc_auc_score(
                subjects["true_label"], subjects["score"]
            ))
    except (ValueError, FloatingPointError, RuntimeError) as error:
        return {
            "parameters": parameters,
            "mean_subject_auc": -np.inf,
            "error": str(error),
        }
    return {
        "parameters": parameters,
        "mean_subject_auc": float(np.mean(fold_scores)),
        "error": None,
    }


def fit_subject_level_search(
    pipeline, parameter_grid, inner_cv, X, y, groups, n_jobs
):
    """Tune without exposing inner validation subjects to granular-ball fit."""
    splits = list(inner_cv.split(X, y, groups))
    parameter_sets = list(ParameterGrid(parameter_grid))
    evaluations = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(evaluate_parameter_set)(
            pipeline, parameters, splits, X, y, groups
        )
        for parameters in parameter_sets
    )
    valid = [
        evaluation for evaluation in evaluations
        if np.isfinite(evaluation["mean_subject_auc"])
    ]
    if not valid:
        details = "; ".join(
            evaluation["error"] or "unknown error"
            for evaluation in evaluations[:3]
        )
        raise RuntimeError(
            "All granular-ball parameter sets failed during inner grouped CV. "
            f"Examples: {details}"
        )
    best = max(valid, key=lambda evaluation: evaluation["mean_subject_auc"])
    model = clone(pipeline).set_params(**best["parameters"])
    model.fit(X, y)
    return model, best["parameters"], best["mean_subject_auc"]


def main():
    parser = argparse.ArgumentParser(
        description="Subject-wise mRMR + granular-ball ASD/TD classification."
    )
    parser.add_argument("--features", required=True)
    parser.add_argument(
        "--output", default="./results_granular_ball_paper_aligned"
    )
    parser.add_argument("--label-column", default="group")
    parser.add_argument("--subject-column", default="subject")
    parser.add_argument("--n-features", type=int, default=50)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--cache-dir",
        default=None,
        help=(
            "Shared joblib cache for the fitted preprocessing pipeline. "
            "Use an ASCII-only path on Windows when n_jobs is greater than 1."
        ),
    )
    # Use one worker on Windows to support non-ASCII temporary paths.
    parser.add_argument("--n-jobs", type=int, default=1 if os.name == "nt" else 2)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = (
        Path(args.cache_dir)
        if args.cache_dir
        else output_dir / ".cache"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    pipeline_memory = Memory(location=str(cache_dir), verbose=0)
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
    # 保存每一折最终入选的高质量粒球，便于分析标签、纯度、半径和深度。
    granular_balls = []

    for fold, (train_index, test_index) in enumerate(
        outer_cv.split(X, y, groups), start=1
    ):
        train_subjects = set(groups[train_index])
        test_subjects = set(groups[test_index])
        if train_subjects & test_subjects:
            raise RuntimeError("Subject leakage detected in outer split.")

        pipeline = build_pipeline(
            args.n_features,
            args.random_state + fold,
            memory=pipeline_memory,
        )
        inner_splits = effective_group_splits(
            y[train_index], groups[train_index], args.inner_folds
        )
        if inner_splits >= 2:
            inner_cv = StratifiedGroupKFold(
                n_splits=inner_splits,
                shuffle=True,
                random_state=args.random_state + 100 + fold,
            )
            # 每组候选参数只在内层训练被试上生成粒球；验证被试先按被试聚合
            # 分段分数，再计算 AUC。外层测试被试完全不参与生成、筛选或调参。
            parameter_grid = [
                {
                    "classifier__split_purity": [0.85],
                    "classifier__split_min_samples": [10],
                    "classifier__selection_purity": [0.85],
                    "classifier__selection_min_samples": [5],
                },
                {
                    "classifier__split_purity": [0.90],
                    "classifier__split_min_samples": [5, 10, 20],
                    "classifier__selection_purity": [0.90],
                    "classifier__selection_min_samples": [5],
                },
                {
                    "classifier__split_purity": [0.95],
                    "classifier__split_min_samples": [10],
                    "classifier__selection_purity": [0.90],
                    "classifier__selection_min_samples": [5, 10],
                },
            ]
            model, parameters, inner_subject_auc = fit_subject_level_search(
                pipeline,
                parameter_grid,
                inner_cv,
                X[train_index],
                y[train_index],
                groups[train_index],
                args.n_jobs,
            )
        else:
            # 内层折数不足时使用固定的粒球参数，保证流程仍可运行。
            model = pipeline.set_params(
                classifier__split_purity=0.90,
                classifier__split_min_samples=10,
                classifier__selection_purity=0.90,
                classifier__selection_min_samples=5,
            )
            model.fit(X[train_index], y[train_index])
            parameters = {
                "classifier__split_purity": 0.90,
                "classifier__split_min_samples": 10,
                "classifier__selection_purity": 0.90,
                "classifier__selection_min_samples": 5,
            }
            inner_subject_auc = np.nan
        best_parameters.append({
            "fold": fold,
            "inner_subject_auc": inner_subject_auc,
            **parameters,
        })

        scores = model.decision_function(X[test_index])
        predictions = (scores >= 0.0).astype(int)
        for row_index, truth, prediction, score in zip(
            test_index, y[test_index], predictions, scores
        ):
            epoch_predictions.append({
                "fold": fold,
                "row_index": int(row_index),
                "subject": groups[row_index],
                "true_label": int(truth),
                "predicted_label": int(prediction),
                "score": float(score),
            })
        fold_metrics.append(metrics_row(
            y[test_index], predictions, scores, fold, "epoch"
        ))

        fold_epoch = pd.DataFrame(epoch_predictions)
        fold_epoch = fold_epoch[fold_epoch["fold"] == fold]
        aggregated = fold_epoch.groupby("subject", as_index=False).agg(
            true_label=("true_label", "first"),
            score=("score", "mean"),
            n_epochs=("row_index", "size"),
        )
        aggregated["predicted_label"] = (
            aggregated["score"] >= 0.0
        ).astype(int)
        aggregated.insert(0, "fold", fold)
        subject_predictions.extend(aggregated.to_dict("records"))
        fold_metrics.append(metrics_row(
            aggregated["true_label"],
            aggregated["predicted_label"],
            aggregated["score"],
            fold,
            "subject",
        ))

        selector = model.named_steps["preprocessor"].named_steps["mrmr"]
        for rank, feature_index in enumerate(
            selector.get_support(indices=True), start=1
        ):
            selected_features.append({
                "fold": fold,
                "rank": rank,
                "feature": feature_names[feature_index],
                "relevance": float(selector.relevance_[feature_index]),
            })
        classifier = model.named_steps["classifier"]
        for ball_id, ball in enumerate(classifier.balls_, start=1):
            granular_balls.append({
                "fold": fold,
                "ball_id": ball_id,
                "label": "ASD" if ball["label"] == 1 else "TD",
                "n_samples": len(ball["indices"]),
                "purity": ball["purity"],
                "radius": ball["radius"],
                "depth": ball["depth"],
                "restart": ball["restart"],
            })
        print(
            f"Fold {fold}/{outer_splits}: "
            f"train subjects={len(train_subjects)}, "
            f"test subjects={len(test_subjects)}, "
            f"selected features={len(selector.selected_indices_)}, "
            f"quality granular balls={len(classifier.balls_)}, "
            f"candidate leaves={len(classifier.candidate_balls_)}, "
            f"restart={classifier.best_restart_}"
        )

    epoch_frame = pd.DataFrame(epoch_predictions)
    subject_frame = pd.DataFrame(subject_predictions)
    epoch_frame.to_csv(output_dir / "epoch_predictions.csv", index=False)
    subject_frame.to_csv(output_dir / "subject_predictions.csv", index=False)
    pd.DataFrame(fold_metrics).to_csv(
        output_dir / "fold_metrics.csv", index=False
    )
    pd.DataFrame(selected_features).to_csv(
        output_dir / "selected_features.csv", index=False
    )
    pd.DataFrame(best_parameters).to_csv(
        output_dir / "best_granular_ball_parameters.csv", index=False
    )
    pd.DataFrame(granular_balls).to_csv(
        output_dir / "granular_balls.csv", index=False
    )

    overall = pd.DataFrame([
        metrics_row(
            epoch_frame["true_label"], epoch_frame["predicted_label"],
            epoch_frame["score"], "pooled", "epoch",
        ),
        metrics_row(
            subject_frame["true_label"], subject_frame["predicted_label"],
            subject_frame["score"], "pooled", "subject",
        ),
    ])
    overall.to_csv(output_dir / "overall_metrics.csv", index=False)
    save_confusion(
        epoch_frame["true_label"], epoch_frame["predicted_label"],
        output_dir, "epoch", title="mRMR + Granular Ball",
    )
    save_confusion(
        subject_frame["true_label"], subject_frame["predicted_label"],
        output_dir, "subject", title="mRMR + Granular Ball",
    )
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as stream:
        json.dump(vars(args), stream, ensure_ascii=False, indent=2)
    print("\nPooled results (subject level is the primary research result):")
    print(overall.to_string(index=False))
    print(f"\nSaved results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()

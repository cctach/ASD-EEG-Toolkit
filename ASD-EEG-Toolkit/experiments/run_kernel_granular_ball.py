#!/usr/bin/env python
"""Subject-grouped mRMR, kernel granular-ball feature selection and RBF-SVM."""

from __future__ import annotations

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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC

from asd_eeg.data_loader import load_feature_table
from asd_eeg.evaluation import (
    aggregate_subject_scores, effective_group_splits, metrics_row, save_confusion, subject_auc,
)
from asd_eeg.feature_selection import fit_preprocessor
from asd_eeg.granular_ball import KernelGranularBallFeatureSelector


def parse_number_list(value, cast=float):
    values = [cast(item.strip()) for item in str(value).split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Expected a comma-separated non-empty list.")
    return values


def build_selector(args, purity, n_features, random_state):
    return KernelGranularBallFeatureSelector(
        n_features=n_features,
        purity_threshold=purity,
        min_samples=args.gb_min_samples,
        min_subjects=args.gb_min_subjects,
        max_depth=args.gb_max_depth,
        min_purity_improvement=args.gb_min_purity_improvement,
        radius_quantile=args.gb_radius_quantile,
        kernel_gamma=args.gb_kernel_gamma,
        max_fit_samples=args.gb_max_fit_samples,
        ball_count_weight=args.gb_ball_count_weight,
        information_loss_weight=args.gb_information_loss_weight,
        subject_concentration_weight=args.gb_subject_concentration_weight,
        margin_weight=args.gb_margin_weight,
        redundancy_weight=args.gb_redundancy_weight,
        prior_relevance_weight=args.gb_prior_relevance_weight,
        structural_score_tolerance=args.gb_structural_score_tolerance,
        min_class_coverage=args.gb_min_class_coverage,
        construction_mode=args.gb_construction_mode,
        exact_feature_rebuild=args.exact_feature_rebuild,
        random_state=random_state,
    )


def choose_best(rows, keys):
    frame = pd.DataFrame(rows)
    required_folds = int(frame["inner_fold"].nunique())
    summary = frame.groupby(keys, as_index=False, dropna=False).agg(
        subject_auc=("subject_auc", "mean"),
        valid_folds=("subject_auc", "count"),
    )
    valid = summary[
        np.isfinite(summary["subject_auc"])
        & (summary["valid_folds"] == required_folds)
    ]
    if valid.empty:
        raise RuntimeError("Every inner validation candidate failed.")
    return valid.sort_values("subject_auc", ascending=False).iloc[0].to_dict(), summary


def main():
    parser = argparse.ArgumentParser(
        description="Subject-wise mRMR + kernel granular-ball feature selection + RBF-SVM."
    )
    parser.add_argument("--features", required=True)
    parser.add_argument("--output", default="./results_kernel_granular_ball_svm")
    parser.add_argument("--label-column", default="group")
    parser.add_argument("--subject-column", default="subject")
    parser.add_argument("--mrmr-features", type=int, default=100)
    parser.add_argument("--gb-feature-counts", default="10,20,30,50")
    parser.add_argument("--gb-purity-thresholds", default="0.65,0.75,0.85,0.90")
    parser.add_argument("--gb-min-samples", type=int, default=8)
    parser.add_argument("--gb-min-subjects", type=int, default=2)
    parser.add_argument("--gb-max-depth", type=int, default=12)
    parser.add_argument("--gb-min-purity-improvement", type=float, default=0.01)
    parser.add_argument("--gb-radius-quantile", type=float, default=0.90)
    parser.add_argument("--gb-kernel-gamma", default="scale")
    parser.add_argument("--gb-max-fit-samples", type=int, default=256)
    parser.add_argument("--gb-ball-count-weight", type=float, default=0.04)
    parser.add_argument("--gb-information-loss-weight", type=float, default=0.25)
    parser.add_argument("--gb-subject-concentration-weight", type=float, default=0.15)
    parser.add_argument("--gb-margin-weight", type=float, default=0.25)
    parser.add_argument("--gb-redundancy-weight", type=float, default=0.10)
    parser.add_argument("--gb-prior-relevance-weight", type=float, default=0.25)
    parser.add_argument("--gb-structural-score-tolerance", type=float, default=1e-8)
    parser.add_argument("--gb-min-class-coverage", type=float, default=0.05)
    parser.add_argument(
        "--gb-construction-mode",
        choices=["class_hypersphere", "kernel_2medoids"],
        default="class_hypersphere",
    )
    parser.add_argument(
        "--exact-feature-rebuild",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Rebuild kernel-space balls after deleting each feature (default: on; "
            "--no-exact-feature-rebuild uses a faster fixed-partition approximation)."
        ),
    )
    parser.add_argument("--svm-c-values", default="0.1,1,10")
    parser.add_argument("--svm-gamma-values", default="scale,0.01,0.1")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    feature_counts = parse_number_list(args.gb_feature_counts, int)
    purity_thresholds = parse_number_list(args.gb_purity_thresholds, float)
    if args.gb_construction_mode == "class_hypersphere":
        # Purity is exactly one by construction; there is no reason to run
        # four duplicate searches in class-conditional mode.
        purity_thresholds = [1.0]
    c_values = parse_number_list(args.svm_c_values, float)
    gamma_values = [
        value.strip() if value.strip() == "scale" else float(value)
        for value in args.svm_gamma_values.split(",") if value.strip()
    ]
    if args.gb_kernel_gamma != "scale":
        args.gb_kernel_gamma = float(args.gb_kernel_gamma)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    X, y, groups, feature_names = load_feature_table(
        args.features, args.label_column, args.subject_column
    )
    outer_splits = effective_group_splits(y, groups, args.outer_folds)
    outer_cv = StratifiedGroupKFold(
        n_splits=outer_splits, shuffle=True, random_state=args.random_state
    )

    epoch_predictions, subject_predictions = [], []
    fold_metrics, selected_features, feature_scores = [], [], []
    best_parameters, ball_rows, inner_rows = [], [], []

    for fold, (train_index, test_index) in enumerate(
        outer_cv.split(X, y, groups), start=1
    ):
        if set(groups[train_index]) & set(groups[test_index]):
            raise RuntimeError("Subject leakage detected in outer split.")
        inner_splits = effective_group_splits(
            y[train_index], groups[train_index], args.inner_folds
        )
        inner_cv = StratifiedGroupKFold(
            n_splits=inner_splits, shuffle=True,
            random_state=args.random_state + 100 + fold,
        )
        cached = []
        selector_search_rows = []
        for inner_fold, (inner_train, inner_valid) in enumerate(
            inner_cv.split(X[train_index], y[train_index], groups[train_index]),
            start=1,
        ):
            tr = train_index[inner_train]
            va = train_index[inner_valid]
            preprocessor, Xtr = fit_preprocessor(
                X[tr], y[tr], args.mrmr_features,
                args.random_state + 1000 * fold + inner_fold,
            )
            Xva = preprocessor.transform(X[va])
            mrmr_indices_inner = preprocessor.mrmr.get_support(indices=True)
            prior_inner = preprocessor.mrmr.relevance_[mrmr_indices_inner]
            selectors = {}
            for purity in purity_thresholds:
                selector = build_selector(
                    args, purity, max(feature_counts),
                    args.random_state + 10000 * fold + 100 * inner_fold + int(purity * 100),
                )
                selector.fit(
                    Xtr, y[tr], groups[tr], prior_scores=prior_inner
                )
                selectors[purity] = selector
                for count in feature_counts:
                    valid_structure = bool(
                        selector.valid_structure_
                        and selector.eligible_feature_count_ > 0
                    )
                    if not valid_structure:
                        selector_search_rows.append({
                            "fold": fold, "inner_fold": inner_fold,
                            "stage": "selector", "selection_mode": "kernel_gb",
                            "purity": purity, "n_features": count,
                            "effective_features": 0, "valid_structure": 0,
                            "C": 1.0, "gamma": "scale", "subject_auc": np.nan,
                        })
                        continue
                    Xtr_selected = selector.transform_top(Xtr, count)
                    Xva_selected = selector.transform_top(Xva, count)
                    model = SVC(
                        kernel="rbf", C=1.0, gamma="scale",
                        class_weight="balanced",
                    )
                    model.fit(Xtr_selected, y[tr])
                    scores = model.decision_function(Xva_selected)
                    selector_search_rows.append({
                        "fold": fold, "inner_fold": inner_fold,
                        "stage": "selector", "selection_mode": "kernel_gb",
                        "purity": purity, "n_features": count,
                        "effective_features": Xtr_selected.shape[1],
                        "valid_structure": 1, "C": 1.0, "gamma": "scale",
                        "subject_auc": subject_auc(y[va], scores, groups[va]),
                    })
            cached.append((tr, va, Xtr, Xva, selectors))

        # Fit the selected structure on the complete outer training fold
        # before SVM tuning. If the structure cannot represent both classes,
        # it is rejected and the pipeline falls back to the proven mRMR order.
        fallback_reason = ""
        try:
            best_selector, selector_summary = choose_best(
                selector_search_rows, ["selection_mode", "purity", "n_features"]
            )
            selection_mode = "kernel_gb"
            best_purity = float(best_selector["purity"])
            best_count = int(best_selector["n_features"])
        except RuntimeError:
            best_selector = {"subject_auc": np.nan}
            selection_mode = "mrmr_fallback"
            best_purity = np.nan
            best_count = min(50, args.mrmr_features)
            fallback_reason = "no_valid_kernel_structure_in_all_inner_folds"

        preprocessor, Xtrain = fit_preprocessor(
            X[train_index], y[train_index], args.mrmr_features,
            args.random_state + fold,
        )
        Xtest = preprocessor.transform(X[test_index])
        mrmr_indices = preprocessor.mrmr.get_support(indices=True)
        prior_full = preprocessor.mrmr.relevance_[mrmr_indices]
        selector = None
        if selection_mode == "kernel_gb":
            selector = build_selector(
                args, best_purity, best_count,
                args.random_state + 20000 + fold,
            )
            selector.fit(
                Xtrain, y[train_index], groups[train_index],
                prior_scores=prior_full,
            )
            if not selector.valid_structure_:
                selection_mode = "mrmr_fallback"
                best_count = min(50, args.mrmr_features)
                fallback_reason = "invalid_kernel_structure_on_outer_training_fold"

        svm_search_rows = []
        for inner_fold, (tr, va, Xtr, Xva, selectors) in enumerate(cached, start=1):
            if selection_mode == "kernel_gb":
                inner_selector = selectors[best_purity]
                Xtr_selected = inner_selector.transform_top(Xtr, best_count)
                Xva_selected = inner_selector.transform_top(Xva, best_count)
            else:
                effective = min(best_count, Xtr.shape[1])
                Xtr_selected = Xtr[:, :effective]
                Xva_selected = Xva[:, :effective]
            for C in c_values:
                for gamma in gamma_values:
                    model = SVC(
                        kernel="rbf", C=C, gamma=gamma,
                        class_weight="balanced",
                    )
                    model.fit(Xtr_selected, y[tr])
                    scores = model.decision_function(Xva_selected)
                    svm_search_rows.append({
                        "fold": fold, "inner_fold": inner_fold,
                        "stage": "svm", "selection_mode": selection_mode,
                        "purity": best_purity,
                        "n_features": best_count, "C": C, "gamma": str(gamma),
                        "subject_auc": subject_auc(y[va], scores, groups[va]),
                    })
        best_svm, svm_summary = choose_best(svm_search_rows, ["C", "gamma"])
        best_C = float(best_svm["C"])
        best_gamma = best_svm["gamma"]
        best_gamma = "scale" if best_gamma == "scale" else float(best_gamma)
        inner_rows.extend(selector_search_rows)
        inner_rows.extend(svm_search_rows)
        if selection_mode == "kernel_gb":
            Xtrain_selected = selector.transform_top(Xtrain, best_count)
            Xtest_selected = selector.transform_top(Xtest, best_count)
        else:
            effective = min(best_count, Xtrain.shape[1])
            Xtrain_selected = Xtrain[:, :effective]
            Xtest_selected = Xtest[:, :effective]
        classifier = SVC(
            kernel="rbf", C=best_C, gamma=best_gamma,
            class_weight="balanced",
        )
        classifier.fit(Xtrain_selected, y[train_index])
        scores = classifier.decision_function(Xtest_selected)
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

        if selection_mode == "kernel_gb":
            selected_local_indices = selector.ranking_[
                :min(best_count, selector.eligible_feature_count_)
            ]
        else:
            selected_local_indices = np.arange(min(best_count, len(mrmr_indices)))
        for rank, local_index in enumerate(selected_local_indices, start=1):
            original_index = int(mrmr_indices[local_index])
            selected_features.append({
                "fold": fold, "rank": rank,
                "selection_mode": selection_mode,
                "feature": feature_names[original_index],
                "gb_structural_score": (
                    selector.structural_scores_[local_index]
                    if selector is not None else np.nan
                ),
                "mrmr_relevance": preprocessor.mrmr.relevance_[original_index],
            })
        if selector is not None:
            for local_index, original_index in enumerate(mrmr_indices):
                feature_scores.append({
                    "fold": fold, "feature": feature_names[int(original_index)],
                    "gb_structural_score": selector.structural_scores_[local_index],
                    "mrmr_relevance": prior_full[local_index],
                    "eligible": int(
                        selector.structural_scores_[local_index]
                        >= -float(args.gb_structural_score_tolerance)
                    ),
                    "gb_rank": int(
                        np.flatnonzero(selector.ranking_ == local_index)[0] + 1
                    ),
                })
            for record in selector.ball_records():
                ball_rows.append({"fold": fold, **record})
        quality = selector.quality_ if selector is not None else {}
        best_parameters.append({
            "fold": fold,
            "inner_selector_auc": best_selector["subject_auc"],
            "inner_svm_auc": best_svm["subject_auc"],
            "selection_mode": selection_mode,
            "fallback_reason": fallback_reason,
            "mrmr_features": min(args.mrmr_features, X.shape[1]),
            "requested_features": best_count,
            "effective_features": Xtrain_selected.shape[1],
            "gb_purity": best_purity,
            "gb_kernel_gamma": (
                selector.resolved_gamma_ if selector is not None else np.nan
            ),
            "gb_coverage": quality.get("coverage", np.nan),
            "gb_td_coverage": quality.get("td_coverage", np.nan),
            "gb_asd_coverage": quality.get("asd_coverage", np.nan),
            "gb_information_loss": quality.get("information_loss", np.nan),
            "gb_subject_concentration": quality.get("subject_concentration", np.nan),
            "gb_margin": quality.get("margin", np.nan),
            "gb_overlap": quality.get("overlap", np.nan),
            "gb_balls": quality.get("n_balls", 0),
            "gb_quality_balls": quality.get("n_quality_balls", 0),
            "svm_C": best_C, "svm_gamma": str(best_gamma),
        })
        print(
            f"Fold {fold}/{outer_splits}: mode={selection_mode}, "
            f"features={Xtrain_selected.shape[1]}, "
            f"balls={len(selector.balls_) if selector is not None else 0}, "
            f"quality={quality.get('n_quality_balls', 0)}, "
            f"subjects={len(np.unique(groups[test_index]))}"
        )

    epoch_frame = pd.DataFrame(epoch_predictions)
    subject_frame = pd.DataFrame(subject_predictions)
    epoch_frame.to_csv(output_dir / "epoch_predictions.csv", index=False)
    subject_frame.to_csv(output_dir / "subject_predictions.csv", index=False)
    pd.DataFrame(fold_metrics).to_csv(output_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(selected_features).to_csv(output_dir / "selected_features.csv", index=False)
    pd.DataFrame(feature_scores).to_csv(output_dir / "kernel_gb_feature_scores.csv", index=False)
    pd.DataFrame(best_parameters).to_csv(output_dir / "best_parameters.csv", index=False)
    pd.DataFrame(ball_rows).to_csv(output_dir / "kernel_granular_balls.csv", index=False)
    pd.DataFrame(inner_rows).to_csv(output_dir / "inner_search_scores.csv", index=False)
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
        epoch_frame["true_label"], epoch_frame["predicted_label"], output_dir, "epoch",
        title="mRMR + Kernel-GB FS + SVM",
    )
    save_confusion(
        subject_frame["true_label"], subject_frame["predicted_label"], output_dir, "subject",
        title="mRMR + Kernel-GB FS + SVM",
    )
    config = vars(args).copy()
    config.update({
        "gb_feature_counts_parsed": feature_counts,
        "gb_purity_thresholds_parsed": purity_thresholds,
        "svm_c_values_parsed": c_values,
        "svm_gamma_values_parsed": gamma_values,
        "selection_note": (
            "Exact leave-one-feature-out structure rebuilding is enabled by "
            "default; --no-exact-feature-rebuild enables a faster approximate "
            "fixed-partition score."
        ),
    })
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2)
    print("\nPooled results:")
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()

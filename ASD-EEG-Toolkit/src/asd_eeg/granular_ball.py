"""Adaptive granular-ball classification and kernel-space feature ranking."""

from __future__ import annotations

import math

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .feature_selection import MRMRSelector


class GranularBallClassifier(ClassifierMixin, BaseEstimator):
    """Paper-aligned closed-set adaptive granular-ball classifier.

    ``split_purity``/``split_min_samples`` correspond to the paper's p_l/n_l
    splitting limits. ``selection_purity``/``selection_min_samples`` correspond
    to p_t/n_t and determine which leaf balls may define decision boundaries.
    """

    def __init__(
        self,
        split_purity=0.90,
        split_min_samples=10,
        selection_purity=0.90,
        selection_min_samples=5,
        n_restarts=3,
        random_state=42,
    ):
        self.split_purity = split_purity
        self.split_min_samples = split_min_samples
        self.selection_purity = selection_purity
        self.selection_min_samples = selection_min_samples
        self.n_restarts = n_restarts
        self.random_state = random_state

    @staticmethod
    def _purity(y):
        # 粒球纯度 = 球内多数类样本数 / 球内总样本数；label 是多数类标签。
        counts = np.bincount(y.astype(int), minlength=2)
        return float(np.max(counts) / len(y)), int(np.argmax(counts))

    def _make_ball(self, X, y, indices, depth):
        # 根据一组样本创建粒球的几何与类别描述。
        points = X[indices]
        purity, label = self._purity(y[indices])
        center = np.mean(points, axis=0)
        distances = np.linalg.norm(points - center, axis=1)
        # 论文定义：半径是球内所有样本到球心的平均欧氏距离。
        radius = float(np.mean(distances)) if len(distances) else 0.0
        return {
            "indices": np.asarray(indices, dtype=int),
            "center": center,
            "radius": max(radius, 1e-12),
            "label": label,
            "purity": purity,
            "depth": int(depth),
        }

    @staticmethod
    def _validate_fraction(name, value):
        if not 0.0 < float(value) <= 1.0:
            raise ValueError(f"{name} must be in (0, 1], got {value!r}.")

    def _split_ball(self, X, y, indices, rng):
        """Select one pseudo-centroid per class and assign by Euclidean distance."""
        labels = np.unique(y[indices])
        if len(labels) < 2:
            return None

        pseudo_indices = []
        local_labels = y[indices]
        for label in labels:
            candidates = indices[local_labels == label]
            pseudo_indices.append(int(rng.choice(candidates)))
        pseudo_centers = X[np.asarray(pseudo_indices, dtype=int)]

        distances = np.linalg.norm(
            X[indices, None, :] - pseudo_centers[None, :, :], axis=2
        )
        assignments = np.argmin(distances, axis=1)
        children = [
            indices[assignments == child]
            for child in range(len(pseudo_centers))
        ]
        if any(len(child) == 0 for child in children):
            return None
        return children

    def _generate_leaves(self, X, y, rng):
        queue = [(np.arange(len(y), dtype=int), 0)]
        leaves = []
        while queue:
            indices, depth = queue.pop(0)
            ball = self._make_ball(X, y, indices, depth)
            should_split = (
                ball["purity"] < self.split_purity
                and len(indices) > self.split_min_samples
            )
            if not should_split:
                leaves.append(ball)
                continue

            children = self._split_ball(X, y, indices, rng)
            if children is None:
                leaves.append(ball)
                continue
            queue.extend((child, depth + 1) for child in children)
        return leaves

    def _select_quality_balls(self, leaves):
        return [
            ball for ball in leaves
            if ball["purity"] >= self.selection_purity
            and len(ball["indices"]) >= self.selection_min_samples
        ]

    def fit(self, X, y):
        # 每次 fit 只接收当前交叉验证训练折的数据，并在该折内部生成粒球。
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y)
        if not np.array_equal(self.classes_, np.array([0, 1])):
            raise ValueError("GranularBallClassifier requires binary labels 0 and 1.")

        self._validate_fraction("split_purity", self.split_purity)
        self._validate_fraction("selection_purity", self.selection_purity)
        if int(self.split_min_samples) < 1:
            raise ValueError("split_min_samples must be at least 1.")
        if int(self.selection_min_samples) < 1:
            raise ValueError("selection_min_samples must be at least 1.")
        if int(self.n_restarts) < 1:
            raise ValueError("n_restarts must be at least 1.")

        best = None
        for restart in range(int(self.n_restarts)):
            rng = np.random.default_rng(
                int(self.random_state) + restart * 104729
            )
            leaves = self._generate_leaves(X, y, rng)
            selected = self._select_quality_balls(leaves)
            present = {ball["label"] for ball in selected}
            if present != {0, 1}:
                continue

            # Prefer restarts that cover more reliable training samples. The
            # last term provides a deterministic preference for fewer balls.
            quality_coverage = sum(
                len(ball["indices"]) * ball["purity"] for ball in selected
            ) / len(y)
            coverage = sum(len(ball["indices"]) for ball in selected) / len(y)
            score = (quality_coverage, coverage, -len(selected))
            if best is None or score > best[0]:
                best = (score, restart, leaves, selected)

        if best is None:
            raise ValueError(
                "No restart produced selected granular balls for both TD and "
                "ASD. Lower selection_purity/selection_min_samples or adjust "
                "the split limits."
            )

        (
            self.restart_score_,
            self.best_restart_,
            self.candidate_balls_,
            self.balls_,
        ) = best
        for ball in self.balls_:
            ball["restart"] = int(self.best_restart_)
        self.n_features_in_ = X.shape[1]
        return self

    def _class_costs(self, X):
        # 闭集模式：对每个类别保留到其高质量粒球的最小 distance/radius。
        # 小于等于 1 表示样本落在该球的平均半径边界内；如果没有球覆盖，
        # 仍用最小归一化距离在 ASD/TD 之间作出闭集预测。
        X = np.asarray(X, dtype=float)
        costs = np.full((len(X), 2), np.inf)
        for ball in self.balls_:
            distance = np.linalg.norm(X - ball["center"], axis=1)
            normalized_distance = distance / ball["radius"]
            costs[:, ball["label"]] = np.minimum(
                costs[:, ball["label"]], normalized_distance
            )
        return costs

    def decision_function(self, X):
        # 分数 = TD 最小代价 - ASD 最小代价；分数越大越倾向 ASD。
        costs = self._class_costs(X)
        return costs[:, 0] - costs[:, 1]

    def predict(self, X):
        return (self.decision_function(X) >= 0.0).astype(int)

    def predict_proba(self, X):
        decision = np.clip(self.decision_function(X), -40, 40)
        probability_asd = 1.0 / (1.0 + np.exp(-decision))
        return np.column_stack([1.0 - probability_asd, probability_asd])


def build_pipeline(n_features, random_state, memory=None):
    # 把三个确定性的特征转换步骤封装为一个子管道。外层 Pipeline 只缓存
    # 子管道最终的 50 维输出，避免同时缓存填补、标准化后的 2016 维矩阵。
    preprocessor = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("mrmr", MRMRSelector(n_features=n_features, random_state=random_state)),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", GranularBallClassifier(random_state=random_state)),
    ], memory=memory)


class KernelGranularBallFeatureSelector(BaseEstimator, TransformerMixin):
    """Rank features by preservation of an RBF-kernel granular-ball structure."""

    def __init__(
        self,
        n_features=30,
        purity_threshold=0.75,
        min_samples=8,
        min_subjects=2,
        max_depth=12,
        min_purity_improvement=0.01,
        radius_quantile=0.90,
        kernel_gamma="scale",
        max_fit_samples=256,
        ball_count_weight=0.04,
        information_loss_weight=0.25,
        subject_concentration_weight=0.15,
        margin_weight=0.25,
        redundancy_weight=0.10,
        prior_relevance_weight=0.25,
        structural_score_tolerance=1e-8,
        min_class_coverage=0.05,
        construction_mode="class_hypersphere",
        exact_feature_rebuild=True,
        random_state=42,
    ):
        self.n_features = n_features
        self.purity_threshold = purity_threshold
        self.min_samples = min_samples
        self.min_subjects = min_subjects
        self.max_depth = max_depth
        self.min_purity_improvement = min_purity_improvement
        self.radius_quantile = radius_quantile
        self.kernel_gamma = kernel_gamma
        self.max_fit_samples = max_fit_samples
        self.ball_count_weight = ball_count_weight
        self.information_loss_weight = information_loss_weight
        self.subject_concentration_weight = subject_concentration_weight
        self.margin_weight = margin_weight
        self.redundancy_weight = redundancy_weight
        self.prior_relevance_weight = prior_relevance_weight
        self.structural_score_tolerance = structural_score_tolerance
        self.min_class_coverage = min_class_coverage
        self.construction_mode = construction_mode
        self.exact_feature_rebuild = exact_feature_rebuild
        self.random_state = random_state

    @staticmethod
    def _subject_balanced_indices(groups, maximum, rng):
        groups = np.asarray(groups, dtype=str)
        unique = np.unique(groups)
        shuffled = {}
        for subject in unique:
            indices = np.flatnonzero(groups == subject).copy()
            rng.shuffle(indices)
            shuffled[subject] = indices.tolist()
        selected = []
        position = {subject: 0 for subject in unique}
        while len(selected) < min(int(maximum), len(groups)):
            added = False
            order = unique.copy()
            rng.shuffle(order)
            for subject in order:
                pos = position[subject]
                if pos < len(shuffled[subject]):
                    selected.append(shuffled[subject][pos])
                    position[subject] += 1
                    added = True
                    if len(selected) >= min(int(maximum), len(groups)):
                        break
            if not added:
                break
        return np.asarray(sorted(selected), dtype=int)

    @staticmethod
    def _subject_weights(groups):
        groups = np.asarray(groups, dtype=str)
        _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
        weights = 1.0 / counts[inverse]
        return weights / np.sum(weights)

    def _resolve_gamma(self, X):
        if isinstance(self.kernel_gamma, str):
            if self.kernel_gamma != "scale":
                raise ValueError("kernel_gamma must be 'scale' or a positive float.")
            variance = float(np.var(X))
            return 1.0 / (X.shape[1] * variance) if variance > 1e-15 else 1.0
        gamma = float(self.kernel_gamma)
        if gamma <= 0:
            raise ValueError("kernel_gamma must be positive.")
        return gamma

    def _kernel(self, X, gamma=None):
        # Resolve gamma once on the complete candidate space.  During
        # leave-one-feature-out scoring the same value must be reused;
        # recomputing ``scale`` after deletion cancels most of the distance
        # change and makes structurally different features receive zero score.
        gamma = self._resolve_gamma(X) if gamma is None else float(gamma)
        norms = np.sum(X * X, axis=1)
        squared = norms[:, None] + norms[None, :] - 2.0 * X.dot(X.T)
        np.maximum(squared, 0.0, out=squared)
        return np.exp(-gamma * squared), gamma

    @staticmethod
    def _weighted_purity(y, indices, weights):
        local_weights = weights[indices]
        class_weights = np.bincount(
            y[indices].astype(int), weights=local_weights, minlength=2
        )
        label = int(np.argmax(class_weights))
        total = float(np.sum(class_weights))
        return float(class_weights[label] / total), label

    def _make_ball(self, K, y, groups, weights, indices, depth):
        indices = np.asarray(indices, dtype=int)
        local = weights[indices]
        local = local / np.sum(local)
        block = K[np.ix_(indices, indices)]
        center_norm = float(local @ block @ local)
        distances2 = (
            np.diag(block) - 2.0 * block.dot(local) + center_norm
        )
        distances = np.sqrt(np.maximum(distances2, 0.0))
        purity, label = self._weighted_purity(y, indices, weights)
        subject_values, subject_counts = np.unique(groups[indices], return_counts=True)
        radius = float(np.quantile(distances, self.radius_quantile))
        return {
            "indices": indices,
            "depth": int(depth),
            "purity": purity,
            "label": label,
            "radius": max(radius, 1e-12),
            "center_norm": center_norm,
            "center_weights": local,
            "n_subjects": int(len(subject_values)),
            "max_subject_fraction": float(np.max(subject_counts) / len(indices)),
            "weight": float(np.sum(weights[indices])),
        }

    @staticmethod
    def _kernel_distance_matrix(K, indices):
        block = K[np.ix_(indices, indices)]
        diagonal = np.diag(block)
        distances = diagonal[:, None] + diagonal[None, :] - 2.0 * block
        np.maximum(distances, 0.0, out=distances)
        return distances

    def _split_ball(self, K, groups, indices):
        indices = np.asarray(indices, dtype=int)
        distances = self._kernel_distance_matrix(K, indices)
        first, second = np.unravel_index(np.argmax(distances), distances.shape)
        if first == second or distances[first, second] <= 1e-15:
            return None
        medoids = np.array([first, second], dtype=int)
        assignments = None
        for _ in range(5):
            new_assignments = np.argmin(distances[:, medoids], axis=1)
            if assignments is not None and np.array_equal(assignments, new_assignments):
                break
            assignments = new_assignments
            new_medoids = medoids.copy()
            for child in (0, 1):
                members = np.flatnonzero(assignments == child)
                if len(members) == 0:
                    return None
                within = distances[np.ix_(members, members)]
                new_medoids[child] = members[int(np.argmin(np.sum(within, axis=1)))]
            medoids = new_medoids
        children = [indices[assignments == child] for child in (0, 1)]
        if any(len(child) < int(self.min_samples) for child in children):
            return None
        if any(len(np.unique(groups[child])) < int(self.min_subjects) for child in children):
            return None
        return children

    def _generate_balls(self, K, y, groups, weights):
        queue = [(np.arange(len(y), dtype=int), 0)]
        leaves = []
        while queue:
            indices, depth = queue.pop(0)
            ball = self._make_ball(K, y, groups, weights, indices, depth)
            stop = (
                ball["purity"] >= float(self.purity_threshold)
                or len(indices) < 2 * int(self.min_samples)
                or ball["n_subjects"] < 2 * int(self.min_subjects)
                or depth >= int(self.max_depth)
            )
            if stop:
                leaves.append(ball)
                continue
            children = self._split_ball(K, groups, indices)
            if children is None:
                leaves.append(ball)
                continue
            child_balls = [
                self._make_ball(K, y, groups, weights, child, depth + 1)
                for child in children
            ]
            child_purity = sum(item["weight"] * item["purity"] for item in child_balls)
            parent_purity = ball["weight"] * ball["purity"]
            improvement = (child_purity - parent_purity) / max(ball["weight"], 1e-15)
            if improvement < float(self.min_purity_improvement):
                leaves.append(ball)
            else:
                queue.extend((child, depth + 1) for child in children)
        return leaves

    def _recalculate_balls(self, K, y, groups, weights, template):
        return [
            self._make_ball(
                K, y, groups, weights, ball["indices"], ball["depth"]
            )
            for ball in template
        ]

    def _generate_class_hyperspheres(self, K, y, groups, weights):
        """Construct one RBF-kernel hypersphere for each diagnosis.

        Unlike the former global unsupervised split, this follows the HNRS
        idea of describing every known class in kernel space.  A sphere is
        estimated only from samples of its own class, so its center cannot be
        pulled toward the opposite diagnosis by a mixed root ball.
        """
        balls = []
        for label in (0, 1):
            indices = np.flatnonzero(y == label)
            if len(indices) < int(self.min_samples):
                continue
            if len(np.unique(groups[indices])) < int(self.min_subjects):
                continue
            ball = self._make_ball(K, y, groups, weights, indices, 0)
            ball["purity"] = 1.0
            ball["label"] = label
            balls.append(ball)
        return balls

    @staticmethod
    def _distances_to_ball(K, ball):
        indices = ball["indices"]
        local = ball["center_weights"]
        cross = K[:, indices].dot(local)
        squared = np.diag(K) - 2.0 * cross + ball["center_norm"]
        return np.sqrt(np.maximum(squared, 0.0))

    def _hypersphere_quality(self, K, y, groups, weights, balls):
        """Evaluate the generated positive domain of class hyperspheres."""
        by_label = {ball["label"]: ball for ball in balls}
        if set(by_label) != {0, 1}:
            return {
                "objective": -np.inf,
                "coverage": 0.0,
                "td_coverage": 0.0,
                "asd_coverage": 0.0,
                "information_loss": 1.0,
                "subject_concentration": 1.0,
                "margin": 0.0,
                "n_balls": len(balls),
                "n_quality_balls": 0,
                "overlap": 1.0,
            }
        distances = {
            label: self._distances_to_ball(K, by_label[label])
            for label in (0, 1)
        }
        inside = {
            label: distances[label] <= by_label[label]["radius"]
            for label in (0, 1)
        }
        class_coverage = {}
        positive_masks = {}
        class_margins = []
        for label in (0, 1):
            mask = y == label
            positive = mask & inside[label] & ~inside[1 - label]
            positive_masks[label] = positive
            denominator = float(np.sum(weights[mask]))
            class_coverage[label] = float(
                np.sum(weights[positive]) / max(denominator, 1e-15)
            )
            own = distances[label][mask] / by_label[label]["radius"]
            other = distances[1 - label][mask] / by_label[1 - label]["radius"]
            # Continuous margin prevents a discrete positive-domain tie from
            # assigning zero importance to every feature.
            normalized_margin = np.tanh(other - own)
            local_weights = weights[mask] / max(np.sum(weights[mask]), 1e-15)
            class_margins.append(float(np.sum(local_weights * normalized_margin)))
        coverage = float(np.mean([class_coverage[0], class_coverage[1]]))
        overlap_mask = inside[0] & inside[1]
        overlap = float(np.sum(weights[overlap_mask]))
        margin = float((np.mean(class_margins) + 1.0) / 2.0)
        concentration = float(sum(
            ball["weight"] * ball["max_subject_fraction"] for ball in balls
        ))
        information_loss = overlap
        objective = (
            coverage
            - float(self.information_loss_weight) * overlap
            - float(self.subject_concentration_weight) * concentration
            + float(self.margin_weight) * margin
        )
        for label in (0, 1):
            by_label[label]["positive_coverage"] = class_coverage[label]
        n_quality = sum(
            class_coverage[label] >= float(self.min_class_coverage)
            for label in (0, 1)
        )
        return {
            "objective": float(objective),
            "coverage": coverage,
            "td_coverage": float(class_coverage[0]),
            "asd_coverage": float(class_coverage[1]),
            "information_loss": information_loss,
            "subject_concentration": concentration,
            "margin": margin,
            "n_balls": len(balls),
            "n_quality_balls": int(n_quality),
            "overlap": overlap,
        }

    @staticmethod
    def _center_distance(K, first, second):
        ia, ib = first["indices"], second["indices"]
        wa, wb = first["center_weights"], second["center_weights"]
        cross = float(wa @ K[np.ix_(ia, ib)] @ wb)
        squared = first["center_norm"] + second["center_norm"] - 2.0 * cross
        return math.sqrt(max(squared, 0.0))

    def _quality(self, K, balls):
        useful = [
            ball for ball in balls
            if ball["purity"] >= float(self.purity_threshold)
            and ball["n_subjects"] >= int(self.min_subjects)
        ]
        class_total = {
            label: float(sum(ball["weight"] for ball in balls if ball["label"] == label))
            for label in (0, 1)
        }
        class_covered = {
            label: float(sum(ball["weight"] for ball in useful if ball["label"] == label))
            for label in (0, 1)
        }
        class_coverage = {
            label: class_covered[label] / max(class_total[label], 1e-15)
            for label in (0, 1)
        }
        # Macro coverage prevents the majority diagnosis from dominating the
        # feature score when group sizes or epoch counts are imbalanced.
        coverage = float(np.mean([class_coverage[0], class_coverage[1]]))
        information_loss = 0.0
        concentration = 0.0
        for ball in balls:
            error = min(max(1.0 - ball["purity"], 1e-12), 1.0 - 1e-12)
            entropy = -(error * math.log(error) + (1.0 - error) * math.log(1.0 - error))
            information_loss += ball["weight"] * entropy
            concentration += ball["weight"] * ball["max_subject_fraction"]
        opposite_margins = []
        for i, first in enumerate(useful):
            candidates = [ball for ball in useful if ball["label"] != first["label"]]
            if not candidates:
                continue
            values = []
            for second in candidates:
                distance = self._center_distance(K, first, second)
                scale = first["radius"] + second["radius"] + 1e-12
                gap = (distance - first["radius"] - second["radius"]) / scale
                values.append(1.0 / (1.0 + math.exp(-4.0 * float(np.clip(gap, -20, 20)))))
            opposite_margins.append(min(values))
        margin = float(np.mean(opposite_margins)) if opposite_margins else 0.0
        count_penalty = len(balls) / max(math.sqrt(sum(len(b["indices"]) for b in balls)), 1.0)
        objective = (
            coverage
            - float(self.ball_count_weight) * count_penalty
            - float(self.information_loss_weight) * information_loss
            - float(self.subject_concentration_weight) * concentration
            + float(self.margin_weight) * margin
        )
        return {
            "objective": float(objective),
            "coverage": float(coverage),
            "td_coverage": float(class_coverage[0]),
            "asd_coverage": float(class_coverage[1]),
            "information_loss": float(information_loss),
            "subject_concentration": float(concentration),
            "margin": float(margin),
            "n_balls": int(len(balls)),
            "n_quality_balls": int(len(useful)),
        }

    def _redundancy_aware_ranking(self, X, structural_scores, prior_scores):
        scores = np.asarray(structural_scores, dtype=float)
        prior = np.asarray(prior_scores, dtype=float)
        if len(prior) != X.shape[1]:
            raise ValueError("prior_scores must match the candidate feature count.")
        positive = scores > float(self.structural_score_tolerance)
        neutral = np.abs(scores) <= float(self.structural_score_tolerance)
        negative = scores < -float(self.structural_score_tolerance)
        normalized = np.zeros_like(scores)
        if np.any(positive):
            maximum = float(np.max(scores[positive]))
            normalized[positive] = scores[positive] / max(maximum, 1e-15)
        prior_span = float(np.ptp(prior))
        prior_normalized = (
            (prior - np.min(prior)) / prior_span
            if prior_span > 1e-15 else np.ones_like(prior)
        )
        correlation = np.abs(np.corrcoef(X, rowvar=False))
        np.nan_to_num(correlation, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        selected = []
        # Positive structural evidence comes first. Zero-score ties fall back
        # to mRMR relevance. Negative features are retained only at the tail
        # for diagnostics and can never enter the selected subset.
        tiers = [np.flatnonzero(positive), np.flatnonzero(neutral), np.flatnonzero(negative)]
        for tier_index, tier in enumerate(tiers):
            remaining = set(map(int, tier))
            while remaining:
                best = None
                best_score = -np.inf
                for feature in remaining:
                    redundancy = (
                        float(np.mean(correlation[feature, selected])) if selected else 0.0
                    )
                    if tier_index == 0:
                        score = (
                            normalized[feature]
                            + float(self.prior_relevance_weight) * prior_normalized[feature]
                            - float(self.redundancy_weight) * redundancy
                        )
                    else:
                        score = (
                            prior_normalized[feature]
                            - float(self.redundancy_weight) * redundancy
                        )
                    if score > best_score:
                        best_score = score
                        best = feature
                selected.append(int(best))
                remaining.remove(best)
        return np.asarray(selected, dtype=int), int(np.sum(positive | neutral))

    def fit(self, X, y, groups=None, prior_scores=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        if groups is None:
            groups = np.asarray([f"row-{index}" for index in range(len(y))])
        else:
            groups = np.asarray(groups, dtype=str)
        if X.ndim != 2 or len(X) != len(y) or len(groups) != len(y):
            raise ValueError("X, y, and groups have incompatible shapes.")
        if len(np.unique(y)) != 2:
            raise ValueError("Both TD and ASD are required to fit the selector.")
        if self.construction_mode not in {"class_hypersphere", "kernel_2medoids"}:
            raise ValueError(
                "construction_mode must be 'class_hypersphere' or 'kernel_2medoids'."
            )
        if not 0.5 <= float(self.purity_threshold) <= 1.0:
            raise ValueError("purity_threshold must be in [0.5, 1].")
        rng = np.random.default_rng(self.random_state)
        sample_indices = self._subject_balanced_indices(
            groups, min(int(self.max_fit_samples), len(y)), rng
        )
        Xs, ys, gs = X[sample_indices], y[sample_indices], groups[sample_indices]
        weights = self._subject_weights(gs)
        if prior_scores is None:
            # mRMR output columns are already in greedy selection order.
            prior_scores = np.linspace(1.0, 0.0, X.shape[1], endpoint=False)
        prior_scores = np.asarray(prior_scores, dtype=float)
        kernel, resolved_gamma = self._kernel(Xs)
        if self.construction_mode == "class_hypersphere":
            balls = self._generate_class_hyperspheres(kernel, ys, gs, weights)
            base_quality = self._hypersphere_quality(
                kernel, ys, gs, weights, balls
            )
        else:
            balls = self._generate_balls(kernel, ys, gs, weights)
            base_quality = self._quality(kernel, balls)
        structural_scores = np.empty(X.shape[1], dtype=float)
        for feature in range(X.shape[1]):
            reduced = np.delete(Xs, feature, axis=1)
            # Fixed gamma is essential: it exposes the contribution of the
            # deleted dimension instead of renormalizing it away.
            reduced_kernel, _ = self._kernel(reduced, gamma=resolved_gamma)
            if self.construction_mode == "class_hypersphere":
                reduced_balls = self._generate_class_hyperspheres(
                    reduced_kernel, ys, gs, weights
                )
                reduced_quality = self._hypersphere_quality(
                    reduced_kernel, ys, gs, weights, reduced_balls
                )
            elif self.exact_feature_rebuild:
                reduced_balls = self._generate_balls(
                    reduced_kernel, ys, gs, weights
                )
                reduced_quality = self._quality(reduced_kernel, reduced_balls)
            else:
                reduced_balls = self._recalculate_balls(
                    reduced_kernel, ys, gs, weights, balls
                )
                reduced_quality = self._quality(reduced_kernel, reduced_balls)
            structural_scores[feature] = (
                base_quality["objective"] - reduced_quality["objective"]
            )
        ranking, eligible_count = self._redundancy_aware_ranking(
            Xs, structural_scores, prior_scores
        )
        k = min(max(1, int(self.n_features)), eligible_count)
        self.sample_indices_ = sample_indices
        self.resolved_gamma_ = float(resolved_gamma)
        self.balls_ = balls
        self.quality_ = base_quality
        self.structural_scores_ = structural_scores
        self.prior_scores_ = prior_scores
        self.ranking_ = ranking
        self.selected_indices_ = ranking[:k]
        self.eligible_feature_count_ = eligible_count
        self.valid_structure_ = bool(
            base_quality["td_coverage"] >= float(self.min_class_coverage)
            and base_quality["asd_coverage"] >= float(self.min_class_coverage)
            and base_quality["n_quality_balls"] >= 2
            and eligible_count > 0
        )
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.selected_indices_]

    def transform_top(self, X, n_features):
        k = min(max(1, int(n_features)), self.eligible_feature_count_)
        return np.asarray(X, dtype=float)[:, self.ranking_[:k]]

    def get_support(self, indices=False):
        if indices:
            return self.selected_indices_.copy()
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.selected_indices_] = True
        return mask

    def ball_records(self):
        return [{
            "ball_id": index,
            "label": "ASD" if ball["label"] == 1 else "TD",
            "n_samples": len(ball["indices"]),
            "n_subjects": ball["n_subjects"],
            "max_subject_fraction": ball["max_subject_fraction"],
            "purity": ball["purity"],
            "radius": ball["radius"],
            "depth": ball["depth"],
            "positive_coverage": ball.get("positive_coverage", np.nan),
            "quality_ball": int(
                (
                    ball.get("positive_coverage", 0.0)
                    >= float(self.min_class_coverage)
                    if self.construction_mode == "class_hypersphere"
                    else ball["purity"] >= float(self.purity_threshold)
                )
                and ball["n_subjects"] >= int(self.min_subjects)
            ),
        } for index, ball in enumerate(self.balls_, start=1)]

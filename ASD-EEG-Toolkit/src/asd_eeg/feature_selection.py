"""Greedy mRMR selection and fold-specific preprocessing."""

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class MRMRSelector(BaseEstimator, TransformerMixin):
    """Greedy maximum-relevance/minimum-redundancy feature selector."""

    def __init__(self, n_features=50, redundancy_weight=1.0, random_state=42):
        self.n_features = n_features
        self.redundancy_weight = redundancy_weight
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional feature matrix.")
        k = min(max(1, int(self.n_features)), X.shape[1])
        # mRMR 的“最大相关性”：用互信息衡量每个特征与类别标签的关联。
        relevance = mutual_info_classif(
            X, y, random_state=self.random_state, discrete_features=False
        )
        max_relevance = np.max(relevance)
        relevance = relevance / max_relevance if max_relevance > 0 else relevance

        # 一次性计算所有特征之间的绝对相关系数。旧实现会在每轮选择中
        # 对每个候选特征和每个已选特征重复调用 np.corrcoef；这里用一次
        # 矩阵运算代替数百万次小数组运算，并用累计冗余保持相同的 mRMR
        # 评分定义。常量特征产生的非有限相关系数仍按旧实现视为 0。
        if k > 1:
            correlation = np.corrcoef(X, rowvar=False)
            np.abs(correlation, out=correlation)
            np.nan_to_num(
                correlation, copy=False, nan=0.0, posinf=0.0, neginf=0.0
            )

        # 先选择相关性最高的特征，然后逐个加入 mRMR 得分最高的特征。
        first_feature = int(np.argmax(relevance))
        selected = [first_feature]
        selected_mask = np.zeros(X.shape[1], dtype=bool)
        selected_mask[first_feature] = True
        if k > 1:
            redundancy_sum = correlation[:, first_feature].copy()
            while len(selected) < k:
                scores = (
                    relevance
                    - self.redundancy_weight
                    * redundancy_sum / len(selected)
                )
                scores[selected_mask] = -np.inf
                best_feature = int(np.argmax(scores))
                selected.append(best_feature)
                selected_mask[best_feature] = True
                redundancy_sum += correlation[:, best_feature]

        self.selected_indices_ = np.asarray(selected, dtype=int)
        self.relevance_ = relevance
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.selected_indices_]

    def get_support(self, indices=False):
        if indices:
            return self.selected_indices_.copy()
        mask = np.zeros(len(self.relevance_), dtype=bool)
        mask[self.selected_indices_] = True
        return mask


@dataclass
class FittedPreprocessor:
    imputer: SimpleImputer
    scaler: StandardScaler
    mrmr: MRMRSelector

    def transform(self, X):
        return self.mrmr.transform(self.scaler.transform(self.imputer.transform(X)))


def fit_preprocessor(X, y, n_features, random_state):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    mrmr = MRMRSelector(n_features=n_features, random_state=random_state)
    Xt = imputer.fit_transform(X)
    Xt = scaler.fit_transform(Xt)
    Xt = mrmr.fit_transform(Xt, y)
    return FittedPreprocessor(imputer, scaler, mrmr), Xt

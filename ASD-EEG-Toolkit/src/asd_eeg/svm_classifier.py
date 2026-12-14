"""Build the mRMR and balanced RBF-SVM baseline."""

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .feature_selection import MRMRSelector


def build_pipeline(n_features, random_state):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        # mRMR：从全部 EEG 特征中选择 n_features 个特征。
        ("mrmr", MRMRSelector(n_features=n_features, random_state=random_state)),
        # SVM：RBF 核完成 ASD/TD 二分类；balanced 补偿类别数量不均衡。
        ("classifier", SVC(kernel="rbf", class_weight="balanced")),
    ])

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from common import benchmark


def build(metadata):
    return Pipeline([
        ("pca", PCA(n_components=.95, svd_solver="covariance_eigh")),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)),
    ])


CONFIGS = [
    dict(pca__n_components=0.85, lr__C=0.1),
    dict(pca__n_components=0.9, lr__C=1),
    dict(pca__n_components=0.95, lr__C=10),
    dict(pca__n_components=0.99, lr__C=1),
    dict(pca__n_components=0.95, lr__C=0.1),
]


if __name__ == "__main__":
    benchmark("pca_logistic_regression", build, CONFIGS)

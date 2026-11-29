from sklearn.ensemble import RandomForestClassifier

from common import benchmark


def build(metadata):
    return RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=42)


CONFIGS = [
    dict(max_depth=10, min_samples_leaf=60, max_features="sqrt", n_estimators=200),
    dict(max_depth=14, min_samples_leaf=30, max_features="sqrt", n_estimators=200),
    dict(max_depth=18, min_samples_leaf=10, max_features="sqrt", n_estimators=200),
    dict(max_depth=14, min_samples_leaf=30, max_features=0.3, n_estimators=200),
]


if __name__ == "__main__":
    benchmark("random_forest", build, CONFIGS)

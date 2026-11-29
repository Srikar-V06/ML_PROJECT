from sklearn.ensemble import RandomForestClassifier

from common import benchmark


def build(metadata):
    return RandomForestClassifier(n_estimators=80, max_depth=12, min_samples_leaf=30,
                                  class_weight="balanced", n_jobs=4, random_state=42)


if __name__ == "__main__":
    benchmark("random_forest", build, weight_arg=None)

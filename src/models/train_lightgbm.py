from lightgbm import LGBMClassifier

from common import benchmark


def build(metadata):
    return LGBMClassifier(n_estimators=100, num_leaves=20, learning_rate=.06, class_weight="balanced",
                          verbosity=-1, n_jobs=4, random_state=42)


if __name__ == "__main__":
    benchmark("lightgbm", build, weight_arg=None)

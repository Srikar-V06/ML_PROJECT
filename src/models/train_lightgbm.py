from lightgbm import LGBMClassifier

from common import benchmark


def build(metadata):
    return LGBMClassifier(class_weight="balanced", subsample_freq=1, verbosity=-1, n_jobs=-1, random_state=42)


CONFIGS = [
    dict(num_leaves=31, learning_rate=0.08, min_child_samples=30, subsample=0.8, colsample_bytree=0.7),
    dict(num_leaves=31, learning_rate=0.03, min_child_samples=100, subsample=0.8, colsample_bytree=0.9),
    dict(num_leaves=63, learning_rate=0.08, min_child_samples=100, subsample=0.8, colsample_bytree=0.7),
    dict(num_leaves=127, learning_rate=0.03, min_child_samples=30, subsample=0.8, colsample_bytree=0.9),
]


if __name__ == "__main__":
    benchmark("lightgbm", build, CONFIGS)

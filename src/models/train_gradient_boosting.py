from sklearn.ensemble import GradientBoostingClassifier

from common import benchmark


def build(metadata):
    return GradientBoostingClassifier(random_state=42)


CONFIGS = [
    dict(n_estimators=100, learning_rate=0.05, max_depth=3, subsample=0.8),
    dict(n_estimators=100, learning_rate=0.1, max_depth=3, subsample=1),
    dict(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8),
    dict(n_estimators=100, learning_rate=0.05, max_depth=5, subsample=0.8),
]


if __name__ == "__main__":
    benchmark("gradient_boosting", build, CONFIGS)

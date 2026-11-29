from sklearn.ensemble import GradientBoostingClassifier

from common import benchmark


def build(metadata):
    return GradientBoostingClassifier(n_estimators=60, max_depth=3, subsample=.7,
                                      learning_rate=.08, random_state=42)


if __name__ == "__main__":
    benchmark("gradient_boosting", build)

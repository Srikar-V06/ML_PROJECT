from sklearn.ensemble import AdaBoostClassifier

from common import benchmark


def build(metadata):
    return AdaBoostClassifier(n_estimators=50, learning_rate=.7, random_state=42)


if __name__ == "__main__":
    benchmark("adaboost", build)

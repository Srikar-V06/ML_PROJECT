from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier

from common import benchmark


def build(metadata):
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(random_state=42), random_state=42)


CONFIGS = [
    dict(n_estimators=50, learning_rate=0.1, estimator__max_depth=1),
    dict(n_estimators=100, learning_rate=0.5, estimator__max_depth=1),
    dict(n_estimators=200, learning_rate=1, estimator__max_depth=1),
    dict(n_estimators=50, learning_rate=0.5, estimator__max_depth=2),
]


if __name__ == "__main__":
    benchmark("adaboost", build, CONFIGS)

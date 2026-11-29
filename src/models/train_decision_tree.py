from sklearn.tree import DecisionTreeClassifier

from common import benchmark


def build(metadata):
    return DecisionTreeClassifier(class_weight="balanced", random_state=42)


CONFIGS = [
    dict(max_depth=5, min_samples_leaf=250, ccp_alpha=0.0005),
    dict(max_depth=8, min_samples_leaf=100, ccp_alpha=0.0001),
    dict(max_depth=12, min_samples_leaf=50, ccp_alpha=0.0001),
    dict(max_depth=16, min_samples_leaf=20, ccp_alpha=0),
]


if __name__ == "__main__":
    benchmark("decision_tree", build, CONFIGS)

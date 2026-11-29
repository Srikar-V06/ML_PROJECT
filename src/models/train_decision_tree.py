from sklearn.tree import DecisionTreeClassifier

from common import benchmark


def build(metadata):
    return DecisionTreeClassifier(max_depth=7, min_samples_leaf=80, class_weight="balanced", random_state=42)


if __name__ == "__main__":
    benchmark("decision_tree", build, weight_arg=None)

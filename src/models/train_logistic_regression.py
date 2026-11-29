from sklearn.linear_model import LogisticRegression

from common import benchmark


def build(metadata):
    return LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)


if __name__ == "__main__":
    benchmark("logistic_regression", build, weight_arg=None)

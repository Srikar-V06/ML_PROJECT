from sklearn.linear_model import LogisticRegression

from common import benchmark


def build(metadata):
    return LogisticRegression(class_weight="balanced", penalty="l2", max_iter=250, tol=.001, n_jobs=-1, random_state=42)


CONFIGS = [
    dict(C=0.01, solver="saga"),
    dict(C=0.1, solver="lbfgs"),
    dict(C=1, solver="lbfgs"),
    dict(C=10, solver="lbfgs"),
]


if __name__ == "__main__":
    benchmark("logistic_regression", build, CONFIGS)

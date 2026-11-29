from sklearn.dummy import DummyClassifier

from common import BASELINE, benchmark


def build(metadata):
    return DummyClassifier(strategy="prior")


if __name__ == "__main__":
    benchmark(BASELINE, build, [])

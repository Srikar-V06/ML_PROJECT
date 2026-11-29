from catboost import CatBoostClassifier

from common import benchmark


def build(metadata):
    return CatBoostClassifier(iterations=100, depth=5, learning_rate=.08, auto_class_weights="Balanced",
                             allow_writing_files=False, verbose=False, thread_count=4, random_seed=42)


if __name__ == "__main__":
    benchmark("catboost", build, weight_arg=None)

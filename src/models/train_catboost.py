from catboost import CatBoostClassifier

from common import benchmark


def build(metadata):
    return CatBoostClassifier(auto_class_weights="Balanced", allow_writing_files=False, verbose=False, thread_count=-1, random_seed=42)


CONFIGS = [
    dict(depth=4, learning_rate=0.08, l2_leaf_reg=3),
    dict(depth=6, learning_rate=0.03, l2_leaf_reg=7),
    dict(depth=6, learning_rate=0.08, l2_leaf_reg=15),
    dict(depth=8, learning_rate=0.03, l2_leaf_reg=15),
]


if __name__ == "__main__":
    benchmark("catboost", build, CONFIGS)

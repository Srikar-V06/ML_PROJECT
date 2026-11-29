from xgboost import XGBClassifier

from common import benchmark


def build(metadata):
    return XGBClassifier(tree_method="hist", scale_pos_weight=metadata["scale_pos_weight"], n_jobs=-1, random_state=42)


CONFIGS = [
    dict(max_depth=4, learning_rate=0.08, subsample=0.8, colsample_bytree=0.7, min_child_weight=5, reg_lambda=1),
    dict(max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.9, min_child_weight=20, reg_lambda=5),
    dict(max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.9, min_child_weight=20, reg_lambda=5),
    dict(max_depth=8, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7, min_child_weight=5, reg_lambda=5),
]


if __name__ == "__main__":
    benchmark("xgboost", build, CONFIGS)

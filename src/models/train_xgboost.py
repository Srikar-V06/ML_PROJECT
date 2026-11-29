from xgboost import XGBClassifier

from common import benchmark


def build(metadata):
    return XGBClassifier(n_estimators=100, max_depth=4, learning_rate=.08, tree_method="hist",
                         scale_pos_weight=metadata["scale_pos_weight"], n_jobs=4, random_state=42)


if __name__ == "__main__":
    benchmark("xgboost", build, weight_arg=None)

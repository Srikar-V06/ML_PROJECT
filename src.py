from importlib import import_module
import sys

# The frozen joblib files store fully qualified class names from before branch 6.
# Resolve only those old names to the original classes at their current locations.
__path__ = []
for former, current in {
    "features": "preprocessing.features",
    "features.block2": "preprocessing.features.block2",
    "models": "models.estimators",
    "models.baselines": "models.estimators.baselines",
    "models.scorecard": "models.estimators.scorecard",
    "block3": "models.block3",
    "block3_ensembles": "models.block3_ensembles",
    "evaluation": "scores.evaluation",
    "evaluation.calibration": "scores.evaluation.calibration",
}.items():
    sys.modules[f"src.{former}"] = import_module(current)

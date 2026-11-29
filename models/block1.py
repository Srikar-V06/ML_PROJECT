"""Run the real Block 1 workflow from the repository root."""
import pandas as pd

from preprocessing.audit.leakage import run as audit
from preprocessing.data.download import ensure
from preprocessing.prep_lending_club import run as prepare_lending
from preprocessing.prep_prosper import run as prepare_prosper
from preprocessing.data.splits import freeze
from scores.evaluation.comparison import run as compare
from models.train import run as train
from models.utils.io import cli_config


def run(cfg):
    ensure(cfg)
    prepare_lending(cfg)
    freeze(pd.read_parquet(cfg["paths"]["sample"], columns=["id", "issue_d", "target"]), cfg)
    audit(cfg)
    for model in ("constant", "grade_only", "logreg_baseline", "woe_scorecard"):
        train(model, cfg)
    compare(cfg)
    prepare_prosper(cfg)


if __name__ == "__main__":
    run(cli_config())

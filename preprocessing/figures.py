"""Store cohort diagnostics beside the preparation code; isolate fixture outputs."""
from pathlib import Path


def graph_path(cfg, filename):
    artifacts = Path(cfg["paths"]["artifacts"])
    if artifacts.resolve() == Path("scores/artifacts/p1p2_300k").resolve():
        directory = Path(__file__).parent / "graphs"
    else:
        directory = artifacts / "plots"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / filename

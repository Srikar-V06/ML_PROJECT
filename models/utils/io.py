import argparse
import hashlib
import json
from pathlib import Path

import yaml


def config(path="preprocessing/config/base.yaml"):
    return yaml.safe_load(Path(path).read_text())


def cli_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="preprocessing/config/base.yaml")
    return config(parser.parse_args().config)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def artifact(cfg, name):
    path = Path(cfg["paths"]["artifacts"]) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def read_model_manifest(path):
    """Resolve paths from the frozen manifest while preserving its recorded digest."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    for entry in manifest["models"].values():
        for key in ("path", "val_pred_path"):
            value = entry.get(key)
            if value and value.replace("\\", "/").startswith("artifacts/"):
                entry[key] = "scores/" + value.replace("\\", "/")
    return manifest

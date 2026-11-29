"""Run the nine standalone benchmarks sequentially against the frozen arrays."""
import csv
import json
import subprocess
import sys

from models.common import KEYS, METRICS, ROOT


def run():
    rows = []
    for key in KEYS:
        script = ROOT / "src/models" / f"train_{key}.py"
        subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)
        report = json.loads((METRICS / f"{key}.json").read_text())
        row = {"model_key": key}
        for setting, scores in report["metrics"].items():
            row.update({f"{setting}_{k}": v for k, v in scores.items()})
        for field in ("train_time_sec", "single_inference_ms", "batch_inference_ms_per_1k",
                      "model_size_mb", "complexity_summary"):
            row[field] = report[field]
        rows.append(row)
    (METRICS / "model_comparison.json").write_text(json.dumps(rows, indent=2)+"\n", encoding="utf-8")
    with (METRICS / "model_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, complexity_summary=json.dumps(row["complexity_summary"])))


if __name__ == "__main__":
    run()

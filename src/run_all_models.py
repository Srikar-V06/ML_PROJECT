"""Run the nine standalone benchmarks sequentially against the frozen arrays."""
import argparse
import csv
import json
import subprocess
import sys

from models.common import ALL_KEYS, BASELINE, METRICS, ROOT


def run(aggregate_only=False):
    rows = []
    baseline = {r["model_key"]: r for r in json.loads((METRICS / "baseline_model_comparison.json").read_text())}
    tuning = {}
    for key in ALL_KEYS:
        script = ROOT / "src/models" / f"train_{key}.py"
        if not aggregate_only:
            subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)
        report = json.loads((METRICS / f"{key}.json").read_text())
        reference = key == BASELINE
        if "is_baseline" not in report:
            report["is_baseline"] = reference
            (METRICS / f"{key}.json").write_text(json.dumps(report, allow_nan=False, separators=(",", ":")))
        row = {"model_key": key, "is_baseline": reference}
        for setting, scores in report["metrics"].items():
            row.update({f"{setting}_{k}": v for k, v in scores.items()})
        if "uncalibrated_metrics" in report:
            row["uncalibrated_brier_score"] = report["uncalibrated_metrics"]["brier_score"]
            row["uncalibrated_ece"] = report["uncalibrated_metrics"]["ece"]
            row["uncalibrated_log_loss"] = report["uncalibrated_metrics"]["log_loss"]
        else:
            row["uncalibrated_brier_score"] = row.get("tuned_brier_score")
            row["uncalibrated_ece"] = row.get("tuned_ece")
            row["uncalibrated_log_loss"] = row.get("tuned_log_loss")
        for field in ("train_time_sec", "single_inference_ms", "batch_inference_ms_per_1k",
                      "model_size_mb", "complexity_summary"):
            row[field] = report[field]
        rows.append(row)
        if reference:
            continue
        entry = {k:report[k] for k in ("best_params","tuning_trials","tuning_time_sec","final_train_time_sec",
                 "search_train_rows","validation_rows","train_roc_auc","val_roc_auc","test_roc_auc",
                 "train_pr_auc","val_pr_auc","test_pr_auc","overfit_gap_roc_auc","overfit_gap_pr_auc")}
        entry["trials_evaluated"] = len(entry["tuning_trials"])
        for metric in ("roc_auc","pr_auc","f1","log_loss","brier_score"):
            before = baseline[key]["tuned_"+metric]
            after = row["tuned_"+metric]
            entry.update({f"baseline_{metric}":before, f"tuned_{metric}":after, f"delta_{metric}":after-before})
        tuning[key] = entry
    (METRICS / "tuning_summary.json").write_text(json.dumps(tuning, indent=2)+"\n", encoding="utf-8")
    (METRICS / "model_comparison.json").write_text(json.dumps(rows, indent=2)+"\n", encoding="utf-8")
    with (METRICS / "model_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, complexity_summary=json.dumps(row["complexity_summary"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregate-only", action="store_true", help="Merge existing benchmark reports")
    run(parser.parse_args().aggregate_only)

# Three rubric analyses

Open **Explore analyses** in the local app. [dashboard.py](dashboard.py) reads the saved experiment tables so each comparison uses the original held-out scores.

| Activity | Comparison | Production code and evidence |
|---|---|---|
| B · Prediction visualization | Predicted and actual default rates by grade for each available model. Inspect the largest gap and the number of loans behind it. | [Generator](../analysis/block5_errors.py) · [Grade-level outcomes](../artifacts/p5/tables/prediction_by_grade.csv) · [Train EDA](../../preprocessing/graphs/) |
| C · Model efficiency | Test ROC AUC versus inference time per 1,000 loans. Compare training time, training rows and saved size in the table. | [Timing runner](../../models/run_block3_f2_efficiency.py) · [Benchmark](../artifacts/p3/tables/benchmark.csv) |
| E · Error analysis | Compare errors by segment at a shared 10-to-1 cost threshold. Counts distinguish small groups from common failure modes. | [Generator](../analysis/block5_errors.py) · [Segment counts and rates](../artifacts/p5/tables/error_by_segment.csv) |

The default risk-band comparison covers every model in the frozen benchmark. Regenerate its compact table with `python -m scores.analyses.risk_bands` from the repository root. The applicant-segment option uses the models available in the original P5 analyses.

The sidebar-free design starts with one task per screen and reveals detail on demand. [Dashboard design reference](https://motherduck.com/blog/vibecoding-dashboards-best-practices/)

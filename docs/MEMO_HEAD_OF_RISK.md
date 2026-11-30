# Memorandum — Cost-Sensitive Credit Underwriting Policy

**To:** Head of Credit Risk  
**From:** Credit Analytics & ML Engineering
**Subject:** Calibrated Underwriting Thresholds, Expected Dollar Profit Policy, and Monitoring Controls  

---

## 1. Executive Recommendation

Pilot **Platt-calibrated CatBoost**, selected by validation average precision (0.440306 across 45,000 loans). On test it achieved `PR-AUC = 0.4287`, `ROC-AUC = 0.7440`, `Brier = 0.1386`, `ECE = 0.0081`. Apply the **data-driven Bayes profit-maximizing rule** (`P(default) < 0.2155`, derived from `R = 3.64:1` Loss-Given-Default to net interest margin) for risk-adjusted return maximization, or **`P(default) < 0.0909`** under a conservative **`10:1` capital-preservation mandate**.

The table gives modeled policy outcomes on the previously reported `45,000`-loan Test vintage (`2015-09` to `2015-12`, `19.91%` base default rate, [`artifacts/metrics/cost_analysis.json`](../artifacts/metrics/cost_analysis.json)):

| Underwriting Policy | Approval Rate | Approved Default Rate | Unit Cost / 1k (`R=10`) | Net Profit (45k Book) | Net Profit / Applicant |
|---|---:|---:|---:|---:|---:|
| **Approve All** (historical status quo) | `100.0%` | `19.91%` | `1,990.9` | \$210,398 | \$4.68 |
| **Grades A–C only** | `78.6%` | `14.81%` | `1,295.8` | \$22,262,669 | \$494.73 |
| **Calibrated CatBoost @ `0.50`** | `95.3%` | `17.94%` | `1,729.1` | \$11,192,663 | \$248.73 |
| **Calibrated CatBoost @ F1-tuned (`0.237`)** | `70.0%` | `12.17%` | `1,037.7` | \$28,617,059 | \$635.93 |
| **Calibrated CatBoost @ validation 80th percentile (0.320545)** | `82.5%` | `14.48%` | `1,290.4` | \$25,040,509 | \$556.46 |
| **Calibrated CatBoost @ Bayes `R=3.64` (`0.2155`) / Dollar EV rule** | **`65.8%`** | **`11.52%`** | `976.8` | **\$28,732,174** | **\$638.49** |
| **Calibrated CatBoost @ Bayes `R=10` (`0.0909`)** | `28.7%` | `5.69%` | **`693.6`** | \$20,734,601 | \$460.77 |

---

The volume policy fixes its probability cutoff at the validation 80th percentile. Applied to the later cohort, it approved 37,142 of 45,000 loans.

## 2. Empirical Cost Assumptions & Per-Loan Dollar Rule

Computed strictly from the `210,000` chronological **Train** originations from the aligned sample and audit Parquet files:
- **Loss Given Default (LGD):** `55.80%` mean (`(funded_amnt - total_rec_prncp - recoveries) / funded_amnt` across charged-off loans).
- **Net Interest Margin:** `15.33%` mean (`19.33%` gross interest collected on fully paid loans minus `4.00%` assumed cost of funds).
- **Data-Driven Ratio:** $R = \frac{0.5580}{0.1533} = 3.64 : 1 \implies t^* = \frac{1}{1+R} = 0.2155$.
- **Per-Loan Approval Rule:** Approve loan $i$ iff expected interest margin exceeds expected credit loss:
  $$(1 - p_i) \cdot \text{margin} \cdot \text{loan\_amnt}_i > p_i \cdot \text{LGD} \cdot \text{loan\_amnt}_i$$

---

## 3. Why Post-Hoc Platt Calibration Is Mandatory

Training with balanced class weights inflates raw CatBoost Test probabilities toward `~0.50` (`Brier = 0.1984`, `ECE = 0.2344`). Applying the theoretical Bayes rule $t^* = 1/(1+R)$ directly to raw scores mis-triggers declines and inflates `10:1` Test unit cost from **`693.6` (calibrated)** to **`779.8` (raw)**. Across all tested cost ratios ($R \in [2, 20]$):
- At $R=2$ (`t* = 0.333`): calibrated Bayes cuts unit cost `534.8 -> 334.9` per 1k (`83.9%` approval).
- At $R=10$ (`t* = 0.091`): calibrated Bayes closely matches the Validation-swept empirical optimum (`693.6` vs `692.7`, within `0.13%`).
- At $R=20$ (`t* = 0.048`): calibrated Bayes lowers approval to `12.7%` (`768.6` cost vs `799.3` uncalibrated).

---

## 4. Key Caveats & Quarterly Governance Controls

1. **Reject Inference Bias:** All historical outcomes (`Fully Paid` vs `Charged Off`) belong exclusively to loans originally funded by LendingClub. Model risk ordering on previously declined segments is unobserved and requires controlled shadow scoring before expanding credit criteria.
2. **Macro & Vintage Drift:** Test prevalence (`19.91%`) is `+2.22 pp` higher than Train (`17.69%`). Even a modest base-rate shift affects calibration intercepts.
3. **Monitoring Triggers:** Track Validation/production **Expected Calibration Error (`ECE`)** and score **PSI** quarterly. Trigger Platt re-fitting whenever rolling `ECE > 0.020` or realized default rate shifts `> 2.0 pp` from Train baseline.

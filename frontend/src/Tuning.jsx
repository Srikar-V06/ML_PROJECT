import React, { Fragment, useEffect, useState } from "react";
import { Bars, Panel, Select, keys, names } from "./charts";

const metrics = { pr_auc: "PR-AUC", roc_auc: "ROC-AUC" };
const signed = (value) => (value >= 0 ? "+" : "") + value.toFixed(5);
function Params({ params }) {
  return (
    <code>
      {Object.entries(params)
        .map(([key, value]) => key + "=" + value)
        .join(", ")}
    </code>
  );
}

export default function Tuning() {
  const [metric, setMetric] = useState("pr_auc");
  const [expanded, setExpanded] = useState(null);
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setError("");
    fetch("/api/tuning", { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw Error("Tuning results are unavailable.");
        return response.json();
      })
      .then(setData)
      .catch((e) => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => controller.abort();
  }, [attempt]);
  const rows = data
    ? keys.map((key) => ({ ...data[key], name: names[key] }))
    : [];
  return (
    <Panel
      title="Hyperparameter tuning & generalization"
      action={
        <Select
          label="Tuning comparison metric"
          value={metric}
          onChange={setMetric}
          options={metrics}
        />
      }
    >
      {error ? (
        <div role="alert">
          {error} <button onClick={() => setAttempt(attempt + 1)}>Retry</button>
        </div>
      ) : !data ? (
        <div className="skeleton">Loading validation trials…</div>
      ) : (
        <>
          <p>
            Configurations ranked by validation average precision. Positive test
            deltas indicate improvement. The generalization gap is training
            score minus test score.
          </p>
          <div className="two">
            <div>
              <h3>Before and after tuning · {metrics[metric]}</h3>
              <Bars
                data={rows}
                height={360}
                fields={[
                  [`baseline_${metric}`, "Baseline"],
                  [`tuned_${metric}`, "Tuned"],
                ]}
              />
            </div>
            <div>
              <h3>Generalization by split · {metrics[metric]}</h3>
              <Bars
                data={rows}
                height={360}
                fields={[
                  [`train_${metric}`, "Train"],
                  [`val_${metric}`, "Validation"],
                  [`test_${metric}`, "Test"],
                ]}
              />
            </div>
          </div>
          <div className="tablewrap">
            <table>
              <thead>
                <tr>
                  {[
                    "Model / trials",
                    "Δ PR-AUC",
                    "Δ ROC-AUC",
                    "Δ F1",
                    "Train − test · " + metrics[metric],
                    "Search (s)",
                    "Final fit (s)",
                  ].map((v) => (
                    <th key={v}>{v}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {keys.map((key) => {
                  const row = data[key];
                  return (
                    <Fragment key={key}>
                      <tr>
                        <td>
                          <button
                            aria-expanded={expanded === key}
                            onClick={() =>
                              setExpanded(expanded === key ? null : key)
                            }
                          >
                            {names[key]} · {row.trials_evaluated} trials
                          </button>
                        </td>
                        {["delta_pr_auc", "delta_roc_auc", "delta_f1"].map(
                          (v) => (
                            <td key={v}>
                              <span
                                className={
                                  "delta " + (row[v] > 0 ? "positive" : "")
                                }
                              >
                                {signed(row[v])}
                              </span>
                            </td>
                          ),
                        )}
                        <td>{signed(row["overfit_gap_" + metric])}</td>
                        <td>{row.tuning_time_sec.toFixed(2)}</td>
                        <td>{row.final_train_time_sec.toFixed(2)}</td>
                      </tr>
                      {expanded === key && (
                        <tr>
                          <td colSpan={7} className="trial-detail">
                            <h3>Selected parameters</h3>
                            <Params params={row.best_params} />
                            <p>
                              Test {metrics[metric]} · baseline {row["baseline_" + metric].toFixed(6)}
                              {" · "}tuned {row["test_" + metric].toFixed(6)}
                              {" · "}train {row["train_" + metric].toFixed(6)}
                              {" · "}validation {row["val_" + metric].toFixed(6)}
                            </p>
                            <p>
                              {row.search_train_rows.toLocaleString()} training
                              loans per candidate ·{" "}
                              {row.validation_rows.toLocaleString()} validation
                              loans
                            </p>
                            <table>
                              <thead>
                                <tr>
                                  <th>Trial parameters</th>
                                  <th>Val PR-AUC</th>
                                  <th>Val ROC-AUC</th>
                                  <th>Seconds</th>
                                </tr>
                              </thead>
                              <tbody>
                                {row.tuning_trials.map((trial, i) => (
                                  <tr key={i}>
                                    <td>
                                      <Params params={trial.params} />
                                    </td>
                                    <td>{trial.val_pr_auc.toFixed(6)}</td>
                                    <td>{trial.val_roc_auc.toFixed(6)}</td>
                                    <td>{trial.trial_time_sec.toFixed(2)}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </Panel>
  );
}

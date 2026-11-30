import React, { useState } from "react";
import Tuning from "./Tuning";
import {
  Panel,
  Select,
  Lines,
  Bars,
  Frontier,
  names,
  allNames,
  baselineKey,
  keys,
  color,
  pct,
  fixed,
} from "./charts";
const measures = {
  roc_auc: "ROC-AUC",
  pr_auc: "PR-AUC",
  f1: "F1",
  precision: "Precision",
  recall: "Recall",
  accuracy: "Accuracy",
  log_loss: "Log loss",
  brier_score: "Brier",
};
const costs = {
  train_time_sec: "Training time (s)",
  single_inference_ms: "Single inference (ms)",
  model_size_mb: "Model size (MB)",
};
function Pills({ selected, toggle }) {
  return (
    <div className="pills">
      {keys.map((k) => (
        <button
          key={k}
          aria-pressed={selected.includes(k)}
          onClick={() => toggle(k)}
        >
          <i style={{ background: color(k) }} />
          {names[k]}
        </button>
      ))}
    </div>
  );
}
export function Comparison({ data, base }) {
  const [sort, setSort] = useState(["roc_auc", -1]),
    [active, setActive] = useState(keys),
    [model, setModel] = useState("xgboost");
  const leader = keys.reduce((a,b)=>data[a].metrics.tuned.pr_auc >= data[b].metrics.tuned.pr_auc ? a : b);
  const floor = data[baselineKey].metrics.tuned;
  const rows = Object.keys(allNames)
    .slice()
    .sort(
      (a, b) =>
        sort[1] *
        (data[a].metrics.tuned[sort[0]] - data[b].metrics.tuned[sort[0]]),
    );
  const best = Object.fromEntries(
    Object.keys(measures).map((m) => [
      m,
      Math[m === "log_loss" || m === "brier_score" ? "min" : "max"](
        ...rows.map((k) => data[k].metrics.tuned[m]),
      ),
    ]),
  );
  const m = data[model];
  return (
    <>
      <Panel
        title="Test leaderboard"
        action={<span className="meta">Validation-tuned thresholds</span>}
      >
        <div className="tablewrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                {Object.entries(measures).map(([k, v]) => (
                  <th key={k}>
                    <button
                      onClick={() =>
                        setSort([
                          k,
                          sort[0] === k
                            ? -sort[1]
                            : ["log_loss", "brier_score"].includes(k)
                              ? 1
                              : -1,
                        ])
                      }
                    >
                      {v} {sort[0] === k ? (sort[1] === 1 ? "↑" : "↓") : "↕"}
                    </button>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((k) => (
                <tr key={k} className={data[k].is_baseline ? "prior-row" : undefined}>
                  <td>
                    <i className="dot" style={{ background: color(k) }} />
                    {allNames[k]} {data[k].is_baseline && <span className="prior-badge">Non-ML Baseline</span>}
                  </td>
                  {Object.keys(measures).map((f) => (
                    <td
                      key={f}
                      className={
                        data[k].metrics.tuned[f] === best[f] ? "best" : ""
                      }
                    >
                      {fixed(data[k].metrics.tuned[f])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      <p className="note"><b>Lift vs. Baseline · {names[leader]}</b>{" · "}
        +{(data[leader].metrics.tuned.roc_auc-floor.roc_auc).toFixed(6)} ROC-AUC ·
        {" "}{(data[leader].metrics.tuned.pr_auc/floor.pr_auc).toFixed(2)}× PR-AUC</p>
      <Tuning />
      <Panel title="Discrimination curves">
        <Pills
          selected={active}
          toggle={(k) =>
            setActive(
              active.includes(k)
                ? active.filter((i) => i !== k)
                : [...active, k],
            )
          }
        />
        <div className="two">
          {[
            ["roc", "fpr", "tpr", "False positive rate", "True positive rate"],
            ["pr", "recall", "precision", "Recall", "Precision"],
          ].map(([key, x, y, xl, yl]) => (
            <Lines
              key={key}
              unit
              xLabel={xl}
              yLabel={yl}

              series={active.map((k) => ({
                id: k,
                points: data[k][key][x].map((v, i) => [v, data[k][key][y][i]]),
              })).concat([{id:baselineKey,color:"#687780",points:key==="pr"?[[0,base],[1,base]]:[[0,0],[1,1]]}])}
            />
          ))}
        </div>
      </Panel>
      <Panel
        title="Model diagnostics"
        action={
          <Select
            label="Diagnostic model"
            value={model}
            onChange={setModel}
            options={allNames}
          />
        }
      >
        <div className="two">
          <div>
            <h3>Confusion matrix</h3>
            <small>
              Actual class by predicted class · within-row percentages
            </small>
            <table className="matrix">
              <thead>
                <tr>
                  <th></th>
                  <th>Fully paid</th>
                  <th>Default</th>
                </tr>
              </thead>
              <tbody>
                {m.confusion_counts.map((r, i) => (
                  <tr key={i}>
                    <th>{i ? "Default" : "Fully paid"}</th>
                    {r.map((v, j) => (
                      <td key={j}>
                        <b>{v.toLocaleString()}</b>
                        <small>{pct(m.confusion_row_fractions[i][j])}</small>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Lines
            unit
            xLabel="Mean predicted probability"
            yLabel="Observed default rate"
            series={[
              {
                id: "Ideal",
                color: "#aab4b6",
                points: [
                  [0, 0],
                  [1, 1],
                ],
              },
              {
                id: model,
                points: m.calibration.prob_pred.map((v, i) => [
                  v,
                  m.calibration.prob_true[i],
                ]),
              },
            ]}
          />
        </div>
      </Panel>
    </>
  );
}
export function Features({ a }) {
  const [method, setMethod] = useState("catboost"),
    [group, setGroup] = useState("Missingness Indicator Flags"),
    [metric, setMetric] = useState("pr_auc");
  const g = Object.keys(a.ablation.catboost);
  const options = {
    ...names,
    ...Object.fromEntries(
      Object.keys(a.importance.permutation).map((k) => [
        "perm_" + k,
        names[k] + " · permutation",
      ]),
    ),
  };
  const imp = method.startsWith("perm_")
    ? Object.entries(a.importance.permutation[method.slice(5)]).map(
        ([name, v]) => ({ name, value: v.mean }),
      )
    : Object.entries(a.importance.native[method]).map(([name, value]) => ({
        name,
        value,
      }));
  return (
    <>
      <Panel
        title="Top feature importances"
        action={
          <Select
            label="Importance method"
            value={method}
            options={options}
            onChange={setMethod}
          />
        }
      >
        <Bars
          data={imp.sort((a, b) => b.value - a.value).slice(0, 10)}
          fields={[
            [
              "value",
              method.startsWith("perm_")
                ? "Average precision loss"
                : "Importance",
            ],
          ]}
        />
      </Panel>
      <Panel
        title="Feature group ablation"
        action={
          <Select
            label="Removed feature group"
            value={group}
            options={Object.fromEntries(g.map((x) => [x, x]))}
            onChange={setGroup}
          />
        }
      >
        <p>
          Change from the matched full-feature baseline on 30,000 validation loans.
        </p>
        <Bars
          height={340}
          data={keys.map((k) => ({
            name: names[k],
            ...a.ablation[k][group].delta,
          }))}
          fields={[
            ["roc_auc", "Δ ROC-AUC"],
            ["pr_auc", "Δ PR-AUC"],
          ]}
        />
      </Panel>
      <Panel title="PCA variance budget">
        <p>
          The 100% point uses full logistic regression. The 95% budget retains{" "}
          {a.pca.budgets.find((b) => b.budget === 0.95).components} components.
        </p>
        <div className="two">
          <Lines
            xLabel="Number of components"
            yLabel="Cumulative variance"
            series={[
              {
                id: "Explained variance",
                points: a.pca.cumulative_variance.map((v, i) => [i + 1, v]),
              },
            ]}
          />
          <Lines
            xLabel="Variance budget (%)"
            yLabel="Validation score"
            series={["roc_auc", "pr_auc"].map((m, i) => ({
              id: measures[m],
              color: i ? "#bd7243" : "#166d79",
              points: a.pca.budgets.map((b) => [100 * b.budget, b[m]]),
            }))}
          />
        </div>
      </Panel>
      <Panel
        title="Top-K feature selection"
        action={
          <Select
            label="Selection metric"
            options={{ pr_auc: "PR-AUC", roc_auc: "ROC-AUC", f1: "F1" }}
            value={metric}
            onChange={setMetric}
          />
        }
      >
        <p>
          10, 20, 35, 50 and all {a.ranking.length} processed features, ranked
          on the 70,000 training loans.
        </p>
        <Lines
          xLabel="Selected features"
          yLabel={measures[metric]}
          series={keys.map((k) => ({
            id: k,
            points: ["10", "20", "35", "50", "All"].map((n) => [
              n === "All" ? a.ranking.length : Number(n),
              a.top_k[k][n][metric],
            ]),
          }))}
        />
        <div className="legend">
          {keys.map((k) => (
            <span key={k}>
              <i className="dot" style={{ background: color(k) }} />
              {names[k]}
            </span>
          ))}
        </div>
      </Panel>
    </>
  );
}
export function Efficiency({ a }) {
  const [x, setX] = useState("single_inference_ms"),
    [y, setY] = useState("roc_auc"),
    [complex, setComplex] = useState("trees");
  const { models, pareto } = a.efficiency,
    rows = Object.keys(models).map((k) => ({ name: k===baselineKey?"Reference floor":names[k], ...models[k] }));
  const comp = {
    trees: "Trees",
    lr_parameters: "LR parameters",
    pca_components: "Principal components",
    total_leaves: "Leaves",
    max_depth: "Maximum depth",
  };
  return (
    <>
      <Panel
        title="Performance versus cost"
        action={
          <div className="controls">
            <Select
              label="Cost axis"
              value={x}
              onChange={setX}
              options={costs}
            />
            <Select
              label="Performance axis"
              value={y}
              onChange={setY}
              options={{ roc_auc: "ROC-AUC", pr_auc: "PR-AUC" }}
            />
          </div>
        }
      >
        <Frontier
          models={models}
          front={pareto[x][y]}
          x={x}
          y={y}
          xLabel={costs[x]}
          yLabel={measures[y]}
        />
        <p className="note">
          Hollow dashed marker: prior reference floor. ML Pareto frontier · {pareto[x][y].map((k) => names[k]).join(" · ")}
        </p>
      </Panel>
      <div className="two">
        {[
          ["Training time", [["train_time_sec", "Seconds"]]],
          [
            "Inference latency",
            [
              ["single_inference_ms", "Single (ms)"],
              ["batch_inference_ms_per_1k", "1,000 loans (ms)"],
            ],
          ],
          ["Serialized model size", [["model_size_mb", "MB"]]],
        ].map(([title, fields]) => (
          <Panel key={title} title={title}>
            <Bars data={rows} fields={fields} />
          </Panel>
        ))}
        <Panel
          title="Model complexity"
          action={
            <Select
              label="Complexity measure"
              value={complex}
              onChange={setComplex}
              options={comp}
            />
          }
        >
          <Bars
            data={rows
              .filter((r) => r.complexity_summary[complex] != null)
              .map((r) => ({
                name: r.name,
                value: r.complexity_summary[complex],
              }))}
            fields={[["value", comp[complex]]]}
          />
        </Panel>
      </div>
      <Panel title="Validation-selected policy model">
        <p>{a.insights.at(-1)}</p>
      </Panel>
    </>
  );
}

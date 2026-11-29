import React from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ReferenceLine,
  Cell,
  Legend,
} from "recharts";

export const names = {
  logistic_regression: "Logistic regression",
  pca_logistic_regression: "PCA + LR",
  decision_tree: "Decision tree",
  random_forest: "Random forest",
  adaboost: "AdaBoost",
  gradient_boosting: "Gradient boosting",
  xgboost: "XGBoost",
  lightgbm: "LightGBM",
  catboost: "CatBoost",
};
export const keys = Object.keys(names);
export const baselineKey = "dummy_baseline";
export const allNames = {...names, [baselineKey]: "Baseline (Majority / Prior)"};
export const palette = [
  "#146e80",
  "#b86b32",
  "#6771a5",
  "#72a29b",
  "#a66d88",
  "#528949",
  "#637888",
  "#116d4d",
  "#c58932",
];
export const color = (k) => palette[keys.indexOf(k)] || palette[0];
export const pct = (n) => (100 * n).toFixed(1) + "%";
export const fixed = (n) => Number(n).toFixed(4);
export function Panel({ title, action, children }) {
  return (
    <section className="panel">
      <header>
        <h2>{title}</h2>
        {action}
      </header>
      {children}
    </section>
  );
}
export function Select({ value, onChange, options, label }) {
  return (
    <select
      aria-label={label}
      value={value}
      onChange={(e) => onChange(e.target.value)}
    >
      {Object.entries(options).map(([k, v]) => (
        <option key={k} value={k}>
          {v}
        </option>
      ))}
    </select>
  );
}
export function Lines({ series, xLabel, yLabel, baseline, unit = false }) {
  const rows = new Map();
  for (const { id, points } of series)
    for (const [x, y] of points) {
      // Preserve vertical segments when several points share an x coordinate.
      const group = rows.get(x) || [];
      let row = group.find((item) => !(id in item));
      if (!row) {
        row = { x };
        group.push(row);
      }
      row[id] = y;
      rows.set(x, group);
    }
  const data = [...rows].sort(([a], [b]) => a - b).flatMap(([, r]) => r);
  return (
    <div className="graph" role="img" aria-label={yLabel + " versus " + xLabel}>
      <small>{yLabel}</small>
      <ResponsiveContainer width="100%" height={245}>
        <LineChart
          data={data}
          margin={{ left: 0, right: 16, top: 8, bottom: 0 }}
        >
          <CartesianGrid vertical={false} strokeDasharray="3 4" />
          <XAxis
            dataKey="x"
            type="number"
            domain={unit ? [0, 1] : ["dataMin", "dataMax"]}
            tickFormatter={(v) => Number(v.toFixed(2))}
          />
          <YAxis
            width={45}
            domain={unit ? [0, 1] : ["auto", "auto"]}
            tickFormatter={(v) => Number(v.toFixed(3))}
          />
          <Tooltip formatter={(v) => fixed(v)} />
          {series.map((s) => (
            <Line
              key={s.id}
              dataKey={s.id}
              name={allNames[s.id] || s.id}
              strokeDasharray={s.id === baselineKey ? "6 4" : undefined}
              stroke={s.color || color(s.id)}
              connectNulls
              dot={data.length < 20}
              strokeWidth={2}
              isAnimationActive={false}
            />
          ))}
          {baseline != null && (
            <ReferenceLine
              y={baseline}
              stroke="#758382"
              strokeDasharray="4 4"
            />
          )}
        </LineChart>
      </ResponsiveContainer>
      <small className="axis">{xLabel}</small>
    </div>
  );
}
export function Bars({ data, fields, height = 280 }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart
        layout="vertical"
        data={data}
        margin={{ left: 6, right: 26, top: 8, bottom: 0 }}
      >
        <CartesianGrid horizontal={false} strokeDasharray="3 4" />
        <XAxis type="number" tickFormatter={(v) => Number(v.toPrecision(3))} />
        <YAxis
          type="category"
          dataKey="name"
          width={135}
          tick={{ fontSize: 11 }}
          interval={0}
        />
        <Tooltip formatter={(v) => Number(v).toPrecision(4)} />
        {fields.length > 1 && <Legend />}
        {fields.map(([key, label], i) => (
          <Bar
            key={key}
            name={label}
            dataKey={key}
            fill={palette[i]}
            radius={[0, 3, 3, 0]}
            maxBarSize={14}
            isAnimationActive={false}
          >
            {data.some(row=>row.is_baseline) && data.map(row=><Cell key={row.name}
              fill={row.is_baseline ? "#c7d1d4" : palette[i]} stroke={row.is_baseline ? "#516570" : undefined}
              strokeDasharray={row.is_baseline ? "3 2" : undefined}/>)}
          </Bar>
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}
export function Frontier({ models, front, x, y, xLabel, yLabel }) {
  const data = Object.keys(models).map((k) => ({
    ...models[k],
    name: allNames[k],
    front: front.includes(k),
  }));
  return (
    <div className="graph">
      <small>{yLabel}</small>
      <ResponsiveContainer width="100%" height={285}>
        <ScatterChart margin={{ left: 10, right: 20, top: 12 }}>
          <CartesianGrid strokeDasharray="3 4" />
          <XAxis
            type="number"
            dataKey={x}
            domain={["dataMin", "dataMax"]}
            scale="log"
            tickFormatter={(v) => Number(v.toPrecision(2))}
          />
          <YAxis
            type="number"
            dataKey={y}
            domain={["auto", "auto"]}
            tickFormatter={(v) => v.toFixed(3)}
          />
          <Tooltip
            content={({ active, payload }) =>
              active && payload?.length ? (
                <div className="tip">
                  <b>{payload[0].payload.name}</b>
                  <p>
                    {xLabel} · {fixed(payload[0].payload[x])}
                  </p>
                  <p>
                    {yLabel} · {fixed(payload[0].payload[y])}
                  </p>
                </div>
              ) : null
            }
          />
          <Scatter data={data} isAnimationActive={false}>
            {data.map((d) => (
              <Cell key={d.name} strokeDasharray={d.is_baseline ? "2 2" : undefined} stroke={d.is_baseline ? "#38474f" : undefined} fill={d.is_baseline ? "white" : d.front ? "#097965" : "#acb7bb"} />
            ))}
          </Scatter>
        </ScatterChart>
      </ResponsiveContainer>
      <small className="axis">{xLabel} · log scale</small>
    </div>
  );
}

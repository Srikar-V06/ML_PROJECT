import React, { useState } from "react";
import {
  Database,
  Layers3,
  Fingerprint,
  CircleGauge,
  ScanLine,
  ChartNoAxesColumn,
  Tags,
  Scale,
  Grid2X2,
  ExternalLink,
} from "lucide-react";
import { Panel, pct } from "./charts";
const icons = [ScanLine, ChartNoAxesColumn, Tags, Scale, Grid2X2];
export default function Overview({ data }) {
  const { audit: a, eda, test_default_rate } = data;
  const [selected, setSelected] = useState(0),
    [filter, setFilter] = useState("");
  const item = eda.gallery[selected];
  const kpis = [
    [
      Database,
      "Modeling cohort",
      a.modeling_rows.toLocaleString(),
      "100,000 rows required",
    ],
    [
      Layers3,
      "Raw features",
      a.raw_feature_count,
      "50 varying inputs required",
    ],
    [
      Fingerprint,
      "Duplicate rows",
      a.duplicates_removed,
      "Exact row matches removed",
    ],
    [
      CircleGauge,
      "Test default rate",
      pct(test_default_rate),
      "8,959 of 45,000 loans",
    ],
  ];
  return (
    <>
      <div className="kpis">
        {kpis.map(([Icon, title, value, sub]) => (
          <article key={title}>
            <div>
              <span>{title}</span>
              <Icon size={18} />
            </div>
            <strong>{value}</strong>
            <small>{sub}</small>
          </article>
        ))}
      </div>
      <section className="cohort">
        <div className="cohort-title">
          <div>
            <span className="overline">LENDING CLUB</span>
            <h2>Chronological cohort split</h2>
          </div>
          <span className="date-range">Jun 2007 – Dec 2015</span>
        </div>
        <div className="split-track">
          {Object.entries(a.splits).map(([k, s]) => (
            <div key={k} className={k} style={{ flex: s.rows }}>
              {Math.round((100 * s.rows) / a.modeling_rows)}%
            </div>
          ))}
        </div>
        <div className="split-key">
          {Object.entries(a.splits).map(([k, s]) => (
            <span key={k}>
              <i className={k} />
              {{ train: "Training", val: "Validation", test: "Test" }[k]}{" "}
              <b>{s.rows.toLocaleString()}</b>
            </span>
          ))}
        </div>
      </section>
      <Panel
        title="Exploratory data analysis"
        action={<span className="meta">Training split · 210,000 loans</span>}
      >
        <div className="gallery">
          <div className="gallery-nav">
            {eda.gallery.map((g, i) => {
              const Icon = icons[i];
              return (
                <button
                  key={g.id}
                  className={selected === i ? "chosen" : ""}
                  onClick={() => setSelected(i)}
                >
                  <Icon size={17} />
                  {g.title}
                </button>
              );
            })}
          </div>
          <figure>
            <a
              href={item.image_url}
              target="_blank"
              rel="noreferrer"
              aria-label={"Open " + item.title + " at full size"}
            >
              <img src={item.image_url} alt={item.title} />
              <ExternalLink size={15} />
            </a>
            <figcaption>{item.takeaway}</figcaption>
          </figure>
        </div>
      </Panel>
      <Panel title="Preprocessing audit">
        <div className="audit-grid">
          {[
            [
              "Leakage exclusions",
              data.excluded_fields.join(", ") + " excluded from predictors.",
            ],
            [
              "Missing values",
              a.all_missing_in_train.length +
                " all-missing training fields. Numeric median and categorical Missing imputations preserve explicit flags.",
            ],
            [
              "Outliers",
              Object.values(a.numeric).filter((v) => v.capped > 0).length +
                " numeric fields had values capped at training percentiles 1 and 99.",
            ],
            [
              "Skew and scaling",
              Object.values(a.numeric).filter((v) => v.method !== "identity")
                .length +
                " skewed fields transformed. Continuous columns use train-fitted standardization.",
            ],
            [
              "Encoding",
              a.one_hot.length +
                " one-hot and " +
                a.frequency_encoded.length +
                " frequency-encoded fields produce " +
                a.processed_feature_count +
                " total processed columns including flags.",
            ],
            [
              "Class imbalance",
              a.scale_pos_weight.toFixed(2) +
                " fully paid loans per default. Models use balanced training weights and validation-selected F1 thresholds.",
            ],
          ].map(([k, v]) => (
            <div key={k}>
              <b>{k}</b>
              <p>{v}</p>
            </div>
          ))}
        </div>
      </Panel>
      <Panel
        title="Missingness as a signal"
        action={
          <input
            aria-label="Filter missingness table"
            placeholder="Find a feature…"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          />
        }
      >
        <div className="tablewrap scroll">
          <table>
            <thead>
              <tr>
                {[
                  "Training feature",
                  "Missing rows",
                  "Default if missing",
                  "Default if present",
                ].map((t) => (
                  <th key={t}>{t}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {Object.entries(a.missingness)
                .filter(([k]) => k.includes(filter.toLowerCase()))
                .map(([k, v]) => (
                  <tr key={k}>
                    <td>{k}</td>
                    <td>{v.missing_count.toLocaleString()}</td>
                    <td>{pct(v.default_rate_missing)}</td>
                    <td>
                      {v.default_rate_present == null
                        ? "No observations"
                        : pct(v.default_rate_present)}
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </>
  );
}

import React, { useEffect, useState } from "react";
import { Panel, Select, Bars, allNames as names, pct } from "./charts";
import { SlidersHorizontal } from "lucide-react";
function Field({ spec: s, value, edit }) {
  const props = {
    id: "field-" + s.key,
    value: value ?? "",
    onChange: (e) => edit(s.key, e.target.value),
    placeholder: "Missing",
  };
  const free =
    s.dtype === "category" && (s.open_vocabulary || !s.options.length);
  return (
    <div className="field">
      <label htmlFor={props.id}>{s.label}</label>
      {s.dtype === "category" && !free ? (
        <select {...props}>
          <option value="">Missing</option>
          {[...new Set([...s.options, ...(value ? [value] : [])])].map((o) => (
            <option key={o}>{o}</option>
          ))}
        </select>
      ) : (
        <input
          {...props}
          type={
            s.dtype === "number"
              ? "number"
              : s.dtype === "date"
                ? "date"
                : "text"
          }
          step={s.step}
          list={free ? "options-" + s.key : undefined}
        />
      )}
      {free && (
        <datalist id={"options-" + s.key}>
          {s.options.map((v) => (
            <option key={v} value={v} />
          ))}
        </datalist>
      )}
      <button
        className="clear"
        onClick={() => edit(s.key, null)}
        disabled={value === null || value === ""}
      >
        Set missing
      </button>
    </div>
  );
}
export default function Playground({ schema, presets }) {
  const [values, setValues] = useState(presets[0].features),
    [preset, setPreset] = useState(0),
    [model, setModel] = useState("all"),
    [inspect, setInspect] = useState("lightgbm"),
    [results, setResults] = useState(null),
    [error, setError] = useState(""),
    [pending, setPending] = useState(true),
    [retry, setRetry] = useState(0);
  useEffect(() => {
    const ctrl = new AbortController();
    setPending(true);
    setError("");
    const timer = setTimeout(async () => {
      try {
        const r = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: ctrl.signal,
          body: JSON.stringify({ model_name: model, features: values }),
        });
        if (!r.ok) throw Error("Check the input values and try again.");
        const d = await r.json();
        if (!ctrl.signal.aborted) {
          setResults(d);
          setPending(false);
        }
      } catch (e) {
        if (!ctrl.signal.aborted) {
          setError(e.message);
          setPending(false);
        }
      }
    }, 350);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [values, model, retry]);
  function edit(k, v) {
    setValues((prev) => ({ ...prev, [k]: v }));
    setPreset(-1);
  }
  const k = model === "all" ? inspect : model,
    r = results?.[k];
  const fields = (list) =>
    list.map((s) => (
      <Field key={s.key} spec={s} value={values[s.key]} edit={edit} />
    ));
  return (
    <>
      <Panel title="Borrower profiles">
        <div className="presets">
          {presets.map((p, i) => (
            <button
              className={i === preset ? "selected" : ""}
              key={p.name}
              onClick={() => {
                setPreset(i);
                setValues(p.features);
              }}
            >
              {p.name}
            </button>
          ))}
        </div>
      </Panel>
      <div className="play">
        <div>
          <Panel
            title="Primary loan inputs"
            action={<SlidersHorizontal size={18} />}
          >
            <div className="form-grid">{fields(schema.primary_features)}</div>
          </Panel>
          <details className="panel">
            <summary>
              Advanced features ·{" "}
              {Object.values(schema.advanced_features).flat().length} fields
            </summary>
            {Object.entries(schema.advanced_features).map(([g, list]) => (
              <section key={g}>
                <h3>{g}</h3>
                <div className="form-grid">{fields(list)}</div>
              </section>
            ))}
          </details>
        </div>
        <div>
          <Panel
            title="Live prediction"
            action={
              <Select
                label="Prediction model"
                value={model}
                onChange={setModel}
                options={{ all: "Compare all · 9 ML + prior", ...names }}
              />
            }
          >
            {model === "all" && (
              <label className="inline-label">
                Inspect{" "}
                <Select
                  value={inspect}
                  onChange={setInspect}
                  options={names}
                  label="Inspect model result"
                />
              </label>
            )}
            <div role="status">
              {error ? (
                <p>
                  {error}{" "}
                  <button onClick={() => setRetry(retry + 1)}>Retry</button>
                </p>
              ) : pending ? (
                <div className="skeleton">Scoring borrower…</div>
              ) : (
                r && (
                  <>
                    <div className="score">
                      <small>{names[k]} · default probability</small>
                      <strong>{pct(r.default_probability)}</strong>
                      <div className="gauge">
                        <i style={{ width: pct(r.default_probability) }} />
                      </div>
                      <b>{r.risk_tier} risk</b>
                      <p>
                        {r.prediction
                          ? "Predicted default"
                          : "Predicted fully paid"}{" "}
                        · threshold {pct(r.threshold)} ·{" "}
                        {r.inference_ms.toFixed(2)} ms
                      </p>
                    </div>
                    <h3>Top prediction drivers</h3>
                    <small>
                      Score change versus resetting one input to its training
                      default.
                    </small>
                    {r.top_drivers.length ? (
                      r.top_drivers.map((d) => (
                        <div className="driver" key={d.feature}>
                          <span>{d.feature}</span>
                          <b>
                            {d.delta_probability > 0 ? "+" : ""}
                            {(100 * d.delta_probability).toFixed(2)} pp
                          </b>
                        </div>
                      ))
                    ) : (
                      <p>{r.is_baseline ? "The training prior is constant for every applicant." : "No change from the training defaults."}</p>
                    )}
                    <details>
                      <summary>
                        Triggered missingness flags (
                        {r.missing_flags_triggered.length})
                      </summary>
                      <div className="badges">
                        {r.missing_flags_triggered.map((f) => (
                          <span key={f}>{f}</span>
                        ))}
                      </div>
                    </details>
                  </>
                )
              )}
            </div>
          </Panel>
        </div>
      </div>
      {model === "all" && !pending && !error && results && (
        <Panel title="All-model predictions">
          <div className="two">
            {[
              ["default_probability", "Default probability (%)"],
              ["inference_ms", "Single inference (ms)"],
            ].map(([field, title]) => (
              <div key={field}>
                <h3>{title}</h3>
                <Bars
                  data={Object.entries(results).map(([k, r]) => ({
                    name: r.is_baseline ? "Reference floor (prior)" : names[k],
                    is_baseline:r.is_baseline,
                    value:
                      r[field] * (field === "default_probability" ? 100 : 1),
                  }))}
                  fields={[["value", title]]}
                />
              </div>
            ))}
          </div>
        </Panel>
      )}
    </>
  );
}

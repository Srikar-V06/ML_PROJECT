import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  Layers3,
  ChartNoAxesCombined,
  ChartNetwork,
  FlaskConical,
  LayoutDashboard,
  PanelLeftOpen,
  ChevronRight,
  BookOpen,
  Database,
} from "lucide-react";
import Overview from "./Overview";
import { Comparison, Features, Efficiency } from "./Research";
import Playground from "./Playground";
import "./style.css";
const pages = [
  [
    "overview",
    "Overview & EDA",
    LayoutDashboard,
    "Dataset overview",
    "Explore the loan cohort, training distributions and preprocessing audit.",
  ],
  [
    "models",
    "Model comparison",
    ChartNoAxesCombined,
    "Model comparison",
    "Compare nine classifiers on the same 45,000 held-out loans.",
  ],
  [
    "features",
    "Feature analysis",
    ChartNetwork,
    "Feature & ablation analysis",
    "Inspect feature contributions, group removals and dimensionality reduction.",
  ],
  [
    "efficiency",
    "Model efficiency",
    Activity,
    "Efficiency & trade-offs",
    "Compare predictive performance with the cost of training and inference.",
  ],
  [
    "playground",
    "Live playground",
    FlaskConical,
    "Prediction playground",
    "Edit a borrower profile to score it with the fitted course models.",
  ],
];
function current() {
  return pages.find((p) => p[0] === location.hash.slice(1)) || pages[0];
}
function App() {
  const [page, setPage] = useState(current),
    [open, setOpen] = useState(false),
    [data, setData] = useState(null),
    [error, setError] = useState(""),
    [retry, setRetry] = useState(0);
  useEffect(() => {
    function update() {
      setPage(current());
      setOpen(false);
      window.scrollTo(0, 0);
    }
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  useEffect(() => {
    const ctrl = new AbortController();
    setError("");
    Promise.all(
      ["health", "overview", "models", "analysis", "schema", "presets"].map(
        async (k) => {
          const res = await fetch("/api/" + k, { signal: ctrl.signal });
          if (!res.ok) throw Error(k + " returned " + res.status);
          return [k, await res.json()];
        },
      ),
    )
      .then((v) => setData(Object.fromEntries(v)))
      .catch((e) => {
        if (!ctrl.signal.aborted) setError(e.message);
      });
    return () => ctrl.abort();
  }, [retry]);
  return (
    <div className="layout">
      {open && (
        <button
          aria-label="Close navigation"
          className="scrim"
          onClick={() => setOpen(false)}
        />
      )}
      <aside className={open ? "open" : ""}>
        <div className="brand">
          <span className="brand-icon">
            <Layers3 size={25} />
          </span>
          Credit Atlas
        </div>
        <div className="workspace">
          <span className="overline">RESEARCH WORKSPACE</span>
          <nav>
            {pages.map(([id, name, Icon]) => (
              <a
                key={id}
                aria-current={page[0] === id ? "page" : undefined}
                href={"#" + id}
              >
                <Icon size={18} />
                {name}
              </a>
            ))}
          </nav>
        </div>
        <div className="side-foot">
          <Database size={18} />
          <div>
            Lending Club<small>Loan default study</small>
          </div>
        </div>
      </aside>
      <main>
        <div className="topbar">
          <button
            className="mobile"
            aria-label="Toggle navigation"
            onClick={() => setOpen(!open)}
          >
            <PanelLeftOpen size={20} />
          </button>
          <span>Workspace</span>
          <ChevronRight size={14} />
          <b>{page[1]}</b>
          <div className="status">
            <i />
            {data
              ? "9 ML models + prior"
              : error
                ? "API unavailable"
                : "Connecting"}
          </div>
        </div>
        <div className="canvas">
          <div className="heading">
            <div className="overline">
              <BookOpen size={14} /> CREDIT RISK RESEARCH
            </div>
            <h1>{page[3]}</h1>
            <p>{page[4]}</p>
          </div>
          {error ? (
            <section className="panel" role="alert">
              <h2>Workspace unavailable</h2>
              <p>{error}. Check that FastAPI is running on port 8000.</p>
              <button onClick={() => setRetry(retry + 1)}>
                Retry connection
              </button>
            </section>
          ) : !data ? (
            <div className="skeleton" role="status">
              Loading research workspace…
            </div>
          ) : page[0] === "overview" ? (
            <Overview data={data.overview} />
          ) : page[0] === "models" ? (
            <Comparison
              data={data.models}
              base={data.overview.test_default_rate}
            />
          ) : page[0] === "features" ? (
            <Features a={data.analysis} />
          ) : page[0] === "efficiency" ? (
            <Efficiency a={data.analysis} />
          ) : (
            <Playground schema={data.schema} presets={data.presets} />
          )}
        </div>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")).render(<App />);

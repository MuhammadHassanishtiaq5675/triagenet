import React, { useEffect, useRef, useState } from "react";
import {
  Activity, HeartPulse, ShieldAlert, Clock3, Users, ChevronDown,
  Stethoscope, Info, AlertTriangle, Thermometer, Wind, Droplets,
  Gauge, Brain, UserRound, Zap, Loader2, Check
} from "lucide-react";

/* ---------- constants (labels = verified dataset codes) ---------- */
const OPTIONS = {
  sex: [[1, "Female"], [2, "Male"]],
  arrival: [[1, "Walking"], [2, "Public ambulance"], [3, "Private vehicle"], [4, "Private ambulance"], [5, "Other"]],
  injury: [[1, "No"], [2, "Yes"]],
  mental: [[1, "Alert"], [2, "Verbal"], [3, "Pain"], [4, "Unresponsive"]],
  pain: [[0, "No"], [1, "Yes"]],
};
// form key -> field name expected by the API (dataset column names)
const API_NAMES = {
  age: "Age", sex: "Sex", crowd: "Patients number per hour", arrival: "Arrival mode",
  injury: "Injury", mental: "Mental", pain: "Pain", nrs: "NRS_pain",
  sbp: "SBP", dbp: "DBP", hr: "HR", rr: "RR", temp: "BT", spo2: "Saturation",
};
const KEY_BY_API = Object.fromEntries(Object.entries(API_NAMES).map(([k, v]) => [v, k]));

const EMPTY = {
  age: "", sex: "", arrival: "", injury: "", mental: "", crowd: "",
  sbp: "", dbp: "", hr: "", rr: "", temp: "", spo2: "", spo2Missing: false,
  pain: "", nrs: "5",
};
// Illustrative examples (made-up values inside the training ranges, NOT real patients)
const EXAMPLE_STABLE = {
  ...EMPTY, age: "42", sex: "1", arrival: "1", injury: "1", mental: "1", crowd: "8",
  sbp: "120", dbp: "80", hr: "78", rr: "16", temp: "36.8", spo2: "98", pain: "0",
};
const EXAMPLE_CRITICAL = {
  ...EMPTY, age: "68", sex: "2", arrival: "2", injury: "2", mental: "2", crowd: "14",
  sbp: "82", dbp: "48", hr: "132", rr: "30", temp: "39.1", spo2: "88", pain: "1", nrs: "8",
};
const PROB_COLORS = { Normal: "#25c879", Urgent: "#f3ae36", Critical: "#ff5a5f" };

function ProbRing({ name, value, color }) {
  const [shown, setShown] = useState(0);
  const [isResetting, setIsResetting] = useState(false);

  useEffect(() => {
    let t1, loopId;
    const runCycle = () => {
      setIsResetting(true);
      setShown(0);
      t1 = setTimeout(() => {
        setIsResetting(false);
        setShown(value * 100);
      }, 80);
    };
    runCycle();
    loopId = setInterval(runCycle, 3200);
    return () => {
      clearTimeout(t1);
      clearInterval(loopId);
    };
  }, [value]);

  const r = 46;
  const hasValue = value > 0;
  return (
    <div className="ring" role="img" aria-label={`${name} ${(value * 100).toFixed(1)} percent`}>
      <div className="ring-box">
        <svg viewBox="0 0 116 116" aria-hidden="true" style={{ overflow: "visible" }}>
          <circle className="ring-track" cx="58" cy="58" r={r} />
          <circle
            className="ring-fill"
            cx="58"
            cy="58"
            r={r}
            pathLength={100}
            stroke={color}
            strokeDasharray={100}
            strokeDashoffset={100 - shown}
            style={{
              opacity: hasValue ? 1 : 0,
              transition: isResetting ? "none" : "stroke-dashoffset 1.3s cubic-bezier(.22,.8,.3,1), opacity .2s ease",
              filter: hasValue ? `drop-shadow(0 0 6px ${color})` : "none",
            }}
          />
        </svg>
        <b>{(value * 100).toFixed(1)}%</b>
      </div>
      <span>{name}</span>
    </div>
  );
}

function EcgLine() {
  const d = "M0 20 H40 L48 20 L54 8 L62 32 L70 4 L78 20 H110 L118 20 L124 12 L132 28 L138 20 H200";
  return (
    <svg className="ecg" viewBox="0 0 200 40" aria-hidden="true">
      <path className="ecg-base" d={d} />
      <path className="ecg-live" d={d} pathLength="100" />
    </svg>
  );
}

const labelOf = (list, value) => (list.find(([c]) => String(c) === String(value)) || [null, "—"])[1];

/* ---------- API helpers ---------- */
function buildPayload(f) {
  const cat = (v) => (v === "" ? null : Number(v));
  return {
    Sex: cat(f.sex), Age: f.age.trim(), "Patients number per hour": f.crowd.trim(),
    "Arrival mode": cat(f.arrival), Injury: cat(f.injury), Mental: cat(f.mental),
    Pain: cat(f.pain), NRS_pain: f.pain === "1" ? f.nrs : null,
    SBP: f.sbp.trim(), DBP: f.dbp.trim(), HR: f.hr.trim(), RR: f.rr.trim(), BT: f.temp.trim(),
    Saturation: f.spo2Missing ? null : f.spo2.trim(),
  };
}
async function getJson(url, options) {
  const res = await fetch(url, options);
  let data = null;
  try { data = await res.json(); } catch { /* not JSON */ }
  return { ok: res.ok, status: res.status, data };
}

/* ---------- small form components ---------- */
function Field({ label, unit, icon: Icon, error, children }) {
  return (
    <div className={`field ${error ? "invalid" : ""}`}>
      <span className="field-label">{Icon && <Icon size={14} />} {label} {unit && <em>{unit}</em>}</span>
      {children}
      {error && <span className="field-error" role="alert">{error}</span>}
    </div>
  );
}
function NumberField({ label, unit, icon, value, onChange, error, min = "0", disabled = false, placeholder }) {
  return (
    <label className={`field ${error ? "invalid" : ""}`}>
      <span className="field-label">{icon && React.createElement(icon, { size: 14 })} {label} {unit && <em>{unit}</em>}</span>
      <input type="number" inputMode="decimal" step="any" min={min} value={value} disabled={disabled}
        placeholder={placeholder} onChange={(e) => onChange(e.target.value)} />
      {error && <span className="field-error" role="alert">{error}</span>}
    </label>
  );
}

/* Magnetic Floating Pill-Stack Custom Dropdown */
function SelectField({ label, value, onChange, options, icon: Icon, error }) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef(null);

  useEffect(() => {
    const onDocClick = (e) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target)) setOpen(false);
    };
    const onKeyDown = (e) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDocClick);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, []);

  const selected = options.find(([c]) => String(c) === String(value));

  return (
    <Field label={label} icon={Icon} error={error}>
      <div className={`pill-select ${open ? "is-open" : ""}`} ref={wrapRef}>
        <button
          type="button"
          className={`pill-trigger ${selected ? "has-val" : ""}`}
          onClick={() => setOpen((o) => !o)}
          aria-haspopup="listbox"
          aria-expanded={open}
        >
          <span className="pill-trigger-text">{selected ? selected[1] : "Select…"}</span>
          <span className="pill-trigger-right">
            {selected && <i className="pill-active-dot" />}
            <ChevronDown size={15} className="pill-chevron" />
          </span>
        </button>

        {open && (
          <div className="pill-stack" role="listbox" aria-label={label}>
            {options.map(([code, text], idx) => {
              const isSelected = String(code) === String(value);
              return (
                <button
                  type="button"
                  key={code}
                  role="option"
                  aria-selected={isSelected}
                  className={`pill-option ${isSelected ? "selected" : ""}`}
                  style={{ animationDelay: `${idx * 40}ms` }}
                  onClick={() => {
                    onChange(String(code));
                    setOpen(false);
                  }}
                >
                  <span className="pill-option-left">
                    <span className="pill-radio">
                      {isSelected ? <Check size={12} /> : null}
                    </span>
                    <span>{text}</span>
                  </span>
                  {isSelected && <i className="pill-glow-dot" />}
                </button>
              );
            })}
          </div>
        )}
      </div>
    </Field>
  );
}

function Metric({ title, value, detail, icon: Icon, tone, unit }) {
  return (
    <div className={`metric ${tone}`}>
      <div className="metric-icon"><Icon size={22} /></div>
      <div className="metric-copy">
        <span>{title}</span>
        <strong>{value}{value !== "—" && unit && <small>{unit}</small>}</strong>
        <em>{detail}</em>
      </div>
    </div>
  );
}

/* ---------- result panel ---------- */
function ResultPanel({ status, result, errorMsg, runId }) {
  const probs = result ? ["Normal", "Urgent", "Critical"].map((n) => ({ name: n, value: result.probabilities[n] })) : null;
  return (
    <div className="panel result-panel">
      <div className="panel-head">
        <div>
          <div className="panel-kicker">OUTPUT / MODEL RESULT</div>
          <h2><Activity size={19} /> Triage result</h2>
          <p>{status === "done" ? "Model prediction for the entered values" : "Enter values and press Predict triage"}</p>
        </div>
        <span className="step-tag">02 / RESULT</span>
      </div>

      {status === "loading" && (
        <div className="result-placeholder"><div className="pulse-icon"><Loader2 className="spin" size={28} /></div><h3>Predicting…</h3></div>
      )}
      {status === "idle" && (
        <div className="result-placeholder">
          <div className="pulse-icon"><Stethoscope size={28} /></div>
          <h3>Ready for assessment</h3>
          <p>Fill in the form (or load an illustrative example) and press “Predict triage”.</p>
        </div>
      )}
      {status === "error" && (
        <div className="error-box" role="alert"><AlertTriangle size={16} /> {errorMsg}</div>
      )}
      {status === "done" && result && (
        <>
          <div className={`triage-badge ${result.triage_label.toLowerCase()}`} role="status">
            <b>{result.triage_label.toUpperCase()}</b>
            <EcgLine />
            <small>TRIAGE LEVEL</small>
          </div>
          {result.warnings.length > 0 && (
            <div className="result-warnings">
              {result.warnings.map((w) => <div className="warning" key={w}><AlertTriangle size={16} /> {w}</div>)}
            </div>
          )}
          <div className="prob-title"><b>Class probabilities</b></div>
          <div className="ring-row" key={runId}>
            {probs.map((p) => (
              <ProbRing key={p.name} name={p.name} value={p.value} color={PROB_COLORS[p.name]} />
            ))}
          </div>
          <div className="stay-card">
            <div className="stay-icon"><Clock3 size={20} /></div>
            <div>
              <span>ESTIMATED ED STAY</span>
              <b>Estimated ED stay: ≈ {result.stay_minutes} <small>min</small>
                <small className="err">typical error ± {result.stay_typical_error_min} min</small></b>
              <p>Model version {result.model_version_date}</p>
            </div>
          </div>
          <p className="stay-note">Stay time is hard to predict from triage data; the model is only slightly better than predicting the median.</p>
        </>
      )}
    </div>
  );
}

/* ---------- "Model & data" view ---------- */
const pct = (x) => (typeof x === "number" ? x.toFixed(3) : "—");
function ModelView({ info, infoError }) {
  const m = info?.metrics;
  return (
    <div className="panel model-panel">
      <div className="panel-head"><div><div className="panel-kicker">TRANSPARENCY</div><h2><Brain size={19} /> Model & data</h2><p>Training context, test results and prototype limitations</p></div></div>
      {infoError && <div className="error-box" role="alert"><AlertTriangle size={16} /> {infoError}</div>}
      {info && (
        <>
          <div className="model-cards">
            <div className="model-stat"><span>TRAINING SET</span><b>{info.n_train_rows}</b><small>patients (80 % split)</small></div>
            <div className="model-stat"><span>TEST SET</span><b>{info.n_eval_rows}</b><small>patients, used once</small></div>
            <div className="model-stat"><span>MODEL VERSION</span><b>{info.model_version_date}</b><small>{info.model_name} · PyTorch multi-task</small></div>
          </div>
          <h3>Final test results ({info.n_eval_rows} patients)</h3>
          <table className="metric-table"><tbody>
            <tr><td>Triage accuracy</td><td>{pct(m.triage_accuracy)}</td></tr>
            <tr><td>Macro-F1 (95 % bootstrap interval {pct(info.macro_f1_ci[0])}–{pct(info.macro_f1_ci[1])})</td><td>{pct(m.macro_f1)}</td></tr>
            <tr><td>Balanced accuracy</td><td>{pct(m.balanced_accuracy)}</td></tr>
            <tr><td>Critical recall</td><td>{pct(m.critical_recall)}</td></tr>
            <tr><td>Critical precision</td><td>{pct(m.critical_precision)}</td></tr>
            <tr><td>Critical patients predicted as Normal</td><td>{Math.round(m.critical_missed_as_normal)}</td></tr>
            <tr><td>Stay error (MAE), minutes</td><td>{Math.round(m.stay_mae_min)}</td></tr>
            <tr><td>Stay R² (log scale)</td><td>{pct(m.stay_r2_log)}</td></tr>
          </tbody></table>
          <p className="small-print">Run ID {info.mlflow_run_id}. These numbers are read from the exported model file, not typed by hand.</p>
        </>
      )}
      <h3>About the data</h3>
      <p className="body-copy">Public Kaggle dataset “Emergency Service Triage Application” (KTAS): {info ? `${info.n_train_rows + info.n_eval_rows} ` : ""}patients from two emergency departments in Korea, collected October 2016 – September 2017. Original study: Moon SH, Shim JL, Park KS, Park CS (2019), “Triage accuracy and causes of mistriage using the Korean Triage and Acuity Scale”, PLOS ONE, doi 10.1371/journal.pone.0216972. The five KTAS levels are grouped into three classes here (1–2 Critical, 3 Urgent, 4–5 Normal). Only information known at triage time is used as input.</p>
      <h3>Limitations</h3>
      <ul className="limitations">
        <li>Small dataset from only two emergency departments in one country.</li>
        <li>Three-level grouping simplifies the real five-level KTAS system.</li>
        <li>The neural network is only slightly better than simple baseline models, within the uncertainty of the test set.</li>
        {m && <li>In the final test, {Math.round(m.critical_missed_as_normal)} truly Critical patients were predicted as Normal.</li>}
        <li>Stay-time estimates are noisy: tests, bed availability and disposition are not known at triage.</li>
        <li>Free-text chief complaint is not used. No fairness audit was done.</li>
      </ul>
      <div className="warning"><AlertTriangle size={16} /> Not validated for clinical use. Do not use for real patient triage or treatment decisions.</div>
    </div>
  );
}

/* ---------- main app ---------- */
function App() {
  const [form, setForm] = useState(EMPTY);
  const [tab, setTab] = useState("assessment");
  const [status, setStatus] = useState("idle"); // idle | loading | done | error
  const [result, setResult] = useState(null);
  const [runId, setRunId] = useState(0);
  const [errorMsg, setErrorMsg] = useState("");
  const [fieldErrors, setFieldErrors] = useState({});
  const [health, setHealth] = useState({ state: "checking", version: "" });
  const [info, setInfo] = useState(null);
  const [infoError, setInfoError] = useState("");

  // real model status (no fake "system ready")
  useEffect(() => {
    getJson("/api/health")
      .then(({ ok, data }) => setHealth(ok && data?.model_loaded ? { state: "ok", version: data.model_version_date } : { state: "down", version: "" }))
      .catch(() => setHealth({ state: "down", version: "" }));
  }, []);
  // load model facts when the "Model & data" view is opened
  useEffect(() => {
    if (tab !== "model" || info) return;
    getJson("/api/info")
      .then(({ ok, data }) => (ok ? setInfo(data) : setInfoError("Model information is not available right now.")))
      .catch(() => setInfoError("Could not reach the server."));
  }, [tab, info]);

  const update = (key, value) => {
    setForm((f) => ({ ...f, [key]: value }));
    setFieldErrors((e) => (e[key] ? { ...e, [key]: undefined } : e));
  };
  const loadExample = (data) => {
    setForm(data); setFieldErrors({}); setResult(null); setStatus("idle"); setErrorMsg("");
  };
  const reset = () => loadExample(EMPTY);

  const predict = async () => {
    setStatus("loading"); setErrorMsg(""); setFieldErrors({}); setResult(null);
    try {
      const { ok, status: code, data } = await getJson("/api/predict", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildPayload(form)),
      });
      if (ok) { setResult(data); setRunId((n) => n + 1); setStatus("done"); return; }
      if (code === 400 && data?.errors) {
        const fe = {};
        data.errors.forEach((e) => { const k = KEY_BY_API[e.field]; if (k && !fe[k]) fe[k] = e.message; });
        setFieldErrors(fe);
        setErrorMsg(data.error || "Please check the highlighted values.");
      } else {
        setErrorMsg(data?.error || "Something went wrong. Please try again.");
      }
      setStatus("error");
    } catch {
      setErrorMsg("Could not reach the server. Check your connection and try again.");
      setStatus("error");
    }
  };

  const pillText = health.state === "ok" ? "MODEL READY" : health.state === "down" ? "MODEL UNAVAILABLE" : "CHECKING…";

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand"><div className="brand-mark"><Activity size={22} /></div><div><b>TriageNet</b><small>ER INTELLIGENCE</small></div></div>
        <div className="side-label">WORKSPACE</div>
        <button className={`nav-item ${tab === "assessment" ? "active" : ""}`} onClick={() => setTab("assessment")}><Gauge size={18} /> Assessment</button>
        <button className={`nav-item ${tab === "model" ? "active" : ""}`} onClick={() => setTab("model")}><Brain size={18} /> Model & data</button>
        <div className="sidebar-bottom">
          <div className={`status-dot ${health.state}`}></div>
          <div><b>Educational prototype</b><small>{health.version ? `Model ${health.version}` : pillText.toLowerCase()}</small></div>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="mobile-brand"><div className="brand-mark"><Activity size={19} /></div><b>TriageNet</b></div>
          <div className="crumb">Workspace <span>/</span> <b>{tab === "assessment" ? "Assessment" : "Model & data"}</b></div>
          <div className="top-actions"><span className={`live-pill ${health.state}`}><i /> {pillText}</span></div>
        </header>

        <div className="content">
          <section className="welcome">
            <div>
              <div className="eyebrow"><span /> EMERGENCY CARE ANALYTICS</div>
              <h1>ER Triage <span>Assistant</span></h1>
              <p>Patient assessment and emergency department stay-time insights.</p>
            </div>
            <button className="outline-btn" onClick={() => setTab("model")}><Info size={16} /> About this prototype</button>
          </section>

          <div className="disclaimer"><ShieldAlert size={19} /><p><b>Educational prototype — not for real clinical use.</b> Trained on a small public dataset from two Korean emergency departments (KTAS), simplified to 3 levels.</p></div>

          <div className="tab-row">
            <button className={tab === "assessment" ? "selected" : ""} onClick={() => setTab("assessment")}>Assessment</button>
            <button className={tab === "model" ? "selected" : ""} onClick={() => setTab("model")}>Model & data</button>
          </div>

          {tab === "assessment" ? (
            <div className="dashboard-grid">
              <section className="panel patient-panel">
                <div className="panel-head">
                  <div><div className="panel-kicker">INPUT / ASSESSMENT</div><h2><UserRound size={19} /> Patient information</h2><p>Enter triage-time observations</p></div>
                  <span className="step-tag">01 / INPUT</span>
                </div>

                <div className="form-section">
                  <div className="section-title">PATIENT PROFILE</div>
                  <div className="fields two">
                    <NumberField label="Age" unit="years (16+)" icon={UserRound} min="16" value={form.age} error={fieldErrors.age} onChange={(v) => update("age", v)} />
                    <SelectField label="Sex" value={form.sex} error={fieldErrors.sex} onChange={(v) => update("sex", v)} options={OPTIONS.sex} />
                    <SelectField label="Arrival mode" value={form.arrival} error={fieldErrors.arrival} onChange={(v) => update("arrival", v)} options={OPTIONS.arrival} />
                    <SelectField label="Injury" value={form.injury} error={fieldErrors.injury} onChange={(v) => update("injury", v)} options={OPTIONS.injury} />
                    <SelectField label="Mental status" icon={Brain} value={form.mental} error={fieldErrors.mental} onChange={(v) => update("mental", v)} options={OPTIONS.mental} />
                    <NumberField label="Patients per hour" unit="patients" icon={Users} value={form.crowd} error={fieldErrors.crowd} onChange={(v) => update("crowd", v)} />
                  </div>
                </div>

                <div className="form-section">
                  <div className="section-title">VITAL SIGNS <span>At time of triage</span></div>
                  <div className="fields three">
                    <NumberField label="Systolic BP" unit="mmHg" icon={HeartPulse} value={form.sbp} error={fieldErrors.sbp} onChange={(v) => update("sbp", v)} />
                    <NumberField label="Diastolic BP" unit="mmHg" value={form.dbp} error={fieldErrors.dbp} onChange={(v) => update("dbp", v)} />
                    <NumberField label="Heart rate" unit="/min" icon={Activity} value={form.hr} error={fieldErrors.hr} onChange={(v) => update("hr", v)} />
                    <NumberField label="Resp. rate" unit="/min" icon={Wind} value={form.rr} error={fieldErrors.rr} onChange={(v) => update("rr", v)} />
                    <NumberField label="Temperature" unit="°C" icon={Thermometer} value={form.temp} error={fieldErrors.temp} onChange={(v) => update("temp", v)} />
                    <div>
                      <NumberField label="SpO₂" unit="%" icon={Droplets} value={form.spo2} disabled={form.spo2Missing} error={fieldErrors.spo2} onChange={(v) => update("spo2", v)} />
                      <label className="check-row">
                        <input type="checkbox" checked={form.spo2Missing} onChange={(e) => update("spo2Missing", e.target.checked)} /> SpO₂ not measured
                      </label>
                    </div>
                  </div>
                </div>

                <div className="form-section last">
                  <div className="section-title">PAIN ASSESSMENT</div>
                  <div className="fields two">
                    <SelectField label="Pain present" value={form.pain} error={fieldErrors.pain} onChange={(v) => update("pain", v)} options={OPTIONS.pain} />
                    {form.pain === "1" && (
                      <Field label="NRS pain score" unit="0–10" error={fieldErrors.nrs}>
                        <div className={`amb-inline ${Number(form.nrs) <= 3 ? "mild" : Number(form.nrs) <= 6 ? "mod" : "sev"}`}>
                          <div className="amb-track-wrap">
                            <div className="amb-track-bg" />
                            <div
                              className="amb-thumb"
                              style={{ left: `${(Number(form.nrs) / 10) * 100}%` }}
                              aria-hidden="true"
                            >
                              <span className="amb-icon">🚑</span>
                            </div>
                            <input
                              type="range"
                              min="0"
                              max="10"
                              step="1"
                              value={form.nrs}
                              onChange={(e) => update("nrs", e.target.value)}
                              className="amb-input"
                              aria-label="NRS pain score"
                            />
                          </div>
                          <b className="amb-val">{form.nrs}</b>
                        </div>
                      </Field>
                    )}
                  </div>
                </div>

                {status === "error" && errorMsg && Object.keys(fieldErrors).length > 0 && (
                  <div className="error-box" role="alert"><AlertTriangle size={16} /> {errorMsg}</div>
                )}
                <div className="form-actions">
                  <button className="primary-btn" onClick={predict} disabled={status === "loading"}><Zap size={17} /> Predict triage</button>
                  <button className="ghost-btn" onClick={() => loadExample(EXAMPLE_STABLE)}>Stable example</button>
                  <button className="ghost-btn" onClick={() => loadExample(EXAMPLE_CRITICAL)}>Critical-looking example</button>
                  <button className="ghost-btn" onClick={reset}>Clear form</button>
                </div>
                <p className="micro-note">Illustrative example, not a real patient. Example buttons only fill in made-up values; the model result is shown as it is.</p>
              </section>

              <section className="right-stack">
                <ResultPanel status={status === "error" && Object.keys(fieldErrors).length > 0 ? "idle" : status} result={result} errorMsg={errorMsg} runId={runId} />
                <div className="metrics-grid">
                  <Metric title="Patient profile" value={form.age || "—"} unit=" yrs" detail={`${labelOf(OPTIONS.sex, form.sex)} · ${labelOf(OPTIONS.arrival, form.arrival)}`} icon={UserRound} tone="blue" />
                  <Metric title="Heart rate" value={form.hr || "—"} unit=" /min" detail="Entered value" icon={HeartPulse} tone="green" />
                </div>
              </section>
            </div>
          ) : (
            <ModelView info={info} infoError={infoError} />
          )}

          <footer><span>TRIAGENET <i>•</i> EDUCATIONAL PROTOTYPE</span><span>Not a medical device</span></footer>
        </div>
      </main>
    </div>
  );
}
export default App;

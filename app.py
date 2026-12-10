# app.py
# Run: python app.py  (open http://127.0.0.1:5000/)
# Requires: pip install flask optuna joblib numpy pandas

from __future__ import annotations
import json
import uuid
import queue
import threading
import numpy as np
import pandas as pd
from flask import Flask, request, redirect, url_for, render_template_string, flash, Response, jsonify
import joblib
import optuna
from optuna.samplers import TPESampler

# ===================== CONFIG =====================
MODEL_PATH = "model_xgb.pkl"
META_PATH  = "model_meta.json"

DEFAULT_SEED = 10
DEFAULT_N_TRIALS = 150

# ---- Default bounds (override meta if present) ----
DEFAULT_BOUNDS_OVERRIDE: dict[str, list[float]] = {
    "Median Particle size (µm)":               [10.0, 274.0],
    "Sulphuric acid to Monazite ratio":        [0.6, 40.0],
    "Sulphuric acid concentration (%)":        [4.8, 99.0],
    "Baking time (min)":                        [15.0, 540.0],
    "Baking temperature (°C)":                  [80.0, 800.0],
    "Liquid to Solid ratio":                   [1.34, 40.0],
    "Leaching Temperature (°C)":               [25.0, 75.0],
    "Leaching time (min)":                     [30.0, 900.0],
}

# ===================== LOAD ARTIFACTS =====================
model = joblib.load(MODEL_PATH)
with open(META_PATH, "r", encoding="utf-8") as f:
    meta = json.load(f)

FEATURES: list[str] = meta["feature_names"]
TARGET: str = meta.get("target_name", "efficiency")
clip_range = meta.get("clip_range") or [0.0, 100.0]
CLIP_LOW, CLIP_HIGH = float(clip_range[0]), float(clip_range[1])

META_DEFAULT_BOUNDS = None
if isinstance(meta.get("defaults"), dict):
    META_DEFAULT_BOUNDS = meta["defaults"].get("bounds_robust_1_99") or meta["defaults"].get("bounds_minmax")

EFFECTIVE_DEFAULT_BOUNDS: dict[str, list[float]] = {}
for f in FEATURES:
    if f in DEFAULT_BOUNDS_OVERRIDE:
        EFFECTIVE_DEFAULT_BOUNDS[f] = DEFAULT_BOUNDS_OVERRIDE[f]
    elif META_DEFAULT_BOUNDS and f in META_DEFAULT_BOUNDS:
        EFFECTIVE_DEFAULT_BOUNDS[f] = META_DEFAULT_BOUNDS[f]
    else:
        EFFECTIVE_DEFAULT_BOUNDS[f] = None

# ===================== HELPERS =====================
def clip_preds(y: float) -> float:
    return float(np.clip(y, CLIP_LOW, CLIP_HIGH))

def df_from_features_dict(d: dict) -> pd.DataFrame:
    missing = [c for c in FEATURES if c not in d]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    row = [d[c] for c in FEATURES]
    return pd.DataFrame([row], columns=FEATURES)

def make_bounds_from_form(form) -> list[tuple[float, float]]:
    bounds = []
    for feat in FEATURES:
        lo_key = f"bound_lo__{feat}"
        hi_key = f"bound_hi__{feat}"
        lo_val = form.get(lo_key, "").strip()
        hi_val = form.get(hi_key, "").strip()

        if lo_val == "" or hi_val == "":
            if EFFECTIVE_DEFAULT_BOUNDS.get(feat) is not None:
                lo, hi = EFFECTIVE_DEFAULT_BOUNDS[feat]
            else:
                raise ValueError(f"No bounds provided for '{feat}'. Fill both low & high.")
        else:
            lo, hi = float(lo_val), float(hi_val)

        if lo > hi:
            lo, hi = hi, lo
        bounds.append((float(lo), float(hi)))
    return bounds

def predict_vector(vec: np.ndarray) -> float:
    df = pd.DataFrame([vec], columns=FEATURES)
    pred = float(model.predict(df)[0])
    return clip_preds(pred)

# ===================== FLASK APP =====================
app = Flask(__name__)
app.secret_key = "dev-secret"

JOBS: dict[str, dict] = {}

def start_bayesian_job(bounds, n_trials, seed):
    job_id = str(uuid.uuid4())
    q = queue.Queue()
    JOBS[job_id] = {"queue": q, "status": "running", "result": None, "error": None}

    def worker():
        try:
            sampler = TPESampler(seed=seed)
            study = optuna.create_study(direction="minimize", sampler=sampler)
            state = {"trial": 0}

            feat_names = FEATURES[:]
            feat_bounds = bounds[:]

            def objective(trial: optuna.Trial):
                x = []
                for i, fname in enumerate(feat_names):
                    lo, hi = feat_bounds[i]
                    if lo == hi:
                        val = float(lo)
                    else:
                        val = trial.suggest_float(fname, lo, hi)
                    x.append(val)
                pred = predict_vector(np.array(x, dtype=float))
                return -pred

            def trial_cb(study: optuna.Study, trial: optuna.FrozenTrial):
                state["trial"] += 1
                best_value = study.best_value
                best_pred = clip_preds(-best_value)
                percent = int(min(100, round(100.0 * state["trial"] / max(1, n_trials))))
                q.put({"type": "progress", "iter": state["trial"], "percent": percent, "best_pred": best_pred})

            study.optimize(objective, n_trials=n_trials, callbacks=[trial_cb], show_progress_bar=False)

            if study.best_params:
                best_value = study.best_value
                best_pred = clip_preds(-best_value)
                best = {}
                for i, fname in enumerate(feat_names):
                    lo, hi = feat_bounds[i]
                    if lo == hi:
                        best[fname] = float(lo)
                    else:
                        best[fname] = float(study.best_params.get(fname))
            else:
                best = {FEATURES[i]: float(bounds[i][0]) for i in range(len(FEATURES))}
                best_pred = predict_vector(np.array([v for v in best.values()], dtype=float))

            payload = {
                "method": "bayesian_optuna_tpe",
                "success": True,
                "message": f"Completed {state['trial']} trials.",
                "trials": int(state["trial"]),
                "best": best,
                "pred_efficiency": float(best_pred),
                "used_bounds": {FEATURES[i]: [bounds[i][0], bounds[i][1]] for i in range(len(FEATURES))}
            }

            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["result"] = payload
            q.put({"type": "done", "payload": payload})

        except Exception as e:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(e)
            q.put({"type": "error", "message": str(e)})

    threading.Thread(target=worker, daemon=True).start()
    return job_id

@app.route("/stream/<job_id>")
def stream(job_id):
    if job_id not in JOBS:
        return "job not found", 404
    q: queue.Queue = JOBS[job_id]["queue"]

    def event_stream():
        yield f"event: hello\ndata: {{\"job_id\": \"{job_id}\"}}\n\n"
        while True:
            try:
                msg = q.get(timeout=60)
            except queue.Empty:
                yield "event: ping\ndata: {}\n\n"
                continue

            if msg["type"] == "progress":
                yield f"event: progress\ndata: {json.dumps(msg)}\n\n"
            elif msg["type"] == "done":
                yield f"event: done\ndata: {json.dumps(msg['payload'])}\n\n"
                break
            elif msg["type"] == "error":
                yield f"event: error\ndata: {json.dumps({'message': msg['message']})}\n\n"
                break

    return Response(event_stream(), mimetype="text/event-stream")

@app.get("/result/<job_id>")
def result_api(job_id):
    job = JOBS.get(job_id)
    if not job:
        return jsonify({"error": "job not found"}), 404
    if job["status"] == "done":
        return jsonify(job["result"])
    if job["status"] == "error":
        return jsonify({"error": job["error"]}), 500
    return jsonify({"status": "running"}), 202

# ===================== UI TEMPLATE =====================
PAGE = r""" 
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Leaching Efficiency Optimizer</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    :root { --bg:#f4f6f9; --card:#ffffff; --ink:#212529; --muted:#6c757d; --accent:#0069d9; --danger:#dc3545; --barbg:#e9ecef; }
    * { box-sizing: border-box; }
    body { margin:0; font-family: "Segoe UI", Roboto, Arial, sans-serif; background: var(--bg); color: var(--ink); }
    .container { max-width: 1100px; margin: 32px auto; padding: 0 16px; }
    .row { display:flex; flex-wrap:wrap; gap:16px; }
    .card { background: var(--card); border-radius: 8px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,.08); }
    .card h2, .card h3 { margin: 4px 0 12px; font-weight: 600; }
    .w-100 { width:100%; }
    .w-50 { width: calc(50% - 8px); }
    .grid { display:grid; grid-template-columns: 1fr 1fr 1fr; gap:12px; }
    label { font-size: 13px; color: var(--muted); display:block; margin-bottom:6px; font-weight:500; }
    input[type=number], input[type=text] { width:100%; padding:10px 12px; border-radius: 6px; border:1px solid #ced4da; background:#fff; color:var(--ink); font-size:14px; }
    input[type=submit], button { background: var(--accent); color:#fff; border:none; padding:10px 16px; border-radius: 6px; cursor:pointer; font-weight:600; font-size:14px; }
    input[type=submit]:hover, button:hover { background:#0053ba; }
    .muted { color: var(--muted); font-size: 13px; }
    .pill { display:inline-block; background:#e9ecef; padding:4px 10px; border-radius:999px; margin:2px 4px 2px 0; font-size: 12px; color:var(--muted); }
    .error { color: var(--danger); }
    table { width:100%; border-collapse: collapse; font-size:14px; }
    th, td { border-bottom: 1px solid #dee2e6; padding: 8px 6px; text-align: left; }
    .flex { display:flex; align-items: center; gap: 8px; }
    .right { text-align:right; }
    .section-title { margin: 6px 0 14px; font-size:16px; }
    .progress { background: var(--barbg); border-radius: 6px; overflow: hidden; height: 14px; }
    .progress-bar { height: 100%; width: 0%; background: var(--accent); transition: width .2s ease; }
    .progress-wrap { display:none; margin-top:12px; }
    .log { font-family: monospace; font-size: 12px; color: var(--muted); background:#f8f9fa; border-radius: 6px; padding:8px; max-height:160px; overflow:auto; border:1px solid #dee2e6; }
    @media (max-width: 900px) { .w-50 { width:100%; } .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <div class="container">
    {% with messages = get_flashed_messages() %}
      {% if messages %}
        <div class="card" style="border-left: 4px solid var(--danger); margin-bottom:16px;">
          {% for m in messages %}<div>{{ m|safe }}</div>{% endfor %}
        </div>
      {% endif %}
    {% endwith %}

    <div class="row">
      <div class="card w-100">
        <h2>Leaching Efficiency Optimizer</h2>
        <div class="muted">Features: {% for f in features %}<span class="pill">{{ f }}</span>{% endfor %}</div>
      </div>

      <!-- Predict card -->
      <div class="card w-50">
        <h3 class="section-title">Predict Efficiency</h3>
        <form method="POST" action="{{ url_for('predict_route') }}">
          <div class="grid">
            {% for f in features %}
              <div>
                <label>{{ f }}</label>
                <input required type="number" step="any" name="feat__{{ f }}" placeholder="Enter {{ f }}">
              </div>
            {% endfor %}
          </div>
          <div style="margin-top:14px;">
            <input type="submit" value="Predict">
          </div>
        </form>
        {% if pred is not none %}
          <hr>
          <div><strong>Predicted {{ target }}:</strong> {{ "%.4f"|format(pred) }}</div>
        {% endif %}
      </div>

      <!-- Optimize card -->
      <div class="card w-50">
        <h3 class="section-title">Optimize Parameters</h3>
        <form id="optForm">
          <div class="grid">
            {% for f in features %}
              <div>
                <label>{{ f }} — lower bound</label>
                <input type="number" step="any" name="bound_lo__{{ f }}" placeholder="low"
                       value="{{ defaults[f][0] if defaults and f in defaults else '' }}">
              </div>
              <div>
                <label>{{ f }} — upper bound</label>
                <input type="number" step="any" name="bound_hi__{{ f }}" placeholder="high"
                       value="{{ defaults[f][1] if defaults and f in defaults else '' }}">
              </div>
              <div></div>
            {% endfor %}
          </div>

          <div style="margin-top:12px;">
            <label>Total trials (n_trials)</label>
            <input type="number" name="n_trials" min="1" step="1" value="{{ n_trials }}">
          </div>

          <div style="margin-top:14px;">
            <input type="submit" value="Start Optimization">
          </div>
        </form>

        <div class="progress-wrap" id="progWrap">
          <div class="flex" style="justify-content: space-between; margin: 10px 0 6px;">
            <div class="muted">Progress: <span id="progPct">0%</span></div>
            <div class="muted">Best so far: <span id="bestSoFar">-</span></div>
          </div>
          <div class="progress"><div id="progBar" class="progress-bar"></div></div>
          <div class="log" id="log" style="margin-top:8px;"></div>
        </div>

        <div id="resultCard" style="display:none; margin-top:12px;">
          <hr>
          <h3 class="section-title">Best Parameters</h3>
          <table id="resultTable"></table>
          <div style="margin-top:8px;">
            <strong>Predicted {{ target }}:</strong> <span id="resultPred"></span>
          </div>
          <div class="muted" id="solverMsg" style="margin-top:6px;"></div>
        </div>
      </div>
    </div>
  </div>

<script>
(function() {
  const form = document.getElementById('optForm');
  const progWrap = document.getElementById('progWrap');
  const progBar = document.getElementById('progBar');
  const progPct = document.getElementById('progPct');
  const bestSoFar = document.getElementById('bestSoFar');
  const logEl = document.getElementById('log');
  const resultCard = document.getElementById('resultCard');
  const resultTable = document.getElementById('resultTable');
  const resultPred = document.getElementById('resultPred');
  const solverMsg = document.getElementById('solverMsg');

  function appendLog(text) {
    const time = new Date().toLocaleTimeString();
    logEl.textContent += `[${time}] ${text}\n`;
    logEl.scrollTop = logEl.scrollHeight;
  }

  form.addEventListener('submit', async function(e) {
    e.preventDefault();
    resultCard.style.display = 'none';
    resultTable.innerHTML = '';
    resultPred.textContent = '';
    solverMsg.textContent = '';
    progWrap.style.display = 'block';
    progBar.style.width = '0%';
    progPct.textContent = '0%';
    bestSoFar.textContent = '-';
    logEl.textContent = '';

    const formData = new FormData(form);
    const params = new URLSearchParams();
    for (const [k, v] of formData.entries()) { params.append(k, v); }

    const resp = await fetch('{{ url_for("optimize_start") }}', {
      method: 'POST',
      headers: {'Content-Type': 'application/x-www-form-urlencoded'},
      body: params.toString()
    });

    if (!resp.ok) {
      const txt = await resp.text();
      appendLog('Error starting job: ' + txt);
      return;
    }

    const { job_id } = await resp.json();
    appendLog('Job started: ' + job_id);

    const sse = new EventSource('{{ url_for("stream", job_id="") }}' + job_id);
    sse.addEventListener('hello', ev => { appendLog('Stream opened.'); });
    sse.addEventListener('progress', ev => {
      const data = JSON.parse(ev.data);
      const pct = Math.max(0, Math.min(100, data.percent|0));
      progBar.style.width = pct + '%';
      progPct.textContent = pct + '%';
      if (typeof data.best_pred === 'number') {
        bestSoFar.textContent = data.best_pred.toFixed(6);
      }
      appendLog(`Trial ${data.iter}: best=${Number(data.best_pred).toFixed(6)} (${pct}%)`);
    });
    sse.addEventListener('done', ev => {
      sse.close();
      appendLog('Optimization complete.');
      const payload = JSON.parse(ev.data);
      renderResult(payload);
    });
    sse.addEventListener('error', ev => {
      sse.close();
      appendLog('Server error during optimization.');
    });
    sse.addEventListener('ping', ev => {});
  });

  function renderResult(payload) {
    const feats = payload.best || {};
    let html = '<thead><tr><th>Feature</th><th class="right">Value</th></tr></thead><tbody>';
    Object.keys(feats).forEach(k => {
      html += `<tr><td>${k}</td><td class="right">${Number(feats[k]).toFixed(6)}</td></tr>`;
    });
    html += '</tbody>';
    resultTable.innerHTML = html;
    resultPred.textContent = Number(payload.pred_efficiency).toFixed(6);
    solverMsg.textContent = 'Method: Bayesian (Optuna TPE). ' + (payload.message || '');
    resultCard.style.display = 'block';
  }
})();
</script>

</body>
</html>
"""

# ===================== ROUTES =====================
@app.route("/", methods=["GET"])
def index():
    return render_template_string(
        PAGE,
        target=TARGET,
        clip=[CLIP_LOW, CLIP_HIGH],
        features=FEATURES,
        defaults=EFFECTIVE_DEFAULT_BOUNDS,
        pred=None,
        n_trials=DEFAULT_N_TRIALS,
    )

@app.route("/predict", methods=["POST"])
def predict_route():
    try:
        feats = {}
        for f in FEATURES:
            v = request.form.get(f"feat__{f}", None)
            if v is None or v.strip() == "":
                raise ValueError(f"Missing value for '{f}'")
            feats[f] = float(v)
        X = df_from_features_dict(feats)
        pred = float(model.predict(X)[0])
        pred = clip_preds(pred)
        return render_template_string(
            PAGE,
            target=TARGET,
            clip=[CLIP_LOW, CLIP_HIGH],
            features=FEATURES,
            defaults=EFFECTIVE_DEFAULT_BOUNDS,
            pred=pred,
            n_trials=DEFAULT_N_TRIALS,
        )
    except Exception as e:
        flash(f"<strong>Error:</strong> {str(e)}")
        return redirect(url_for("index"))

@app.post("/optimize_start")
def optimize_start():
    try:
        n_trials = int(request.form.get("n_trials", DEFAULT_N_TRIALS))
        seed = DEFAULT_SEED
        bounds = make_bounds_from_form(request.form)
        job_id = start_bayesian_job(bounds, n_trials, seed)
        return jsonify({"job_id": job_id})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)

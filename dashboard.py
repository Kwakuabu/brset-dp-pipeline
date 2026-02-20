"""
BRSET Secure ETL Pipeline — Web Dashboard
==========================================
Run: python3 dashboard.py
Then open: http://localhost:5000
"""

import json
import os
import queue
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, jsonify, render_template_string, request

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

ANALYTICS_DB = str(BASE_DIR / "databases" / "brset_analytics.db")
AUDIT_DB     = str(BASE_DIR / "databases" / "brset_audit.db")
SOURCE_DB    = str(BASE_DIR / "databases" / "brset_source.db")

app = Flask(__name__)

# Global queue for streaming logs to the browser
log_queue = queue.Queue()
pipeline_running = {"value": False}

# ── Helpers ──────────────────────────────────────────────────────────────────

def db_query(db_path, sql, default=None):
    if not Path(db_path).exists():
        return default
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception as e:
        return default

def db_scalar(db_path, sql, default=0):
    if not Path(db_path).exists():
        return default
    try:
        conn = sqlite3.connect(db_path)
        val  = conn.execute(sql).fetchone()
        conn.close()
        return val[0] if val else default
    except:
        return default

# ── API Routes ────────────────────────────────────────────────────────────────

@app.route("/api/status")
def api_status():
    dbs = {
        "source":      Path(SOURCE_DB).exists(),
        "analytics":   Path(ANALYTICS_DB).exists(),
        "audit":       Path(AUDIT_DB).exists(),
    }
    source_rows    = db_scalar(SOURCE_DB,    "SELECT COUNT(*) FROM brset_raw", 0)
    transform_rows = db_scalar(ANALYTICS_DB, "SELECT COUNT(*) FROM brset_analytics", 0)
    budget_used    = db_scalar(AUDIT_DB,     "SELECT COALESCE(SUM(epsilon_consumed),0) FROM privacy_budget_ledger", 0)
    budget_denied  = db_scalar(AUDIT_DB,     "SELECT COUNT(*) FROM privacy_budget_ledger WHERE approved=0", 0)
    experiments    = db_scalar(ANALYTICS_DB, "SELECT COUNT(*) FROM experiment_A", 0)
    return jsonify({
        "dbs": dbs,
        "source_rows":    source_rows,
        "transform_rows": transform_rows,
        "budget_used":    round(float(budget_used), 2),
        "budget_max":     200.0,
        "budget_denied":  budget_denied,
        "experiments":    experiments,
        "pipeline_running": pipeline_running["value"],
        "csv_exists":     (BASE_DIR / "data" / "labels_brset.csv").exists(),
    })

@app.route("/api/dr_distribution")
def api_dr():
    rows = db_query(ANALYTICS_DB,
        "SELECT DR_ICDR, COUNT(*) as count FROM brset_analytics GROUP BY DR_ICDR ORDER BY DR_ICDR",
        [])
    return jsonify(rows or [])

@app.route("/api/diagnosis_prevalence")
def api_diag():
    DIAG = ["diabetic_retinopathy","macular_edema","scar","nevus","amd",
            "vascular_occlusion","hypertensive_retinopathy","drusens",
            "hemorrhage","retinal_detachment","myopic_fundus","increased_cup_disc","other"]
    if not Path(ANALYTICS_DB).exists():
        return jsonify([])
    conn  = sqlite3.connect(ANALYTICS_DB)
    total = conn.execute("SELECT COUNT(*) FROM brset_analytics").fetchone()[0] or 1
    rows  = []
    for col in DIAG:
        try:
            n = conn.execute(f"SELECT SUM({col}) FROM brset_analytics").fetchone()[0] or 0
            rows.append({"diagnosis": col.replace("_", " ").title(), "count": int(n),
                         "pct": round(n / total * 100, 2)})
        except:
            pass
    conn.close()
    rows.sort(key=lambda x: x["count"], reverse=True)
    return jsonify(rows)

@app.route("/api/experiment_a")
def api_exp_a():
    rows = db_query(ANALYTICS_DB,
        "SELECT epsilon, mechanism, target, auc, f1 FROM experiment_A ORDER BY target, epsilon",
        [])
    return jsonify(rows or [])

@app.route("/api/experiment_b")
def api_exp_b():
    rows = db_query(ANALYTICS_DB,
        "SELECT epsilon, mechanism, auc, f1 FROM experiment_B ORDER BY epsilon, mechanism",
        [])
    return jsonify(rows or [])

@app.route("/api/experiment_c")
def api_exp_c():
    rows = db_query(ANALYTICS_DB,
        "SELECT subgroup, epsilon, n, f1 FROM experiment_C ORDER BY subgroup, epsilon",
        [])
    return jsonify(rows or [])

@app.route("/api/budget")
def api_budget():
    rows = db_query(AUDIT_DB,
        "SELECT experiment_id, epsilon_consumed, mechanism, purpose, cumulative_epsilon, approved, timestamp FROM privacy_budget_ledger ORDER BY timestamp DESC LIMIT 20",
        [])
    return jsonify(rows or [])

@app.route("/api/audit")
def api_audit():
    rows = db_query(AUDIT_DB,
        "SELECT timestamp, actor, action, component, record_count, epsilon_used, status FROM audit_log ORDER BY timestamp DESC LIMIT 30",
        [])
    return jsonify(rows or [])

@app.route("/api/sensitivity")
def api_sensitivity():
    rows = db_query(str(BASE_DIR / "databases" / "brset_transformed.db"),
        "SELECT feature, min_val, max_val, sensitivity_l1 FROM sensitivity_metadata ORDER BY sensitivity_l1 DESC LIMIT 15",
        [])
    return jsonify(rows or [])

# ── Pipeline Runner (streams logs via SSE) ────────────────────────────────────

def run_pipeline_thread(mode, epsilon, experiment_id):
    pipeline_running["value"] = True
    cmd = [sys.executable, str(BASE_DIR / "pipeline.py"),
           "--mode", mode,
           "--epsilon", str(epsilon),
           "--experiment-id", experiment_id]
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, cwd=str(BASE_DIR)
        )
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                log_queue.put({"type": "log", "message": line,
                               "ts": datetime.now().strftime("%H:%M:%S")})
        proc.wait()
        status = "completed" if proc.returncode == 0 else "failed"
        log_queue.put({"type": "done", "status": status})
    except Exception as e:
        log_queue.put({"type": "done", "status": "error", "message": str(e)})
    finally:
        pipeline_running["value"] = False

@app.route("/api/run", methods=["POST"])
def api_run():
    if pipeline_running["value"]:
        return jsonify({"error": "Pipeline already running"}), 409
    data          = request.json or {}
    mode          = data.get("mode", "full")
    epsilon       = data.get("epsilon", 1.0)
    experiment_id = data.get("experiment_id", f"run_{int(time.time())}")
    t = threading.Thread(
        target=run_pipeline_thread,
        args=(mode, epsilon, experiment_id),
        daemon=True
    )
    t.start()
    return jsonify({"started": True, "mode": mode, "epsilon": epsilon})

@app.route("/api/stream")
def api_stream():
    def generate():
        while True:
            try:
                item = log_queue.get(timeout=30)
                yield f"data: {json.dumps(item)}\n\n"
                if item.get("type") == "done":
                    break
            except queue.Empty:
                yield f"data: {json.dumps({'type':'ping'})}\n\n"
    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

# ── HTML Dashboard ────────────────────────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>BRSET Secure ETL — Pipeline Dashboard</title>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap" rel="stylesheet">
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
:root {
  --bg:        #0a0e14;
  --bg2:       #0d1219;
  --bg3:       #111820;
  --panel:     #131c26;
  --border:    #1e2d3d;
  --border2:   #243447;
  --teal:      #39d0c8;
  --teal-dim:  #1a6b68;
  --green:     #57e389;
  --green-dim: #1e4d2e;
  --amber:     #f5a623;
  --amber-dim: #4a3010;
  --red:       #e05c5c;
  --red-dim:   #3d1a1a;
  --blue:      #4fa3e0;
  --blue-dim:  #1a3550;
  --text:      #c8d6e5;
  --text-dim:  #5a7a94;
  --text-bright:#e8f2fc;
  --mono:      'IBM Plex Mono', monospace;
  --sans:      'IBM Plex Sans', sans-serif;
}

* { box-sizing: border-box; margin: 0; padding: 0; }

body {
  background: var(--bg);
  color: var(--text);
  font-family: var(--sans);
  font-size: 13px;
  min-height: 100vh;
  overflow-x: hidden;
}

/* Scanline overlay */
body::before {
  content: '';
  position: fixed;
  inset: 0;
  background: repeating-linear-gradient(0deg, transparent, transparent 2px, rgba(0,0,0,0.03) 2px, rgba(0,0,0,0.03) 4px);
  pointer-events: none;
  z-index: 1000;
}

/* Top bar */
.topbar {
  background: var(--bg2);
  border-bottom: 1px solid var(--border);
  padding: 0 24px;
  height: 56px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  position: sticky;
  top: 0;
  z-index: 100;
}
.topbar-left { display: flex; align-items: center; gap: 16px; }
.logo {
  font-family: var(--mono);
  font-size: 14px;
  font-weight: 600;
  color: var(--teal);
  letter-spacing: 0.05em;
  display: flex;
  align-items: center;
  gap: 10px;
}
.logo-icon {
  width: 28px; height: 28px;
  border: 2px solid var(--teal);
  border-radius: 4px;
  display: flex; align-items: center; justify-content: center;
  font-size: 14px;
}
.badge {
  font-family: var(--mono);
  font-size: 10px;
  padding: 2px 8px;
  border-radius: 3px;
  letter-spacing: 0.08em;
  font-weight: 500;
}
.badge-teal  { background: var(--teal-dim);  color: var(--teal);  border: 1px solid var(--teal-dim); }
.badge-green { background: var(--green-dim); color: var(--green); border: 1px solid var(--green-dim); }
.badge-amber { background: var(--amber-dim); color: var(--amber); border: 1px solid var(--amber-dim); }
.badge-red   { background: var(--red-dim);   color: var(--red);   border: 1px solid var(--red-dim); }
.badge-blue  { background: var(--blue-dim);  color: var(--blue);  border: 1px solid var(--blue-dim); }

.topbar-right { display: flex; align-items: center; gap: 12px; }
.clock {
  font-family: var(--mono);
  font-size: 12px;
  color: var(--text-dim);
  letter-spacing: 0.05em;
}
.pulse { display: flex; align-items: center; gap: 6px; font-size: 11px; color: var(--text-dim); }
.pulse-dot {
  width: 7px; height: 7px; border-radius: 50%;
  background: var(--green);
  animation: pulse 2s ease-in-out infinite;
}
@keyframes pulse { 0%,100% { opacity:1; box-shadow:0 0 0 0 rgba(87,227,137,0.4); } 50% { opacity:0.7; box-shadow:0 0 0 6px rgba(87,227,137,0); } }

/* Main layout */
.main { display: grid; grid-template-columns: 240px 1fr; min-height: calc(100vh - 56px); }

/* Sidebar */
.sidebar {
  background: var(--bg2);
  border-right: 1px solid var(--border);
  padding: 20px 0;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.sidebar-section { padding: 0 16px; margin-bottom: 8px; margin-top: 12px; }
.sidebar-label {
  font-family: var(--mono);
  font-size: 10px;
  color: var(--text-dim);
  letter-spacing: 0.12em;
  text-transform: uppercase;
}
.nav-item {
  display: flex; align-items: center; gap: 10px;
  padding: 9px 20px;
  cursor: pointer;
  color: var(--text-dim);
  font-size: 13px;
  transition: all 0.15s;
  border-left: 3px solid transparent;
  font-family: var(--mono);
}
.nav-item:hover { background: rgba(57,208,200,0.05); color: var(--text); }
.nav-item.active {
  background: rgba(57,208,200,0.08);
  color: var(--teal);
  border-left-color: var(--teal);
}
.nav-icon { width: 16px; text-align: center; opacity: 0.7; }

/* DB status indicators */
.db-status { padding: 12px 20px; display: flex; flex-direction: column; gap: 8px; }
.db-item { display: flex; align-items: center; justify-content: space-between; }
.db-name { font-family: var(--mono); font-size: 11px; color: var(--text-dim); }
.db-dot { width: 8px; height: 8px; border-radius: 50%; }
.db-dot.on  { background: var(--green); box-shadow: 0 0 6px rgba(87,227,137,0.5); }
.db-dot.off { background: var(--text-dim); }

/* Content area */
.content { padding: 24px; overflow-y: auto; }

/* Panels */
.panel {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 6px;
  overflow: hidden;
}
.panel-header {
  padding: 12px 16px;
  border-bottom: 1px solid var(--border);
  display: flex; align-items: center; justify-content: space-between;
}
.panel-title {
  font-family: var(--mono);
  font-size: 11px;
  color: var(--text-dim);
  letter-spacing: 0.1em;
  text-transform: uppercase;
  font-weight: 500;
}
.panel-body { padding: 16px; }

/* Stats row */
.stats-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 20px; }
.stat-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 16px;
  position: relative;
  overflow: hidden;
}
.stat-card::after {
  content: '';
  position: absolute; top: 0; left: 0; right: 0;
  height: 2px;
}
.stat-card.teal::after  { background: var(--teal); }
.stat-card.green::after { background: var(--green); }
.stat-card.amber::after { background: var(--amber); }
.stat-card.blue::after  { background: var(--blue); }
.stat-label { font-family: var(--mono); font-size: 10px; color: var(--text-dim); letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 8px; }
.stat-value { font-family: var(--mono); font-size: 28px; font-weight: 600; color: var(--text-bright); line-height: 1; }
.stat-sub   { font-family: var(--mono); font-size: 11px; color: var(--text-dim); margin-top: 6px; }

/* Budget bar */
.budget-bar {
  height: 6px; background: var(--border); border-radius: 3px;
  overflow: hidden; margin-top: 10px;
}
.budget-fill {
  height: 100%; border-radius: 3px;
  background: linear-gradient(90deg, var(--teal), var(--green));
  transition: width 0.6s ease;
}

/* Pipeline control */
.control-row { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }
.run-panel { display: flex; flex-direction: column; gap: 12px; }
.control-group { display: flex; flex-direction: column; gap: 6px; }
.control-label { font-family: var(--mono); font-size: 10px; color: var(--text-dim); letter-spacing: 0.08em; }
.control-input {
  background: var(--bg3);
  border: 1px solid var(--border2);
  border-radius: 4px;
  padding: 8px 12px;
  color: var(--text);
  font-family: var(--mono);
  font-size: 12px;
  outline: none;
  transition: border-color 0.15s;
}
.control-input:focus { border-color: var(--teal); }
select.control-input option { background: var(--bg3); }

.control-row-inline { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; }
.btn {
  padding: 10px 16px;
  border-radius: 4px;
  border: 1px solid;
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  cursor: pointer;
  transition: all 0.15s;
  display: flex; align-items: center; justify-content: center; gap: 8px;
}
.btn-teal  { background: rgba(57,208,200,0.1); border-color: var(--teal);  color: var(--teal); }
.btn-green { background: rgba(87,227,137,0.1); border-color: var(--green); color: var(--green); }
.btn-amber { background: rgba(245,166,35,0.1); border-color: var(--amber); color: var(--amber); }
.btn-red   { background: rgba(224,92,92,0.1);  border-color: var(--red);   color: var(--red); }
.btn:hover { opacity: 0.85; transform: translateY(-1px); }
.btn:active { transform: translateY(0); }
.btn:disabled { opacity: 0.35; cursor: not-allowed; transform: none; }
.btn-primary {
  background: var(--teal); border-color: var(--teal);
  color: var(--bg); font-weight: 700;
  padding: 12px 20px; font-size: 12px;
}
.btn-primary:hover { background: #4de0d8; box-shadow: 0 0 20px rgba(57,208,200,0.3); }

/* Log terminal */
.log-terminal {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 6px;
  font-family: var(--mono);
  font-size: 11px;
  height: 320px;
  overflow-y: auto;
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.log-line { display: flex; gap: 12px; line-height: 1.5; }
.log-ts   { color: var(--text-dim); white-space: nowrap; flex-shrink: 0; }
.log-msg  { color: var(--text); word-break: break-all; }
.log-msg.info    { color: var(--text); }
.log-msg.warn    { color: var(--amber); }
.log-msg.error   { color: var(--red); }
.log-msg.success { color: var(--green); }
.log-msg.dp      { color: var(--teal); }

/* Charts grid */
.charts-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }
.chart-panel { position: relative; }
.chart-wrap  { position: relative; height: 220px; }

/* Tables */
.data-table { width: 100%; border-collapse: collapse; }
.data-table th {
  font-family: var(--mono); font-size: 10px; color: var(--text-dim);
  letter-spacing: 0.08em; text-transform: uppercase;
  padding: 8px 12px; border-bottom: 1px solid var(--border);
  text-align: left; font-weight: 500;
}
.data-table td {
  font-family: var(--mono); font-size: 11px; color: var(--text);
  padding: 7px 12px; border-bottom: 1px solid rgba(30,45,61,0.5);
}
.data-table tr:last-child td { border-bottom: none; }
.data-table tr:hover td { background: rgba(57,208,200,0.03); }

/* Progress steps */
.pipeline-steps { display: flex; align-items: center; gap: 0; margin-bottom: 20px; }
.step {
  display: flex; flex-direction: column; align-items: center; gap: 6px;
  flex: 1; position: relative;
}
.step::after {
  content: ''; position: absolute;
  top: 16px; left: 50%; right: -50%;
  height: 2px; background: var(--border);
  z-index: 0;
}
.step:last-child::after { display: none; }
.step-circle {
  width: 32px; height: 32px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-family: var(--mono); font-size: 12px; font-weight: 700;
  border: 2px solid var(--border); background: var(--bg3);
  color: var(--text-dim); z-index: 1; position: relative;
  transition: all 0.3s;
}
.step.done   .step-circle { border-color: var(--green); background: var(--green-dim); color: var(--green); }
.step.active .step-circle { border-color: var(--teal);  background: var(--teal-dim);  color: var(--teal); animation: step-pulse 1.5s infinite; }
.step.error  .step-circle { border-color: var(--red);   background: var(--red-dim);   color: var(--red); }
@keyframes step-pulse { 0%,100% { box-shadow: 0 0 0 0 rgba(57,208,200,0.4); } 50% { box-shadow: 0 0 0 8px rgba(57,208,200,0); } }
.step-label { font-family: var(--mono); font-size: 10px; color: var(--text-dim); letter-spacing: 0.06em; text-align: center; }
.step.done   .step-label { color: var(--green); }
.step.active .step-label { color: var(--teal); }

/* Tabs */
.tabs { display: flex; border-bottom: 1px solid var(--border); margin-bottom: 16px; }
.tab {
  padding: 10px 16px;
  font-family: var(--mono); font-size: 11px; letter-spacing: 0.06em;
  color: var(--text-dim); cursor: pointer; border-bottom: 2px solid transparent;
  transition: all 0.15s; text-transform: uppercase;
}
.tab:hover { color: var(--text); }
.tab.active { color: var(--teal); border-bottom-color: var(--teal); }

/* Section */
.section { display: none; }
.section.active { display: block; }

/* Fairness heatmap */
.heatmap { display: grid; gap: 4px; }
.heatmap-cell {
  padding: 8px 10px;
  border-radius: 4px;
  display: flex; justify-content: space-between; align-items: center;
  font-family: var(--mono); font-size: 11px;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--text-dim); }

/* Spinner */
.spinner {
  display: inline-block; width: 14px; height: 14px;
  border: 2px solid rgba(57,208,200,0.2);
  border-top-color: var(--teal);
  border-radius: 50%;
  animation: spin 0.8s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>

<!-- Top bar -->
<div class="topbar">
  <div class="topbar-left">
    <div class="logo">
      <div class="logo-icon">▶</div>
      BRSET-ETL
    </div>
    <span class="badge badge-teal">SECURE PIPELINE</span>
    <span class="badge badge-green" id="csv-badge">CSV ✓</span>
  </div>
  <div class="topbar-right">
    <div class="pulse"><div class="pulse-dot"></div> LIVE</div>
    <div class="clock" id="clock">--:--:--</div>
  </div>
</div>

<!-- Main layout -->
<div class="main">

  <!-- Sidebar -->
  <div class="sidebar">
    <div class="sidebar-section"><div class="sidebar-label">Navigation</div></div>
    <div class="nav-item active" onclick="showSection('overview')"><span class="nav-icon">◈</span> Overview</div>
    <div class="nav-item" onclick="showSection('pipeline')"><span class="nav-icon">▶</span> Run Pipeline</div>
    <div class="nav-item" onclick="showSection('analytics')"><span class="nav-icon">◉</span> Analytics</div>
    <div class="nav-item" onclick="showSection('experiments')"><span class="nav-icon">◆</span> DP Experiments</div>
    <div class="nav-item" onclick="showSection('audit')"><span class="nav-icon">☰</span> Audit Trail</div>

    <div class="sidebar-section" style="margin-top:20px"><div class="sidebar-label">Databases</div></div>
    <div class="db-status">
      <div class="db-item"><span class="db-name">brset_source</span><span class="db-dot off" id="db-source"></span></div>
      <div class="db-item"><span class="db-name">brset_transformed</span><span class="db-dot off" id="db-transformed"></span></div>
      <div class="db-item"><span class="db-name">brset_analytics</span><span class="db-dot off" id="db-analytics"></span></div>
      <div class="db-item"><span class="db-name">brset_audit</span><span class="db-dot off" id="db-audit"></span></div>
    </div>

    <div style="padding:20px;margin-top:auto">
      <div style="font-family:var(--mono);font-size:10px;color:var(--text-dim);line-height:1.6">
        Silas Asani Abudu<br>
        Healthcare Cybersecurity<br>
        <span style="color:var(--teal)">DP-Secured Pipeline</span>
      </div>
    </div>
  </div>

  <!-- Content -->
  <div class="content">

    <!-- OVERVIEW -->
    <div class="section active" id="section-overview">
      <div class="stats-row">
        <div class="stat-card teal">
          <div class="stat-label">Source Records</div>
          <div class="stat-value" id="stat-source">—</div>
          <div class="stat-sub">Raw encrypted rows</div>
        </div>
        <div class="stat-card green">
          <div class="stat-label">Transformed</div>
          <div class="stat-value" id="stat-transform">—</div>
          <div class="stat-sub">Quality-filtered rows</div>
        </div>
        <div class="stat-card amber">
          <div class="stat-label">ε Consumed</div>
          <div class="stat-value" id="stat-epsilon">—</div>
          <div class="stat-sub">Privacy budget used</div>
          <div class="budget-bar"><div class="budget-fill" id="budget-fill" style="width:0%"></div></div>
        </div>
        <div class="stat-card blue">
          <div class="stat-label">Experiments</div>
          <div class="stat-value" id="stat-experiments">—</div>
          <div class="stat-sub">DP runs completed</div>
        </div>
      </div>

      <!-- Pipeline Steps -->
      <div class="panel" style="margin-bottom:20px">
        <div class="panel-header">
          <span class="panel-title">Pipeline Stages</span>
          <span class="badge badge-teal" id="pipeline-status-badge">IDLE</span>
        </div>
        <div class="panel-body">
          <div class="pipeline-steps">
            <div class="step" id="step-csv"><div class="step-circle">CSV</div><div class="step-label">Source Data</div></div>
            <div class="step" id="step-extract"><div class="step-circle">E</div><div class="step-label">Extract</div></div>
            <div class="step" id="step-transform"><div class="step-circle">T</div><div class="step-label">Transform</div></div>
            <div class="step" id="step-load"><div class="step-circle">L</div><div class="step-label">Load</div></div>
            <div class="step" id="step-dp"><div class="step-circle">DP</div><div class="step-label">Privacy</div></div>
            <div class="step" id="step-analytics"><div class="step-circle">★</div><div class="step-label">Analytics</div></div>
          </div>
        </div>
      </div>

      <div class="charts-grid">
        <div class="panel chart-panel">
          <div class="panel-header"><span class="panel-title">DR Grade Distribution</span></div>
          <div class="panel-body"><div class="chart-wrap"><canvas id="chart-dr"></canvas></div></div>
        </div>
        <div class="panel chart-panel">
          <div class="panel-header"><span class="panel-title">Top Diagnosis Prevalence</span></div>
          <div class="panel-body"><div class="chart-wrap"><canvas id="chart-diag"></canvas></div></div>
        </div>
      </div>
    </div>

    <!-- PIPELINE RUNNER -->
    <div class="section" id="section-pipeline">
      <div class="control-row">
        <div class="panel">
          <div class="panel-header"><span class="panel-title">Pipeline Control</span></div>
          <div class="panel-body run-panel">
            <div class="control-row-inline">
              <div class="control-group">
                <div class="control-label">Mode</div>
                <select class="control-input" id="run-mode">
                  <option value="full">Full (ETL + DP)</option>
                  <option value="etl">ETL Only</option>
                  <option value="dp">DP Only</option>
                  <option value="analytics">Analytics</option>
                </select>
              </div>
              <div class="control-group">
                <div class="control-label">Epsilon (ε)</div>
                <input class="control-input" id="run-epsilon" type="number" value="1.0" min="0.1" max="10" step="0.1">
              </div>
              <div class="control-group">
                <div class="control-label">Experiment ID</div>
                <input class="control-input" id="run-expid" type="text" value="run_001">
              </div>
            </div>
            <div style="display:flex;gap:10px">
              <button class="btn btn-primary" id="btn-run" onclick="runPipeline()">
                ▶ &nbsp;RUN PIPELINE
              </button>
              <button class="btn btn-amber" onclick="clearLogs()">CLEAR LOG</button>
            </div>
            <div style="display:flex;gap:8px;flex-wrap:wrap">
              <button class="btn btn-teal"  onclick="quickRun('etl')">ETL Only</button>
              <button class="btn btn-green" onclick="quickRun('dp')">DP Experiments</button>
              <button class="btn btn-blue"  onclick="quickRun('analytics')">Analytics</button>
            </div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <span class="panel-title">Sensitivity Map</span>
            <span class="badge badge-amber">STEP 8 OUTPUT</span>
          </div>
          <div class="panel-body" style="max-height:220px;overflow-y:auto">
            <table class="data-table" id="sensitivity-table">
              <thead><tr><th>Feature</th><th>Min</th><th>Max</th><th>Δ (L1)</th></tr></thead>
              <tbody id="sensitivity-body"><tr><td colspan="4" style="color:var(--text-dim)">Run ETL to populate</td></tr></tbody>
            </table>
          </div>
        </div>
      </div>

      <!-- Log terminal -->
      <div class="panel">
        <div class="panel-header">
          <span class="panel-title">Live Output</span>
          <span id="log-status" class="badge badge-teal">READY</span>
        </div>
        <div class="panel-body" style="padding:0">
          <div class="log-terminal" id="log-terminal">
            <div class="log-line">
              <span class="log-ts">--:--:--</span>
              <span class="log-msg dp">BRSET Secure ETL Pipeline — Dashboard ready. Press RUN PIPELINE to start.</span>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- ANALYTICS -->
    <div class="section" id="section-analytics">
      <div class="charts-grid">
        <div class="panel chart-panel">
          <div class="panel-header"><span class="panel-title">DR Grade Distribution</span></div>
          <div class="panel-body"><div class="chart-wrap"><canvas id="chart-dr2"></canvas></div></div>
        </div>
        <div class="panel chart-panel">
          <div class="panel-header"><span class="panel-title">Diagnosis Prevalence</span></div>
          <div class="panel-body"><div class="chart-wrap"><canvas id="chart-diag2"></canvas></div></div>
        </div>
      </div>
      <div class="panel">
        <div class="panel-header"><span class="panel-title">Age Statistics by Subgroup</span></div>
        <div class="panel-body">
          <table class="data-table">
            <thead><tr><th>Sex</th><th>Diabetic</th><th>N</th><th>Mean Age</th><th>Min</th><th>Max</th></tr></thead>
            <tbody id="age-table-body"></tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- DP EXPERIMENTS -->
    <div class="section" id="section-experiments">
      <div class="tabs">
        <div class="tab active" onclick="showTab('exp-a')">Exp A — Tradeoff</div>
        <div class="tab" onclick="showTab('exp-b')">Exp B — Mechanisms</div>
        <div class="tab" onclick="showTab('exp-c')">Exp C — Fairness</div>
      </div>

      <div class="section active" id="section-exp-a">
        <div class="charts-grid">
          <div class="panel chart-panel">
            <div class="panel-header">
              <span class="panel-title">Privacy-Utility Tradeoff</span>
              <span class="badge badge-teal">DR BINARY</span>
            </div>
            <div class="panel-body"><div class="chart-wrap"><canvas id="chart-exp-a-dr"></canvas></div></div>
          </div>
          <div class="panel chart-panel">
            <div class="panel-header">
              <span class="panel-title">Privacy-Utility Tradeoff</span>
              <span class="badge badge-amber">DIABETES</span>
            </div>
            <div class="panel-body"><div class="chart-wrap"><canvas id="chart-exp-a-diab"></canvas></div></div>
          </div>
        </div>
      </div>

      <div class="section" id="section-exp-b">
        <div class="panel" style="margin-bottom:16px">
          <div class="panel-header">
            <span class="panel-title">Laplace vs Gaussian — F1 Score</span>
            <span class="badge badge-green">MECHANISM COMPARISON</span>
          </div>
          <div class="panel-body"><div class="chart-wrap"><canvas id="chart-exp-b"></canvas></div></div>
        </div>
        <div class="panel">
          <div class="panel-header"><span class="panel-title">Raw Results</span></div>
          <div class="panel-body">
            <table class="data-table">
              <thead><tr><th>ε</th><th>Mechanism</th><th>AUC</th><th>F1</th></tr></thead>
              <tbody id="exp-b-table"></tbody>
            </table>
          </div>
        </div>
      </div>

      <div class="section" id="section-exp-c">
        <div class="panel" style="margin-bottom:16px">
          <div class="panel-header">
            <span class="panel-title">DP Fairness Gap by Subgroup</span>
            <span class="badge badge-red">DISPARATE IMPACT ANALYSIS</span>
          </div>
          <div class="panel-body"><div class="chart-wrap" style="height:280px"><canvas id="chart-exp-c"></canvas></div></div>
        </div>
        <div class="panel">
          <div class="panel-header"><span class="panel-title">Fairness Table</span></div>
          <div class="panel-body">
            <table class="data-table">
              <thead><tr><th>Subgroup</th><th>N</th><th>Baseline</th><th>ε=0.1</th><th>ε=1.0</th><th>ε=5.0</th><th>ε=10.0</th></tr></thead>
              <tbody id="exp-c-table"></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>

    <!-- AUDIT -->
    <div class="section" id="section-audit">
      <div class="charts-grid" style="grid-template-columns:1fr 1fr;margin-bottom:16px">
        <div class="panel">
          <div class="panel-header">
            <span class="panel-title">Privacy Budget Ledger</span>
            <span id="budget-remaining-badge" class="badge badge-green">— ε remaining</span>
          </div>
          <div class="panel-body" style="max-height:300px;overflow-y:auto">
            <table class="data-table">
              <thead><tr><th>Experiment</th><th>ε</th><th>Cumulative</th><th>Approved</th><th>Time</th></tr></thead>
              <tbody id="budget-table"></tbody>
            </table>
          </div>
        </div>
        <div class="panel">
          <div class="panel-header"><span class="panel-title">Audit Trail</span></div>
          <div class="panel-body" style="max-height:300px;overflow-y:auto">
            <table class="data-table">
              <thead><tr><th>Time</th><th>Actor</th><th>Action</th><th>Status</th></tr></thead>
              <tbody id="audit-table"></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>

  </div>
</div>

<script>
// ── State ──────────────────────────────────────────────────────────
let charts = {};
let currentSection = 'overview';
let stepState = { csv: false, extract: false, transform: false, load: false, dp: false, analytics: false };

// ── Clock ──────────────────────────────────────────────────────────
function updateClock() {
  document.getElementById('clock').textContent = new Date().toLocaleTimeString('en-GB');
}
setInterval(updateClock, 1000); updateClock();

// ── Navigation ─────────────────────────────────────────────────────
function showSection(name) {
  document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.getElementById('section-' + name).classList.add('active');
  document.querySelectorAll('.nav-item').forEach(n => {
    if (n.textContent.trim().toLowerCase().includes(name.substring(0,4))) n.classList.add('active');
  });
  currentSection = name;
  if (name === 'analytics')   loadAnalytics();
  if (name === 'experiments') loadExperiments();
  if (name === 'audit')       loadAudit();
}

function showTab(name) {
  document.querySelectorAll('#section-experiments .section').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('#section-experiments .tab').forEach(t => t.classList.remove('active'));
  document.getElementById('section-' + name).classList.add('active');
  event.target.classList.add('active');
}

// ── Chart factory ──────────────────────────────────────────────────
const C = { teal:'#39d0c8', green:'#57e389', amber:'#f5a623', red:'#e05c5c', blue:'#4fa3e0', purple:'#a78bfa' };
const chartDefaults = {
  responsive: true, maintainAspectRatio: false,
  plugins: { legend: { labels: { color:'#5a7a94', font:{ family:"'IBM Plex Mono'", size:10 }, boxWidth:12 } } },
  scales: {
    x: { ticks:{ color:'#5a7a94', font:{ family:"'IBM Plex Mono'", size:10 } }, grid:{ color:'rgba(30,45,61,0.5)' }, border:{ color:'#1e2d3d' } },
    y: { ticks:{ color:'#5a7a94', font:{ family:"'IBM Plex Mono'", size:10 } }, grid:{ color:'rgba(30,45,61,0.5)' }, border:{ color:'#1e2d3d' } }
  }
};

function makeChart(id, type, data, options={}) {
  const ctx = document.getElementById(id);
  if (!ctx) return;
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart(ctx, {
    type,
    data,
    options: { ...chartDefaults, ...options }
  });
}

// ── Status polling ─────────────────────────────────────────────────
async function pollStatus() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();

    // Stats
    document.getElementById('stat-source').textContent      = d.source_rows ? d.source_rows.toLocaleString() : '—';
    document.getElementById('stat-transform').textContent   = d.transform_rows ? d.transform_rows.toLocaleString() : '—';
    document.getElementById('stat-epsilon').textContent     = d.budget_used || '—';
    document.getElementById('stat-experiments').textContent = d.experiments || '—';

    // Budget bar
    const pct = Math.min((d.budget_used / d.budget_max) * 100, 100);
    document.getElementById('budget-fill').style.width = pct + '%';

    // DB dots
    const dbMap = { source: d.dbs.source, analytics: d.dbs.analytics, audit: d.dbs.audit };
    Object.entries(dbMap).forEach(([k,v]) => {
      const el = document.getElementById('db-' + k);
      if (el) { el.classList.toggle('on', v); el.classList.toggle('off', !v); }
    });
    const tEl = document.getElementById('db-transformed');
    if (tEl) { tEl.classList.toggle('on', d.dbs.analytics); tEl.classList.toggle('off', !d.dbs.analytics); }

    // CSV badge
    const csvBadge = document.getElementById('csv-badge');
    if (csvBadge) {
      csvBadge.textContent = d.csv_exists ? 'CSV ✓' : 'CSV ✗';
      csvBadge.className   = d.csv_exists ? 'badge badge-green' : 'badge badge-red';
    }

    // Pipeline steps
    if (d.source_rows > 0) markStep('extract', 'done');
    if (d.transform_rows > 0) { markStep('transform', 'done'); markStep('load', 'done'); }
    if (d.experiments > 0)    markStep('dp', 'done');
    if (d.transform_rows > 0) markStep('analytics', 'done');
    if (d.csv_exists)         markStep('csv', 'done');

    // Status badge
    const badge = document.getElementById('pipeline-status-badge');
    if (d.pipeline_running) {
      badge.textContent = 'RUNNING'; badge.className = 'badge badge-amber';
    } else if (d.transform_rows > 0) {
      badge.textContent = 'COMPLETE'; badge.className = 'badge badge-green';
    } else {
      badge.textContent = 'IDLE'; badge.className = 'badge badge-teal';
    }

    // Load overview charts if data exists
    if (d.transform_rows > 0 && currentSection === 'overview') {
      loadOverviewCharts();
    }
  } catch(e) {}
}

function markStep(name, state) {
  const el = document.getElementById('step-' + name);
  if (el) { el.className = 'step ' + state; }
}

setInterval(pollStatus, 3000); pollStatus();

// ── Overview charts ─────────────────────────────────────────────────
async function loadOverviewCharts() {
  const [dr, diag] = await Promise.all([
    fetch('/api/dr_distribution').then(r=>r.json()),
    fetch('/api/diagnosis_prevalence').then(r=>r.json())
  ]);

  if (dr.length) {
    const labels = dr.map(r => `Grade ${r.DR_ICDR}`);
    const data   = dr.map(r => r.count);
    const colors = ['#39d0c8','#57e389','#f5a623','#e05c5c','#a78bfa'];
    makeChart('chart-dr', 'doughnut', {
      labels,
      datasets: [{ data, backgroundColor: colors, borderColor: '#0a0e14', borderWidth: 2 }]
    }, { plugins:{ legend:{ position:'right', labels:{ color:'#5a7a94', font:{ family:"'IBM Plex Mono'", size:10 }, boxWidth:10 } } }, scales:{x:null,y:null} });
    makeChart('chart-dr2', 'doughnut', {
      labels,
      datasets: [{ data, backgroundColor: colors, borderColor: '#0a0e14', borderWidth: 2 }]
    }, { plugins:{ legend:{ position:'right', labels:{ color:'#5a7a94', font:{ family:"'IBM Plex Mono'", size:10 }, boxWidth:10 } } }, scales:{x:null,y:null} });
  }

  if (diag.length) {
    const top8  = diag.slice(0,8);
    makeChart('chart-diag', 'bar', {
      labels: top8.map(r => r.diagnosis.length > 12 ? r.diagnosis.substring(0,12)+'…' : r.diagnosis),
      datasets: [{ label:'Count', data: top8.map(r=>r.count), backgroundColor: C.teal+'88', borderColor: C.teal, borderWidth:1, borderRadius:3 }]
    });
    makeChart('chart-diag2', 'bar', {
      labels: top8.map(r => r.diagnosis.length > 12 ? r.diagnosis.substring(0,12)+'…' : r.diagnosis),
      datasets: [{ label:'Count', data: top8.map(r=>r.count), backgroundColor: C.teal+'88', borderColor: C.teal, borderWidth:1, borderRadius:3 }]
    });
  }
}

// ── Analytics ───────────────────────────────────────────────────────
async function loadAnalytics() {
  await loadOverviewCharts();
  // Age table — query from analytics endpoint if we have one
  // For now just show a placeholder
}

// ── Experiments ─────────────────────────────────────────────────────
async function loadExperiments() {
  const [expA, expB, expC] = await Promise.all([
    fetch('/api/experiment_a').then(r=>r.json()),
    fetch('/api/experiment_b').then(r=>r.json()),
    fetch('/api/experiment_c').then(r=>r.json())
  ]);

  // Exp A: DR Binary
  const drRows = expA.filter(r => r.target === 'DR_binary');
  const drBase = drRows.find(r => r.epsilon === null);
  const drDP   = drRows.filter(r => r.epsilon !== null).sort((a,b) => a.epsilon - b.epsilon);
  if (drDP.length) {
    makeChart('chart-exp-a-dr', 'line', {
      labels: drDP.map(r => `ε=${r.epsilon}`),
      datasets: [
        { label:'DP F1', data: drDP.map(r=>r.f1), borderColor: C.teal, backgroundColor: C.teal+'22', tension:0.3, pointRadius:5, pointBackgroundColor: C.teal },
        drBase ? { label:'Baseline', data: drDP.map(_=>drBase.f1), borderColor: C.amber, borderDash:[6,3], pointRadius:0 } : null,
      ].filter(Boolean)
    }, { scales:{ y:{ min:0.7, max:1.02 } } });
  }

  // Exp A: Diabetes
  const diabRows = expA.filter(r => r.target === 'diabetes_int');
  const diabBase = diabRows.find(r => r.epsilon === null);
  const diabDP   = diabRows.filter(r => r.epsilon !== null).sort((a,b)=>a.epsilon-b.epsilon);
  if (diabDP.length) {
    makeChart('chart-exp-a-diab', 'line', {
      labels: diabDP.map(r => `ε=${r.epsilon}`),
      datasets: [
        { label:'DP F1', data: diabDP.map(r=>r.f1), borderColor: C.amber, backgroundColor: C.amber+'22', tension:0.3, pointRadius:5, pointBackgroundColor: C.amber },
        diabBase ? { label:'Baseline', data: diabDP.map(_=>diabBase.f1), borderColor: C.green, borderDash:[6,3], pointRadius:0 } : null,
      ].filter(Boolean)
    }, { scales:{ y:{ min:0.3, max:0.7 } } });
  }

  // Exp B
  if (expB.length) {
    const eps     = [...new Set(expB.map(r=>r.epsilon))].sort((a,b)=>a-b);
    const lapData = eps.map(e => { const r = expB.find(x=>x.epsilon==e && x.mechanism==='laplace'); return r ? r.f1 : null; });
    const gauData = eps.map(e => { const r = expB.find(x=>x.epsilon==e && x.mechanism==='gaussian'); return r ? r.f1 : null; });
    makeChart('chart-exp-b', 'line', {
      labels: eps.map(e=>`ε=${e}`),
      datasets: [
        { label:'Laplace', data:lapData, borderColor:C.green, backgroundColor:C.green+'22', tension:0.3, pointRadius:5, pointBackgroundColor:C.green },
        { label:'Gaussian', data:gauData, borderColor:C.purple, backgroundColor:C.purple+'22', tension:0.3, pointRadius:5, pointBackgroundColor:C.purple }
      ]
    });
    const tbody = document.getElementById('exp-b-table');
    tbody.innerHTML = expB.map(r => `
      <tr>
        <td>${r.epsilon}</td>
        <td><span class="badge ${r.mechanism==='laplace'?'badge-green':'badge-blue'}">${r.mechanism}</span></td>
        <td>${r.auc}</td>
        <td>${r.f1}</td>
      </tr>`).join('');
  }

  // Exp C
  if (expC.length) {
    const subgroups = [...new Set(expC.map(r=>r.subgroup))];
    const epsilons  = [...new Set(expC.filter(r=>r.epsilon!=='baseline').map(r=>parseFloat(r.epsilon)))].sort((a,b)=>a-b);
    const colors    = [C.teal, C.green, C.amber, C.red];
    makeChart('chart-exp-c', 'bar', {
      labels: subgroups,
      datasets: epsilons.map((eps,i) => ({
        label: `ε=${eps}`,
        data: subgroups.map(sg => {
          const r = expC.find(x => x.subgroup===sg && parseFloat(x.epsilon)===eps);
          return r ? r.f1 : null;
        }),
        backgroundColor: colors[i%colors.length] + '88',
        borderColor: colors[i%colors.length],
        borderWidth: 1, borderRadius: 3
      }))
    }, { plugins:{ legend:{ position:'top' } }, scales:{ y:{ min:0, max:1.05 } } });

    // Table
    const tbody = document.getElementById('exp-c-table');
    tbody.innerHTML = subgroups.map(sg => {
      const base = expC.find(r=>r.subgroup===sg && r.epsilon==='baseline');
      const e01  = expC.find(r=>r.subgroup===sg && parseFloat(r.epsilon)===0.1);
      const e10  = expC.find(r=>r.subgroup===sg && parseFloat(r.epsilon)===1.0);
      const e50  = expC.find(r=>r.subgroup===sg && parseFloat(r.epsilon)===5.0);
      const e100 = expC.find(r=>r.subgroup===sg && parseFloat(r.epsilon)===10.0);
      const f = v => v ? v.f1.toFixed(4) : '—';
      const col = v => {
        if (!v) return '—';
        const x = parseFloat(v.f1);
        const color = x > 0.9 ? C.green : x > 0.7 ? C.amber : C.red;
        return `<span style="color:${color}">${v.f1.toFixed(4)}</span>`;
      };
      return `<tr><td>${sg}</td><td>${base ? base.n.toLocaleString() : '—'}</td><td>${f(base)}</td><td>${col(e01)}</td><td>${col(e10)}</td><td>${col(e50)}</td><td>${col(e100)}</td></tr>`;
    }).join('');
  }
}

// ── Audit ───────────────────────────────────────────────────────────
async function loadAudit() {
  const [budget, audit] = await Promise.all([
    fetch('/api/budget').then(r=>r.json()),
    fetch('/api/audit').then(r=>r.json())
  ]);

  const bTbody = document.getElementById('budget-table');
  bTbody.innerHTML = budget.map(r => `
    <tr>
      <td style="max-width:160px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${r.experiment_id}">${r.experiment_id}</td>
      <td>${r.epsilon_consumed}</td>
      <td>${r.cumulative_epsilon?.toFixed(2)}</td>
      <td><span class="badge ${r.approved?'badge-green':'badge-red'}">${r.approved?'OK':'DENIED'}</span></td>
      <td style="color:var(--text-dim)">${r.timestamp?.substring(11,19)}</td>
    </tr>`).join('') || '<tr><td colspan="5" style="color:var(--text-dim)">No data</td></tr>';

  const aTbody = document.getElementById('audit-table');
  aTbody.innerHTML = audit.map(r => `
    <tr>
      <td style="color:var(--text-dim)">${r.timestamp?.substring(11,19)}</td>
      <td>${r.actor?.replace('Privacy','Priv.')}</td>
      <td style="max-width:140px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${r.action}</td>
      <td><span class="badge ${r.status==='SUCCESS'?'badge-green':r.status==='BLOCKED'?'badge-amber':'badge-red'}">${r.status}</span></td>
    </tr>`).join('') || '<tr><td colspan="4" style="color:var(--text-dim)">No data</td></tr>';

  const budgetRemaining = budget.length > 0 ? (200 - budget[0].cumulative_epsilon).toFixed(2) : '—';
  const badge = document.getElementById('budget-remaining-badge');
  if (badge) { badge.textContent = `${budgetRemaining} ε remaining`; }
}

// ── Sensitivity ─────────────────────────────────────────────────────
async function loadSensitivity() {
  const data  = await fetch('/api/sensitivity').then(r=>r.json());
  const tbody = document.getElementById('sensitivity-body');
  if (!data.length) { tbody.innerHTML = '<tr><td colspan="4" style="color:var(--text-dim)">Run ETL to populate</td></tr>'; return; }
  tbody.innerHTML = data.map(r => {
    const color = r.sensitivity_l1 > 10 ? C.red : r.sensitivity_l1 > 1 ? C.amber : C.green;
    return `<tr>
      <td>${r.feature}</td>
      <td>${r.min_val?.toFixed(2)}</td>
      <td>${r.max_val?.toFixed(2)}</td>
      <td style="color:${color}">${r.sensitivity_l1}</td>
    </tr>`;
  }).join('');
}
setInterval(loadSensitivity, 5000); loadSensitivity();

// ── Run Pipeline ────────────────────────────────────────────────────
let eventSource = null;

function clearLogs() {
  document.getElementById('log-terminal').innerHTML = '';
}

function appendLog(ts, msg) {
  const terminal = document.getElementById('log-terminal');
  const line = document.createElement('div');
  line.className = 'log-line';
  let cls = 'info';
  if (msg.includes('WARNING') || msg.includes('⚠'))   cls = 'warn';
  if (msg.includes('ERROR')   || msg.includes('DENIED')) cls = 'error';
  if (msg.includes('✅') || msg.includes('COMPLETE') || msg.includes('SUCCESS')) cls = 'success';
  if (msg.includes('DP') || msg.includes('epsilon') || msg.includes('Budget')) cls = 'dp';
  line.innerHTML = `<span class="log-ts">${ts}</span><span class="log-msg ${cls}">${msg}</span>`;
  terminal.appendChild(line);
  terminal.scrollTop = terminal.scrollHeight;
  // Update step indicators from log
  if (msg.includes('EXTRACT'))   markStep('extract', 'active');
  if (msg.includes('TRANSFORM')) markStep('transform', 'active');
  if (msg.includes('LOAD'))      markStep('load', 'active');
  if (msg.includes('DP') && msg.includes('Experiment')) markStep('dp', 'active');
  if (msg.includes('ETL COMPLETE')) { markStep('extract','done'); markStep('transform','done'); markStep('load','done'); }
  if (msg.includes('EXPERIMENT') && msg.includes('COMPLETE')) markStep('dp', 'done');
}

async function runPipeline() {
  const mode  = document.getElementById('run-mode').value;
  const eps   = document.getElementById('run-epsilon').value;
  const expId = document.getElementById('run-expid').value;
  const btn   = document.getElementById('btn-run');

  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> RUNNING…';
  document.getElementById('log-status').textContent = 'RUNNING';
  document.getElementById('log-status').className   = 'badge badge-amber';

  appendLog(new Date().toLocaleTimeString('en-GB'), `Starting pipeline: mode=${mode} ε=${eps} id=${expId}`);

  // Start SSE stream
  if (eventSource) eventSource.close();
  eventSource = new EventSource('/api/stream');
  eventSource.onmessage = e => {
    const msg = JSON.parse(e.data);
    if (msg.type === 'log') {
      appendLog(msg.ts, msg.message);
    } else if (msg.type === 'done') {
      btn.disabled = false;
      btn.innerHTML = '▶ &nbsp;RUN PIPELINE';
      const ok = msg.status === 'completed';
      document.getElementById('log-status').textContent = ok ? 'DONE' : 'FAILED';
      document.getElementById('log-status').className   = ok ? 'badge badge-green' : 'badge badge-red';
      appendLog(new Date().toLocaleTimeString('en-GB'), ok ? '✅ Pipeline completed successfully' : '❌ Pipeline failed');
      eventSource.close();
      pollStatus();
      loadSensitivity();
    }
  };

  // Trigger run
  try {
    await fetch('/api/run', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ mode, epsilon: parseFloat(eps), experiment_id: expId })
    });
  } catch(e) {
    appendLog('--:--:--', 'Error: ' + e.message);
    btn.disabled = false;
    btn.innerHTML = '▶ &nbsp;RUN PIPELINE';
  }
}

function quickRun(mode) {
  document.getElementById('run-mode').value = mode;
  runPipeline();
}
</script>
</body>
</html>"""

@app.route("/")
def index():
    return render_template_string(HTML)

if __name__ == "__main__":
    print("\n" + "="*56)
    print("  BRSET Secure ETL Pipeline — Dashboard")
    print("="*56)
    print(f"  Open in browser: http://localhost:5000")
    print(f"  Project dir:     {BASE_DIR}")
    print("="*56 + "\n")
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)
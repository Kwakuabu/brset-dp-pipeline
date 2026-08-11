#!/usr/bin/env python3
"""
[LEGACY — SUPERSEDED, DO NOT CITE AS CORRECTED METHODOLOGY]
Frozen as of methodology-v2 Phase 1/2. This script trains a SEPARATE
model per demographic subgroup (build_groups -> precompute_folds per
group), which is not a valid audit of a shared deployed model — see
docs/audit/current_methodology_audit.md Sec 3.1 and
docs/audit/remediation_plan.md item A. Its outputs are relocated to
outputs/legacy_pre_methodology_v2/experiment_e_full/ and must not be
cited as corrected findings. The corrected shared-model fairness
evaluation is being built under brset_dp_pipeline/fairness/ (Phase 6).
Do not re-run this script against freshly transformed data — the
transform output schema changed in Phase 2 (n_diagnoses ->
n_non_dr_diagnoses; patient_group_id retained), which this script's
imported FEATURE_COLS (src/dp/dp_engine_v2.py) no longer matches.

Experiment E (Full Parity) — Intersectional Fairness Across All Models & Mechanisms
Privacy-Utility-Fairness Trilemma in Ophthalmological ML (BRSET)

Extends the original Experiment E (LogisticRegression + Laplace only) to full
parity with Experiments A-D: 4 models (LogisticRegression, RandomForest, SVM, MLP)
x 2 mechanisms (Laplace, Gaussian) x 15 epsilon levels (+ non-DP baseline),
across 8 three-way intersectional subgroups (sex x diabetes x age band).

Also recomputes the 6-group single-dimension subgroup gap (Experiment C's
grouping) at the SAME 15-epsilon / 2-mechanism grid, since the existing
experiment_C_v3 table only covers Laplace at 6 epsilon levels -- not a fair
basis for a matched per-model/mechanism comparison. This recompute does not
modify experiment_C_v3; it is written to a new namespaced table.

All methodology (models, CV scheme, DP noise injection, bootstrap CI) is
imported directly from src/dp/dp_engine_v2.py to guarantee exact parity with
Experiments A-D rather than re-implementing it.

NAMESPACING (v3 artifacts are never touched):
  New DB tables : experiment_E_full_v4, experiment_C_full_v4,
                  experiment_E_vs_C_comparison_v4, experiment_E_stats_v4
  New outputs   : outputs/experiment_e_full/
  New checkpoint: outputs/experiment_e_full/checkpoint_experiment_e_full.json
"""

import argparse
import json
import sqlite3
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sstats
from scipy.stats import friedmanchisquare
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE = Path("/Users/sil/Documents/brset_pipeline")
sys.path.insert(0, str(BASE))

from src.dp.dp_engine_v2 import (        # noqa: E402  (methodology re-use, not reimplementation)
    EPSILON_GRID, RANDOM_SEED, N_SPLITS, N_REPEATS, BOOTSTRAP_N, ALPHA, DELTA,
    FEATURE_COLS, get_models, inject_dp_noise, bootstrap_ci,
)

ANALYTICS_DB = str(BASE / "databases" / "brset_analytics.db")
OUT_DIR      = BASE / "outputs" / "experiment_e_full"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT   = OUT_DIR / "checkpoint_experiment_e_full.json"

TARGET       = "DR_binary"
N_FEATURES   = len(FEATURE_COLS)
MIN_GROUP_N  = 50
MIN_TEST_N   = 10
RUN_ID       = "e_full_v4"          # fixed (not timestamped) so reruns can resume/skip

MODEL_ORDER      = ["LogisticRegression", "RandomForest", "SVM", "MLP"]
MECHANISM_ORDER  = ["laplace", "gaussian"]
ALL_EPSILONS     = [None] + EPSILON_GRID   # None = non-private baseline

# ── 8-way intersectional groups (identical definitions to experiment_e.py) ────
GROUP_DEFS_8 = {
    "G1: Male, Diabetic, Age<50":       lambda df: (df["patient_sex_binary"] == 1) & (df["diabetes_int"] == 1) & (df["patient_age_scaled"] < 0.5),
    "G2: Male, Diabetic, Age>=50":      lambda df: (df["patient_sex_binary"] == 1) & (df["diabetes_int"] == 1) & (df["patient_age_scaled"] >= 0.5),
    "G3: Male, Non-Diabetic, Age<50":   lambda df: (df["patient_sex_binary"] == 1) & (df["diabetes_int"] == 0) & (df["patient_age_scaled"] < 0.5),
    "G4: Male, Non-Diabetic, Age>=50":  lambda df: (df["patient_sex_binary"] == 1) & (df["diabetes_int"] == 0) & (df["patient_age_scaled"] >= 0.5),
    "G5: Female, Diabetic, Age<50":     lambda df: (df["patient_sex_binary"] == 0) & (df["diabetes_int"] == 1) & (df["patient_age_scaled"] < 0.5),
    "G6: Female, Diabetic, Age>=50":    lambda df: (df["patient_sex_binary"] == 0) & (df["diabetes_int"] == 1) & (df["patient_age_scaled"] >= 0.5),
    "G7: Female, Non-Diabetic, Age<50": lambda df: (df["patient_sex_binary"] == 0) & (df["diabetes_int"] == 0) & (df["patient_age_scaled"] < 0.5),
    "G8: Female, Non-Diabetic, Age>=50":lambda df: (df["patient_sex_binary"] == 0) & (df["diabetes_int"] == 0) & (df["patient_age_scaled"] >= 0.5),
}

# ── 6-way single-dimension groups (identical to dp_engine_v2.SUBGROUPS) ──────
GROUP_DEFS_6 = {
    "Male_NonDiabetic":    lambda df: (df["patient_sex_binary"] == 1) & (df["diabetes_int"] == 0),
    "Male_Diabetic":       lambda df: (df["patient_sex_binary"] == 1) & (df["diabetes_int"] == 1),
    "Female_NonDiabetic":  lambda df: (df["patient_sex_binary"] == 0) & (df["diabetes_int"] == 0),
    "Female_Diabetic":     lambda df: (df["patient_sex_binary"] == 0) & (df["diabetes_int"] == 1),
    "Age_under_50":        lambda df: df["patient_age_scaled"] < 0.50,
    "Age_over_60":         lambda df: df["patient_age_scaled"] >= 0.60,
}

# ══════════════════════════════════════════════════════════════════════════════
# DB setup — new namespaced tables only
# ══════════════════════════════════════════════════════════════════════════════

def get_conn():
    conn = sqlite3.connect(ANALYTICS_DB)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_tables():
    conn = get_conn()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS experiment_E_full_v4 (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT, run_id TEXT,
        model TEXT, mechanism TEXT, group_name TEXT, n INTEGER,
        epsilon REAL,
        mean_macro_f1 REAL, ci_lower REAL, ci_upper REAL,
        mean_balanced_acc REAL, mean_auc REAL,
        baseline_macro_f1 REAL, dp_impact REAL,
        n_folds INTEGER,
        UNIQUE(run_id, model, mechanism, group_name, epsilon)
    );
    CREATE TABLE IF NOT EXISTS experiment_C_full_v4 (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT, run_id TEXT,
        model TEXT, mechanism TEXT, subgroup TEXT, n INTEGER,
        epsilon REAL,
        mean_macro_f1 REAL, ci_lower REAL, ci_upper REAL,
        mean_balanced_acc REAL, mean_auc REAL,
        baseline_macro_f1 REAL, dp_impact REAL,
        n_folds INTEGER,
        UNIQUE(run_id, model, mechanism, subgroup, epsilon)
    );
    CREATE TABLE IF NOT EXISTS experiment_E_vs_C_comparison_v4 (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT, run_id TEXT,
        model TEXT, mechanism TEXT, epsilon REAL,
        gap_8group REAL, gap_8group_ci_lower REAL, gap_8group_ci_upper REAL,
        best_group_8 TEXT, worst_group_8 TEXT,
        gap_6group REAL, gap_6group_ci_lower REAL, gap_6group_ci_upper REAL,
        best_group_6 TEXT, worst_group_6 TEXT,
        underestimation_pct REAL,
        UNIQUE(run_id, model, mechanism, epsilon)
    );
    CREATE TABLE IF NOT EXISTS experiment_E_stats_v4 (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT, run_id TEXT,
        model TEXT, mechanism TEXT, analysis TEXT,
        friedman_stat REAL, friedman_p REAL, invariant INTEGER,
        gap_slope REAL, gap_intercept REAL, gap_lr_p REAL, gap_r REAL,
        UNIQUE(run_id, model, mechanism, analysis)
    );
    """)
    conn.commit()
    conn.close()
    print("[DB] v4 tables initialised (namespaced, v3 untouched)")


def verify_v3_untouched(manifest_path, label):
    """Compare current v3/original table row counts against the pre-run manifest."""
    with open(manifest_path) as f:
        manifest = json.load(f)
    conn = get_conn()
    mismatches = []
    for table, expected_n in manifest.items():
        if table == "sqlite_sequence":
            continue  # expected to change: new AUTOINCREMENT tables add rows here
        try:
            n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        except Exception as e:
            mismatches.append((table, expected_n, f"ERROR: {e}"))
            continue
        if n != expected_n:
            mismatches.append((table, expected_n, n))
    conn.close()
    print(f"\n[VERIFY:{label}] Checked {len(manifest)} pre-existing tables against manifest")
    if mismatches:
        print("  MISMATCHES DETECTED:")
        for t, exp, got in mismatches:
            print(f"    {t}: expected {exp}, found {got}")
        raise RuntimeError(f"v3/original table row-count mismatch detected at {label} — aborting")
    print("  All pre-existing table row counts match the pre-run manifest. OK.")


# ══════════════════════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════════════════════

def load_data():
    conn = sqlite3.connect(ANALYTICS_DB)
    df = pd.read_sql("SELECT * FROM brset_analytics", conn)
    conn.close()
    group_vars = ["patient_sex_binary", "diabetes_int", "patient_age_scaled"]
    missing = [c for c in FEATURE_COLS + [TARGET] + group_vars if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in brset_analytics: {missing}")
    df = df.dropna(subset=[TARGET])
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(df[FEATURE_COLS].median())
    print(f"[DATA] Loaded {len(df):,} rows | DR+={df[TARGET].sum():.0f} ({df[TARGET].mean()*100:.1f}%)")
    return df


def build_groups(df, group_defs):
    info = {}
    for name, filt in group_defs.items():
        mask = filt(df)
        gdf = df[mask]
        n = len(gdf)
        n_dr = int(gdf[TARGET].sum())
        info[name] = {
            "n": n, "n_dr": n_dr,
            "dr_pct": (n_dr / n * 100 if n else 0.0),
            "df": gdf,
        }
    return info


# ══════════════════════════════════════════════════════════════════════════════
# Core evaluator — folds are precomputed ONCE per (group, epsilon, mechanism)
# and reused across all 4 models. This is a pure performance optimization:
# inject_dp_noise() and the CV split are both deterministic given the fixed
# RANDOM_SEED, so the noised/scaled fold data seen by each model is bit-identical
# to what an independent per-model call to dp_engine_v2's evaluate_with_dp()
# would produce. Verified empirically before this script was written.
# ══════════════════════════════════════════════════════════════════════════════

def precompute_folds(X, y, epsilon, mechanism):
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_SEED)
    folds = []
    for train_idx, test_idx in rskf.split(X, y):
        if len(test_idx) < MIN_TEST_N:
            continue
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        if epsilon is not None:
            X_train_s = inject_dp_noise(X_train_s, epsilon, mechanism)
        folds.append((X_train_s, X_test_s, y_train, y_test))
    return folds


def evaluate_model_on_folds(folds, model_proto):
    if not folds:
        return None
    macro_f1, bacc, auc = [], [], []
    for X_train_s, X_test_s, y_train, y_test in folds:
        if len(np.unique(y_train)) < 2:
            continue
        try:
            m = type(model_proto)(**model_proto.get_params())
            m.fit(X_train_s, y_train)
            y_pred = m.predict(X_test_s)
            macro_f1.append(f1_score(y_test, y_pred, average="macro", zero_division=0))
            bacc.append(balanced_accuracy_score(y_test, y_pred))
            if hasattr(m, "predict_proba") and len(np.unique(y_test)) > 1:
                y_proba = m.predict_proba(X_test_s)[:, 1]
                auc.append(roc_auc_score(y_test, y_proba))
        except Exception:
            continue
    if not macro_f1:
        return None
    ci_lo, ci_hi = bootstrap_ci(macro_f1, n_boot=BOOTSTRAP_N)
    return {
        "mean_macro_f1": round(float(np.mean(macro_f1)), 4),
        "ci_lower": ci_lo, "ci_upper": ci_hi,
        "mean_balanced_acc": round(float(np.mean(bacc)), 4) if bacc else None,
        "mean_auc": round(float(np.mean(auc)), 4) if auc else None,
        "macro_f1_scores": macro_f1,
        "n_folds": len(macro_f1),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Resume support
# ══════════════════════════════════════════════════════════════════════════════

def load_done_keys(table):
    conn = get_conn()
    try:
        rows = conn.execute(
            f"SELECT model, mechanism, {'group_name' if table=='experiment_E_full_v4' else 'subgroup'}, epsilon FROM {table} WHERE run_id=?",
            (RUN_ID,)).fetchall()
    except Exception:
        rows = []
    conn.close()
    return set((m, mech, g, (None if e is None else float(e))) for m, mech, g, e in rows)


# ══════════════════════════════════════════════════════════════════════════════
# Main sweep for one group-set (8-group intersectional OR 6-group single-dim)
# ══════════════════════════════════════════════════════════════════════════════

def run_sweep(df, group_info, table_name, group_col_label, valid_only=True):
    valid_groups = {k: v for k, v in group_info.items() if v["n"] >= MIN_GROUP_N} if valid_only else group_info
    models = get_models()
    conn = get_conn()
    ts = datetime.utcnow().isoformat()
    done = load_done_keys(table_name)

    results = []   # in-memory mirror for stats/plots later
    n_written = 0
    start = time.time()

    for g_name, g_info in valid_groups.items():
        gdf = g_info["df"]
        X = gdf[FEATURE_COLS].values
        y = gdf[TARGET].values.astype(int)
        if len(np.unique(y)) < 2:
            print(f"  [{table_name}] {g_name}: single-class target, skipping entirely")
            continue

        print(f"\n  [{table_name}] {g_name}  n={g_info['n']}")

        # ── Baseline (no DP), mechanism-independent ───────────────────────
        base_folds = precompute_folds(X, y, None, "none")
        baselines = {}
        for model_name in MODEL_ORDER:
            key = ("baseline", model_name, "none")
            if (model_name, "baseline", g_name, None) in done:
                # already recorded — pull baseline f1 back from DB for dp_impact calc
                row = conn.execute(
                    f"SELECT mean_macro_f1 FROM {table_name} WHERE run_id=? AND model=? AND mechanism='baseline' AND {'group_name' if table_name=='experiment_E_full_v4' else 'subgroup'}=? AND epsilon IS NULL",
                    (RUN_ID, model_name, g_name)).fetchone()
                baselines[model_name] = row[0] if row else None
                continue
            res = evaluate_model_on_folds(base_folds, models[model_name])
            if res is None:
                baselines[model_name] = None
                continue
            baselines[model_name] = res["mean_macro_f1"]
            col = "group_name" if table_name == "experiment_E_full_v4" else "subgroup"
            conn.execute(
                f"INSERT OR REPLACE INTO {table_name} (timestamp,run_id,model,mechanism,{col},n,epsilon,mean_macro_f1,ci_lower,ci_upper,mean_balanced_acc,mean_auc,baseline_macro_f1,dp_impact,n_folds) "
                f"VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ts, RUN_ID, model_name, "baseline", g_name, g_info["n"], None,
                 res["mean_macro_f1"], res["ci_lower"], res["ci_upper"],
                 res["mean_balanced_acc"], res["mean_auc"],
                 res["mean_macro_f1"], 0.0, res["n_folds"]))
            conn.commit()
            n_written += 1
            results.append({"group_name": g_name, "model": model_name, "mechanism": "baseline",
                             "epsilon": None, **res})
            print(f"    baseline | {model_name:20s} F1={res['mean_macro_f1']:.4f}")

        # ── DP sweep ───────────────────────────────────────────────────────
        for eps in EPSILON_GRID:
            for mechanism in MECHANISM_ORDER:
                pending_models = [m for m in MODEL_ORDER if (m, mechanism, g_name, float(eps)) not in done]
                if not pending_models:
                    continue
                t0 = time.time()
                folds = precompute_folds(X, y, eps, mechanism)
                for model_name in pending_models:
                    res = evaluate_model_on_folds(folds, models[model_name])
                    if res is None:
                        continue
                    base_f1 = baselines.get(model_name)
                    impact = round(base_f1 - res["mean_macro_f1"], 4) if base_f1 is not None else None
                    col = "group_name" if table_name == "experiment_E_full_v4" else "subgroup"
                    conn.execute(
                        f"INSERT OR REPLACE INTO {table_name} (timestamp,run_id,model,mechanism,{col},n,epsilon,mean_macro_f1,ci_lower,ci_upper,mean_balanced_acc,mean_auc,baseline_macro_f1,dp_impact,n_folds) "
                        f"VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (ts, RUN_ID, model_name, mechanism, g_name, g_info["n"], eps,
                         res["mean_macro_f1"], res["ci_lower"], res["ci_upper"],
                         res["mean_balanced_acc"], res["mean_auc"],
                         base_f1, impact, res["n_folds"]))
                    conn.commit()
                    n_written += 1
                    results.append({"group_name": g_name, "model": model_name, "mechanism": mechanism,
                                     "epsilon": eps, **res})
                dt = time.time() - t0
                if pending_models:
                    print(f"    eps={eps:<5} {mechanism:9s} [{','.join(pending_models)}]  ({dt:.1f}s)")

        # checkpoint after every group
        _save_checkpoint(table_name, n_written, time.time() - start)

    conn.close()
    print(f"\n  [{table_name}] sweep complete: {n_written} new rows written "
          f"({time.time()-start:.0f}s)")
    return results, valid_groups


def _save_checkpoint(table_name, n_written, elapsed):
    state = {}
    if CHECKPOINT.exists():
        try:
            state = json.loads(CHECKPOINT.read_text())
        except Exception:
            state = {}
    state[table_name] = {
        "n_written_this_session": n_written,
        "elapsed_sec": round(elapsed, 1),
        "updated": datetime.utcnow().isoformat(),
    }
    CHECKPOINT.write_text(json.dumps(state, indent=2))


# ══════════════════════════════════════════════════════════════════════════════
# Gap computation from DB (used for comparison + stats, so it works on resume too)
# ══════════════════════════════════════════════════════════════════════════════

def fetch_grouped(table_name, model, mechanism, epsilon):
    conn = get_conn()
    col = "group_name" if table_name == "experiment_E_full_v4" else "subgroup"
    if epsilon is None:
        rows = conn.execute(
            f"SELECT {col}, mean_macro_f1, ci_lower, ci_upper FROM {table_name} "
            f"WHERE run_id=? AND model=? AND mechanism='baseline' AND epsilon IS NULL",
            (RUN_ID, model)).fetchall()
    else:
        rows = conn.execute(
            f"SELECT {col}, mean_macro_f1, ci_lower, ci_upper FROM {table_name} "
            f"WHERE run_id=? AND model=? AND mechanism=? AND epsilon=?",
            (RUN_ID, model, mechanism, epsilon)).fetchall()
    conn.close()
    return rows


def compute_gap(rows):
    if not rows:
        return None
    f1s = [r[1] for r in rows]
    best_i, worst_i = int(np.argmax(f1s)), int(np.argmin(f1s))
    gap = round(f1s[best_i] - f1s[worst_i], 4)
    gap_lo = round(rows[best_i][2] - rows[worst_i][3], 4)
    gap_hi = round(rows[best_i][3] - rows[worst_i][2], 4)
    return {
        "gap": gap, "gap_lo": gap_lo, "gap_hi": gap_hi,
        "best": rows[best_i][0], "worst": rows[worst_i][0],
    }


# ══════════════════════════════════════════════════════════════════════════════
# Comparison table + stats
# ══════════════════════════════════════════════════════════════════════════════

def build_comparison_and_stats():
    conn = get_conn()
    ts = datetime.utcnow().isoformat()
    comparison_rows = []

    for model in MODEL_ORDER:
        for mechanism in MECHANISM_ORDER:
            # per-epsilon comparison rows (baseline handled separately, mechanism-agnostic)
            for eps in EPSILON_GRID:
                g8 = compute_gap(fetch_grouped("experiment_E_full_v4", model, mechanism, eps))
                g6 = compute_gap(fetch_grouped("experiment_C_full_v4", model, mechanism, eps))
                if g8 is None or g6 is None:
                    continue
                underest = round((g8["gap"] - g6["gap"]) / g6["gap"] * 100, 2) if g6["gap"] else None
                conn.execute(
                    "INSERT OR REPLACE INTO experiment_E_vs_C_comparison_v4 "
                    "(timestamp,run_id,model,mechanism,epsilon,gap_8group,gap_8group_ci_lower,gap_8group_ci_upper,"
                    "best_group_8,worst_group_8,gap_6group,gap_6group_ci_lower,gap_6group_ci_upper,"
                    "best_group_6,worst_group_6,underestimation_pct) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (ts, RUN_ID, model, mechanism, eps,
                     g8["gap"], g8["gap_lo"], g8["gap_hi"], g8["best"], g8["worst"],
                     g6["gap"], g6["gap_lo"], g6["gap_hi"], g6["best"], g6["worst"],
                     underest))
                comparison_rows.append({
                    "model": model, "mechanism": mechanism, "epsilon": eps,
                    "gap_8group": g8["gap"], "gap_6group": g6["gap"], "underestimation_pct": underest,
                })
            conn.commit()

            # Friedman + linear regression on the gap, per model x mechanism x analysis
            for analysis, table_name in [("8group", "experiment_E_full_v4"), ("6group", "experiment_C_full_v4")]:
                col = "group_name" if analysis == "8group" else "subgroup"
                names = sorted({r[0] for r in fetch_grouped(table_name, model, mechanism, EPSILON_GRID[0])})
                if not names:
                    continue
                f1_matrix = []
                col_eps = [None] + EPSILON_GRID
                matrix_by_group = {n: [] for n in names}
                valid_cols = []
                for eps in col_eps:
                    rows = fetch_grouped(table_name, model, mechanism, eps)
                    row_map = {r[0]: r[1] for r in rows}
                    if all(n in row_map for n in names):
                        valid_cols.append(eps)
                        for n in names:
                            matrix_by_group[n].append(row_map[n])
                if len(valid_cols) >= 3:
                    mat = np.array([matrix_by_group[n] for n in names])
                    try:
                        f_stat, f_p = friedmanchisquare(*[mat[:, j] for j in range(mat.shape[1])])
                        f_stat, f_p = round(float(f_stat), 4), round(float(f_p), 6)
                    except Exception:
                        f_stat, f_p = None, None
                else:
                    f_stat, f_p = None, None

                dp_gaps = []
                for eps in EPSILON_GRID:
                    g = compute_gap(fetch_grouped(table_name, model, mechanism, eps))
                    dp_gaps.append(g["gap"] if g else np.nan)
                valid_mask = ~np.isnan(dp_gaps)
                slope = intercept = r_val = lr_p = None
                if valid_mask.sum() >= 3:
                    s, i, r, p, se = sstats.linregress(np.array(EPSILON_GRID)[valid_mask],
                                                        np.array(dp_gaps)[valid_mask])
                    slope, intercept, r_val, lr_p = round(float(s), 6), round(float(i), 4), round(float(r), 4), round(float(p), 4)

                invariant = int(f_p >= ALPHA) if f_p is not None else None
                conn.execute(
                    "INSERT OR REPLACE INTO experiment_E_stats_v4 "
                    "(timestamp,run_id,model,mechanism,analysis,friedman_stat,friedman_p,invariant,"
                    "gap_slope,gap_intercept,gap_lr_p,gap_r) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (ts, RUN_ID, model, mechanism, analysis, f_stat, f_p, invariant,
                     slope, intercept, lr_p, r_val))
                conn.commit()

    conn.close()
    return comparison_rows


# ══════════════════════════════════════════════════════════════════════════════
# Outputs — CSVs, per-combo heatmaps/gap-plots, cross-model summary figure
# ══════════════════════════════════════════════════════════════════════════════

def save_csvs():
    conn = get_conn()
    df8 = pd.read_sql(f"SELECT * FROM experiment_E_full_v4 WHERE run_id='{RUN_ID}'", conn)
    df6 = pd.read_sql(f"SELECT * FROM experiment_C_full_v4 WHERE run_id='{RUN_ID}'", conn)
    dfc = pd.read_sql(f"SELECT * FROM experiment_E_vs_C_comparison_v4 WHERE run_id='{RUN_ID}'", conn)
    dfs = pd.read_sql(f"SELECT * FROM experiment_E_stats_v4 WHERE run_id='{RUN_ID}'", conn)
    conn.close()
    df8.to_csv(OUT_DIR / "intersectional_fairness_results_full.csv", index=False)
    df6.to_csv(OUT_DIR / "sixgroup_fairness_results_full.csv", index=False)
    dfc.to_csv(OUT_DIR / "gap_comparison_summary.csv", index=False)
    dfs.to_csv(OUT_DIR / "gap_invariance_stats_full.csv", index=False)
    print(f"  [CSV] Saved 4 result CSVs to {OUT_DIR}")
    return df8, df6, dfc, dfs


def make_heatmap(df8, model, mechanism):
    sub = df8[(df8.model == model) & (df8.mechanism.isin([mechanism, "baseline"]))]
    if sub.empty:
        return
    col_eps = [None] + EPSILON_GRID
    col_labels = ["Baseline"] + [str(e) for e in EPSILON_GRID]
    groups = sorted(sub.group_name.unique())
    baseline_f1 = {g: sub[(sub.group_name == g) & (sub.epsilon.isna())]["mean_macro_f1"].mean() for g in groups}
    groups_sorted = sorted(groups, key=lambda g: -(baseline_f1.get(g) or 0))

    mat = np.full((len(groups_sorted), len(col_eps)), np.nan)
    for i, g in enumerate(groups_sorted):
        for j, eps in enumerate(col_eps):
            if eps is None:
                v = sub[(sub.group_name == g) & (sub.epsilon.isna())]["mean_macro_f1"]
            else:
                v = sub[(sub.group_name == g) & (sub.epsilon == eps)]["mean_macro_f1"]
            if len(v):
                mat[i, j] = v.values[0]

    gap_row = np.full((1, len(col_eps)), np.nan)
    for j, eps in enumerate(col_eps):
        col_vals = mat[:, j]
        if not np.all(np.isnan(col_vals)):
            gap_row[0, j] = np.nanmax(col_vals) - np.nanmin(col_vals)

    fig = plt.figure(figsize=(12, 7.5), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[len(groups_sorted), 1.4], hspace=0.08)
    ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    vmin = max(0, np.nanmin(mat) - 0.02)
    vmax = min(1, np.nanmax(mat) + 0.02)
    im1 = ax1.imshow(mat, cmap=plt.cm.RdYlGn, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(len(groups_sorted)):
        for j in range(len(col_eps)):
            v = mat[i, j]
            if not np.isnan(v):
                ax1.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=6.5)
    ax1.set_yticks(range(len(groups_sorted)))
    ax1.set_yticklabels(groups_sorted, fontsize=7.5)
    ax1.set_xticks(range(len(col_eps)))
    ax1.set_xticklabels([])
    ax1.set_title(f"Intersectional Fairness — {model} / {mechanism.capitalize()}", fontsize=10, fontweight="bold")
    fig.colorbar(im1, ax=ax1, fraction=0.02, pad=0.02).set_label("Macro F1", fontsize=8)

    im2 = ax2.imshow(gap_row, cmap=plt.cm.YlOrRd_r, vmin=0, vmax=max(0.6, np.nanmax(gap_row) + 0.05), aspect="auto")
    for j in range(len(col_eps)):
        v = gap_row[0, j]
        if not np.isnan(v):
            ax2.text(j, 0, f"{v:.3f}", ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax2.set_yticks([0]); ax2.set_yticklabels(["Gap"], fontsize=8, fontweight="bold")
    ax2.set_xticks(range(len(col_eps))); ax2.set_xticklabels(col_labels, fontsize=7.5)
    ax2.set_xlabel("Privacy Budget ε", fontsize=9)
    fig.colorbar(im2, ax=ax2, fraction=0.02, pad=0.02).set_label("Gap", fontsize=8)

    fig.tight_layout()
    fname = OUT_DIR / f"intersectional_fairness_heatmap_{model}_{mechanism}.png"
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_gap_plot_all_models(dfc):
    """Overlay 8-group fairness gap vs epsilon for all 4 models, one panel per mechanism."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="white", sharey=True)
    colors = {"LogisticRegression": "#e07b39", "RandomForest": "#3b7de0",
              "SVM": "#5cb85c", "MLP": "#a349a4"}
    for ax, mechanism in zip(axes, MECHANISM_ORDER):
        for model in MODEL_ORDER:
            sub = dfc[(dfc.model == model) & (dfc.mechanism == mechanism)].sort_values("epsilon")
            if sub.empty:
                continue
            ax.plot(sub.epsilon, sub.gap_8group, marker="o", ms=4, lw=1.6,
                    color=colors[model], label=model)
        ax.set_xlabel("ε (privacy budget)", fontsize=9)
        ax.set_title(mechanism.capitalize(), fontsize=10, fontweight="bold")
        ax.grid(axis="y", lw=0.4, alpha=0.5, color="gray")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Intersectional fairness gap (8-group)", fontsize=9)
    axes[0].legend(fontsize=7.5, loc="best")
    fig.suptitle("Intersectional Fairness Gap Across ε — All Models", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "gap_invariance_all_models.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_underestimation_plot(dfc):
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")
    colors = {"LogisticRegression": "#e07b39", "RandomForest": "#3b7de0",
              "SVM": "#5cb85c", "MLP": "#a349a4"}
    markers = {"laplace": "o", "gaussian": "s"}
    for model in MODEL_ORDER:
        for mechanism in MECHANISM_ORDER:
            sub = dfc[(dfc.model == model) & (dfc.mechanism == mechanism)].sort_values("epsilon")
            if sub.empty:
                continue
            ax.plot(sub.epsilon, sub.underestimation_pct, marker=markers[mechanism], ms=4,
                    lw=1.4, ls=("-" if mechanism == "laplace" else "--"),
                    color=colors[model], label=f"{model} ({mechanism})", alpha=0.85)
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_xlabel("ε (privacy budget)", fontsize=9)
    ax.set_ylabel("Underestimation of fairness gap (%)\n[(8-group − 6-group) / 6-group]", fontsize=9)
    ax.set_title("Does the 6-Group Gap Underestimate the True (8-Group) Gap?", fontsize=10, fontweight="bold")
    ax.legend(fontsize=6.5, loc="best", ncol=2)
    ax.grid(axis="y", lw=0.4, alpha=0.5, color="gray")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "underestimation_across_models.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Summary text
# ══════════════════════════════════════════════════════════════════════════════

def save_summary(dfc, dfs, group_info_8, group_info_6):
    lines = []
    lines.append("EXPERIMENT E (FULL PARITY) — INTERSECTIONAL FAIRNESS, ALL MODELS x MECHANISMS")
    lines.append(f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lines.append("=" * 78)

    lines.append("\nSECTION 1: GROUP SIZES")
    lines.append("-" * 60)
    lines.append("  8-way intersectional (sex x diabetes x age band):")
    for g, info in group_info_8.items():
        lines.append(f"    {g}: n={info['n']:,}  DR%={info['dr_pct']:.1f}%")
    lines.append("\n  6-way single-dimension (Experiment C style, recomputed at matched grid):")
    for g, info in group_info_6.items():
        lines.append(f"    {g}: n={info['n']:,}  DR%={info['dr_pct']:.1f}%")

    lines.append("\nSECTION 2: UNDERESTIMATION PERCENTAGE BY MODEL x MECHANISM (mean over ε grid)")
    lines.append("-" * 60)
    lines.append(f"  {'Model':<20} {'Mechanism':<10} {'Mean gap_8':>11} {'Mean gap_6':>11} {'Mean underest.%':>16}")
    summary_rows = []
    for model in MODEL_ORDER:
        for mechanism in MECHANISM_ORDER:
            sub = dfc[(dfc.model == model) & (dfc.mechanism == mechanism)]
            if sub.empty:
                continue
            row = (model, mechanism, sub.gap_8group.mean(), sub.gap_6group.mean(), sub.underestimation_pct.mean())
            summary_rows.append(row)
            lines.append(f"  {model:<20} {mechanism:<10} {row[2]:>11.4f} {row[3]:>11.4f} {row[4]:>16.2f}")

    all_underest = [r[4] for r in summary_rows]
    lines.append(f"\n  Overall mean underestimation across all models x mechanisms: {np.mean(all_underest):.2f}%")
    lines.append(f"  Range across models x mechanisms: [{min(all_underest):.2f}%, {max(all_underest):.2f}%]")
    lr_lap = [r[4] for r in summary_rows if r[0] == "LogisticRegression" and r[1] == "laplace"]
    if lr_lap:
        lines.append(f"  LogisticRegression + Laplace only (original claim basis): {lr_lap[0]:.2f}%")

    lines.append("\nSECTION 3: GAP-INVARIANCE (FRIEDMAN TEST) BY MODEL x MECHANISM — 8-GROUP")
    lines.append("-" * 60)
    for _, r in dfs[dfs.analysis == "8group"].iterrows():
        inv = "INVARIANT" if r.invariant == 1 else ("SIGNIFICANT VARIATION" if r.invariant == 0 else "N/A")
        lines.append(f"  {r.model:<20} {r.mechanism:<10} chi2={r.friedman_stat}  p={r.friedman_p}  -> {inv}  "
                     f"| slope={r.gap_slope}  p={r.gap_lr_p}")

    lines.append("\nSECTION 4: GENERALIZATION VERDICT")
    lines.append("-" * 60)
    spread = max(all_underest) - min(all_underest)
    if spread < 15:
        verdict = ("The underestimation effect appears CONSISTENT across all four model architectures "
                    "and both mechanisms (spread < 15 percentage points) — supports a general claim.")
    else:
        verdict = ("The underestimation effect VARIES substantially across model architectures "
                    f"(spread = {spread:.1f} percentage points) — this should be reported as "
                    "model-dependent, not a universal finding, unless a strong non-LR-specific pattern is visible.")
    lines.append(f"  {verdict}")

    lines.append("\n" + "=" * 78)
    lines.append("END OF SUMMARY")

    (OUT_DIR / "experiment_e_full_summary.txt").write_text("\n".join(lines))
    print(f"\n  [Summary] Saved: {OUT_DIR / 'experiment_e_full_summary.txt'}")
    return summary_rows, verdict


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-sweep", action="store_true",
                        help="Skip the CV sweep and only rebuild comparison/outputs from existing DB rows")
    parser.add_argument("--manifest", default=str(BASE / "backups" / "pre_experiment_e_full" / "table_rowcounts_manifest.json"))
    args = parser.parse_args()

    print(f"\nExperiment E (Full Parity) — run_id={RUN_ID}")
    print(f"Models: {MODEL_ORDER}")
    print(f"Mechanisms: {MECHANISM_ORDER}")
    print(f"Epsilon grid: {EPSILON_GRID}")
    print(f"CV: {N_REPEATS}x{N_SPLITS} = {N_REPEATS*N_SPLITS} folds | Bootstrap: {BOOTSTRAP_N}")
    print(f"Outputs: {OUT_DIR}")

    verify_v3_untouched(args.manifest, "PRE-RUN")
    init_tables()
    df = load_data()

    group_info_8 = build_groups(df, GROUP_DEFS_8)
    group_info_6 = build_groups(df, GROUP_DEFS_6)

    if not args.skip_sweep:
        print("\n" + "=" * 60)
        print("SWEEP 1 — 8-GROUP INTERSECTIONAL (all models x mechanisms)")
        print("=" * 60)
        run_sweep(df, group_info_8, "experiment_E_full_v4", "group_name")

        print("\n" + "=" * 60)
        print("SWEEP 2 — 6-GROUP SINGLE-DIMENSION (matched grid, all models x mechanisms)")
        print("=" * 60)
        run_sweep(df, group_info_6, "experiment_C_full_v4", "subgroup")

    print("\n" + "=" * 60)
    print("BUILDING COMPARISON TABLE + STATS")
    print("=" * 60)
    build_comparison_and_stats()

    print("\n" + "=" * 60)
    print("GENERATING OUTPUTS")
    print("=" * 60)
    df8, df6, dfc, dfs = save_csvs()
    for model in MODEL_ORDER:
        for mechanism in MECHANISM_ORDER:
            make_heatmap(df8, model, mechanism)
    make_gap_plot_all_models(dfc)
    make_underestimation_plot(dfc)
    summary_rows, verdict = save_summary(dfc, dfs, group_info_8, group_info_6)

    verify_v3_untouched(args.manifest, "POST-RUN")

    print("\n" + "=" * 60)
    print("EXPERIMENT E (FULL PARITY) COMPLETE")
    print(f"All outputs in: {OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()

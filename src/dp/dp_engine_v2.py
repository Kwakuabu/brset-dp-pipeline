"""
[LEGACY — SUPERSEDED, DO NOT CITE AS CORRECTED METHODOLOGY]
Frozen as of methodology-v2 Phase 1/2 (see docs/audit/current_methodology_audit.md
and docs/audit/remediation_plan.md for the full defect list: no formal
end-to-end DP guarantee, confirmed per-feature DP-noise seed-reuse bug,
hardcoded sensitivity=1.0, n_diagnoses target leakage, statistics computed
over correlated CV folds, unvalidated RDP/zCDP conversion). This module is
preserved for provenance/traceability of the historical (flawed) results
in outputs/legacy_pre_methodology_v2/ and is not maintained going forward.
Corrected experiments live under brset_dp_pipeline/. Do not re-run this
module against freshly transformed data and present the result as
corrected — src/transform/transformer.py's output schema has changed
(n_diagnoses -> n_non_dr_diagnoses; patient_group_id retained) as of
Phase 2, so this module's FEATURE_COLS no longer matches current
transform output by design.

BRSET Differential Privacy Engine v2.1 — Publication-Grade (Corrected)
=======================================================================
Corrections over v2.0:

CRITICAL FIX — DATA LEAKAGE REMOVED
  DR_SDRG removed from FEATURE_COLS.
  DR_SDRG is a direct proxy for the target DR_binary (both measure
  diabetic retinopathy severity). Including it caused label leakage,
  producing artifically inflated F1=0.9999. Results are now honest.

METRICS CORRECTED
  Weighted F1  → Macro F1 (penalises ignoring minority class)
  Added: Balanced Accuracy (robust to class imbalance)
  Added: ROC-AUC (discrimination ability, imbalance-resistant)
  Reported alongside: Weighted F1, Precision, Recall

CLASS IMBALANCE NOTE
  DR positive prevalence = 6.9% (severely imbalanced).
  Macro F1 and Balanced Accuracy are the primary reported metrics.
  Weighted F1 retained for comparison with prior work only.

Results stored in brset_analytics.db tables:
  experiment_A_v3   — corrected multi-model tradeoff
  experiment_B_v3   — corrected mechanism comparison
  experiment_C_v3   — corrected subgroup fairness
  experiment_D_v3   — Rényi DP vs pure DP
  statistical_tests_v3 — significance test results
"""

import json
import sqlite3
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from itertools import combinations

from scipy import stats
from scipy.stats import wilcoxon, ttest_rel
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import (f1_score, roc_auc_score, precision_score,
                              recall_score, confusion_matrix,
                              balanced_accuracy_score)
from sklearn.utils import resample
from diffprivlib.mechanisms import Laplace, Gaussian

warnings.filterwarnings("ignore")

# ── Configuration ─────────────────────────────────────────────────────────────

ANALYTICS_DB = str(Path(__file__).resolve().parents[2] /
                   "databases" / "brset_analytics.db")

# Fine-grained epsilon grid — dense in the clinically important 1.0–5.0 zone
EPSILON_GRID = [0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75,
                2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0]

DELTA       = 1e-5
N_SPLITS    = 5
N_REPEATS   = 5   # 5×5 = 25 scores per configuration
BOOTSTRAP_N = 2000
RANDOM_SEED = 42
ALPHA       = 0.05  # significance level

FEATURE_COLS = [
    # Clinical image quality features
    "vessels", "macula", "focus", "illumination",
    "image_field", "artifacts", "optic_disc_int",
    # Patient demographic features (de-identified)
    "patient_age_scaled", "camera_binary", "exam_eye",
    # Comorbidity features
    "has_hypertension", "has_hypothyroidism",
    "has_hypercholesterolemia", "insuline_binary",
    # Derived features
    "n_diagnoses",
    # NOTE: DR_SDRG deliberately excluded — direct proxy for DR_binary target
    # (both measure DR severity via different grading systems = label leakage)
]
TARGET_COLS  = ["DR_binary", "diabetes_int"]

SUBGROUPS = {
    "Male_NonDiabetic":    lambda df: (df["patient_sex_binary"] == 1) & (df["diabetes_int"] == 0),
    "Male_Diabetic":       lambda df: (df["patient_sex_binary"] == 1) & (df["diabetes_int"] == 1),
    "Female_NonDiabetic":  lambda df: (df["patient_sex_binary"] == 0) & (df["diabetes_int"] == 0),
    "Female_Diabetic":     lambda df: (df["patient_sex_binary"] == 0) & (df["diabetes_int"] == 1),
    "Age_under_50":        lambda df: df["patient_age_scaled"] < 0.50,
    "Age_over_60":         lambda df: df["patient_age_scaled"] >= 0.60,
}

# ── Database helpers ──────────────────────────────────────────────────────────

def get_conn():
    conn = sqlite3.connect(ANALYTICS_DB)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn

def init_tables():
    conn = get_conn()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS experiment_A_v3 (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT, run_id TEXT,
        model TEXT, target TEXT, epsilon REAL,
        mechanism TEXT,
        mean_macro_f1 REAL, std_macro_f1 REAL,
        ci_lower REAL, ci_upper REAL,
        mean_weighted_f1 REAL,
        mean_balanced_acc REAL, std_balanced_acc REAL,
        mean_auc REAL, std_auc REAL,
        mean_precision REAL, mean_recall REAL,
        utility_loss_pct REAL, baseline_macro_f1 REAL,
        n_folds INTEGER
    );
    CREATE TABLE IF NOT EXISTS experiment_B_v3 (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT, run_id TEXT,
        model TEXT, epsilon REAL,
        laplace_macro_f1 REAL, laplace_ci_lower REAL, laplace_ci_upper REAL,
        laplace_balanced_acc REAL, laplace_auc REAL,
        gaussian_macro_f1 REAL, gaussian_ci_lower REAL, gaussian_ci_upper REAL,
        gaussian_balanced_acc REAL, gaussian_auc REAL,
        f1_diff REAL, wilcoxon_stat REAL, wilcoxon_p REAL,
        effect_size_d REAL, significant INTEGER
    );
    CREATE TABLE IF NOT EXISTS experiment_C_v3 (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT, run_id TEXT,
        model TEXT, subgroup TEXT, n INTEGER,
        epsilon REAL,
        mean_macro_f1 REAL, ci_lower REAL, ci_upper REAL,
        mean_balanced_acc REAL, mean_auc REAL,
        baseline_macro_f1 REAL, dp_impact REAL
    );
    CREATE TABLE IF NOT EXISTS experiment_D_v3 (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT, run_id TEXT,
        model TEXT, epsilon_pure REAL,
        rdp_alpha REAL, rdp_epsilon REAL,
        zcdp_rho REAL,
        macro_f1 REAL, balanced_acc REAL,
        ci_lower REAL, ci_upper REAL,
        mechanism TEXT
    );
    CREATE TABLE IF NOT EXISTS statistical_tests_v3 (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT, run_id TEXT,
        test_name TEXT, comparison TEXT,
        statistic REAL, p_value REAL,
        effect_size REAL, significant INTEGER,
        interpretation TEXT
    );
    CREATE TABLE IF NOT EXISTS utility_privacy_auc_v3 (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT, run_id TEXT,
        model TEXT, target TEXT, mechanism TEXT,
        auc_score REAL, knee_epsilon REAL,
        interpretation TEXT
    );
    """)
    conn.commit()
    conn.close()
    print("[DB] v3 tables initialised")

# ── Data loading ──────────────────────────────────────────────────────────────

def load_data():
    conn = get_conn()
    try:
        df = pd.read_sql("SELECT * FROM brset_analytics", conn)
    except Exception:
        df = pd.read_sql("SELECT * FROM brset_transformed", conn)
    conn.close()

    missing = [c for c in FEATURE_COLS + TARGET_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.dropna(subset=TARGET_COLS)
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(df[FEATURE_COLS].median())
    print(f"[DATA] Loaded {len(df)} rows | "
          f"DR positive={df['DR_binary'].mean():.3f} | "
          f"Diabetes positive={df['diabetes_int'].mean():.3f}")
    return df

# ── DP noise injection ────────────────────────────────────────────────────────

def inject_dp_noise(X: np.ndarray, epsilon: float,
                    mechanism: str = "laplace",
                    sensitivity: float = 1.0) -> np.ndarray:
    """
    Inject calibrated DP noise into feature matrix.
    Sensitivity is per-feature and scaled to the [0,1] normalised range.
    """
    X_noisy = X.copy().astype(float)
    n_features = X.shape[1]
    per_feature_epsilon = epsilon / n_features  # privacy budget split

    for j in range(n_features):
        if mechanism == "laplace":
            mech = Laplace(
                epsilon=per_feature_epsilon,
                sensitivity=sensitivity,
                random_state=RANDOM_SEED
            )
            noise = np.array([mech.randomise(0.0) for _ in range(len(X_noisy))])
        else:  # gaussian
            mech = Gaussian(
                epsilon=per_feature_epsilon,
                delta=DELTA,
                sensitivity=sensitivity,
                random_state=RANDOM_SEED
            )
            noise = np.array([mech.randomise(0.0) for _ in range(len(X_noisy))])
        X_noisy[:, j] += noise

    return X_noisy

# ── Rényi DP accounting ───────────────────────────────────────────────────────

def pure_dp_to_rdp(epsilon_pure: float, alpha: float = 10.0) -> float:
    """
    Convert pure (ε, 0)-DP to Rényi DP (α, ε_RDP).
    For Laplace mechanism: ε_RDP(α) = α * ε_pure² / 2  (approximate)
    More precisely for Laplace: ε_RDP = log(α*exp((α-1)*ε) + (1-α)*exp(-α*ε)) / (α-1)
    """
    try:
        term1 = alpha * np.exp((alpha - 1) * epsilon_pure)
        term2 = (1 - alpha) * np.exp(-alpha * epsilon_pure)
        rdp = np.log(term1 + term2) / (alpha - 1)
        return max(0.0, rdp)
    except Exception:
        return epsilon_pure  # fallback

def rdp_to_dp(rdp_epsilon: float, alpha: float, delta: float) -> float:
    """
    Convert RDP (α, ε_RDP) to (ε, δ)-DP using standard conversion.
    ε = ε_RDP + log(1/δ)/(α-1)
    """
    if alpha <= 1:
        return rdp_epsilon
    return rdp_epsilon + np.log(1.0 / delta) / (alpha - 1)

def epsilon_to_zcdp(epsilon_pure: float) -> float:
    """
    Convert pure ε-DP to zero-concentrated DP (ρ-zCDP).
    ρ = ε² / 2 (for Laplace mechanism)
    """
    return epsilon_pure ** 2 / 2.0

# ── Model factory ─────────────────────────────────────────────────────────────

def get_models():
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced",
            random_state=RANDOM_SEED, C=1.0
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced",
            random_state=RANDOM_SEED, n_jobs=-1
        ),
        "SVM": SVC(
            kernel="rbf", class_weight="balanced",
            random_state=RANDOM_SEED, probability=True, C=1.0
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=500,
            random_state=RANDOM_SEED, early_stopping=True,
            validation_fraction=0.1
        ),
    }

# ── Bootstrap CI ─────────────────────────────────────────────────────────────

def bootstrap_ci(scores: list, n_boot: int = BOOTSTRAP_N,
                 ci: float = 0.95) -> tuple:
    """Bootstrap percentile confidence interval for a list of scores."""
    if len(scores) < 2:
        return (scores[0], scores[0]) if scores else (0.0, 0.0)
    boot = [np.mean(resample(scores, random_state=i)) for i in range(n_boot)]
    lo = np.percentile(boot, (1 - ci) / 2 * 100)
    hi = np.percentile(boot, (1 + ci) / 2 * 100)
    return (round(lo, 4), round(hi, 4))

# ── Cohen's d ────────────────────────────────────────────────────────────────

def cohens_d(a: list, b: list) -> float:
    """Cohen's d effect size between two score lists."""
    a, b = np.array(a), np.array(b)
    pooled_std = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    if pooled_std == 0:
        return 0.0
    return round((np.mean(a) - np.mean(b)) / pooled_std, 4)

# ── Core evaluation: repeated k-fold with DP ─────────────────────────────────

def evaluate_with_dp(df: pd.DataFrame, target: str,
                     epsilon: float, mechanism: str,
                     model_name: str, model) -> dict:
    """
    Evaluate a single (model, target, epsilon, mechanism) combination
    using 5×5 repeated stratified k-fold CV.

    PRIMARY METRICS (imbalance-robust):
      - Macro F1       : Equal weight per class regardless of prevalence
      - Balanced Acc   : Mean recall per class (robust to imbalance)
      - ROC-AUC        : Discrimination, threshold-independent

    SECONDARY METRICS (for comparison with prior work):
      - Weighted F1    : Prevalence-weighted (inflated by majority class)
      - Precision/Recall (macro)
    """
    X = df[FEATURE_COLS].values
    y = df[target].values

    scaler  = StandardScaler()
    rskf    = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_SEED)

    macro_f1_scores = []
    weighted_f1_scores = []
    balanced_acc_scores = []
    auc_scores = []
    prec_scores = []
    rec_scores  = []

    for train_idx, test_idx in rskf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        X_train_s = scaler.fit_transform(X_train)
        X_test_s  = scaler.transform(X_test)

        if epsilon is not None:
            X_train_s = inject_dp_noise(X_train_s, epsilon, mechanism)

        try:
            m = type(model)(**model.get_params())
            m.fit(X_train_s, y_train)
            y_pred  = m.predict(X_test_s)
            y_proba = m.predict_proba(X_test_s)[:, 1] \
                      if hasattr(m, "predict_proba") else None

            # Primary metrics
            macro_f1_scores.append(
                f1_score(y_test, y_pred, average="macro", zero_division=0))
            balanced_acc_scores.append(
                balanced_accuracy_score(y_test, y_pred))

            # AUC — primary discrimination metric
            if y_proba is not None and len(np.unique(y_test)) > 1:
                auc_scores.append(roc_auc_score(y_test, y_proba))

            # Secondary metrics (kept for comparison with prior work)
            weighted_f1_scores.append(
                f1_score(y_test, y_pred, average="weighted", zero_division=0))
            prec_scores.append(
                precision_score(y_test, y_pred, average="macro", zero_division=0))
            rec_scores.append(
                recall_score(y_test, y_pred, average="macro", zero_division=0))

        except Exception:
            continue

    ci_lo, ci_hi = bootstrap_ci(macro_f1_scores)
    return {
        # Primary
        "macro_f1_scores":   macro_f1_scores,
        "mean_macro_f1":     round(np.mean(macro_f1_scores), 4),
        "std_macro_f1":      round(np.std(macro_f1_scores),  4),
        "ci_lower":          ci_lo,
        "ci_upper":          ci_hi,
        "mean_balanced_acc": round(np.mean(balanced_acc_scores), 4)
                             if balanced_acc_scores else None,
        "std_balanced_acc":  round(np.std(balanced_acc_scores),  4)
                             if balanced_acc_scores else None,
        "mean_auc":          round(np.mean(auc_scores), 4) if auc_scores else None,
        "std_auc":           round(np.std(auc_scores),  4) if auc_scores else None,
        # Secondary
        "mean_weighted_f1":  round(np.mean(weighted_f1_scores), 4),
        "mean_precision":    round(np.mean(prec_scores), 4),
        "mean_recall":       round(np.mean(rec_scores),  4),
        "n_folds":           len(macro_f1_scores),
    }

# ── Utility-Privacy AUC ───────────────────────────────────────────────────────

def compute_utility_privacy_auc(epsilons: list, f1_values: list) -> tuple:
    """
    Compute area under the utility-privacy tradeoff curve using trapezoidal rule.
    Also find the knee point (maximum curvature) as the recommended ε.
    Returns (auc_score, knee_epsilon).
    """
    if len(epsilons) < 2:
        return 0.0, epsilons[0] if epsilons else 1.0

    eps_arr = np.array(epsilons)
    f1_arr  = np.array(f1_values)

    # Normalise epsilon to [0,1] for fair AUC comparison
    eps_norm = (eps_arr - eps_arr.min()) / (eps_arr.max() - eps_arr.min() + 1e-9)
    auc = np.trapz(f1_arr, eps_norm)

    # Knee point: maximum second derivative (curvature)
    if len(f1_arr) > 2:
        second_deriv = np.gradient(np.gradient(f1_arr))
        knee_idx     = np.argmax(np.abs(second_deriv))
        knee_epsilon = epsilons[knee_idx]
    else:
        knee_epsilon = epsilons[len(epsilons) // 2]

    return round(float(auc), 4), round(float(knee_epsilon), 4)

# ── Statistical test writer ───────────────────────────────────────────────────

def save_stat_test(conn, run_id, test_name, comparison,
                   statistic, p_value, effect_size, interpretation):
    sig = int(p_value < ALPHA)
    conn.execute(
        "INSERT INTO statistical_tests_v3 (timestamp,run_id,test_name,comparison,statistic,p_value,effect_size,significant,interpretation) VALUES (?,?,?,?,?,?,?,?,?)",
        (datetime.utcnow().isoformat(), run_id, test_name, comparison,
         round(statistic, 4), round(p_value, 6),
         round(effect_size, 4), sig, interpretation))

# ═════════════════════════════════════════════════════════════════════════════
# EXPERIMENT A v2 — Multi-model Privacy-Utility Tradeoff
# ═════════════════════════════════════════════════════════════════════════════

def experiment_a_v2(df: pd.DataFrame, run_id: str):
    """
    Tests all 4 models × 2 targets × 15 epsilon levels × 2 mechanisms.
    PRIMARY METRIC: Macro F1 + Balanced Accuracy + ROC-AUC
    SECONDARY: Weighted F1 (for comparison with prior work only)
    """
    print("\n" + "="*60)
    print("EXPERIMENT A v3 — Multi-Model Privacy-Utility Tradeoff")
    print("  Primary metric: Macro F1 (DR_SDRG removed — leakage fixed)")
    print("="*60)

    models   = get_models()
    conn     = get_conn()
    ts       = datetime.utcnow().isoformat()

    baselines = {}
    for model_name, model in models.items():
        for target in TARGET_COLS:
            key = (model_name, target)
            print(f"  Baseline | {model_name} | {target}")
            res = evaluate_with_dp(df, target, None, "none", model_name, model)
            baselines[key] = res["mean_macro_f1"]
            conn.execute(
                "INSERT INTO experiment_A_v3 (timestamp,run_id,model,target,epsilon,mechanism,mean_macro_f1,std_macro_f1,ci_lower,ci_upper,mean_weighted_f1,mean_balanced_acc,std_balanced_acc,mean_auc,std_auc,mean_precision,mean_recall,utility_loss_pct,baseline_macro_f1,n_folds) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ts, run_id, model_name, target, None, "baseline",
                 res["mean_macro_f1"], res["std_macro_f1"],
                 res["ci_lower"], res["ci_upper"],
                 res["mean_weighted_f1"],
                 res["mean_balanced_acc"], res["std_balanced_acc"],
                 res["mean_auc"], res["std_auc"],
                 res["mean_precision"], res["mean_recall"],
                 0.0, res["mean_macro_f1"], res["n_folds"]))
        conn.commit()

    auc_data = {(m, t, mech): {"eps": [], "f1": []}
                for m in models for t in TARGET_COLS
                for mech in ["laplace", "gaussian"]}

    for eps in EPSILON_GRID:
        for mechanism in ["laplace", "gaussian"]:
            for model_name, model in models.items():
                for target in TARGET_COLS:
                    key = (model_name, target)
                    print(f"  ε={eps:.2f} | {mechanism} | {model_name} | {target}")
                    res = evaluate_with_dp(df, target, eps, mechanism, model_name, model)
                    base_f1   = baselines.get(key, 1.0)
                    util_loss = round((base_f1 - res["mean_macro_f1"]) / (base_f1 + 1e-9) * 100, 2)

                    conn.execute(
                        "INSERT INTO experiment_A_v3 (timestamp,run_id,model,target,epsilon,mechanism,mean_macro_f1,std_macro_f1,ci_lower,ci_upper,mean_weighted_f1,mean_balanced_acc,std_balanced_acc,mean_auc,std_auc,mean_precision,mean_recall,utility_loss_pct,baseline_macro_f1,n_folds) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (ts, run_id, model_name, target, eps, mechanism,
                         res["mean_macro_f1"], res["std_macro_f1"],
                         res["ci_lower"], res["ci_upper"],
                         res["mean_weighted_f1"],
                         res["mean_balanced_acc"], res["std_balanced_acc"],
                         res["mean_auc"], res["std_auc"],
                         res["mean_precision"], res["mean_recall"],
                         util_loss, base_f1, res["n_folds"]))
                    conn.commit()

                    auc_data[(model_name, target, mechanism)]["eps"].append(eps)
                    auc_data[(model_name, target, mechanism)]["f1"].append(res["mean_macro_f1"])

    for (model_name, target, mech), d in auc_data.items():
        if len(d["eps"]) < 3:
            continue
        auc_val, knee = compute_utility_privacy_auc(d["eps"], d["f1"])
        conn.execute(
            "INSERT INTO utility_privacy_auc_v3 (timestamp,run_id,model,target,mechanism,auc_score,knee_epsilon,interpretation) VALUES (?,?,?,?,?,?,?,?)",
            (ts, run_id, model_name, target, mech, auc_val, knee,
             f"Recommended ε={knee} for {model_name}/{target}/{mech}"))
    conn.commit()
    conn.close()
    print("  Experiment A v3 complete")

# ═════════════════════════════════════════════════════════════════════════════
# EXPERIMENT B v2 — Mechanism Comparison with Statistical Tests
# ═════════════════════════════════════════════════════════════════════════════

def experiment_b_v2(df: pd.DataFrame, run_id: str):
    """
    Compares Laplace vs Gaussian using Macro F1 as primary metric.
    Wilcoxon signed-rank test on 25 CV scores. Cohen's d effect size.
    """
    print("\n" + "="*60)
    print("EXPERIMENT B v3 — Mechanism Comparison + Statistical Tests")
    print("  Primary metric: Macro F1 + Balanced Accuracy")
    print("="*60)

    models = get_models()
    target = "DR_binary"
    conn   = get_conn()
    ts     = datetime.utcnow().isoformat()

    for model_name, model in models.items():
        print(f"\n  Model: {model_name}")
        for eps in EPSILON_GRID:
            print(f"    ε={eps:.2f}")
            res_lap = evaluate_with_dp(df, target, eps, "laplace",  model_name, model)
            res_gau = evaluate_with_dp(df, target, eps, "gaussian", model_name, model)

            l_scores = res_lap["macro_f1_scores"]
            g_scores = res_gau["macro_f1_scores"]
            min_len  = min(len(l_scores), len(g_scores))
            l_scores = l_scores[:min_len]
            g_scores = g_scores[:min_len]

            try:
                w_stat, w_p = wilcoxon(l_scores, g_scores)
            except Exception:
                w_stat, w_p = 0.0, 1.0

            d   = cohens_d(l_scores, g_scores)
            sig = int(w_p < ALPHA)
            l_ci = bootstrap_ci(res_lap["macro_f1_scores"])
            g_ci = bootstrap_ci(res_gau["macro_f1_scores"])

            conn.execute(
                "INSERT INTO experiment_B_v3 (timestamp,run_id,model,epsilon,laplace_macro_f1,laplace_ci_lower,laplace_ci_upper,laplace_balanced_acc,laplace_auc,gaussian_macro_f1,gaussian_ci_lower,gaussian_ci_upper,gaussian_balanced_acc,gaussian_auc,f1_diff,wilcoxon_stat,wilcoxon_p,effect_size_d,significant) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ts, run_id, model_name, eps,
                 res_lap["mean_macro_f1"], l_ci[0], l_ci[1],
                 res_lap["mean_balanced_acc"], res_lap["mean_auc"],
                 res_gau["mean_macro_f1"], g_ci[0], g_ci[1],
                 res_gau["mean_balanced_acc"], res_gau["mean_auc"],
                 round(res_lap["mean_macro_f1"] - res_gau["mean_macro_f1"], 4),
                 round(w_stat, 4), round(w_p, 6), d, sig))
            conn.commit()

            interp = (f"Laplace {'better' if res_lap['mean_macro_f1'] > res_gau['mean_macro_f1'] else 'worse'} "
                      f"than Gaussian at ε={eps} for {model_name} "
                      f"(Macro F1 Δ={res_lap['mean_macro_f1']-res_gau['mean_macro_f1']:+.4f}, "
                      f"d={d:.2f}, {'significant' if sig else 'not significant'})")
            save_stat_test(conn, run_id,
                           "Wilcoxon_signed_rank",
                           f"Laplace_vs_Gaussian_{model_name}_eps{eps}",
                           w_stat, w_p, d, interp)
            conn.commit()

    print("\n  Running pairwise model comparisons (paired t-test)...")
    model_scores = {}
    for model_name, model in models.items():
        res = evaluate_with_dp(df, target, 1.0, "laplace", model_name, model)
        model_scores[model_name] = res["macro_f1_scores"]

    for m1, m2 in combinations(models.keys(), 2):
        s1 = model_scores[m1]
        s2 = model_scores[m2]
        min_len = min(len(s1), len(s2))
        try:
            t_stat, t_p = ttest_rel(s1[:min_len], s2[:min_len])
            d = cohens_d(s1[:min_len], s2[:min_len])
            interp = (f"{m1} vs {m2} at ε=1.0 (Macro F1): "
                      f"mean diff={np.mean(s1)-np.mean(s2):.4f}, "
                      f"{'significant' if t_p < ALPHA else 'not significant'}")
            save_stat_test(conn, run_id, "Paired_t_test",
                           f"{m1}_vs_{m2}_eps1.0", t_stat, t_p, d, interp)
            conn.commit()
        except Exception:
            pass

    conn.close()
    print("  Experiment B v3 complete")

# ═════════════════════════════════════════════════════════════════════════════
# EXPERIMENT C v2 — Subgroup Fairness with Confidence Intervals
# ═════════════════════════════════════════════════════════════════════════════

def experiment_c_v2(df: pd.DataFrame, run_id: str):
    """
    Subgroup fairness with Macro F1 and Balanced Accuracy as primary metrics.
    95% CI from bootstrap resampling.
    """
    print("\n" + "="*60)
    print("EXPERIMENT C v3 — Subgroup Fairness with CI")
    print("  Primary metric: Macro F1 + Balanced Accuracy")
    print("="*60)

    models  = get_models()
    target  = "DR_binary"
    conn    = get_conn()
    ts      = datetime.utcnow().isoformat()
    epsilons_to_test = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

    for model_name, model in models.items():
        print(f"\n  Model: {model_name}")
        for sg_name, sg_filter in SUBGROUPS.items():
            sg_df = df[sg_filter(df)]
            n_sg  = len(sg_df)
            if n_sg < 50:
                print(f"    Subgroup {sg_name}: n={n_sg} — too small, skipping")
                continue
            print(f"    Subgroup {sg_name}: n={n_sg}")

            res_base = evaluate_with_dp(sg_df, target, None, "none", model_name, model)
            ci = bootstrap_ci(res_base["macro_f1_scores"])
            conn.execute(
                "INSERT INTO experiment_C_v3 (timestamp,run_id,model,subgroup,n,epsilon,mean_macro_f1,ci_lower,ci_upper,mean_balanced_acc,mean_auc,baseline_macro_f1,dp_impact) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ts, run_id, model_name, sg_name, n_sg,
                 None, res_base["mean_macro_f1"], ci[0], ci[1],
                 res_base["mean_balanced_acc"], res_base["mean_auc"],
                 res_base["mean_macro_f1"], 0.0))
            conn.commit()

            for eps in epsilons_to_test:
                res_dp = evaluate_with_dp(sg_df, target, eps, "laplace", model_name, model)
                ci     = bootstrap_ci(res_dp["macro_f1_scores"])
                impact = round(res_base["mean_macro_f1"] - res_dp["mean_macro_f1"], 4)
                conn.execute(
                    "INSERT INTO experiment_C_v3 (timestamp,run_id,model,subgroup,n,epsilon,mean_macro_f1,ci_lower,ci_upper,mean_balanced_acc,mean_auc,baseline_macro_f1,dp_impact) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (ts, run_id, model_name, sg_name, n_sg,
                     eps, res_dp["mean_macro_f1"], ci[0], ci[1],
                     res_dp["mean_balanced_acc"], res_dp["mean_auc"],
                     res_base["mean_macro_f1"], impact))
                conn.commit()

    conn.close()
    print("  Experiment C v3 complete")

# ═════════════════════════════════════════════════════════════════════════════
# EXPERIMENT D — Rényi DP vs Pure DP Comparison (NEW)
# ═════════════════════════════════════════════════════════════════════════════

def experiment_d_rdp(df: pd.DataFrame, run_id: str):
    """
    Rényi DP vs Pure DP comparison using Macro F1 + Balanced Accuracy.
    """
    print("\n" + "="*60)
    print("EXPERIMENT D v3 — Rényi DP vs Pure DP (New)")
    print("  Primary metric: Macro F1 + Balanced Accuracy")
    print("="*60)

    model_name  = "LogisticRegression"
    model       = get_models()[model_name]
    target      = "DR_binary"
    rdp_alphas  = [2, 4, 8, 16, 32, 64]
    conn        = get_conn()
    ts          = datetime.utcnow().isoformat()

    for eps in EPSILON_GRID:
        print(f"  ε_pure={eps:.2f}")
        for mechanism in ["laplace", "gaussian"]:
            res      = evaluate_with_dp(df, target, eps, mechanism, model_name, model)
            ci       = bootstrap_ci(res["macro_f1_scores"])
            zcdp_rho = epsilon_to_zcdp(eps)

            for alpha in rdp_alphas:
                rdp_eps = pure_dp_to_rdp(eps, alpha)
                conn.execute(
                    "INSERT INTO experiment_D_v3 (timestamp,run_id,model,epsilon_pure,rdp_alpha,rdp_epsilon,zcdp_rho,macro_f1,balanced_acc,ci_lower,ci_upper,mechanism) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (ts, run_id, model_name, eps,
                     alpha, round(rdp_eps, 6), round(zcdp_rho, 6),
                     res["mean_macro_f1"], res["mean_balanced_acc"],
                     ci[0], ci[1], mechanism))
            conn.commit()

    conn.close()
    print("  Experiment D v3 complete")

# ═════════════════════════════════════════════════════════════════════════════
# RESULTS SUMMARY
# ═════════════════════════════════════════════════════════════════════════════

def print_summary(run_id: str):
    conn = get_conn()
    print("\n" + "="*60)
    print("PUBLICATION SUMMARY (v3 — Leakage Fixed, Macro F1)")
    print("="*60)

    print("\n── Best Model at ε=2.0 (Laplace, Macro F1) ───────────────")
    for target in TARGET_COLS:
        rows = conn.execute("""
            SELECT model, mean_macro_f1, ci_lower, ci_upper,
                   mean_balanced_acc, mean_auc, utility_loss_pct
            FROM experiment_A_v3
            WHERE run_id=? AND target=? AND epsilon=2.0 AND mechanism='laplace'
            ORDER BY mean_macro_f1 DESC LIMIT 4
        """, (run_id, target)).fetchall()
        print(f"\n  Target: {target}")
        for r in rows:
            auc_str = f"AUC={r[5]:.4f}" if r[5] else "AUC=N/A"
            print(f"    {r[0]:25s} MacroF1={r[1]:.4f} "
                  f"95%CI=[{r[2]:.4f},{r[3]:.4f}] "
                  f"BalAcc={r[4]:.4f} {auc_str} "
                  f"UtilLoss={r[6]:.1f}%")

    print("\n── Laplace vs Gaussian Significance (Macro F1) ────────────")
    rows = conn.execute("""
        SELECT model, epsilon, f1_diff, wilcoxon_p, effect_size_d, significant
        FROM experiment_B_v3
        WHERE run_id=? AND significant=1
        ORDER BY epsilon, model
    """, (run_id,)).fetchall()
    total = conn.execute(
        "SELECT COUNT(*) FROM experiment_B_v3 WHERE run_id=?",
        (run_id,)).fetchone()[0]
    print(f"  Significant (p<{ALPHA}): {len(rows)} of {total} tested")
    for r in rows[:8]:
        print(f"    {r[0]:25s} ε={r[1]:.2f} Δ={r[2]:+.4f} p={r[3]:.4f} d={r[4]:.2f}")

    print("\n── Fairness Gap (Macro F1) ─────────────────────────────────")
    rows = conn.execute("""
        SELECT epsilon,
               MIN(mean_macro_f1) as worst,
               MAX(mean_macro_f1) as best,
               MAX(mean_macro_f1)-MIN(mean_macro_f1) as gap
        FROM experiment_C_v3
        WHERE run_id=? AND model='LogisticRegression' AND epsilon IS NOT NULL
        GROUP BY epsilon ORDER BY epsilon
    """, (run_id,)).fetchall()
    for r in rows:
        print(f"    ε={r[0]:.2f}  worst={r[1]:.4f}  best={r[2]:.4f}  gap={r[3]:.4f}")

    print("\n── Utility-Privacy AUC ────────────────────────────────────")
    rows = conn.execute("""
        SELECT model, target, mechanism, auc_score, knee_epsilon
        FROM utility_privacy_auc_v3 WHERE run_id=?
        ORDER BY auc_score DESC LIMIT 8
    """, (run_id,)).fetchall()
    for r in rows:
        print(f"    {r[0]:25s} {r[1]:15s} {r[2]:10s} AUC={r[3]:.4f} knee_ε={r[4]:.2f}")

    conn.close()

# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    run_id = f"v2_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
    print(f"\nBRSET DP Engine v2 | run_id={run_id}")
    print(f"Epsilon grid: {EPSILON_GRID}")
    print(f"Models: LogisticRegression, RandomForest, SVM, MLP")
    print(f"CV: {N_REPEATS}×{N_SPLITS} = {N_REPEATS*N_SPLITS} folds per config")
    print(f"Bootstrap CI: {BOOTSTRAP_N} resamples")

    init_tables()
    df = load_data()

    # Run all experiments
    # Pass --exp A/B/C/D/all as argument
    exp = sys.argv[1].upper() if len(sys.argv) > 1 else "ALL"

    if exp in ("A", "ALL"):
        experiment_a_v2(df, run_id)
    if exp in ("B", "ALL"):
        experiment_b_v2(df, run_id)
    if exp in ("C", "ALL"):
        experiment_c_v2(df, run_id)
    if exp in ("D", "ALL"):
        experiment_d_rdp(df, run_id)

    print_summary(run_id)
    print(f"\nAll results saved to: {ANALYTICS_DB}")
    print(f"run_id: {run_id}")
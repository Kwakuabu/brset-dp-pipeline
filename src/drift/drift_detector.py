"""
Fix 8: Data Drift Detection
============================
Compares the current batch's distribution against a stored baseline.
Uses:
  - Chi-square test for categorical columns (DR grade, sex, diabetes, quality)
  - Kolmogorov-Smirnov test for numeric columns (patient_age)
  - Distribution shift % for simple comparison

On first run, the current batch becomes the baseline.
On subsequent runs, deviations above the threshold trigger alerts.
"""
import json, sqlite3
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.config import AUDIT_DB_PATH, DRIFT_CONFIG, ALERT_CONFIG
from src.alerts.alerter import Alerter

import logging
logger = logging.getLogger("drift")


class DriftDetector:
    def __init__(self):
        self.alerter = Alerter()
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(AUDIT_DB_PATH)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""CREATE TABLE IF NOT EXISTS drift_baseline (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT, column_name TEXT,
            col_type TEXT, distribution TEXT)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS drift_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, column_name TEXT,
            test_used TEXT, statistic REAL, p_value REAL,
            drift_detected INTEGER, baseline_dist TEXT,
            current_dist TEXT, details TEXT)""")
        conn.commit()
        conn.close()

    def _has_baseline(self) -> bool:
        conn = sqlite3.connect(AUDIT_DB_PATH)
        n    = conn.execute("SELECT COUNT(*) FROM drift_baseline").fetchone()[0]
        conn.close()
        return n > 0

    def _save_baseline(self, df: pd.DataFrame):
        ts   = datetime.utcnow().isoformat()
        conn = sqlite3.connect(AUDIT_DB_PATH)
        conn.execute("PRAGMA journal_mode=WAL")
        for col in DRIFT_CONFIG["monitor_columns"]:
            if col not in df.columns:
                continue
            dist = df[col].value_counts(normalize=True).to_dict()
            conn.execute(
                "INSERT INTO drift_baseline (created_at,column_name,col_type,distribution) VALUES (?,?,?,?)",
                (ts, col, "categorical", json.dumps({str(k): v for k,v in dist.items()})))
        for col in DRIFT_CONFIG["numeric_columns"]:
            if col not in df.columns:
                continue
            desc = df[col].describe().to_dict()
            conn.execute(
                "INSERT INTO drift_baseline (created_at,column_name,col_type,distribution) VALUES (?,?,?,?)",
                (ts, col, "numeric", json.dumps({k: float(v) for k,v in desc.items()})))
        conn.commit()
        conn.close()
        logger.info("Drift baseline saved.")

    def _load_baseline(self) -> dict:
        conn = sqlite3.connect(AUDIT_DB_PATH)
        rows = conn.execute(
            "SELECT column_name, col_type, distribution FROM drift_baseline"
        ).fetchall()
        conn.close()
        return {r[0]: {"type": r[1], "dist": json.loads(r[2])} for r in rows}

    def detect(self, df: pd.DataFrame) -> list:
        """
        Compare current df against baseline.
        Returns list of detected drift events.
        """
        from scipy import stats

        if not self._has_baseline():
            logger.info("No baseline found — saving current batch as baseline.")
            self._save_baseline(df)
            return []

        baseline = self._load_baseline()
        ts       = datetime.utcnow().isoformat()
        alerts   = []

        for col, info in baseline.items():
            if col not in df.columns:
                continue

            conn = sqlite3.connect(AUDIT_DB_PATH)
            conn.execute("PRAGMA journal_mode=WAL")

            if info["type"] == "categorical":
                # Chi-square test
                baseline_dist = info["dist"]
                current_dist  = df[col].value_counts(normalize=True).to_dict()
                current_dist  = {str(k): v for k,v in current_dist.items()}

                # Align keys
                all_keys   = set(baseline_dist) | set(current_dist)
                base_counts= np.array([baseline_dist.get(k,0) for k in all_keys])
                curr_counts= np.array([current_dist.get(k,0) for k in all_keys])

                # Convert to expected counts for chi2
                n = len(df)
                expected = base_counts * n
                observed = curr_counts * n
                # Avoid zero expected
                nonzero  = expected > 0
                if nonzero.sum() < 2:
                    conn.close()
                    continue
                chi2, p = stats.chisquare(
                    observed[nonzero] + 1e-9,
                    f_exp=expected[nonzero] + 1e-9
                )
                drift = p < DRIFT_CONFIG["chi2_pvalue"]

                conn.execute(
                    "INSERT INTO drift_reports (timestamp,column_name,test_used,statistic,p_value,drift_detected,baseline_dist,current_dist) VALUES (?,?,?,?,?,?,?,?)",
                    (ts, col, "chi2", float(chi2), float(p), int(drift),
                     json.dumps(baseline_dist), json.dumps(current_dist)))

                if drift:
                    msg = f"Distribution drift detected in {col} (chi2={chi2:.2f}, p={p:.4f})"
                    logger.warning(msg)
                    alerts.append({"column": col, "test": "chi2", "p": p, "statistic": chi2})
                    self.alerter.warn("DATA_DRIFT", msg, {"column": col, "chi2": chi2, "p_value": p})

            elif info["type"] == "numeric":
                # KS test — regenerate baseline sample from stored statistics
                base_stats = info["dist"]
                mean = base_stats.get("mean", 50)
                std  = max(base_stats.get("std", 10), 1)
                base_sample = np.random.normal(mean, std, size=1000)
                curr_vals   = df[col].dropna().values
                if len(curr_vals) < 10:
                    conn.close()
                    continue
                ks_stat, p = stats.ks_2samp(base_sample, curr_vals)
                drift = ks_stat > DRIFT_CONFIG["ks_threshold"]

                conn.execute(
                    "INSERT INTO drift_reports (timestamp,column_name,test_used,statistic,p_value,drift_detected,baseline_dist,current_dist) VALUES (?,?,?,?,?,?,?,?)",
                    (ts, col, "ks", float(ks_stat), float(p), int(drift),
                     json.dumps(base_stats),
                     json.dumps({"mean": float(curr_vals.mean()), "std": float(curr_vals.std())})))

                if drift:
                    msg = f"Numeric drift in {col} (KS={ks_stat:.3f} > {DRIFT_CONFIG['ks_threshold']})"
                    logger.warning(msg)
                    alerts.append({"column": col, "test": "ks", "ks": ks_stat, "p": p})
                    self.alerter.warn("DATA_DRIFT", msg, {"column": col, "ks_stat": ks_stat})

            conn.commit()
            conn.close()

        if not alerts:
            logger.info(f"Drift check passed — no significant distribution shift detected")
        else:
            logger.warning(f"Drift check: {len(alerts)} drift(s) detected")

        return alerts

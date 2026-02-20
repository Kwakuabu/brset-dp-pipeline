"""
Fix 4: Business Rule Validation
================================
Validates every row against defined rules before it enters the pipeline.
Catches impossible values (age=999, negative ICDR), wrong types,
and domain violations that schema checks miss entirely.
"""
import json, sqlite3
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.config import VALIDATION_RULES, AUDIT_DB_PATH, TABLES
from src.security.security import setup_logger, AuditTrail
from src.alerts.alerter import Alerter

logger = setup_logger("validator")


class DataValidator:
    def __init__(self, audit: AuditTrail):
        self.audit   = audit
        self.alerter = Alerter()
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(AUDIT_DB_PATH)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""CREATE TABLE IF NOT EXISTS validation_report (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT, timestamp TEXT, column_name TEXT,
            rule TEXT, violations INTEGER, pct_affected REAL,
            action_taken TEXT, sample_values TEXT)""")
        conn.commit()
        conn.close()

    def validate(self, df: pd.DataFrame, run_id: str) -> tuple:
        """
        Validate DataFrame against business rules.
        Returns (cleaned_df, violations_report, passed: bool)
        """
        ts          = datetime.utcnow().isoformat()
        violations  = []
        df_clean    = df.copy()
        total_rows  = len(df)
        fatal_errors= 0

        for col, rules in VALIDATION_RULES.items():
            if col not in df.columns:
                continue

            col_violations = []

            # Null check
            null_mask = df_clean[col].isnull()
            if not rules.get("nullable", True) and null_mask.any():
                n = int(null_mask.sum())
                col_violations.append({
                    "rule": "NOT_NULL", "violations": n,
                    "pct": round(n/total_rows*100, 2),
                    "action": "flagged"
                })
                logger.warning(f"Validation | {col} | {n} null values in non-nullable column")

            # Numeric range checks
            if "min" in rules or "max" in rules:
                numeric = pd.to_numeric(df_clean[col], errors="coerce")
                if "min" in rules:
                    below = (~null_mask) & (numeric < rules["min"])
                    if below.any():
                        n = int(below.sum())
                        samples = df_clean.loc[below, col].head(3).tolist()
                        col_violations.append({
                            "rule": f"MIN_{rules['min']}", "violations": n,
                            "pct": round(n/total_rows*100, 2),
                            "action": "clipped_to_null",
                            "sample_values": str(samples)
                        })
                        df_clean.loc[below, col] = np.nan
                        logger.warning(f"Validation | {col} | {n} values below min={rules['min']} — set to NaN")
                if "max" in rules:
                    above = (~null_mask) & (numeric > rules["max"])
                    if above.any():
                        n = int(above.sum())
                        samples = df_clean.loc[above, col].head(3).tolist()
                        col_violations.append({
                            "rule": f"MAX_{rules['max']}", "violations": n,
                            "pct": round(n/total_rows*100, 2),
                            "action": "clipped_to_null",
                            "sample_values": str(samples)
                        })
                        df_clean.loc[above, col] = np.nan
                        logger.warning(f"Validation | {col} | {n} values above max={rules['max']} — set to NaN")

            # Allowed values check
            if "allowed" in rules:
                numeric = pd.to_numeric(df_clean[col], errors="coerce")
                invalid = (~null_mask) & (~numeric.isin(rules["allowed"]))
                if invalid.any():
                    n = int(invalid.sum())
                    samples = df_clean.loc[invalid, col].head(3).tolist()
                    col_violations.append({
                        "rule": f"ALLOWED_{rules['allowed']}", "violations": n,
                        "pct": round(n/total_rows*100, 2),
                        "action": "flagged",
                        "sample_values": str(samples)
                    })
                    logger.warning(f"Validation | {col} | {n} values not in allowed set {rules['allowed']}")
                    if n > total_rows * 0.1:   # >10% invalid = fatal
                        fatal_errors += 1

            # Write each violation to DB
            for v in col_violations:
                conn = sqlite3.connect(AUDIT_DB_PATH)
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute(
                    "INSERT INTO validation_report (run_id,timestamp,column_name,rule,violations,pct_affected,action_taken,sample_values) VALUES (?,?,?,?,?,?,?,?)",
                    (run_id, ts, col, v["rule"], v["violations"], v["pct"],
                     v["action"], v.get("sample_values","")))
                conn.commit()
                conn.close()
                violations.append({**v, "column": col})

        # Alert if too many violations
        total_violations = sum(v["violations"] for v in violations)
        if total_violations > 0:
            self.alerter.warn("VALIDATION",
                f"{total_violations} business rule violations found across {len(violations)} checks",
                {"violations": violations[:5], "run_id": run_id})

        passed = fatal_errors == 0
        logger.info(f"Validation complete | {len(violations)} violation types | "
                    f"{total_violations} total | fatal={fatal_errors} | passed={passed}")
        self.audit.log("DataValidator", "VALIDATE_COMPLETE", "Validation",
                       record_count=total_rows,
                       details={"violations": total_violations, "fatal": fatal_errors, "passed": passed},
                       status="SUCCESS" if passed else "WARNING")
        return df_clean, violations, passed

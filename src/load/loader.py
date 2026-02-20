import sqlite3, json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.config import TRANSFORMED_DB_PATH, ANALYTICS_DB_PATH, TABLES, ML_CONFIG, DP_CONFIG
from src.security.security import AuditTrail, PrivacyBudgetLedger, setup_logger

logger    = setup_logger("load")
DIAG_COLS = ["diabetic_retinopathy","macular_edema","scar","nevus","amd",
             "vascular_occlusion","hypertensive_retinopathy","drusens","hemorrhage",
             "retinal_detachment","myopic_fundus","increased_cup_disc","other"]

class DataLoader:
    def __init__(self, audit, budget_ledger):
        self.audit  = audit
        self.ledger = budget_ledger

    def _init_db(self):
        conn = sqlite3.connect(ANALYTICS_DB_PATH)
        conn.execute("""CREATE TABLE IF NOT EXISTS analytics_summary (
            id INTEGER PRIMARY KEY AUTOINCREMENT, computed_at TEXT,
            metric_group TEXT, metric_name TEXT,
            metric_value REAL, metric_metadata TEXT)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS load_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT,
            rows_loaded INTEGER, dp_cleared INTEGER,
            epsilon_used REAL, details TEXT)""")
        conn.commit()
        conn.close()

    def _precompute_analytics(self, df, conn):
        ts   = datetime.utcnow().isoformat()
        rows = []
        for grade, n in df["DR_ICDR"].value_counts().items():
            rows.append({"computed_at":ts,"metric_group":"DR_distribution",
                         "metric_name":f"DR_grade_{grade}","metric_value":float(n),
                         "metric_metadata":json.dumps({"pct":round(n/len(df)*100,2)})})
        for col in DIAG_COLS:
            if col in df.columns:
                n = int(df[col].sum())
                rows.append({"computed_at":ts,"metric_group":"diagnosis_prevalence",
                             "metric_name":col,"metric_value":float(n),
                             "metric_metadata":json.dumps({"pct":round(n/len(df)*100,2)})})
        if rows:
            pd.DataFrame(rows).to_sql("analytics_summary", conn,
                                      if_exists="append", index=False)

    def load(self, epsilon=None, experiment_id=None):
        self._init_db()
        ts  = datetime.utcnow().isoformat()
        conn_t = sqlite3.connect(TRANSFORMED_DB_PATH)
        df     = pd.read_sql(f"SELECT * FROM {TABLES['transformed']}", conn_t)
        conn_t.close()
        logger.info(f"Read {len(df)} rows from transformed DB")

        dp_cleared, epsilon_used = False, None
        if epsilon is not None and experiment_id is not None:
            if epsilon >= DP_CONFIG["min_epsilon_for_training"]:
                approved     = self.ledger.request_budget(
                    experiment_id, epsilon,
                    DP_CONFIG["delta"], DP_CONFIG["mechanism"],
                    "ML feature access")
                dp_cleared   = approved
                epsilon_used = epsilon if approved else None

        feat_cols = [c for c in ML_CONFIG["feature_columns"] if c in df.columns]
        tgt_cols  = [c for c in ML_CONFIG["target_columns"]  if c in df.columns]
        meta_cols = [c for c in ["quality_adequate","age_band"] if c in df.columns]
        ml_df     = df[feat_cols + tgt_cols + meta_cols].copy()
        ml_df["dp_cleared"]   = int(dp_cleared)
        ml_df["epsilon_used"] = epsilon_used

        conn = sqlite3.connect(ANALYTICS_DB_PATH)
        self._precompute_analytics(df, conn)
        ml_df.to_sql("ml_features_dp_gated", conn,
                     if_exists="replace", index=True)
        df.to_sql(TABLES["analytics"], conn,
                  if_exists="replace", index=False, chunksize=1000)
        conn.execute(
            "INSERT INTO load_log (timestamp,rows_loaded,dp_cleared,epsilon_used,details) VALUES (?,?,?,?,?)",
            (ts, len(df), int(dp_cleared), epsilon_used,
             json.dumps({"features": feat_cols, "experiment_id": experiment_id})))
        conn.commit()
        conn.close()

        self.audit.log("DataLoader","LOAD_SUCCESS","Load",
                       record_count=len(df), epsilon_used=epsilon_used,
                       details={"dp_cleared":dp_cleared,"experiment_id":experiment_id})
        status = "DP CLEARED" if dp_cleared else "DP GATED (analytics only)"
        logger.info(f"{status} | {len(df)} rows in analytics DB")
        return {"rows_loaded":len(df),"dp_cleared":dp_cleared,
                "epsilon_used":epsilon_used,"features_ready":feat_cols}
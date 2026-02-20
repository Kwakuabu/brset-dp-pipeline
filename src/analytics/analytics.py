import sqlite3
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.config import ANALYTICS_DB_PATH, AUDIT_DB_PATH
from src.security.security import AuditTrail, setup_logger

logger = setup_logger("analytics")
DIAG_COLS = ["diabetic_retinopathy","macular_edema","scar","nevus","amd",
             "vascular_occlusion","hypertensive_retinopathy","drusens","hemorrhage",
             "retinal_detachment","myopic_fundus","increased_cup_disc","other"]

class AnalyticsEngine:
    def __init__(self, audit):
        self.audit = audit

    def _q(self, sql):
        conn = sqlite3.connect(ANALYTICS_DB_PATH)
        df   = pd.read_sql(sql, conn)
        conn.close()
        return df

    def dr_distribution(self):
        df = self._q("SELECT DR_ICDR, COUNT(*) as count, ROUND(COUNT(*)*100.0/SUM(COUNT(*)) OVER(),2) as pct FROM brset_analytics GROUP BY DR_ICDR ORDER BY DR_ICDR")
        self.audit.log("Analytics", "QUERY_DR", "Analytics", record_count=len(df))
        return df

    def diagnosis_prevalence(self):
        conn  = sqlite3.connect(ANALYTICS_DB_PATH)
        total = pd.read_sql("SELECT COUNT(*) as n FROM brset_analytics", conn).iloc[0]["n"]
        rows  = []
        for col in DIAG_COLS:
            try:
                n = pd.read_sql(f"SELECT SUM({col}) as n FROM brset_analytics", conn).iloc[0]["n"] or 0
                rows.append({"diagnosis": col, "count": int(n), "pct": round(n/total*100, 2)})
            except:
                pass
        conn.close()
        return pd.DataFrame(rows).sort_values("count", ascending=False)

    def age_by_group(self):
        return self._q("""SELECT patient_sex_binary, diabetes_int, COUNT(*) as n,
            ROUND(AVG(patient_age_imputed),1) as mean_age,
            ROUND(MIN(patient_age_imputed),1) as min_age,
            ROUND(MAX(patient_age_imputed),1) as max_age
            FROM brset_analytics GROUP BY patient_sex_binary, diabetes_int""")

    def budget_report(self):
        conn = sqlite3.connect(AUDIT_DB_PATH)
        df   = pd.read_sql("SELECT experiment_id, epsilon_consumed, mechanism, purpose, cumulative_epsilon, approved, timestamp FROM privacy_budget_ledger ORDER BY timestamp DESC", conn)
        conn.close()
        return df

    def audit_trail(self, n=20):
        conn = sqlite3.connect(AUDIT_DB_PATH)
        df   = pd.read_sql(f"SELECT timestamp, actor, action, component, record_count, epsilon_used, status FROM audit_log ORDER BY timestamp DESC LIMIT {n}", conn)
        conn.close()
        return df

    def experiment_results(self, experiment="A"):
        try:
            return self._q(f"SELECT * FROM experiment_{experiment} ORDER BY epsilon")
        except:
            return pd.DataFrame()
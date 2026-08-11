"""
[LEGACY — SUPERSEDED, DO NOT CITE AS CORRECTED METHODOLOGY]
Pre-v2 DP engine, superseded by dp_engine_v2.py (itself now also
frozen-legacy as of methodology-v2 — see docs/audit/current_methodology_audit.md
and docs/audit/remediation_plan.md). Preserved for provenance only.
"""
import sqlite3, uuid
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.config import ANALYTICS_DB_PATH, DP_CONFIG, ML_CONFIG
from src.security.security import AuditTrail, PrivacyBudgetLedger, setup_logger

logger = setup_logger("dp")

class LaplaceMechanism:
    def __init__(self, sensitivity, epsilon):
        self.scale = sensitivity / epsilon
    def privatise(self, values):
        return values + np.random.laplace(0, self.scale, size=values.shape)

class GaussianMechanism:
    def __init__(self, sensitivity, epsilon, delta=1e-5):
        self.sigma = (sensitivity * np.sqrt(2 * np.log(1.25 / delta))) / epsilon
    def privatise(self, values):
        return values + np.random.normal(0, self.sigma, size=values.shape)

class DPExperimentRunner:
    def __init__(self, audit, budget):
        self.audit  = audit
        self.budget = budget

    def _load_data(self, dp_only=True):
        conn = sqlite3.connect(ANALYTICS_DB_PATH)
        try:
            df = pd.read_sql("SELECT * FROM ml_features_dp_gated", conn)
        except Exception as e:
            logger.error(f"Cannot read ML features: {e}")
            conn.close()
            return None
        conn.close()
        if dp_only:
            df = df[df["dp_cleared"] == 1]
            if len(df) == 0:
                logger.error("ML BLOCKED: No DP-cleared data. Run ETL with --epsilon first.")
                return None
        logger.info(f"Loaded {len(df)} rows")
        return df

    def _train(self, X_tr, X_te, y_tr, y_te, noise_fn=None):
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score, f1_score
        import warnings; warnings.filterwarnings("ignore")
        sc  = StandardScaler()
        Xtr = sc.fit_transform(X_tr)
        Xte = sc.transform(X_te)
        if noise_fn is not None:
            Xtr = noise_fn(Xtr.astype(float))
        m = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        try:
            m.fit(Xtr, y_tr)
            yp   = m.predict(Xte)
            prob = m.predict_proba(Xte)[:, 1]
            if len(np.unique(yp)) < 2:
                return {"auc": 0.5, "f1": 0.0}
            return {"auc": round(float(roc_auc_score(y_te, prob)), 4),
                    "f1":  round(float(f1_score(y_te, yp, zero_division=0)), 4),
                    "n_train": len(y_tr), "n_test": len(y_te)}
        except Exception as e:
            return {"auc": None, "f1": None, "error": str(e)}

    def _split(self, df, target):
        from sklearn.model_selection import train_test_split
        feats = [c for c in ML_CONFIG["feature_columns"] if c in df.columns]
        X = df[feats].select_dtypes(include=[np.number]).fillna(0).values
        y = df[target].fillna(0).values.astype(int)
        mask = ~np.isnan(y.astype(float))
        X, y = X[mask], y[mask]
        return train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)

    def experiment_a_tradeoff(self, target="DR_binary"):
        logger.info(f"=== Experiment A: Privacy-Utility Tradeoff | target={target} ===")
        df = self._load_data()
        if df is None: return pd.DataFrame()
        X_tr, X_te, y_tr, y_te = self._split(df, target)
        results = []
        base = self._train(X_tr, X_te, y_tr, y_te)
        base.update({"epsilon": None, "mechanism": "baseline", "target": target})
        results.append(base)
        logger.info(f"Baseline | AUC={base['auc']} | F1={base['f1']}")
        for eps in DP_CONFIG["epsilon_levels"]:
            exp_id = f"expA_{target}_eps{eps}_{uuid.uuid4().hex[:6]}"
            if not self.budget.request_budget(exp_id, eps, DP_CONFIG["delta"],
                                              "laplace", f"Exp A {target} e={eps}"):
                continue
            mech = LaplaceMechanism(1.0, eps)
            res  = self._train(X_tr, X_te, y_tr, y_te, noise_fn=mech.privatise)
            res.update({"epsilon": eps, "mechanism": "laplace", "target": target})
            results.append(res)
            loss = round((base["f1"] - res["f1"]) / max(base["f1"], 1e-6) * 100, 1) if res["f1"] else None
            logger.info(f"e={eps:5.1f} | AUC={res['auc']} | F1={res['f1']} | utility_loss={loss}%")
        out = pd.DataFrame(results)
        self._save(out, "experiment_A")
        return out

    def experiment_b_mechanisms(self, target="DR_binary"):
        logger.info("=== Experiment B: Laplace vs Gaussian ===")
        df = self._load_data(dp_only=False)
        if df is None: return pd.DataFrame()
        X_tr, X_te, y_tr, y_te = self._split(df, target)
        results = []
        for eps in [0.5, 1.0, 2.0, 5.0]:
            for mech_name in ["laplace", "gaussian"]:
                exp_id = f"expB_{mech_name}_eps{eps}_{uuid.uuid4().hex[:6]}"
                if not self.budget.request_budget(exp_id, eps, DP_CONFIG["delta"],
                                                  mech_name, f"Exp B {mech_name} e={eps}"):
                    continue
                mech = LaplaceMechanism(1.0, eps) if mech_name == "laplace" else GaussianMechanism(1.0, eps)
                res  = self._train(X_tr, X_te, y_tr, y_te, noise_fn=mech.privatise)
                res.update({"epsilon": eps, "mechanism": mech_name, "target": target})
                results.append(res)
                logger.info(f"{mech_name:8s} e={eps} | AUC={res['auc']} | F1={res['f1']}")
        out = pd.DataFrame(results)
        self._save(out, "experiment_B")
        return out

    def experiment_c_subgroups(self, target="DR_binary"):
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import f1_score
        logger.info("=== Experiment C: Subgroup Fairness ===")
        conn = sqlite3.connect(ANALYTICS_DB_PATH)
        try:
            df = pd.read_sql("SELECT * FROM brset_analytics", conn)
        except:
            df = self._load_data(dp_only=False)
        conn.close()
        if df is None: return pd.DataFrame()
        feats = [c for c in ML_CONFIG["feature_columns"] if c in df.columns]
        subgroups = {}
        if "patient_sex_binary"  in df.columns:
            subgroups["Female"] = df["patient_sex_binary"] == 0
            subgroups["Male"]   = df["patient_sex_binary"] == 1
        if "diabetes_int" in df.columns:
            subgroups["Diabetic"]     = df["diabetes_int"] == 1
            subgroups["Non_Diabetic"] = df["diabetes_int"] == 0
        if "patient_age_imputed" in df.columns:
            subgroups["Age_under_50"] = df["patient_age_imputed"] < 50
            subgroups["Age_over_50"]  = df["patient_age_imputed"] >= 50
        results = []
        for gname, mask in subgroups.items():
            grp = df[mask].copy()
            if len(grp) < 50: continue
            X = grp[feats].select_dtypes(include=[np.number]).fillna(0).values
            y = grp[target].fillna(0).values.astype(int) if target in grp.columns else np.zeros(len(grp), dtype=int)
            if len(np.unique(y)) < 2: continue
            try:
                X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
            except:
                continue
            sc = StandardScaler()
            Xtr_s = sc.fit_transform(X_tr)
            Xte_s = sc.transform(X_te)
            base_m = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
            base_m.fit(Xtr_s, y_tr)
            yp = base_m.predict(Xte_s)
            base_f1 = round(float(f1_score(y_te, yp, zero_division=0)), 4)
            results.append({"subgroup": gname, "epsilon": "baseline", "n": len(grp), "f1": base_f1})
            for eps in [0.1, 1.0, 5.0, 10.0]:
                exp_id = f"expC_{gname}_eps{eps}_{uuid.uuid4().hex[:6]}"
                if not self.budget.request_budget(exp_id, eps, DP_CONFIG["delta"],
                                                  "laplace", f"Exp C {gname} e={eps}"):
                    continue
                mech  = LaplaceMechanism(1.0, eps)
                Xtr_n = mech.privatise(Xtr_s.astype(float).copy())
                dp_m  = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
                try:
                    dp_m.fit(Xtr_n, y_tr)
                    yp2  = dp_m.predict(Xte_s)
                    dp_f1= round(float(f1_score(y_te, yp2, zero_division=0)), 4)
                    results.append({"subgroup": gname, "epsilon": eps, "n": len(grp), "f1": dp_f1})
                except:
                    pass
            logger.info(f"{gname:20s} | n={len(grp):5d} | baseline_f1={base_f1:.3f}")
        out = pd.DataFrame(results)
        for eps in [0.1, 1.0, 5.0, 10.0]:
            sub = out[out["epsilon"] == eps]
            if len(sub) > 1:
                gap = sub["f1"].max() - sub["f1"].min()
                logger.info(f"Fairness gap at e={eps}: {gap:.3f}")
        self._save(out, "experiment_C")
        return out

    def _save(self, df, table):
        if df is None or len(df) == 0: return
        conn = sqlite3.connect(ANALYTICS_DB_PATH)
        df["saved_at"] = datetime.utcnow().isoformat()
        df.to_sql(table, conn, if_exists="append", index=False)
        conn.close()
        logger.info(f"Saved -> {table} ({len(df)} rows)")
import sqlite3, json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.config import SOURCE_DB_PATH, TRANSFORMED_DB_PATH, TABLES, QUALITY_FILTER, BATCH_SIZE
from src.security.security import EncryptionManager, AuditTrail, setup_logger
from src.alerts.alerter import Alerter

logger    = setup_logger("transform")
DIAG_COLS = ["diabetic_retinopathy","macular_edema","scar","nevus","amd",
             "vascular_occlusion","hypertensive_retinopathy","drusens","hemorrhage",
             "retinal_detachment","myopic_fundus","increased_cup_disc","other"]


class DataTransformer:
    def __init__(self, audit: AuditTrail, run_id: str = "unknown"):
        self.audit   = audit
        self.enc     = EncryptionManager()
        self.alerter = Alerter()
        self.run_id  = run_id

    def _read_source(self):
        conn = sqlite3.connect(SOURCE_DB_PATH)
        conn.execute("PRAGMA journal_mode=WAL")
        # Fix 1: Only read current rows (incremental)
        df   = pd.read_sql(
            f"SELECT * FROM {TABLES['source_raw']} WHERE is_current=1", conn)
        conn.close()
        logger.info(f"Read {len(df)} current rows from source DB")
        return df

    def _decrypt(self, df):
        logger.info("Decrypting sensitive columns...")
        df["patient_age"]     = df["patient_age_enc"].apply(
            lambda x: float(self.enc.decrypt(x)) if x else np.nan)
        df["comorbidities"]   = df["comorbidities_enc"].apply(
            lambda x: self.enc.decrypt(x))
        df["diabetes_time_y"] = df["diabetes_time_y_enc"].apply(
            lambda x: self.enc.decrypt(x))
        df["insuline"]        = df["insuline_enc"].apply(
            lambda x: self.enc.decrypt(x))
        return df

    def _write_lineage(self, df, stage, status="transformed"):
        """Fix 2: Write lineage entry for each transformed row."""
        ts = datetime.utcnow().isoformat()
        if "image_id" not in df.columns:
            return
        conn = sqlite3.connect(SOURCE_DB_PATH)
        conn.execute("PRAGMA journal_mode=WAL")
        entries = [(self.run_id, int(row.get("source_row_id", -1)),
                    str(row["image_id"]), stage, ts,
                    row.get("row_hash",""), status)
                   for _, row in df.iterrows()]
        conn.executemany(
            "INSERT INTO data_lineage (pipeline_run_id,source_row_id,image_id,stage,timestamp,row_hash,status) VALUES (?,?,?,?,?,?,?)",
            entries)
        conn.commit()
        conn.close()

    def transform(self):
        conn_t = sqlite3.connect(TRANSFORMED_DB_PATH)
        conn_t.execute("PRAGMA journal_mode=WAL")  # Fix 5
        conn_t.execute("""CREATE TABLE IF NOT EXISTS transformation_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, run_id TEXT,
            rows_in INTEGER, rows_out INTEGER, details TEXT)""")
        conn_t.execute("""CREATE TABLE IF NOT EXISTS sensitivity_metadata (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, feature TEXT,
            min_val REAL, max_val REAL, sensitivity_l1 REAL)""")
        conn_t.commit()
        conn_t.close()

        ts      = datetime.utcnow().isoformat()
        df      = self._read_source()
        df      = self._decrypt(df)
        rows_in = len(df)

        # Step 1: Schema
        df["patient_sex_binary"] = df["patient_sex"].map({1:1,2:0})
        df["patient_sex_label"]  = df["patient_sex"].map({1:"Male",2:"Female"})
        df["diabetes_int"]       = df["diabetes"].str.strip().str.lower().map({"yes":1,"no":0})
        df.loc[df["optic_disc"]=="bv","optic_disc"] = np.nan
        df["optic_disc_int"]   = pd.to_numeric(df["optic_disc"],errors="coerce")
        df["camera_binary"]    = (df["camera"]=="Canon CR").astype(int)
        logger.info("Step 1: schema standardised")

        # Step 2: Comorbidities
        for col,pat in {"has_hypertension":"hypertension",
                         "has_hypothyroidism":"hypothyroid",
                         "has_hypercholesterolemia":"hypercholesterol"}.items():
            df[col] = df["comorbidities"].str.contains(pat,case=False,na=False).astype(int)
        logger.info("Step 2: comorbidities parsed")

        # Step 3: Imputation
        df["patient_age_imputed"] = df["patient_age"].copy()
        df["patient_age_imputed"] = df.groupby(
            ["patient_sex_binary","diabetes_int"])["patient_age_imputed"].transform(
            lambda x: x.fillna(x.median()))
        gm = df["patient_age_imputed"].median()
        df["patient_age_imputed"] = df["patient_age_imputed"].fillna(gm)
        df["insuline_binary"] = df["insuline"].apply(
            lambda x: 1 if str(x).strip().lower()=="yes" else 0)
        df.loc[df["diabetes_int"]==0,"insuline_binary"] = 0
        logger.info(f"Step 3: age imputed (median={gm:.1f})")

        # Step 4: Quality filter
        adequate   = df[df["quality"]=="Adequate"].copy()
        inadequate = df[df["quality"]=="Inadequate"].copy()
        df["quality_adequate"] = (df["quality"]=="Adequate").astype(int)
        df = adequate if QUALITY_FILTER else df
        logger.info(f"Step 4: adequate={len(adequate)} inadequate={len(inadequate)}")

        # Step 5: Imbalance + alerts
        self.alerter.minority_class_check(df)

        # Step 6: Features
        # n_non_dr_diagnoses replaces the former n_diagnoses (methodology-v2
        # Phase 2 fix): n_diagnoses summed diabetic_retinopathy alongside the
        # other DIAG_COLS while DR_binary (below) is derived from DR_ICDR —
        # a diagnosis-count feature that partly counts the target is target
        # leakage. See docs/audit/current_methodology_audit.md Sec 3.3 and
        # docs/methodology/patient_unit_definition.md.
        non_dr_diag_cols          = [c for c in DIAG_COLS if c != "diabetic_retinopathy"]
        df["n_non_dr_diagnoses"]  = df[non_dr_diag_cols].sum(axis=1)
        df["DR_binary"]          = (df["DR_ICDR"]>0).astype(int)
        df["patient_age_scaled"] = df["patient_age_imputed"].clip(0,100)/100.0
        df["age_band"]           = pd.cut(df["patient_age_imputed"],
                                          bins=[0,40,60,80,120],
                                          labels=["<40","40-60","60-80","80+"])
        logger.info(f"Step 6: DR_binary positive rate={df['DR_binary'].mean():.3f}")

        # Step 7: De-identify — preserve lineage columns
        # patient_id_hash is RETAINED and renamed to patient_group_id
        # (methodology-v2 Phase 2 fix): BRSET has multiple images per
        # patient, and dropping every patient identifier made patient-level
        # fold assignment impossible downstream (audit Sec 3.2). It is a
        # one-way hash (src/security/security.py EncryptionManager.hash_
        # identifier) and must be used ONLY for grouping/deduplication/fold
        # assignment — never as a model feature. See
        # brset_dp_pipeline/data/feature_provenance.py assert_no_leakage()
        # and docs/methodology/patient_unit_definition.md.
        keep_lineage = ["source_row_id","pipeline_run_id","row_hash"]
        drop = [c for c in ["nationality","patient_age_enc",
                            "comorbidities_enc","diabetes_time_y_enc","insuline_enc",
                            "patient_age","comorbidities","diabetes_time_y","insuline",
                            "patient_sex","diabetes","optic_disc","camera"]
                if c in df.columns]
        df_clean = df.drop(columns=drop, errors="ignore")
        if "patient_id_hash" in df_clean.columns:
            df_clean = df_clean.rename(columns={"patient_id_hash": "patient_group_id"})
        logger.info(f"Step 7: dropped {len(drop)} PII columns | patient_group_id retained (grouping-only) | lineage preserved")

        # Step 8: Sensitivity
        conn_t = sqlite3.connect(TRANSFORMED_DB_PATH)
        conn_t.execute("PRAGMA journal_mode=WAL")
        for col in df_clean.select_dtypes(include=[np.number]).columns:
            lo,hi = float(df_clean[col].min()), float(df_clean[col].max())
            s = hi-lo
            if s > 1:
                logger.warning(f"High sensitivity: {col} Δ={s:.1f}")
            conn_t.execute(
                "INSERT INTO sensitivity_metadata (timestamp,feature,min_val,max_val,sensitivity_l1) VALUES (?,?,?,?,?)",
                (ts,col,lo,hi,round(s,4)))
        logger.info("Step 8: sensitivity metadata stored")

        # Write outputs
        df_clean.to_sql(TABLES["transformed"],conn_t,
                        if_exists="replace",index=False,chunksize=BATCH_SIZE)
        if len(inadequate)>0:
            inadequate.to_sql("brset_inadequate_quality",conn_t,
                              if_exists="replace",index=False)
        conn_t.execute(
            "INSERT INTO transformation_log (timestamp,run_id,rows_in,rows_out,details) VALUES (?,?,?,?,?)",
            (ts,self.run_id,rows_in,len(df_clean),
             json.dumps({"steps":8,"filter":QUALITY_FILTER})))
        conn_t.commit()
        conn_t.close()

        # Fix 2: Write lineage for transformed rows
        self._write_lineage(df_clean, "transform")

        self.audit.log("DataTransformer","TRANSFORM_SUCCESS","Transform",
                       record_count=len(df_clean),
                       details={"run_id":self.run_id,"rows_in":rows_in,"rows_out":len(df_clean)})
        logger.info(f"Transformation complete | {rows_in} -> {len(df_clean)} rows")
        return {"rows_in":rows_in,"rows_out":len(df_clean),"run_id":self.run_id}

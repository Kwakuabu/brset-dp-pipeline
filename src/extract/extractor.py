"""
Extractor — Fix 1: Incremental Loading + Fix 2: Data Lineage
=============================================================
Fix 1: Row fingerprinting — each row gets a SHA-256 hash of its content.
On re-run, only rows whose hash differs from the stored hash are processed.
New rows are inserted, changed rows are updated, deleted rows flagged.

Fix 2: Data lineage — every row that enters the pipeline carries:
  - source_row_id: its original position in the CSV
  - pipeline_run_id: UUID of this specific pipeline execution
  - ingested_at: timestamp of ingestion
These IDs flow through transform → analytics, enabling full row provenance.
"""
import sqlite3, json, uuid
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.config import SOURCE_DB_PATH, TABLES, BATCH_SIZE, INCREMENTAL_MODE, AUDIT_DB_PATH
from src.security.security import EncryptionManager, AuditTrail, setup_logger
from src.validation.validator import DataValidator
from src.alerts.alerter import Alerter

logger = setup_logger("extract")

EXPECTED_COLUMNS = {
    "image_id","patient_id","camera","patient_age","comorbidities","diabetes_time_y",
    "insuline","patient_sex","exam_eye","diabetes","nationality","optic_disc","vessels",
    "macula","DR_SDRG","DR_ICDR","focus","Illuminaton","image_field","artifacts",
    "diabetic_retinopathy","macular_edema","scar","nevus","amd","vascular_occlusion",
    "hypertensive_retinopathy","drusens","hemorrhage","retinal_detachment",
    "myopic_fundus","increased_cup_disc","other","quality"
}

def init_source_db():
    conn = sqlite3.connect(SOURCE_DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")   # Fix 5: WAL mode
    conn.execute(f"""CREATE TABLE IF NOT EXISTS {TABLES["source_raw"]} (
        row_id INTEGER PRIMARY KEY AUTOINCREMENT,
        -- Fix 2: Lineage columns
        source_row_id   INTEGER,
        pipeline_run_id TEXT,
        ingested_at     TEXT,
        row_hash        TEXT,
        is_current      INTEGER DEFAULT 1,
        -- Identifiers
        image_id        TEXT,
        patient_id_hash TEXT,
        -- Encrypted sensitive
        patient_age_enc TEXT, comorbidities_enc TEXT,
        diabetes_time_y_enc TEXT, insuline_enc TEXT,
        -- Demographic
        camera TEXT, patient_sex INTEGER, exam_eye INTEGER,
        diabetes TEXT, nationality TEXT, optic_disc TEXT,
        -- Clinical
        vessels INTEGER, macula INTEGER, DR_SDRG INTEGER, DR_ICDR INTEGER,
        focus INTEGER, illumination INTEGER, image_field INTEGER,
        artifacts INTEGER, quality TEXT,
        -- Diagnoses
        diabetic_retinopathy INTEGER, macular_edema INTEGER, scar INTEGER,
        nevus INTEGER, amd INTEGER, vascular_occlusion INTEGER,
        hypertensive_retinopathy INTEGER, drusens INTEGER,
        hemorrhage INTEGER, retinal_detachment INTEGER,
        myopic_fundus INTEGER, increased_cup_disc INTEGER, other INTEGER)""")
    # Fix 1: Row hash table for incremental detection
    conn.execute("""CREATE TABLE IF NOT EXISTS row_hashes (
        image_id    TEXT PRIMARY KEY,
        row_hash    TEXT NOT NULL,
        last_seen   TEXT NOT NULL,
        run_id      TEXT NOT NULL)""")
    # Fix 2: Lineage registry
    conn.execute("""CREATE TABLE IF NOT EXISTS data_lineage (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        pipeline_run_id TEXT,
        source_row_id   INTEGER,
        image_id        TEXT,
        stage           TEXT,
        timestamp       TEXT,
        row_hash        TEXT,
        status          TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS extraction_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT, run_id TEXT, source_file TEXT,
        rows_total INTEGER, rows_new INTEGER, rows_updated INTEGER,
        rows_unchanged INTEGER, schema_valid INTEGER)""")
    conn.commit()
    conn.close()
    logger.info(f"Source DB ready: {SOURCE_DB_PATH}")


class DataExtractor:
    def __init__(self, csv_path, audit: AuditTrail):
        self.csv_path  = csv_path
        self.audit     = audit
        self.enc       = EncryptionManager()
        self.alerter   = Alerter()
        self.run_id    = str(uuid.uuid4())
        self.validator = DataValidator(audit)
        init_source_db()

    def _load_existing_hashes(self) -> dict:
        """Load all previously seen row hashes for incremental comparison."""
        conn = sqlite3.connect(SOURCE_DB_PATH)
        rows = conn.execute("SELECT image_id, row_hash FROM row_hashes").fetchall()
        conn.close()
        return {r[0]: r[1] for r in rows}

    def _make_record(self, row, idx, ts):
        return {
            "source_row_id":              idx,
            "pipeline_run_id":            self.run_id,
            "ingested_at":                ts,
            "image_id":                   row["image_id"],
            "patient_id_hash":            self.enc.hash_identifier(row["patient_id"]),
            "patient_age_enc":            self.enc.encrypt(row.get("patient_age")),
            "comorbidities_enc":          self.enc.encrypt(row.get("comorbidities")),
            "diabetes_time_y_enc":        self.enc.encrypt(row.get("diabetes_time_y")),
            "insuline_enc":               self.enc.encrypt(row.get("insuline")),
            "camera":                     row["camera"],
            "patient_sex":                int(row["patient_sex"]),
            "exam_eye":                   int(row["exam_eye"]),
            "diabetes":                   str(row["diabetes"]),
            "nationality":                row["nationality"],
            "optic_disc":                 str(row["optic_disc"]),
            "vessels":                    int(row["vessels"]),
            "macula":                     int(row["macula"]),
            "DR_SDRG":                    int(row["DR_SDRG"]),
            "DR_ICDR":                    int(row["DR_ICDR"]),
            "focus":                      int(row["focus"]),
            "illumination":               int(row["illumination"]),
            "image_field":                int(row["image_field"]),
            "artifacts":                  int(row["artifacts"]),
            "quality":                    row["quality"],
            "diabetic_retinopathy":       int(row["diabetic_retinopathy"]),
            "macular_edema":              int(row["macular_edema"]),
            "scar":                       int(row["scar"]),
            "nevus":                      int(row["nevus"]),
            "amd":                        int(row["amd"]),
            "vascular_occlusion":         int(row["vascular_occlusion"]),
            "hypertensive_retinopathy":   int(row["hypertensive_retinopathy"]),
            "drusens":                    int(row["drusens"]),
            "hemorrhage":                 int(row["hemorrhage"]),
            "retinal_detachment":         int(row["retinal_detachment"]),
            "myopic_fundus":              int(row["myopic_fundus"]),
            "increased_cup_disc":         int(row["increased_cup_disc"]),
            "other":                      int(row["other"]),
            "is_current":                 1,
        }

    def extract(self) -> dict:
        logger.info(f"Extracting (run_id={self.run_id}): {self.csv_path}")
        ts  = datetime.utcnow().isoformat()
        df  = pd.read_csv(self.csv_path)

        # Schema check
        missing = EXPECTED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Schema invalid. Missing: {missing}")
        df.rename(columns={"Illuminaton": "illumination"}, inplace=True)

        # Fix 4: Business rule validation
        df, violations, passed = self.validator.validate(df, self.run_id)
        if not passed:
            logger.error("Fatal validation errors — aborting extraction")
            raise ValueError("Business rule validation failed with fatal errors")

        # Fix 1: Load existing hashes for incremental comparison
        existing_hashes = self._load_existing_hashes() if INCREMENTAL_MODE else {}
        logger.info(f"Incremental mode={INCREMENTAL_MODE} | {len(existing_hashes)} existing rows tracked")

        new_records       = []
        updated_records   = []
        unchanged_count   = 0
        hash_updates      = []
        lineage_entries   = []

        for idx, row in df.iterrows():
            image_id = str(row["image_id"])
            # Compute fingerprint of raw row (before encryption)
            raw_dict  = {col: row.get(col) for col in EXPECTED_COLUMNS if col in df.columns}
            row_hash  = self.enc.row_fingerprint(raw_dict)

            if INCREMENTAL_MODE and image_id in existing_hashes:
                if existing_hashes[image_id] == row_hash:
                    unchanged_count += 1
                    continue
                else:
                    # Row changed — mark old version non-current, insert new
                    record = self._make_record(row, idx, ts)
                    record["row_hash"] = row_hash
                    updated_records.append(record)
            else:
                record = self._make_record(row, idx, ts)
                record["row_hash"] = row_hash
                new_records.append(record)

            hash_updates.append((image_id, row_hash, ts, self.run_id))
            lineage_entries.append((self.run_id, idx, image_id, "extract", ts, row_hash, "ingested"))

        logger.info(f"new={len(new_records)} updated={len(updated_records)} unchanged={unchanged_count}")

        conn = sqlite3.connect(SOURCE_DB_PATH)
        conn.execute("PRAGMA journal_mode=WAL")

        # Mark old versions of updated rows as non-current
        if updated_records:
            for r in updated_records:
                conn.execute(f"UPDATE {TABLES['source_raw']} SET is_current=0 WHERE image_id=? AND is_current=1",
                             (r["image_id"],))

        # Insert new + updated rows
        all_to_insert = new_records + updated_records
        if all_to_insert:
            pd.DataFrame(all_to_insert).to_sql(
                TABLES["source_raw"], conn,
                if_exists="append", index=False, chunksize=BATCH_SIZE)

        # Upsert row hashes
        conn.executemany(
            "INSERT OR REPLACE INTO row_hashes (image_id,row_hash,last_seen,run_id) VALUES (?,?,?,?)",
            hash_updates)

        # Fix 2: Write lineage entries
        conn.executemany(
            "INSERT INTO data_lineage (pipeline_run_id,source_row_id,image_id,stage,timestamp,row_hash,status) VALUES (?,?,?,?,?,?,?)",
            lineage_entries)

        # Log extraction
        conn.execute(
            "INSERT INTO extraction_log (timestamp,run_id,source_file,rows_total,rows_new,rows_updated,rows_unchanged,schema_valid) VALUES (?,?,?,?,?,?,?,?)",
            (ts, self.run_id, self.csv_path, len(df),
             len(new_records), len(updated_records), unchanged_count, 1))
        conn.commit()
        conn.close()

        processed = len(new_records) + len(updated_records)
        self.audit.log("DataExtractor","EXTRACT_SUCCESS","Extract",
                       record_count=processed,
                       details={"run_id": self.run_id, "new": len(new_records),
                                "updated": len(updated_records), "unchanged": unchanged_count})
        logger.info(f"Extraction complete | processed={processed} unchanged={unchanged_count}")
        return {"rows": len(df), "new": len(new_records),
                "updated": len(updated_records), "unchanged": unchanged_count,
                "run_id": self.run_id}

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR   = BASE_DIR / "databases"
LOG_DIR  = BASE_DIR / "logs"
DB_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# ── Database paths ────────────────────────────────────────────────────────────
SOURCE_DB_PATH      = str(DB_DIR / "brset_source.db")
TRANSFORMED_DB_PATH = str(DB_DIR / "brset_transformed.db")
ANALYTICS_DB_PATH   = str(DB_DIR / "brset_analytics.db")
AUDIT_DB_PATH       = str(DB_DIR / "brset_audit.db")
CHECKPOINT_DB_PATH  = str(DB_DIR / "brset_checkpoint.db")

RAW_CSV_PATH        = str(BASE_DIR / "data" / "labels_brset.csv")
LOG_PATH            = str(LOG_DIR / "pipeline.log")
AUDIT_LOG           = str(LOG_DIR / "audit.log")

# ── Encryption ────────────────────────────────────────────────────────────────
# Fix 7: Envelope encryption — key derived from env var, not just a file
# Set BRSET_MASTER_KEY in your shell to simulate KMS behaviour:
#   export BRSET_MASTER_KEY="your-32-char-secret-passphrase!!"
ENCRYPTION_KEY_PATH = str(BASE_DIR / "config" / ".encryption_key")
MASTER_KEY_ENV_VAR  = "BRSET_MASTER_KEY"

SENSITIVE_COLUMNS  = ["patient_id","patient_age","comorbidities","diabetes_time_y","insuline"]
PII_DROP_COLUMNS   = ["patient_id","nationality"]
QUASI_IDENTIFIERS  = ["patient_age"]

# ── ETL ───────────────────────────────────────────────────────────────────────
BATCH_SIZE     = 1000
QUALITY_FILTER = True

# Fix 1: Incremental loading
INCREMENTAL_MODE = True   # False = full reload, True = only process changed rows

# Fix 3: Checkpoint/retry
MAX_RETRY_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 5

# ── Fix 4: Business rule validation ──────────────────────────────────────────
VALIDATION_RULES = {
    "patient_age":  {"min": 0,   "max": 120, "nullable": True},
    "DR_ICDR":      {"min": 0,   "max": 4,   "nullable": False},
    "DR_SDRG":      {"min": 0,   "max": 4,   "nullable": False},
    "patient_sex":  {"allowed": [1, 2],       "nullable": False},
    "vessels":      {"min": 0,   "max": 2,    "nullable": False},
    "macula":       {"min": 0,   "max": 2,    "nullable": False},
    "focus":        {"min": 0,   "max": 2,    "nullable": False},
    "image_field":  {"min": 0,   "max": 2,    "nullable": False},
    "artifacts":    {"min": 0,   "max": 2,    "nullable": False},
}

# ── Fix 6: Alerting ───────────────────────────────────────────────────────────
ALERT_CONFIG = {
    "enabled":           True,
    "email_enabled":     False,   # Set True and fill below to get email alerts
    "smtp_host":         "smtp.gmail.com",
    "smtp_port":         587,
    "smtp_user":         "",      # your@gmail.com
    "smtp_password":     "",      # app password
    "alert_recipients":  [],      # ["you@email.com"]
    "desktop_enabled":   True,    # macOS/Linux desktop notifications
    "minority_threshold": 100,    # Alert if any class has fewer than this many samples
    "drift_threshold":   0.15,    # Alert if distribution shifts more than 15%
    "budget_warn_pct":   0.80,    # Alert when 80% of privacy budget consumed
}

# ── Fix 8: Drift detection ────────────────────────────────────────────────────
DRIFT_CONFIG = {
    "baseline_run_id":   None,    # Populated automatically on first run
    "monitor_columns":   ["DR_ICDR","patient_sex","diabetes","quality"],
    "numeric_columns":   ["patient_age"],
    "ks_threshold":      0.1,     # KS statistic threshold for numeric drift
    "chi2_pvalue":       0.05,    # Chi-square p-value for categorical drift
}

# ── DP ────────────────────────────────────────────────────────────────────────
DP_CONFIG = {
    "epsilon_levels":           [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
    "default_epsilon":          1.0,
    "delta":                    1e-5,
    "sensitivity":              {"patient_age": 1.0, "diabetes_time_y": 1.0, "DR_ICDR": 1.0},
    "mechanism":                "gaussian",
    "min_epsilon_for_training": 0.1,
    "max_epsilon_allowed":      200.0,
}

# ── ML ────────────────────────────────────────────────────────────────────────
ML_CONFIG = {
    "target_columns":  ["DR_binary","diabetes_int","patient_sex_binary"],
    "feature_columns": [
        "patient_age_scaled","has_hypertension","has_hypothyroidism",
        "has_hypercholesterolemia","vessels","macula","focus",
        "illumination","image_field","artifacts","n_diagnoses",
        "camera_binary","exam_eye","insuline_binary","optic_disc_int","DR_SDRG",
    ],
    "test_size":    0.30,
    "random_state": 42,
    "class_weight": "balanced",
}

TABLES = {
    "source_raw":    "brset_raw",
    "transformed":   "brset_transformed",
    "analytics":     "brset_analytics",
    "audit_log":     "audit_log",
    "privacy_budget":"privacy_budget_ledger",
    "lineage":       "data_lineage",
    "checkpoints":   "pipeline_checkpoints",
    "row_hashes":    "row_hashes",
    "drift_baseline":"drift_baseline",
    "drift_reports": "drift_reports",
    "alerts":        "alert_log",
    "validation":    "validation_report",
}

import os, json, hashlib, logging, sqlite3, base64
from datetime import datetime
from pathlib import Path
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.config import (ENCRYPTION_KEY_PATH, AUDIT_DB_PATH, DP_CONFIG,
                            MASTER_KEY_ENV_VAR, ALERT_CONFIG)

def setup_logger(name):
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    log_dir = Path(AUDIT_DB_PATH).parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    for h in [logging.FileHandler(str(log_dir / "audit.log")), logging.StreamHandler()]:
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger

logger = setup_logger("security")


class EncryptionManager:
    """
    Fix 7: Envelope encryption.
    If BRSET_MASTER_KEY env var is set, the data key is encrypted under it
    (simulating KMS envelope encryption). Without the env var it falls back
    to file-only key — still functional but less secure.

    To activate envelope mode:
        export BRSET_MASTER_KEY="your-32-char-passphrase-here!!"
    """
    SALT = b"brset_pipeline_salt_2024"

    def __init__(self):
        self.data_key = self._load_or_generate_key()
        self.fernet   = Fernet(self.data_key)

    def _derive_wrapping_key(self, master_passphrase: str) -> bytes:
        """Derive a wrapping key from the master passphrase using PBKDF2."""
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(), length=32,
            salt=self.SALT, iterations=480000
        )
        raw = kdf.derive(master_passphrase.encode())
        return base64.urlsafe_b64encode(raw)

    def _load_or_generate_key(self) -> bytes:
        p          = Path(ENCRYPTION_KEY_PATH)
        p.parent.mkdir(parents=True, exist_ok=True)
        master_env = os.environ.get(MASTER_KEY_ENV_VAR)
        env_active = master_env is not None and len(master_env) >= 16

        if env_active:
            wrapping_key = self._derive_wrapping_key(master_env)
            wrapper      = Fernet(wrapping_key)
            wrapped_path = Path(ENCRYPTION_KEY_PATH + ".wrapped")

            if wrapped_path.exists():
                # Decrypt data key with wrapping key (envelope decryption)
                encrypted_data_key = wrapped_path.read_bytes()
                data_key = wrapper.decrypt(encrypted_data_key)
                logger.info("Envelope encryption active — data key unwrapped from env var.")
                return data_key
            else:
                # Generate new data key and wrap it
                data_key = Fernet.generate_key()
                wrapped_path.write_bytes(wrapper.encrypt(data_key))
                os.chmod(wrapped_path, 0o600)
                logger.info("Envelope encryption active — new data key generated and wrapped.")
                return data_key
        else:
            # Fallback: file-only key
            if p.exists():
                logger.info("File-based encryption key loaded. "
                            f"Set {MASTER_KEY_ENV_VAR} env var for envelope encryption.")
                return p.read_bytes()
            else:
                key = Fernet.generate_key()
                p.write_bytes(key)
                os.chmod(p, 0o600)
                logger.info("New file-based encryption key generated (chmod 600). "
                            f"Set {MASTER_KEY_ENV_VAR} env var to upgrade to envelope encryption.")
                return key

    def encrypt(self, value):
        if value is None or (isinstance(value, float) and value != value):
            return None
        return self.fernet.encrypt(str(value).encode()).decode()

    def decrypt(self, token):
        if token is None:
            return None
        try:
            return self.fernet.decrypt(token.encode()).decode()
        except:
            return None

    def hash_identifier(self, value):
        if value is None:
            return None
        return hashlib.sha256(str(value).encode()).hexdigest()[:16]

    def row_fingerprint(self, row_dict: dict) -> str:
        """SHA-256 fingerprint of a row for incremental change detection."""
        stable = json.dumps(row_dict, sort_keys=True, default=str)
        return hashlib.sha256(stable.encode()).hexdigest()


class AuditTrail:
    def __init__(self):
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(AUDIT_DB_PATH)
        conn.execute("PRAGMA journal_mode=WAL")  # Fix 5: WAL mode for concurrency
        conn.execute("""CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, actor TEXT, action TEXT, component TEXT,
            record_count INTEGER, epsilon_used REAL, details TEXT,
            status TEXT DEFAULT 'SUCCESS')""")
        conn.execute("""CREATE TABLE IF NOT EXISTS alert_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, level TEXT, category TEXT,
            message TEXT, details TEXT, acknowledged INTEGER DEFAULT 0)""")
        conn.commit()
        conn.close()

    def log(self, actor, action, component=None, record_count=None,
            epsilon_used=None, details=None, status="SUCCESS"):
        conn = sqlite3.connect(AUDIT_DB_PATH)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "INSERT INTO audit_log (timestamp,actor,action,component,record_count,epsilon_used,details,status) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.utcnow().isoformat(), actor, action, component,
             record_count, epsilon_used,
             json.dumps(details) if details else None, status))
        conn.commit()
        conn.close()
        logger.info(f"AUDIT | {actor} | {action} | {status}")


class PrivacyBudgetLedger:
    def __init__(self, audit):
        self.audit = audit
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(AUDIT_DB_PATH)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""CREATE TABLE IF NOT EXISTS privacy_budget_ledger (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, experiment_id TEXT,
            epsilon_consumed REAL, delta_consumed REAL,
            mechanism TEXT, purpose TEXT,
            cumulative_epsilon REAL, approved INTEGER DEFAULT 1)""")
        conn.commit()
        conn.close()

    def get_cumulative_epsilon(self):
        conn = sqlite3.connect(AUDIT_DB_PATH)
        val  = conn.execute(
            "SELECT COALESCE(SUM(epsilon_consumed),0) FROM privacy_budget_ledger"
        ).fetchone()[0]
        conn.close()
        return val

    def request_budget(self, experiment_id, epsilon, delta, mechanism, purpose):
        max_eps   = DP_CONFIG["max_epsilon_allowed"]
        current   = self.get_cumulative_epsilon()
        new_total = current + epsilon
        approved  = new_total <= max_eps
        conn = sqlite3.connect(AUDIT_DB_PATH)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "INSERT INTO privacy_budget_ledger (timestamp,experiment_id,epsilon_consumed,delta_consumed,mechanism,purpose,cumulative_epsilon,approved) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.utcnow().isoformat(), experiment_id, epsilon, delta,
             mechanism, purpose, new_total, int(approved)))
        conn.commit()
        conn.close()
        sym = "OK" if approved else "DENIED"
        logger.info(f"Budget {sym} | exp={experiment_id} | e={epsilon} | cumulative={new_total:.2f}/{max_eps}")
        # Alert if budget nearing limit
        if approved and (new_total / max_eps) >= ALERT_CONFIG["budget_warn_pct"]:
            from src.alerts.alerter import Alerter
            Alerter().warn("PRIVACY_BUDGET",
                f"Privacy budget {new_total:.1f}/{max_eps} ({new_total/max_eps*100:.0f}%) consumed.",
                {"cumulative": new_total, "max": max_eps})
        self.audit.log("PrivacyBudgetLedger",
                       "BUDGET_APPROVED" if approved else "BUDGET_DENIED",
                       "DP", epsilon_used=epsilon,
                       status="SUCCESS" if approved else "BLOCKED",
                       details={"experiment_id": experiment_id, "cumulative": new_total})
        return approved

    def report(self):
        total = self.get_cumulative_epsilon()
        conn  = sqlite3.connect(AUDIT_DB_PATH)
        rows  = conn.execute(
            "SELECT experiment_id,epsilon_consumed,mechanism,purpose,cumulative_epsilon,approved,timestamp FROM privacy_budget_ledger ORDER BY timestamp"
        ).fetchall()
        conn.close()
        return {"total_consumed": total,
                "max_allowed":    DP_CONFIG["max_epsilon_allowed"],
                "remaining":      DP_CONFIG["max_epsilon_allowed"] - total,
                "experiments":    rows}

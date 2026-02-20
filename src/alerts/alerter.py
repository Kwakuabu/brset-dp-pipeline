"""
Fix 6: Alerting System
=======================
Sends alerts for critical pipeline events:
  - Business rule violations above threshold
  - Severe minority classes (n < threshold)
  - Privacy budget nearing limit
  - Data drift detected
  - Pipeline step failures

Supports: desktop notifications + email (optional).
All alerts are also written to the audit DB for the dashboard.
"""
import json, sqlite3, smtplib, subprocess, platform
from datetime import datetime
from pathlib import Path
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.config import AUDIT_DB_PATH, ALERT_CONFIG

import logging
logger = logging.getLogger("alerter")


class Alerter:
    LEVELS = {"INFO": "🔵", "WARN": "🟡", "ERROR": "🔴", "CRITICAL": "🚨"}

    def __init__(self):
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(AUDIT_DB_PATH)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""CREATE TABLE IF NOT EXISTS alert_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, level TEXT, category TEXT,
            message TEXT, details TEXT, acknowledged INTEGER DEFAULT 0)""")
        conn.commit()
        conn.close()

    def _store(self, level, category, message, details):
        conn = sqlite3.connect(AUDIT_DB_PATH)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "INSERT INTO alert_log (timestamp,level,category,message,details) VALUES (?,?,?,?,?)",
            (datetime.utcnow().isoformat(), level, category, message,
             json.dumps(details) if details else None))
        conn.commit()
        conn.close()

    def _desktop(self, level, category, message):
        if not ALERT_CONFIG.get("desktop_enabled"):
            return
        try:
            sym  = self.LEVELS.get(level, "")
            title= f"{sym} BRSET Pipeline — {category}"
            plat = platform.system()
            if plat == "Darwin":
                script = f'''display notification "{message}" with title "{title}"''' 
                subprocess.run(["osascript", "-e", script], capture_output=True)
            elif plat == "Linux":
                subprocess.run(["notify-send", title, message], capture_output=True)
        except Exception as e:
            logger.debug(f"Desktop notification failed: {e}")

    def _email(self, level, category, message, details):
        cfg = ALERT_CONFIG
        if not cfg.get("email_enabled") or not cfg.get("smtp_user"):
            return
        try:
            msg = MIMEMultipart()
            msg["From"]    = cfg["smtp_user"]
            msg["To"]      = ", ".join(cfg["alert_recipients"])
            msg["Subject"] = f"[BRSET Pipeline] {level}: {category}"
            body = f"""
BRSET Secure ETL Pipeline Alert
================================
Level:    {level}
Category: {category}
Time:     {datetime.utcnow().isoformat()}

Message:
{message}

Details:
{json.dumps(details, indent=2) if details else "None"}
            """
            msg.attach(MIMEText(body, "plain"))
            with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"]) as server:
                server.starttls()
                server.login(cfg["smtp_user"], cfg["smtp_password"])
                server.send_message(msg)
            logger.info(f"Alert email sent to {cfg['alert_recipients']}")
        except Exception as e:
            logger.warning(f"Alert email failed: {e}")

    def _fire(self, level, category, message, details=None):
        if not ALERT_CONFIG.get("enabled"):
            return
        sym = self.LEVELS.get(level, "")
        logger.warning(f"ALERT {sym} [{level}] {category}: {message}")
        self._store(level, category, message, details)
        self._desktop(level, category, message)
        if level in ("ERROR", "CRITICAL"):
            self._email(level, category, message, details)

    def info(self, category, message, details=None):
        self._fire("INFO", category, message, details)

    def warn(self, category, message, details=None):
        self._fire("WARN", category, message, details)

    def error(self, category, message, details=None):
        self._fire("ERROR", category, message, details)

    def critical(self, category, message, details=None):
        self._fire("CRITICAL", category, message, details)

    def minority_class_check(self, df, threshold=None):
        """Alert on any diagnosis label with dangerously few samples."""
        from config.config import ALERT_CONFIG
        thr = threshold or ALERT_CONFIG["minority_threshold"]
        DIAG = ["diabetic_retinopathy","macular_edema","scar","nevus","amd",
                "vascular_occlusion","hypertensive_retinopathy","drusens","hemorrhage",
                "retinal_detachment","myopic_fundus","increased_cup_disc","other"]
        critical_classes = []
        for col in DIAG:
            if col in df.columns:
                n = int(df[col].sum())
                if n < thr:
                    critical_classes.append({"class": col, "n": n})
        if critical_classes:
            self.warn("MINORITY_CLASS",
                f"{len(critical_classes)} diagnosis classes have fewer than {thr} samples — DP will likely destroy utility",
                {"classes": critical_classes})
        return critical_classes

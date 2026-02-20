"""
Fix 3: Checkpoint and Retry Logic
===================================
Every pipeline step registers itself with the CheckpointManager before
running. If it completes successfully it marks the checkpoint DONE.
On re-run, completed checkpoints are skipped. If a step fails it can
retry up to MAX_RETRY_ATTEMPTS times with exponential backoff.

This means a crash halfway through the transform step allows you to
resume from exactly where you left off rather than restarting from scratch.
"""
import sqlite3, json, time, traceback
from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.config import CHECKPOINT_DB_PATH, MAX_RETRY_ATTEMPTS, RETRY_DELAY_SECONDS
from src.security.security import setup_logger

logger = setup_logger("checkpoint")


class CheckpointManager:
    STEPS = ["extract","validate","transform","load","dp_experiments","analytics"]

    def __init__(self, run_id: str):
        self.run_id = run_id
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(CHECKPOINT_DB_PATH)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""CREATE TABLE IF NOT EXISTS pipeline_checkpoints (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id      TEXT NOT NULL,
            step        TEXT NOT NULL,
            status      TEXT NOT NULL,
            started_at  TEXT,
            finished_at TEXT,
            attempt     INTEGER DEFAULT 1,
            error_msg   TEXT,
            metadata    TEXT,
            UNIQUE(run_id, step, attempt))""")
        conn.execute("""CREATE TABLE IF NOT EXISTS pipeline_runs (
            run_id      TEXT PRIMARY KEY,
            started_at  TEXT,
            finished_at TEXT,
            status      TEXT DEFAULT 'RUNNING',
            mode        TEXT,
            csv_path    TEXT)""")
        conn.commit()
        conn.close()

    def start_run(self, mode: str, csv_path: str):
        conn = sqlite3.connect(CHECKPOINT_DB_PATH)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "INSERT OR IGNORE INTO pipeline_runs (run_id,started_at,status,mode,csv_path) VALUES (?,?,?,?,?)",
            (self.run_id, datetime.utcnow().isoformat(), "RUNNING", mode, csv_path))
        conn.commit()
        conn.close()
        logger.info(f"Pipeline run started | run_id={self.run_id}")

    def finish_run(self, status: str = "COMPLETED"):
        conn = sqlite3.connect(CHECKPOINT_DB_PATH)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "UPDATE pipeline_runs SET finished_at=?, status=? WHERE run_id=?",
            (datetime.utcnow().isoformat(), status, self.run_id))
        conn.commit()
        conn.close()
        logger.info(f"Pipeline run {status} | run_id={self.run_id}")

    def is_done(self, step: str) -> bool:
        """Check if a step already completed successfully in this run."""
        conn   = sqlite3.connect(CHECKPOINT_DB_PATH)
        result = conn.execute(
            "SELECT status FROM pipeline_checkpoints WHERE run_id=? AND step=? AND status='DONE'",
            (self.run_id, step)).fetchone()
        conn.close()
        return result is not None

    def run_step(self, step: str, fn, *args, **kwargs):
        """
        Execute a pipeline step with checkpoint and retry logic.
        If the step already completed in this run, skip it entirely.
        On failure, retries up to MAX_RETRY_ATTEMPTS times.
        """
        if self.is_done(step):
            logger.info(f"CHECKPOINT: step={step} already done — skipping")
            return None

        for attempt in range(1, MAX_RETRY_ATTEMPTS + 1):
            conn = sqlite3.connect(CHECKPOINT_DB_PATH)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                "INSERT OR REPLACE INTO pipeline_checkpoints (run_id,step,status,started_at,attempt) VALUES (?,?,?,?,?)",
                (self.run_id, step, "RUNNING", datetime.utcnow().isoformat(), attempt))
            conn.commit()
            conn.close()

            try:
                logger.info(f"Step [{step}] attempt {attempt}/{MAX_RETRY_ATTEMPTS}")
                result = fn(*args, **kwargs)

                # Mark done
                conn = sqlite3.connect(CHECKPOINT_DB_PATH)
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute(
                    "UPDATE pipeline_checkpoints SET status='DONE', finished_at=? WHERE run_id=? AND step=? AND attempt=?",
                    (datetime.utcnow().isoformat(), self.run_id, step, attempt))
                conn.commit()
                conn.close()
                logger.info(f"Step [{step}] DONE")
                return result

            except Exception as e:
                err = traceback.format_exc()
                conn = sqlite3.connect(CHECKPOINT_DB_PATH)
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute(
                    "UPDATE pipeline_checkpoints SET status='FAILED', finished_at=?, error_msg=? WHERE run_id=? AND step=? AND attempt=?",
                    (datetime.utcnow().isoformat(), err[:2000], self.run_id, step, attempt))
                conn.commit()
                conn.close()

                if attempt < MAX_RETRY_ATTEMPTS:
                    delay = RETRY_DELAY_SECONDS * (2 ** (attempt - 1))  # Exponential backoff
                    logger.warning(f"Step [{step}] FAILED (attempt {attempt}) — retrying in {delay}s: {e}")
                    time.sleep(delay)
                else:
                    logger.error(f"Step [{step}] FAILED after {MAX_RETRY_ATTEMPTS} attempts: {e}")
                    raise

    def resume_info(self) -> dict:
        """Show which steps are done/pending for this run."""
        conn  = sqlite3.connect(CHECKPOINT_DB_PATH)
        rows  = conn.execute(
            "SELECT step, status, attempt, finished_at, error_msg FROM pipeline_checkpoints WHERE run_id=? ORDER BY id",
            (self.run_id,)).fetchall()
        conn.close()
        return {r[0]: {"status":r[1],"attempt":r[2],"finished":r[3],"error":r[4]} for r in rows}

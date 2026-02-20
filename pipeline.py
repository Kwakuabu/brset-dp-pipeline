import argparse, sys, uuid
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.config import RAW_CSV_PATH, DP_CONFIG
from src.security.security   import AuditTrail, PrivacyBudgetLedger, setup_logger
from src.extract.extractor   import DataExtractor
from src.transform.transformer import DataTransformer
from src.load.loader         import DataLoader
from src.dp.dp_engine        import DPExperimentRunner
from src.analytics.analytics import AnalyticsEngine
from src.checkpoint.checkpoint import CheckpointManager
from src.drift.drift_detector  import DriftDetector
from src.alerts.alerter        import Alerter

logger = setup_logger("pipeline")


def run_etl(csv_path, epsilon=None, experiment_id=None, run_id=None):
    run_id  = run_id or str(uuid.uuid4())[:8]
    audit   = AuditTrail()
    budget  = PrivacyBudgetLedger(audit)
    cp      = CheckpointManager(run_id)     # Fix 3
    alerter = Alerter()                     # Fix 6
    drift   = DriftDetector()               # Fix 8

    cp.start_run("etl", csv_path)
    logger.info("=" * 60)
    logger.info(f"BRSET SECURE ETL PIPELINE | run_id={run_id}")
    logger.info("=" * 60)

    try:
        # Fix 3: Each step wrapped in checkpoint + retry
        logger.info("[1/3] EXTRACT")
        e = cp.run_step("extract", lambda: DataExtractor(csv_path, audit).extract())

        logger.info("[2/3] TRANSFORM")
        t = cp.run_step("transform", lambda: DataTransformer(audit, run_id).transform())

        # Fix 8: Drift detection after transform
        def run_drift():
            import sqlite3, pandas as pd
            from config.config import TRANSFORMED_DB_PATH, TABLES
            conn = sqlite3.connect(TRANSFORMED_DB_PATH)
            df   = pd.read_sql(f"SELECT * FROM {TABLES['transformed']}", conn)
            conn.close()
            return drift.detect(df)
        cp.run_step("drift_check", run_drift)

        logger.info("[3/3] LOAD")
        l = cp.run_step("load", lambda: DataLoader(audit, budget).load(
            epsilon=epsilon, experiment_id=experiment_id))

        cp.finish_run("COMPLETED")
        logger.info(f"ETL COMPLETE | extracted={e['rows']} new={e['new']} "
                    f"unchanged={e['unchanged']} transformed={t['rows_out']} "
                    f"loaded={l['rows_loaded']} dp_cleared={l['dp_cleared']}")
        return {"extract": e, "transform": t, "load": l, "run_id": run_id}

    except Exception as ex:
        cp.finish_run("FAILED")
        alerter.critical("PIPELINE_FAILURE", str(ex), {"run_id": run_id})
        raise


def run_dp(run_id=None):
    run_id  = run_id or str(uuid.uuid4())[:8]
    audit   = AuditTrail()
    budget  = PrivacyBudgetLedger(audit)
    runner  = DPExperimentRunner(audit, budget)
    cp      = CheckpointManager(run_id)
    cp.start_run("dp", "")

    logger.info("=" * 60)
    logger.info("DIFFERENTIAL PRIVACY EXPERIMENTS")
    logger.info("=" * 60)

    cp.run_step("dp_exp_a_dr",      lambda: runner.experiment_a_tradeoff("DR_binary"))
    cp.run_step("dp_exp_a_diabetes",lambda: runner.experiment_a_tradeoff("diabetes_int"))
    cp.run_step("dp_exp_b",         lambda: runner.experiment_b_mechanisms())
    cp.run_step("dp_exp_c",         lambda: runner.experiment_c_subgroups())

    rep = budget.report()
    logger.info(f"Budget: consumed={rep['total_consumed']:.2f} remaining={rep['remaining']:.2f}")
    cp.finish_run("COMPLETED")


def run_analytics():
    audit  = AuditTrail()
    engine = AnalyticsEngine(audit)
    print("\n" + "=" * 60 + "\nANALYTICS REPORT\n" + "=" * 60)
    print("\n--- DR Grade Distribution ---")
    print(engine.dr_distribution().to_string(index=False))
    print("\n--- Diagnosis Prevalence ---")
    print(engine.diagnosis_prevalence().to_string(index=False))
    print("\n--- Age Statistics by Subgroup ---")
    print(engine.age_by_group().to_string(index=False))
    print("\n--- Privacy Budget (last 10) ---")
    print(engine.budget_report().head(10).to_string(index=False))
    print("\n--- Audit Trail (last 10) ---")
    print(engine.audit_trail(10).to_string(index=False))
    for exp in ["A","B","C"]:
        res = engine.experiment_results(exp)
        if len(res):
            print(f"\n--- Experiment {exp} ---")
            print(res.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description="BRSET Secure ETL + DP Pipeline")
    p.add_argument("--mode",          choices=["full","etl","dp","analytics"], default="full")
    p.add_argument("--csv",           default=RAW_CSV_PATH)
    p.add_argument("--epsilon",       type=float, default=1.0)
    p.add_argument("--experiment-id", default="default_exp")
    p.add_argument("--run-id",        default=None,
                   help="Resume a previous run by its run_id")
    args = p.parse_args()

    run_id = args.run_id or str(uuid.uuid4())[:8]
    logger.info(f"run_id={run_id}")

    if args.mode in ["full","etl"]:
        run_etl(args.csv,
                epsilon=args.epsilon if args.mode == "full" else None,
                experiment_id=args.experiment_id,
                run_id=run_id)
    if args.mode in ["full","dp"]:        run_dp(run_id)
    if args.mode in ["full","analytics"]: run_analytics()


if __name__ == "__main__":
    main()

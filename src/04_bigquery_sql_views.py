"""
BigQuery SQL analytics and fraud monitoring views runner.
Reads SQL files from sql/, creates/replaces 10 BigQuery views,
queries previews, saves local CSV snapshots, and writes a summary report.
"""

import sys
from pathlib import Path

import pandas as pd
from google.cloud import bigquery

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = PROJECT_ROOT / "sql"
REPORT_DIR = PROJECT_ROOT / "reports" / "sql_outputs"

PROJECT_ID = "fintech-fraud-risk-ops"
DATASET_ID = "fraud_ops"
LOCATION = "US"
RAW_TABLE = "paysim_transactions_raw"
FULL_RAW_TABLE = f"{PROJECT_ID}.{DATASET_ID}.{RAW_TABLE}"
EXPECTED_RAW_ROWS = 6_362_620

VIEW_SPECS = [
    {
        "sql_file": "01_executive_fraud_kpis.sql",
        "view_name": "vw_executive_fraud_kpis",
        "preview_csv": "executive_fraud_kpis_preview.csv",
        "preview_sql": f"SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.vw_executive_fraud_kpis`",
    },
    {
        "sql_file": "02_transaction_type_fraud_summary.sql",
        "view_name": "vw_transaction_type_fraud_summary",
        "preview_csv": "transaction_type_fraud_summary_preview.csv",
        "preview_sql": (
            f"SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.vw_transaction_type_fraud_summary`"
            " LIMIT 100"
        ),
    },
    {
        "sql_file": "03_rule_performance_isflagged.sql",
        "view_name": "vw_rule_performance_isflagged",
        "preview_csv": "rule_performance_isflagged_preview.csv",
        "preview_sql": f"SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.vw_rule_performance_isflagged`",
    },
    {
        "sql_file": "04_fraud_loss_by_step.sql",
        "view_name": "vw_fraud_loss_by_step",
        "preview_csv": "fraud_loss_by_step_preview.csv",
        "preview_sql": (
            f"SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.vw_fraud_loss_by_step`"
            " ORDER BY step LIMIT 100"
        ),
    },
    {
        "sql_file": "05_high_value_transaction_risk.sql",
        "view_name": "vw_high_value_transaction_risk",
        "preview_csv": "high_value_transaction_risk_preview.csv",
        "preview_sql": f"SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.vw_high_value_transaction_risk`",
    },
    {
        "sql_file": "06_balance_drain_patterns.sql",
        "view_name": "vw_balance_drain_patterns",
        "preview_csv": "balance_drain_patterns_preview.csv",
        "preview_sql": (
            f"SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.vw_balance_drain_patterns`"
            " LIMIT 100"
        ),
    },
    {
        "sql_file": "07_origin_account_risk_summary.sql",
        "view_name": "vw_origin_account_risk_summary",
        "preview_csv": "origin_account_risk_summary_preview.csv",
        "preview_sql": (
            f"SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.vw_origin_account_risk_summary`"
            " ORDER BY fraud_amount DESC LIMIT 100"
        ),
    },
    {
        "sql_file": "08_destination_account_risk_summary.sql",
        "view_name": "vw_destination_account_risk_summary",
        "preview_csv": "destination_account_risk_summary_preview.csv",
        "preview_sql": (
            f"SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.vw_destination_account_risk_summary`"
            " ORDER BY fraud_received_amount DESC LIMIT 100"
        ),
    },
    {
        "sql_file": "09_fraud_monitoring_step_view.sql",
        "view_name": "vw_fraud_monitoring_step",
        "preview_csv": "fraud_monitoring_step_preview.csv",
        "preview_sql": (
            f"SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.vw_fraud_monitoring_step`"
            " ORDER BY step LIMIT 100"
        ),
    },
    {
        "sql_file": "10_investigation_seed_queue.sql",
        "view_name": "vw_investigation_seed_queue",
        "preview_csv": "investigation_seed_queue_preview.csv",
        "preview_sql": (
            f"SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.vw_investigation_seed_queue`"
            " ORDER BY sql_risk_score DESC, amount DESC LIMIT 100"
        ),
    },
]


def run_query(client: bigquery.Client, sql: str) -> list:
    return list(client.query(sql, location=LOCATION).result())


def query_to_df(client: bigquery.Client, sql: str) -> pd.DataFrame:
    return client.query(sql, location=LOCATION).to_dataframe()


def sep(title: str) -> str:
    return f"\n{'=' * 72}\n  {title}\n{'=' * 72}"


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    client = bigquery.Client(project=PROJECT_ID, location=LOCATION)

    # ------------------------------------------------------------------
    # 1. Verify dataset and raw table
    # ------------------------------------------------------------------
    print(sep("VERIFYING BIGQUERY SETUP"))
    try:
        client.get_dataset(bigquery.DatasetReference(PROJECT_ID, DATASET_ID))
        print(f"  Dataset OK : {PROJECT_ID}.{DATASET_ID}")
    except Exception as exc:
        print(f"  ERROR: Dataset not found — {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        table = client.get_table(FULL_RAW_TABLE)
        actual_rows = table.num_rows
        print(f"  Table OK   : {FULL_RAW_TABLE}")
        print(f"  Row count  : {actual_rows:,}")
    except Exception as exc:
        print(f"  ERROR: Raw table not found — {exc}", file=sys.stderr)
        sys.exit(1)

    if actual_rows != EXPECTED_RAW_ROWS:
        print(
            f"  ERROR: Row count mismatch. Expected {EXPECTED_RAW_ROWS:,}, "
            f"got {actual_rows:,}",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"  Row count check: PASS ({actual_rows:,} = {EXPECTED_RAW_ROWS:,})")

    # ------------------------------------------------------------------
    # 2. Create/replace all views
    # ------------------------------------------------------------------
    print(sep("CREATING BIGQUERY VIEWS"))
    views_created = []
    for spec in VIEW_SPECS:
        sql_path = SQL_DIR / spec["sql_file"]
        if not sql_path.exists():
            print(f"  ERROR: SQL file not found: {sql_path}", file=sys.stderr)
            sys.exit(1)
        sql_content = sql_path.read_text(encoding="utf-8")
        print(f"  Creating {spec['view_name']} ...", end=" ", flush=True)
        try:
            job = client.query(sql_content, location=LOCATION)
            job.result()
            views_created.append(spec["view_name"])
            print("OK")
        except Exception as exc:
            print(f"\n  ERROR creating {spec['view_name']}: {exc}", file=sys.stderr)
            sys.exit(1)

    # ------------------------------------------------------------------
    # 3. Validate each view exists
    # ------------------------------------------------------------------
    print(sep("VALIDATING VIEWS EXIST"))
    for spec in VIEW_SPECS:
        full_view = f"{PROJECT_ID}.{DATASET_ID}.{spec['view_name']}"
        try:
            client.get_table(full_view)
            print(f"  EXISTS : {spec['view_name']}")
        except Exception as exc:
            print(f"  ERROR  : {spec['view_name']} not found — {exc}", file=sys.stderr)
            sys.exit(1)

    # ------------------------------------------------------------------
    # 4. Query previews and save CSVs
    # ------------------------------------------------------------------
    print(sep("GENERATING PREVIEW CSVs"))
    previews_created = []
    for spec in VIEW_SPECS:
        out_path = REPORT_DIR / spec["preview_csv"]
        print(f"  Querying {spec['view_name']} ...", end=" ", flush=True)
        try:
            df = query_to_df(client, spec["preview_sql"])
            df.to_csv(out_path, index=False)
            previews_created.append(spec["preview_csv"])
            print(f"OK ({len(df)} rows → {spec['preview_csv']})")
        except Exception as exc:
            print(f"\n  ERROR previewing {spec['view_name']}: {exc}", file=sys.stderr)
            sys.exit(1)

    # ------------------------------------------------------------------
    # 5. Pull KPI values for summary report
    # ------------------------------------------------------------------
    print(sep("FETCHING KPI VALUES FOR SUMMARY"))
    kpi_row = run_query(client, f"SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.vw_executive_fraud_kpis`")[0]
    rule_row = run_query(client, f"SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.vw_rule_performance_isflagged`")[0]
    print("  KPI and rule performance rows fetched.")

    # ------------------------------------------------------------------
    # 6. Write summary report
    # ------------------------------------------------------------------
    print(sep("WRITING SUMMARY REPORT"))
    lines = [
        "BIGQUERY SQL VIEWS — CREATION AND VALIDATION SUMMARY",
        "=" * 72,
        "Project: FinTech Fraud Risk Operations Intelligence Platform",
        f"BigQuery project ID : {PROJECT_ID}",
        f"Dataset             : {DATASET_ID}",
        f"Location            : {LOCATION}",
        f"Raw table           : {RAW_TABLE}",
        f"Raw table row count : {actual_rows:,}",
        "",
        "SQL FILES CREATED",
        "-" * 40,
    ]
    for spec in VIEW_SPECS:
        lines.append(f"  sql/{spec['sql_file']}")

    lines += [
        "",
        "BIGQUERY VIEWS CREATED",
        "-" * 40,
    ]
    for v in views_created:
        lines.append(f"  {PROJECT_ID}.{DATASET_ID}.{v}")

    lines += [
        "",
        "PREVIEW CSVs CREATED",
        "-" * 40,
    ]
    for p in previews_created:
        lines.append(f"  reports/sql_outputs/{p}")

    lines += [
        "",
        "EXECUTIVE FRAUD KPIs",
        "-" * 40,
        f"  total_transactions          : {kpi_row['total_transactions']:,}",
        f"  total_fraud_transactions    : {kpi_row['total_fraud_transactions']:,}",
        f"  fraud_rate_pct              : {kpi_row['fraud_rate_pct']:.4f}%",
        f"  total_flagged_transactions  : {kpi_row['total_flagged_transactions']:,}",
        f"  flagged_fraud_transactions  : {kpi_row['flagged_fraud_transactions']:,}",
        f"  existing_rule_recall_pct    : {kpi_row['existing_rule_recall_pct']:.4f}%",
        f"  missed_fraud_transactions   : {kpi_row['missed_fraud_transactions']:,}",
        f"  missed_fraud_amount         : ${kpi_row['missed_fraud_amount']:,.2f}",
        "",
        "RULE PERFORMANCE (isFlaggedFraud confusion matrix)",
        "-" * 40,
        f"  true_positives    : {rule_row['true_positives']:,}",
        f"  false_positives   : {rule_row['false_positives']:,}",
        f"  true_negatives    : {rule_row['true_negatives']:,}",
        f"  false_negatives   : {rule_row['false_negatives']:,}",
        f"  precision_pct     : {rule_row['precision_pct']:.4f}%",
        f"  recall_pct        : {rule_row['recall_pct']:.4f}%",
        f"  missed_fraud_amt  : ${rule_row['missed_fraud_amount']:,.2f}",
        "",
        "VALIDATION STATUS",
        "-" * 40,
        f"  Views created        : {len(views_created)} / {len(VIEW_SPECS)}",
        f"  Preview CSVs created : {len(previews_created)} / {len(VIEW_SPECS)}",
        f"  Row count check      : PASS",
        f"  All views exist      : PASS",
        "",
        f"Overall validation status     : {'PASS' if len(views_created) == len(VIEW_SPECS) else 'FAIL'}",
        f"Safe to proceed to Step 5     : {'yes' if len(views_created) == len(VIEW_SPECS) else 'no'}",
    ]

    report_text = "\n".join(lines)
    report_path = REPORT_DIR / "bigquery_sql_views_summary.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"  Saved: {report_path.relative_to(PROJECT_ROOT)}")
    print()
    print(report_text)
    print()
    print("Step 4 complete.")


if __name__ == "__main__":
    main()

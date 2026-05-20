from pathlib import Path
from google.cloud import bigquery

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROJECT_ID = "fintech-fraud-risk-ops"
DATASET_ID = "fraud_ops"
LOCATION = "US"
TABLE_ID = "paysim_transactions_raw"

RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "sql_outputs"
REPORT_PATH = REPORT_DIR / "bigquery_raw_validation.txt"

EXPECTED_ROWS = 6_362_620
EXPECTED_FRAUD_COUNT = 8_213
EXPECTED_FLAGGED_COUNT = 16

FULL_TABLE_ID = f"{PROJECT_ID}.{DATASET_ID}.{TABLE_ID}"

SCHEMA = [
    bigquery.SchemaField("step", "INTEGER", mode="REQUIRED"),
    bigquery.SchemaField("type", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("amount", "FLOAT", mode="REQUIRED"),
    bigquery.SchemaField("nameOrig", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("oldbalanceOrg", "FLOAT", mode="REQUIRED"),
    bigquery.SchemaField("newbalanceOrig", "FLOAT", mode="REQUIRED"),
    bigquery.SchemaField("nameDest", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("oldbalanceDest", "FLOAT", mode="REQUIRED"),
    bigquery.SchemaField("newbalanceDest", "FLOAT", mode="REQUIRED"),
    bigquery.SchemaField("isFraud", "INTEGER", mode="REQUIRED"),
    bigquery.SchemaField("isFlaggedFraud", "INTEGER", mode="REQUIRED"),
]

def run_query(client: bigquery.Client, query: str):
    return list(client.query(query, location=LOCATION).result())

def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(f"Raw CSV not found: {RAW_CSV_PATH}")

    file_size_mb = RAW_CSV_PATH.stat().st_size / (1024 * 1024)
    print(f"Loading raw CSV to BigQuery: {RAW_CSV_PATH}")
    print(f"File size: {file_size_mb:.2f} MB")
    print(f"Target table: {FULL_TABLE_ID}")

    client = bigquery.Client(project=PROJECT_ID, location=LOCATION)

    dataset_ref = bigquery.DatasetReference(PROJECT_ID, DATASET_ID)
    try:
        client.get_dataset(dataset_ref)
    except Exception as exc:
        raise RuntimeError(
            f"BigQuery dataset not found or inaccessible: {PROJECT_ID}.{DATASET_ID}. "
            f"Create it first in location {LOCATION}."
        ) from exc

    job_config = bigquery.LoadJobConfig(
        schema=SCHEMA,
        skip_leading_rows=1,
        source_format=bigquery.SourceFormat.CSV,
        field_delimiter=",",
        quote_character='"',
        allow_quoted_newlines=True,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )

    with RAW_CSV_PATH.open("rb") as source_file:
        load_job = client.load_table_from_file(
            source_file,
            FULL_TABLE_ID,
            job_config=job_config,
            location=LOCATION,
        )

    print(f"Started BigQuery load job: {load_job.job_id}")
    load_job.result()
    print("BigQuery load job completed.")

    table = client.get_table(FULL_TABLE_ID)

    row_count = table.num_rows
    schema_columns = [field.name for field in table.schema]

    fraud_count = run_query(
        client,
        f"SELECT COUNT(*) AS fraud_count FROM `{FULL_TABLE_ID}` WHERE isFraud = 1"
    )[0]["fraud_count"]

    flagged_count = run_query(
        client,
        f"SELECT COUNT(*) AS flagged_count FROM `{FULL_TABLE_ID}` WHERE isFlaggedFraud = 1"
    )[0]["flagged_count"]

    type_rows = run_query(
        client,
        f"""
        SELECT
          type,
          COUNT(*) AS transaction_count,
          SUM(isFraud) AS fraud_count,
          ROUND(SAFE_DIVIDE(SUM(isFraud), COUNT(*)) * 100, 4) AS fraud_rate_pct,
          ROUND(SUM(amount), 2) AS total_amount
        FROM `{FULL_TABLE_ID}`
        GROUP BY type
        ORDER BY fraud_count DESC, transaction_count DESC
        """
    )

    fraud_dist_rows = run_query(
        client,
        f"""
        SELECT
          isFraud,
          COUNT(*) AS transaction_count,
          ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 4) AS pct_of_transactions
        FROM `{FULL_TABLE_ID}`
        GROUP BY isFraud
        ORDER BY isFraud
        """
    )

    amount_summary = run_query(
        client,
        f"""
        SELECT
          COUNT(*) AS transaction_count,
          ROUND(MIN(amount), 2) AS min_amount,
          ROUND(AVG(amount), 2) AS avg_amount,
          ROUND(APPROX_QUANTILES(amount, 100)[OFFSET(50)], 2) AS median_amount,
          ROUND(APPROX_QUANTILES(amount, 100)[OFFSET(90)], 2) AS p90_amount,
          ROUND(APPROX_QUANTILES(amount, 100)[OFFSET(95)], 2) AS p95_amount,
          ROUND(APPROX_QUANTILES(amount, 100)[OFFSET(99)], 2) AS p99_amount,
          ROUND(MAX(amount), 2) AS max_amount
        FROM `{FULL_TABLE_ID}`
        """
    )[0]

    validations = {
        "row_count_matches_expected": row_count == EXPECTED_ROWS,
        "schema_column_count_is_11": len(schema_columns) == 11,
        "fraud_count_matches_expected": fraud_count == EXPECTED_FRAUD_COUNT,
        "flagged_count_matches_expected": flagged_count == EXPECTED_FLAGGED_COUNT,
    }

    lines = []
    lines.append("BIGQUERY RAW TABLE VALIDATION")
    lines.append("=" * 80)
    lines.append("Project: FinTech Fraud Risk Operations Intelligence Platform")
    lines.append(f"BigQuery project ID: {PROJECT_ID}")
    lines.append(f"Dataset: {DATASET_ID}")
    lines.append(f"Location: {LOCATION}")
    lines.append(f"Raw table: {TABLE_ID}")
    lines.append(f"Fully qualified table: {FULL_TABLE_ID}")
    lines.append(f"Source CSV: {RAW_CSV_PATH.relative_to(PROJECT_ROOT)}")
    lines.append(f"Source CSV size MB: {file_size_mb:.2f}")
    lines.append("")
    lines.append("Table validation:")
    lines.append(f"- BigQuery row count: {row_count:,}")
    lines.append(f"- Expected row count: {EXPECTED_ROWS:,}")
    lines.append(f"- Schema column count: {len(schema_columns)}")
    lines.append(f"- Fraud count: {fraud_count:,}")
    lines.append(f"- Expected fraud count: {EXPECTED_FRAUD_COUNT:,}")
    lines.append(f"- Flagged fraud count: {flagged_count:,}")
    lines.append(f"- Expected flagged fraud count: {EXPECTED_FLAGGED_COUNT:,}")
    lines.append("")
    lines.append("Schema columns:")
    for col in schema_columns:
        lines.append(f"- {col}")
    lines.append("")
    lines.append("Fraud distribution:")
    for row in fraud_dist_rows:
        lines.append(
            f"- isFraud={row['isFraud']}: "
            f"{row['transaction_count']:,} ({row['pct_of_transactions']:.4f}%)"
        )
    lines.append("")
    lines.append("Fraud by transaction type:")
    for row in type_rows:
        lines.append(
            f"- {row['type']}: transactions={row['transaction_count']:,}, "
            f"fraud={row['fraud_count']:,}, "
            f"fraud_rate_pct={row['fraud_rate_pct']:.4f}, "
            f"total_amount={row['total_amount']:,.2f}"
        )
    lines.append("")
    lines.append("Amount summary:")
    for key in amount_summary.keys():
        value = amount_summary[key]
        if isinstance(value, float):
            lines.append(f"- {key}: {value:,.2f}")
        else:
            lines.append(f"- {key}: {value:,}")
    lines.append("")
    lines.append("Validation checks:")
    for key, passed in validations.items():
        lines.append(f"- {key}: {'PASS' if passed else 'FAIL'}")
    lines.append("")
    all_passed = all(validations.values())
    lines.append(f"Overall validation status: {'PASS' if all_passed else 'FAIL'}")
    lines.append(f"Safe to proceed to Step 4 SQL EDA and monitoring views: {'yes' if all_passed else 'no'}")

    report_text = "\n".join(lines)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(report_text)
    print("")
    print(f"Saved report: {REPORT_PATH.relative_to(PROJECT_ROOT)}")

    if not all_passed:
        raise ValueError("BigQuery raw table validation failed. Review before proceeding.")

if __name__ == "__main__":
    main()

"""
Python data quality audit and modeling base preparation for PaySim dataset.
Validates raw data, creates derived features, saves interim Parquet,
and writes audit and profile reports.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PARQUET_OUT = INTERIM_DIR / "paysim_modeling_base.parquet"
REPORT_DIR = PROJECT_ROOT / "reports" / "sql_outputs"
AUDIT_REPORT = REPORT_DIR / "python_data_quality_audit.txt"
PROFILE_CSV = REPORT_DIR / "modeling_base_profile.csv"

EXPECTED_ROWS = 6_362_620
EXPECTED_FRAUD = 8_213
EXPECTED_FLAGGED = 16
EXPECTED_COLS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg",
    "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest",
    "isFraud", "isFlaggedFraud",
]
REQUIRED_DERIVED = [
    "amount_log1p", "is_transfer_or_cashout", "origin_balance_drained",
    "origin_balance_delta", "destination_balance_delta",
    "origin_balance_error", "destination_balance_error",
    "origin_balance_error_abs", "destination_balance_error_abs",
    "origin_balance_error_flag", "destination_balance_error_flag",
    "amount_to_oldbalance_org_ratio", "amount_to_oldbalance_dest_ratio",
    "zero_oldbalance_org_flag", "zero_oldbalance_dest_flag",
    "high_value_100k_flag", "high_value_500k_flag", "high_value_1m_flag",
    "amount_risk_band", "sql_rule_seed_score", "sql_rule_seed_tier",
    "fraud_label", "existing_rule_flag",
]


def sep(title: str) -> str:
    bar = "=" * 72
    return f"\n{bar}\n  {title}\n{bar}"


def build_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["amount_log1p"] = np.log1p(out["amount"])

    out["is_transfer_or_cashout"] = out["type"].isin(["TRANSFER", "CASH_OUT"]).astype(int)

    out["origin_balance_drained"] = (
        (out["oldbalanceOrg"] > 0) & (out["newbalanceOrig"] == 0)
    ).astype(int)

    out["origin_balance_delta"] = out["oldbalanceOrg"] - out["newbalanceOrig"]
    out["destination_balance_delta"] = out["newbalanceDest"] - out["oldbalanceDest"]

    out["origin_balance_error"] = out["origin_balance_delta"] - out["amount"]
    out["destination_balance_error"] = out["destination_balance_delta"] - out["amount"]

    out["origin_balance_error_abs"] = out["origin_balance_error"].abs()
    out["destination_balance_error_abs"] = out["destination_balance_error"].abs()

    out["origin_balance_error_flag"] = (out["origin_balance_error_abs"] > 0.01).astype(int)
    out["destination_balance_error_flag"] = (out["destination_balance_error_abs"] > 0.01).astype(int)

    out["amount_to_oldbalance_org_ratio"] = np.where(
        out["oldbalanceOrg"] > 0,
        out["amount"] / out["oldbalanceOrg"],
        0.0,
    )
    out["amount_to_oldbalance_dest_ratio"] = np.where(
        out["oldbalanceDest"] > 0,
        out["amount"] / out["oldbalanceDest"],
        0.0,
    )

    out["zero_oldbalance_org_flag"] = (out["oldbalanceOrg"] == 0).astype(int)
    out["zero_oldbalance_dest_flag"] = (out["oldbalanceDest"] == 0).astype(int)

    out["high_value_100k_flag"] = (out["amount"] >= 100_000).astype(int)
    out["high_value_500k_flag"] = (out["amount"] >= 500_000).astype(int)
    out["high_value_1m_flag"] = (out["amount"] >= 1_000_000).astype(int)

    out["amount_risk_band"] = pd.cut(
        out["amount"],
        bins=[0, 10_000, 50_000, 100_000, 500_000, 1_000_000, float("inf")],
        labels=["0_10k", "10k_50k", "50k_100k", "100k_500k", "500k_1m", "1m_plus"],
        right=False,
        include_lowest=True,
    ).astype(str)

    tc_flag = out["is_transfer_or_cashout"]
    drain_flag = out["origin_balance_drained"]
    out["sql_rule_seed_score"] = (
        tc_flag * 40
        + (out["amount"] >= 500_000).astype(int) * 30
        + drain_flag * 20
        + out["isFlaggedFraud"] * 20
        + ((out["amount"] >= 100_000) & (tc_flag == 1)).astype(int) * 10
    )

    out["sql_rule_seed_tier"] = pd.cut(
        out["sql_rule_seed_score"],
        bins=[-1, 39, 59, 79, 120],
        labels=["Low", "Medium", "High", "Critical"],
    ).astype(str)

    out["fraud_label"] = out["isFraud"].astype(int)
    out["existing_rule_flag"] = out["isFlaggedFraud"].astype(int)

    return out


def build_audit_report(df_raw: pd.DataFrame, df_base: pd.DataFrame) -> str:
    lines = []

    lines.append("PYTHON DATA QUALITY AUDIT AND MODELING BASE PREPARATION")
    lines.append("=" * 72)
    lines.append("Project : FinTech Fraud Risk Operations Intelligence Platform")
    lines.append("Step    : 5 — Python data quality audit and modeling base")
    lines.append(f"Input   : {RAW_CSV.relative_to(PROJECT_ROOT)}")
    lines.append(f"Output  : {PARQUET_OUT.relative_to(PROJECT_ROOT)}")
    lines.append(f"Generated : {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # ------------------------------------------------------------------
    lines.append(sep("1. RAW DATA SHAPE"))
    lines.append(f"  Raw rows    : {len(df_raw):,}")
    lines.append(f"  Raw columns : {len(df_raw.columns)}")

    # ------------------------------------------------------------------
    lines.append(sep("2. SCHEMA VALIDATION"))
    missing_cols = [c for c in EXPECTED_COLS if c not in df_raw.columns]
    extra_cols = [c for c in df_raw.columns if c not in EXPECTED_COLS]
    lines.append(f"  Expected columns : {EXPECTED_COLS}")
    lines.append(f"  Actual columns   : {list(df_raw.columns)}")
    lines.append(f"  Missing          : {missing_cols if missing_cols else 'None'}")
    lines.append(f"  Unexpected extras: {extra_cols if extra_cols else 'None'}")
    lines.append(f"  Schema OK        : {'YES' if not missing_cols and not extra_cols else 'NO'}")

    # ------------------------------------------------------------------
    lines.append(sep("3. DATA TYPES"))
    for col in df_raw.columns:
        lines.append(f"  {col:<22} {str(df_raw[col].dtype)}")

    # ------------------------------------------------------------------
    lines.append(sep("4. MISSING VALUES"))
    nulls = df_raw.isnull().sum()
    any_nulls = False
    for col, n in nulls.items():
        flag = "  <-- WARNING" if n > 0 else ""
        lines.append(f"  {col:<22} {n:>8,}{flag}")
        if n > 0:
            any_nulls = True
    lines.append(f"  Null-free : {'YES' if not any_nulls else 'NO'}")

    # ------------------------------------------------------------------
    lines.append(sep("5. DUPLICATE ROWS"))
    dup = int(df_raw.duplicated().sum())
    lines.append(f"  Duplicate rows : {dup:,}")
    lines.append(f"  Duplicates OK  : {'YES' if dup == 0 else 'NO'}")

    # ------------------------------------------------------------------
    lines.append(sep("6. FRAUD LABEL DISTRIBUTION"))
    total = len(df_raw)
    fraud_n = int(df_raw["isFraud"].sum())
    legit_n = total - fraud_n
    lines.append(f"  Legit (0)  : {legit_n:>10,}  ({legit_n/total*100:.4f}%)")
    lines.append(f"  Fraud (1)  : {fraud_n:>10,}  ({fraud_n/total*100:.4f}%)")
    lines.append(f"  Fraud rate : {fraud_n/total*100:.4f}%")
    lines.append(f"  Expected fraud count : {EXPECTED_FRAUD:,}")
    lines.append(f"  Match      : {'YES' if fraud_n == EXPECTED_FRAUD else 'NO'}")

    # ------------------------------------------------------------------
    lines.append(sep("7. EXISTING RULE (isFlaggedFraud) DISTRIBUTION"))
    flagged_n = int(df_raw["isFlaggedFraud"].sum())
    lines.append(f"  Not flagged (0) : {total - flagged_n:>10,}")
    lines.append(f"  Flagged     (1) : {flagged_n:>10,}")
    lines.append(f"  Expected flagged: {EXPECTED_FLAGGED:,}")
    lines.append(f"  Match           : {'YES' if flagged_n == EXPECTED_FLAGGED else 'NO'}")

    # ------------------------------------------------------------------
    lines.append(sep("8. EXISTING RULE CONFUSION MATRIX"))
    tp = int(((df_raw["isFraud"] == 1) & (df_raw["isFlaggedFraud"] == 1)).sum())
    fp = int(((df_raw["isFraud"] == 0) & (df_raw["isFlaggedFraud"] == 1)).sum())
    tn = int(((df_raw["isFraud"] == 0) & (df_raw["isFlaggedFraud"] == 0)).sum())
    fn = int(((df_raw["isFraud"] == 1) & (df_raw["isFlaggedFraud"] == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    missed_amt = float(df_raw.loc[(df_raw["isFraud"] == 1) & (df_raw["isFlaggedFraud"] == 0), "amount"].sum())
    lines.append(f"  True positives  : {tp:>10,}  (fraud AND flagged)")
    lines.append(f"  False positives : {fp:>10,}  (legit AND flagged)")
    lines.append(f"  True negatives  : {tn:>10,}  (legit AND not flagged)")
    lines.append(f"  False negatives : {fn:>10,}  (fraud AND not flagged)")
    lines.append(f"  Precision       : {precision*100:.4f}%")
    lines.append(f"  Recall          : {recall*100:.4f}%")
    lines.append(f"  Missed fraud txns  : {fn:,}")
    lines.append(f"  Missed fraud amount: ${missed_amt:,.2f}")
    lines.append(f"  Rule critique: {recall*100:.2f}% recall — existing rule misses {fn:,} fraud")
    lines.append(f"  transactions. Strong justification for ML-based detection.")

    # ------------------------------------------------------------------
    lines.append(sep("9. TRANSACTION TYPE DISTRIBUTION"))
    type_dist = df_raw["type"].value_counts()
    for t, cnt in type_dist.items():
        lines.append(f"  {t:<12} : {cnt:>10,}  ({cnt/total*100:.2f}%)")

    # ------------------------------------------------------------------
    lines.append(sep("10. FRAUD BY TRANSACTION TYPE"))
    type_fraud = (
        df_raw.groupby("type")["isFraud"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "fraud_count", "count": "total_count"})
    )
    type_fraud["fraud_rate_pct"] = type_fraud["fraud_count"] / type_fraud["total_count"] * 100
    for t, row in type_fraud.iterrows():
        lines.append(
            f"  {t:<12} : fraud={int(row['fraud_count']):>6,} / total={int(row['total_count']):>9,}"
            f"  rate={row['fraud_rate_pct']:.4f}%"
        )

    # ------------------------------------------------------------------
    lines.append(sep("11. AMOUNT STATISTICS — ALL TRANSACTIONS"))
    desc_all = df_raw["amount"].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    for k, v in desc_all.items():
        lines.append(f"  {k:<8} : {v:>20,.2f}")

    # ------------------------------------------------------------------
    lines.append(sep("12. AMOUNT STATISTICS — FRAUD ONLY"))
    desc_fraud = df_raw.loc[df_raw["isFraud"] == 1, "amount"].describe(
        percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    )
    for k, v in desc_fraud.items():
        lines.append(f"  {k:<8} : {v:>20,.2f}")

    # ------------------------------------------------------------------
    lines.append(sep("13. HIGH-VALUE TRANSACTION COUNTS"))
    hv_100k = int((df_raw["amount"] >= 100_000).sum())
    hv_500k = int((df_raw["amount"] >= 500_000).sum())
    hv_1m = int((df_raw["amount"] >= 1_000_000).sum())
    fraud_hv_100k = int(((df_raw["amount"] >= 100_000) & (df_raw["isFraud"] == 1)).sum())
    fraud_hv_500k = int(((df_raw["amount"] >= 500_000) & (df_raw["isFraud"] == 1)).sum())
    fraud_hv_1m = int(((df_raw["amount"] >= 1_000_000) & (df_raw["isFraud"] == 1)).sum())
    lines.append(f"  >= 100K : {hv_100k:>8,} total  {fraud_hv_100k:>6,} fraud  ({fraud_hv_100k/max(hv_100k,1)*100:.2f}% of band)")
    lines.append(f"  >= 500K : {hv_500k:>8,} total  {fraud_hv_500k:>6,} fraud  ({fraud_hv_500k/max(hv_500k,1)*100:.2f}% of band)")
    lines.append(f"  >= 1M   : {hv_1m:>8,} total  {fraud_hv_1m:>6,} fraud  ({fraud_hv_1m/max(hv_1m,1)*100:.2f}% of band)")

    # ------------------------------------------------------------------
    lines.append(sep("14. BALANCE DRAIN SUMMARY"))
    drained = int(((df_raw["oldbalanceOrg"] > 0) & (df_raw["newbalanceOrig"] == 0)).sum())
    fraud_drained = int(
        ((df_raw["oldbalanceOrg"] > 0) & (df_raw["newbalanceOrig"] == 0) & (df_raw["isFraud"] == 1)).sum()
    )
    lines.append(f"  Origin account drained to 0          : {drained:>10,}")
    lines.append(f"  Fraud in drained subset               : {fraud_drained:>10,}  ({fraud_drained/max(drained,1)*100:.2f}%)")
    zero_orig = int((df_raw["oldbalanceOrg"] == 0).sum())
    zero_dest = int((df_raw["oldbalanceDest"] == 0).sum())
    lines.append(f"  Transactions with zero old orig bal   : {zero_orig:>10,}")
    lines.append(f"  Transactions with zero old dest bal   : {zero_dest:>10,}")

    # ------------------------------------------------------------------
    lines.append(sep("15. BALANCE ERROR COUNTS (derived columns)"))
    orig_err = int(df_base["origin_balance_error_flag"].sum())
    dest_err = int(df_base["destination_balance_error_flag"].sum())
    orig_err_fraud = int((df_base["origin_balance_error_flag"] * df_base["fraud_label"]).sum())
    dest_err_fraud = int((df_base["destination_balance_error_flag"] * df_base["fraud_label"]).sum())
    lines.append(f"  Origin balance error flag = 1        : {orig_err:>10,}  ({orig_err_fraud:,} fraud)")
    lines.append(f"  Destination balance error flag = 1   : {dest_err:>10,}  ({dest_err_fraud:,} fraud)")

    # ------------------------------------------------------------------
    lines.append(sep("16. SQL RULE SEED SCORE DISTRIBUTION (derived)"))
    tier_dist = df_base["sql_rule_seed_tier"].value_counts().sort_index()
    for tier, cnt in tier_dist.items():
        fraud_in_tier = int(df_base.loc[df_base["sql_rule_seed_tier"] == tier, "fraud_label"].sum())
        lines.append(f"  {tier:<10} : {cnt:>9,}  fraud={fraud_in_tier:>6,}  ({fraud_in_tier/max(cnt,1)*100:.2f}%)")

    # ------------------------------------------------------------------
    lines.append(sep("17. MODELING BASE SUMMARY"))
    lines.append(f"  Modeling base rows    : {len(df_base):,}")
    lines.append(f"  Modeling base columns : {len(df_base.columns)}")
    missing_derived = [c for c in REQUIRED_DERIVED if c not in df_base.columns]
    lines.append(f"  Missing derived cols  : {missing_derived if missing_derived else 'None'}")
    null_check = df_base[REQUIRED_DERIVED].isnull().sum()
    bad = null_check[null_check > 0]
    lines.append(f"  Nulls in derived cols : {'None' if bad.empty else bad.to_dict()}")
    lines.append(f"  Parquet output        : {PARQUET_OUT.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    lines.append(sep("18. DATA LEAKAGE WARNING"))
    lines.append("  Do NOT use isFraud or isFlaggedFraud as model features.")
    lines.append("  isFraud is the label — use fraud_label column instead.")
    lines.append("  isFlaggedFraud is for rule baseline/comparison only.")
    lines.append("  Use existing_rule_flag for rule-vs-ML comparison where appropriate.")
    lines.append("  Drop isFraud, isFlaggedFraud from feature matrix before training.")

    # ------------------------------------------------------------------
    lines.append(sep("19. REQUIRED DERIVED COLUMNS VALIDATION"))
    for col in REQUIRED_DERIVED:
        status = "PASS" if col in df_base.columns else "FAIL"
        lines.append(f"  [{status}] {col}")

    # ------------------------------------------------------------------
    lines.append(sep("20. VALIDATION STATUS"))
    checks = {
        "Row count matches expected (6,362,620)": len(df_raw) == EXPECTED_ROWS,
        "Column count matches expected (11)": len(df_raw.columns) == 11,
        "Fraud count matches expected (8,213)": fraud_n == EXPECTED_FRAUD,
        "Flagged count matches expected (16)": flagged_n == EXPECTED_FLAGGED,
        "No null values in raw": not any_nulls,
        "No duplicate rows in raw": dup == 0,
        "All required derived columns created": not missing_derived,
        "No nulls in required derived columns": bad.empty,
        "Modeling base row count matches raw": len(df_base) == len(df_raw),
    }
    all_pass = all(checks.values())
    for check, passed in checks.items():
        lines.append(f"  [{'PASS' if passed else 'FAIL'}] {check}")
    lines.append(f"\n  Overall status         : {'PASS' if all_pass else 'FAIL — see above'}")
    lines.append(f"  Safe to proceed to Step 6: {'yes' if all_pass else 'no'}")

    return "\n".join(lines) + "\n"


def build_profile_df(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        series = df[col]
        non_null = int(series.notna().sum())
        null_cnt = int(series.isna().sum())
        try:
            uniq = int(series.nunique())
        except Exception:
            uniq = -1
        try:
            samples = str(series.dropna().sample(min(3, non_null), random_state=42).tolist())
        except Exception:
            samples = ""
        rows.append({
            "column_name": col,
            "dtype": str(series.dtype),
            "non_null_count": non_null,
            "null_count": null_cnt,
            "unique_count": uniq,
            "sample_values": samples,
        })
    return pd.DataFrame(rows)


def main() -> None:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not RAW_CSV.exists():
        print(f"ERROR: Raw CSV not found: {RAW_CSV}", file=sys.stderr)
        sys.exit(1)

    # ------------------------------------------------------------------
    # Load raw CSV
    # ------------------------------------------------------------------
    print("Loading raw CSV ...")
    df_raw = pd.read_csv(RAW_CSV)
    print(f"  Loaded: {len(df_raw):,} rows x {len(df_raw.columns)} columns")

    # ------------------------------------------------------------------
    # Basic raw validations
    # ------------------------------------------------------------------
    if len(df_raw) != EXPECTED_ROWS:
        print(f"ERROR: Expected {EXPECTED_ROWS:,} rows, got {len(df_raw):,}", file=sys.stderr)
        sys.exit(1)
    if df_raw["isFraud"].sum() != EXPECTED_FRAUD:
        print(f"ERROR: Expected {EXPECTED_FRAUD} fraud rows, got {df_raw['isFraud'].sum()}", file=sys.stderr)
        sys.exit(1)
    if df_raw["isFlaggedFraud"].sum() != EXPECTED_FLAGGED:
        print(f"ERROR: Expected {EXPECTED_FLAGGED} flagged rows, got {df_raw['isFlaggedFraud'].sum()}", file=sys.stderr)
        sys.exit(1)
    print("  Raw validations passed.")

    # ------------------------------------------------------------------
    # Build derived columns
    # ------------------------------------------------------------------
    print("Building derived columns ...")
    df_base = build_derived_columns(df_raw)
    print(f"  Modeling base: {len(df_base):,} rows x {len(df_base.columns)} columns")

    # Validate derived columns
    missing_derived = [c for c in REQUIRED_DERIVED if c not in df_base.columns]
    if missing_derived:
        print(f"ERROR: Missing derived columns: {missing_derived}", file=sys.stderr)
        sys.exit(1)
    null_check = df_base[REQUIRED_DERIVED].isnull().sum()
    bad_nulls = null_check[null_check > 0]
    if not bad_nulls.empty:
        print(f"ERROR: Nulls in derived columns: {bad_nulls.to_dict()}", file=sys.stderr)
        sys.exit(1)
    print("  Derived column validation passed.")

    # ------------------------------------------------------------------
    # Save Parquet
    # ------------------------------------------------------------------
    print(f"Saving Parquet to {PARQUET_OUT.relative_to(PROJECT_ROOT)} ...")
    df_base.to_parquet(PARQUET_OUT, index=False, engine="pyarrow")
    pq_size_mb = PARQUET_OUT.stat().st_size / 1024 / 1024
    print(f"  Parquet saved: {pq_size_mb:.1f} MB")

    # ------------------------------------------------------------------
    # Build and save audit report
    # ------------------------------------------------------------------
    print("Building audit report ...")
    report_text = build_audit_report(df_raw, df_base)
    AUDIT_REPORT.write_text(report_text, encoding="utf-8")
    print(f"  Audit report saved: {AUDIT_REPORT.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    # Save modeling base profile CSV
    # ------------------------------------------------------------------
    print("Building modeling base profile CSV ...")
    profile_df = build_profile_df(df_base)
    profile_df.to_csv(PROFILE_CSV, index=False)
    print(f"  Profile CSV saved: {PROFILE_CSV.relative_to(PROJECT_ROOT)} ({len(profile_df)} columns profiled)")

    # ------------------------------------------------------------------
    # Print summary
    # ------------------------------------------------------------------
    print()
    print("=" * 72)
    fraud_n = int(df_raw["isFraud"].sum())
    flagged_n = int(df_raw["isFlaggedFraud"].sum())
    tp = int(((df_raw["isFraud"] == 1) & (df_raw["isFlaggedFraud"] == 1)).sum())
    fn = int(((df_raw["isFraud"] == 1) & (df_raw["isFlaggedFraud"] == 0)).sum())
    recall = tp / fraud_n * 100
    missed_amt = float(df_raw.loc[(df_raw["isFraud"] == 1) & (df_raw["isFlaggedFraud"] == 0), "amount"].sum())
    print(f"  Rows loaded          : {len(df_raw):,}")
    print(f"  Fraud transactions   : {fraud_n:,}  ({fraud_n/len(df_raw)*100:.4f}%)")
    print(f"  Flagged by rule      : {flagged_n:,}  (recall={recall:.4f}%)")
    print(f"  Missed fraud         : {fn:,}  (${missed_amt:,.2f})")
    print(f"  Modeling base cols   : {len(df_base.columns)}")
    print(f"  Parquet size         : {pq_size_mb:.1f} MB")
    print("=" * 72)
    print()
    print("STEP 5 Python data quality audit and modeling base preparation completed successfully.")


if __name__ == "__main__":
    main()

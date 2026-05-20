"""
Raw dataset profiler for PaySim Mobile Money Fraud dataset.
Outputs a plain-text report to reports/sql_outputs/raw_dataset_profile.txt.
"""

import os
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "sql_outputs"
REPORT_FILE = REPORT_DIR / "raw_dataset_profile.txt"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Expected schema
# ---------------------------------------------------------------------------
EXPECTED_COLUMNS = [
    "step", "type", "amount", "nameOrig",
    "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest",
    "isFraud", "isFlaggedFraud",
]

FRAUD_LABEL = "isFraud"
FLAGGED_LABEL = "isFlaggedFraud"
AMOUNT_COL = "amount"
TYPE_COL = "type"
STEP_COL = "step"


def section(title: str) -> str:
    bar = "=" * 70
    return f"\n{bar}\n  {title}\n{bar}\n"


def build_report(df: pd.DataFrame) -> str:
    lines = []

    # ------------------------------------------------------------------
    # 1. Header
    # ------------------------------------------------------------------
    lines.append(section("RAW DATASET PROFILE — PaySim Mobile Money Fraud"))
    lines.append(f"  Source file : {RAW_CSV.name}")
    lines.append(f"  Generated   : {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # ------------------------------------------------------------------
    # 2. Shape
    # ------------------------------------------------------------------
    lines.append(section("1. SHAPE"))
    lines.append(f"  Rows    : {len(df):,}")
    lines.append(f"  Columns : {len(df.columns)}")

    # ------------------------------------------------------------------
    # 3. Schema validation
    # ------------------------------------------------------------------
    lines.append(section("2. SCHEMA VALIDATION"))
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra   = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    lines.append(f"  Expected columns  : {EXPECTED_COLUMNS}")
    lines.append(f"  Actual columns    : {list(df.columns)}")
    lines.append(f"  Missing columns   : {missing if missing else 'None'}")
    lines.append(f"  Unexpected extras : {extra if extra else 'None'}")
    lines.append(f"  Schema OK         : {'YES' if not missing and not extra else 'NO — see above'}")

    # ------------------------------------------------------------------
    # 4. Data types
    # ------------------------------------------------------------------
    lines.append(section("3. DATA TYPES"))
    for col in df.columns:
        lines.append(f"  {col:<22} {str(df[col].dtype)}")

    # ------------------------------------------------------------------
    # 5. Null / missing values
    # ------------------------------------------------------------------
    lines.append(section("4. NULL / MISSING VALUES"))
    null_counts = df.isnull().sum()
    any_nulls = False
    for col, cnt in null_counts.items():
        pct = cnt / len(df) * 100
        flag = " <-- WARNING" if cnt > 0 else ""
        lines.append(f"  {col:<22} nulls={cnt:>8,}  ({pct:.4f}%){flag}")
        if cnt > 0:
            any_nulls = True
    lines.append(f"\n  Null-free dataset : {'NO — see warnings above' if any_nulls else 'YES'}")

    # ------------------------------------------------------------------
    # 6. Fraud label distribution
    # ------------------------------------------------------------------
    lines.append(section("5. FRAUD LABEL DISTRIBUTION (isFraud)"))
    fraud_counts = df[FRAUD_LABEL].value_counts().sort_index()
    total = len(df)
    for val, cnt in fraud_counts.items():
        label = "Fraud    " if val == 1 else "Legit    "
        lines.append(f"  {label} (={val}) : {cnt:>10,}  ({cnt/total*100:.4f}%)")
    lines.append(f"\n  Fraud rate : {df[FRAUD_LABEL].mean()*100:.4f}%")

    lines.append(section("6. FLAGGED FRAUD DISTRIBUTION (isFlaggedFraud)"))
    flag_counts = df[FLAGGED_LABEL].value_counts().sort_index()
    for val, cnt in flag_counts.items():
        label = "Flagged  " if val == 1 else "Not flag."
        lines.append(f"  {label} (={val}) : {cnt:>10,}  ({cnt/total*100:.6f}%)")

    # ------------------------------------------------------------------
    # 7. Transaction type breakdown
    # ------------------------------------------------------------------
    lines.append(section("7. TRANSACTION TYPE BREAKDOWN"))
    type_counts = df[TYPE_COL].value_counts()
    for t, cnt in type_counts.items():
        pct = cnt / total * 100
        lines.append(f"  {t:<12} : {cnt:>10,}  ({pct:.2f}%)")

    lines.append(section("8. FRAUD BY TRANSACTION TYPE"))
    fraud_by_type = (
        df.groupby(TYPE_COL)[FRAUD_LABEL]
        .agg(["sum", "count"])
        .rename(columns={"sum": "fraud_txns", "count": "total_txns"})
    )
    fraud_by_type["fraud_rate_%"] = fraud_by_type["fraud_txns"] / fraud_by_type["total_txns"] * 100
    for t, row in fraud_by_type.iterrows():
        lines.append(
            f"  {t:<12} : fraud={int(row['fraud_txns']):>7,} / total={int(row['total_txns']):>9,}"
            f"  rate={row['fraud_rate_%']:.4f}%"
        )

    # ------------------------------------------------------------------
    # 8. Amount statistics
    # ------------------------------------------------------------------
    lines.append(section("9. AMOUNT STATISTICS (all transactions)"))
    desc = df[AMOUNT_COL].describe(percentiles=[0.25, 0.5, 0.75, 0.90, 0.95, 0.99])
    for stat, val in desc.items():
        lines.append(f"  {stat:<8} : {val:>18,.2f}")

    lines.append(section("10. AMOUNT STATISTICS (fraud only)"))
    fraud_df = df[df[FRAUD_LABEL] == 1]
    desc_f = fraud_df[AMOUNT_COL].describe(percentiles=[0.25, 0.5, 0.75, 0.90, 0.95, 0.99])
    for stat, val in desc_f.items():
        lines.append(f"  {stat:<8} : {val:>18,.2f}")

    # ------------------------------------------------------------------
    # 9. Step (time) range
    # ------------------------------------------------------------------
    lines.append(section("11. SIMULATION STEP RANGE (proxy for time)"))
    lines.append(f"  Min step : {df[STEP_COL].min()}")
    lines.append(f"  Max step : {df[STEP_COL].max()}")
    lines.append(f"  Unique steps : {df[STEP_COL].nunique()}")

    # ------------------------------------------------------------------
    # 10. Duplicate rows
    # ------------------------------------------------------------------
    lines.append(section("12. DUPLICATE ROW CHECK"))
    dup_count = df.duplicated().sum()
    lines.append(f"  Duplicate rows : {dup_count:,}")
    lines.append(f"  Duplicates OK  : {'YES' if dup_count == 0 else 'NO — review needed'}")

    # ------------------------------------------------------------------
    # 11. Zero-balance anomaly (common fraud signal)
    # ------------------------------------------------------------------
    lines.append(section("13. ZERO-BALANCE ANOMALY (fraud signal)"))
    # Transactions where orig account drops to exactly 0 but dest also stays 0
    zero_orig = df[(df["newbalanceOrig"] == 0) & (df["oldbalanceOrg"] > 0)]
    zero_both = df[(df["newbalanceOrig"] == 0) & (df["newbalanceDest"] == 0) & (df["amount"] > 0)]
    lines.append(f"  Orig balance drained to 0      : {len(zero_orig):>10,}")
    lines.append(f"  Both balances zero on non-zero : {len(zero_both):>10,}")
    fraud_in_zero_orig = zero_orig[FRAUD_LABEL].sum()
    lines.append(f"  Fraud in drained-to-0 subset   : {fraud_in_zero_orig:>10,}  "
                 f"({fraud_in_zero_orig/max(len(zero_orig),1)*100:.2f}% of that subset)")

    # ------------------------------------------------------------------
    # 12. Summary verdict
    # ------------------------------------------------------------------
    lines.append(section("14. SUMMARY VERDICT"))
    checks = {
        "Schema valid"            : not missing and not extra,
        "No null values"          : not any_nulls,
        "No duplicate rows"       : dup_count == 0,
        "Fraud label present"     : FRAUD_LABEL in df.columns,
        "Row count > 1M"          : len(df) > 1_000_000,
        "Fraud txns > 0"          : df[FRAUD_LABEL].sum() > 0,
    }
    all_pass = all(checks.values())
    for check, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        lines.append(f"  [{status}] {check}")
    lines.append(f"\n  Overall : {'READY FOR NEXT STEP' if all_pass else 'ISSUES FOUND — review above'}")

    return "\n".join(lines) + "\n"


def main():
    if not RAW_CSV.exists():
        print(f"ERROR: Raw CSV not found at {RAW_CSV}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading {RAW_CSV.name} ...")
    df = pd.read_csv(RAW_CSV)
    print(f"  Loaded {len(df):,} rows x {len(df.columns)} columns")

    print("Building profile report ...")
    report = build_report(df)

    REPORT_FILE.write_text(report, encoding="utf-8")
    print(f"  Report written to: {REPORT_FILE}")

    # Also echo to stdout so CI/terminal can capture it
    print(report)


if __name__ == "__main__":
    main()

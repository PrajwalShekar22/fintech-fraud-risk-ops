"""
Leakage-safe feature engineering pipeline for fraud detection model.
Reads modeling base parquet, engineers 41 new features, performs time-based
train/test split, saves processed feature parquet and validation reports.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports" / "sql_outputs"

INPUT_PARQUET = INTERIM_DIR / "paysim_modeling_base.parquet"
OUTPUT_PARQUET = PROCESSED_DIR / "fraud_model_features.parquet"

TRAIN_STEP_QUANTILE = 0.80
EXPECTED_INPUT_ROWS = 6_362_620


# ---------------------------------------------------------------------------
# Leakage controls — these columns MUST NOT appear in baseline feature set
# ---------------------------------------------------------------------------
LABEL_COLS = ["isFraud", "fraud_label"]
RULE_FLAG_COLS = ["isFlaggedFraud", "existing_rule_flag"]
ID_COLS = ["nameOrig", "nameDest"]
RAW_CATEGORICAL_COLS = ["type", "amount_risk_band", "sql_rule_seed_tier"]
SQL_SEED_COLS = ["sql_rule_seed_score"]
BALANCE_ERROR_RAW_COLS = ["origin_balance_error", "destination_balance_error"]
SQL_SEED_TIER_OHE_COLS = [
    "sql_seed_tier_Low",
    "sql_seed_tier_Medium",
    "sql_seed_tier_High",
    "sql_seed_tier_Critical",
]
ACCOUNT_AGGREGATE_COLS = [
    "orig_txn_count", "orig_total_amount", "orig_avg_amount",
    "orig_max_amount", "orig_unique_dest_count",
    "dest_txn_count", "dest_total_amount", "dest_avg_amount",
    "dest_max_amount", "dest_unique_orig_count",
]
SPLIT_COLS = ["split", "split_reason"]

ALL_EXCLUDED = (
    LABEL_COLS
    + RULE_FLAG_COLS
    + ID_COLS
    + RAW_CATEGORICAL_COLS
    + SQL_SEED_COLS
    + BALANCE_ERROR_RAW_COLS
    + SQL_SEED_TIER_OHE_COLS
    + ACCOUNT_AGGREGATE_COLS
    + SPLIT_COLS
)


def sep(title: str) -> str:
    return f"\n{'=' * 72}\n  {title}\n{'=' * 72}"


# ---------------------------------------------------------------------------
# B — Time features
# ---------------------------------------------------------------------------
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    max_step = df["step"].max()
    df["step_normalized"] = (df["step"] / max_step).round(6)
    df["step_day"] = df["step"] // 24
    df["step_hour"] = df["step"] % 24
    df["is_late_night_step"] = df["step_hour"].between(0, 5).astype(np.int8)
    df["is_weekend_proxy"] = (df["step_day"] % 7).isin([5, 6]).astype(np.int8)
    return df


# ---------------------------------------------------------------------------
# C — Transaction type one-hot encoding
# ---------------------------------------------------------------------------
TYPE_VALUES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


def add_type_ohe(df: pd.DataFrame) -> pd.DataFrame:
    for t in TYPE_VALUES:
        df[f"type_{t}"] = (df["type"] == t).astype(np.int8)
    return df


# ---------------------------------------------------------------------------
# D — Amount features
# ---------------------------------------------------------------------------
AMOUNT_BANDS = [
    ("0_10k",      lambda df: df["amount_risk_band"] == "0_10k"),
    ("10k_50k",    lambda df: df["amount_risk_band"] == "10k_50k"),
    ("50k_100k",   lambda df: df["amount_risk_band"] == "50k_100k"),
    ("100k_500k",  lambda df: df["amount_risk_band"] == "100k_500k"),
    ("500k_1m",    lambda df: df["amount_risk_band"] == "500k_1m"),
    ("1m_plus",    lambda df: df["amount_risk_band"] == "1m_plus"),
]


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    df["amount_squared_log"] = df["amount_log1p"] ** 2
    for band, cond_fn in AMOUNT_BANDS:
        df[f"amount_band_{band}"] = cond_fn(df).astype(np.int8)
    return df


# ---------------------------------------------------------------------------
# E — Balance ratio caps and log transforms
# ---------------------------------------------------------------------------
RATIO_CAP = 100.0


def add_balance_features(df: pd.DataFrame) -> pd.DataFrame:
    df["amount_to_oldbalance_org_ratio_capped"] = (
        df["amount_to_oldbalance_org_ratio"].clip(0, RATIO_CAP)
    )
    df["amount_to_oldbalance_dest_ratio_capped"] = (
        df["amount_to_oldbalance_dest_ratio"].clip(0, RATIO_CAP)
    )
    df["oldbalanceOrg_log1p"] = np.log1p(df["oldbalanceOrg"])
    df["newbalanceOrig_log1p"] = np.log1p(df["newbalanceOrig"])
    df["oldbalanceDest_log1p"] = np.log1p(df["oldbalanceDest"])
    df["newbalanceDest_log1p"] = np.log1p(df["newbalanceDest"])
    df["origin_balance_delta_abs_log1p"] = np.log1p(df["origin_balance_delta"].abs())
    df["destination_balance_delta_abs_log1p"] = np.log1p(
        df["destination_balance_delta"].abs()
    )
    return df


# ---------------------------------------------------------------------------
# F — SQL seed tier one-hot (created but excluded from baseline)
# ---------------------------------------------------------------------------
SEED_TIERS = ["Low", "Medium", "High", "Critical"]


def add_sql_seed_tier_ohe(df: pd.DataFrame) -> pd.DataFrame:
    for tier in SEED_TIERS:
        df[f"sql_seed_tier_{tier}"] = (df["sql_rule_seed_tier"] == tier).astype(np.int8)
    return df


# ---------------------------------------------------------------------------
# G — Account-level aggregate features (excluded from baseline — data leakage
#     risk when computed on the full dataset before split)
# ---------------------------------------------------------------------------
def add_account_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    orig_agg = (
        df.groupby("nameOrig")
        .agg(
            orig_txn_count=("amount", "count"),
            orig_total_amount=("amount", "sum"),
            orig_avg_amount=("amount", "mean"),
            orig_max_amount=("amount", "max"),
            orig_unique_dest_count=("nameDest", "nunique"),
        )
        .reset_index()
    )
    df = df.merge(orig_agg, on="nameOrig", how="left")

    dest_agg = (
        df.groupby("nameDest")
        .agg(
            dest_txn_count=("amount", "count"),
            dest_total_amount=("amount", "sum"),
            dest_avg_amount=("amount", "mean"),
            dest_max_amount=("amount", "max"),
            dest_unique_orig_count=("nameOrig", "nunique"),
        )
        .reset_index()
    )
    df = df.merge(dest_agg, on="nameDest", how="left")
    return df


# ---------------------------------------------------------------------------
# H — Time-based train/test split
# ---------------------------------------------------------------------------
def add_split_column(df: pd.DataFrame) -> pd.DataFrame:
    step_threshold = int(df["step"].quantile(TRAIN_STEP_QUANTILE))
    df["split"] = np.where(df["step"] <= step_threshold, "train", "test")
    df["split_reason"] = "time_based_step_split"
    return df, step_threshold


# ---------------------------------------------------------------------------
# Feature list definitions
# ---------------------------------------------------------------------------
BASELINE_FEATURES = [
    # Time (6)
    "step", "step_normalized", "step_day", "step_hour",
    "is_late_night_step", "is_weekend_proxy",
    # Type one-hot (5)
    "type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER",
    # Type derived (1)
    "is_transfer_or_cashout",
    # Amount (12)
    "amount", "amount_log1p", "amount_squared_log",
    "high_value_100k_flag", "high_value_500k_flag", "high_value_1m_flag",
    "amount_band_0_10k", "amount_band_10k_50k", "amount_band_50k_100k",
    "amount_band_100k_500k", "amount_band_500k_1m", "amount_band_1m_plus",
    # Balance (23)
    "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
    "origin_balance_delta", "destination_balance_delta",
    "origin_balance_drained",
    "origin_balance_error_abs", "destination_balance_error_abs",
    "origin_balance_error_flag", "destination_balance_error_flag",
    "zero_oldbalance_org_flag", "zero_oldbalance_dest_flag",
    "amount_to_oldbalance_org_ratio", "amount_to_oldbalance_dest_ratio",
    "amount_to_oldbalance_org_ratio_capped", "amount_to_oldbalance_dest_ratio_capped",
    "oldbalanceOrg_log1p", "newbalanceOrig_log1p",
    "oldbalanceDest_log1p", "newbalanceDest_log1p",
    "origin_balance_delta_abs_log1p", "destination_balance_delta_abs_log1p",
]


def build_feature_metadata(df: pd.DataFrame, baseline: list, excluded: list) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        if col in baseline:
            role = "feature_baseline"
        elif col in excluded:
            role = "excluded"
        elif col in LABEL_COLS:
            role = "label"
        elif col in RULE_FLAG_COLS:
            role = "rule_flag"
        elif col in SPLIT_COLS:
            role = "split_marker"
        elif col in ID_COLS:
            role = "identifier"
        else:
            role = "other"

        null_count = int(df[col].isna().sum())
        dtype = str(df[col].dtype)
        rows.append({
            "column": col,
            "dtype": dtype,
            "role": role,
            "null_count": null_count,
            "null_pct": round(null_count / len(df) * 100, 4),
        })
    return pd.DataFrame(rows)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load modeling base
    # ------------------------------------------------------------------
    print(sep("LOADING MODELING BASE"))
    if not INPUT_PARQUET.exists():
        print(f"  ERROR: input not found: {INPUT_PARQUET}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_parquet(INPUT_PARQUET, engine="pyarrow")
    print(f"  Loaded  : {INPUT_PARQUET.name}")
    print(f"  Shape   : {df.shape[0]:,} rows × {df.shape[1]} columns")
    if df.shape[0] != EXPECTED_INPUT_ROWS:
        print(
            f"  ERROR: row count mismatch. Expected {EXPECTED_INPUT_ROWS:,}, "
            f"got {df.shape[0]:,}",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"  Row count check: PASS ({df.shape[0]:,})")

    # ------------------------------------------------------------------
    # 2. Engineer features
    # ------------------------------------------------------------------
    print(sep("ENGINEERING FEATURES"))

    cols_before = set(df.columns)

    print("  B: time features ...", end=" ", flush=True)
    df = add_time_features(df)
    print("OK")

    print("  C: transaction type one-hot ...", end=" ", flush=True)
    df = add_type_ohe(df)
    print("OK")

    print("  D: amount features ...", end=" ", flush=True)
    df = add_amount_features(df)
    print("OK")

    print("  E: balance ratio caps and log transforms ...", end=" ", flush=True)
    df = add_balance_features(df)
    print("OK")

    print("  F: SQL seed tier one-hot (excluded from baseline) ...", end=" ", flush=True)
    df = add_sql_seed_tier_ohe(df)
    print("OK")

    print("  G: account-level aggregates (excluded from baseline) ...", end=" ", flush=True)
    df = add_account_aggregates(df)
    print("OK")

    print("  H: time-based train/test split ...", end=" ", flush=True)
    df, step_threshold = add_split_column(df)
    print("OK")

    new_cols = [c for c in df.columns if c not in cols_before]
    print(f"\n  New columns added : {len(new_cols)}")
    print(f"  Total columns     : {df.shape[1]}")

    # ------------------------------------------------------------------
    # 3. Validate baseline features all exist
    # ------------------------------------------------------------------
    print(sep("VALIDATING BASELINE FEATURES"))
    missing = [f for f in BASELINE_FEATURES if f not in df.columns]
    if missing:
        print(f"  ERROR: missing baseline features: {missing}", file=sys.stderr)
        sys.exit(1)
    print(f"  All {len(BASELINE_FEATURES)} baseline features present: PASS")

    # Validate no labels leaked into baseline
    for col in LABEL_COLS + RULE_FLAG_COLS:
        if col in BASELINE_FEATURES:
            print(f"  ERROR: leakage detected — {col} in baseline features!", file=sys.stderr)
            sys.exit(1)
    print("  Leakage check (labels/rule flags not in baseline): PASS")

    # ------------------------------------------------------------------
    # 4. Train/test split summary
    # ------------------------------------------------------------------
    print(sep("TRAIN/TEST SPLIT SUMMARY"))
    split_counts = df["split"].value_counts()
    train_fraud = df.loc[df["split"] == "train", "fraud_label"].sum()
    test_fraud = df.loc[df["split"] == "test", "fraud_label"].sum()
    train_rows = split_counts.get("train", 0)
    test_rows = split_counts.get("test", 0)

    print(f"  Step threshold (80th pct) : step <= {step_threshold}")
    print(f"  Train rows : {train_rows:,}  ({train_rows/len(df)*100:.1f}%)")
    print(f"  Test rows  : {test_rows:,}  ({test_rows/len(df)*100:.1f}%)")
    print(f"  Train fraud: {train_fraud:,}  ({train_fraud/train_rows*100:.4f}% of train)")
    print(f"  Test fraud : {test_fraud:,}  ({test_fraud/test_rows*100:.4f}% of test)")

    split_df = pd.DataFrame([
        {
            "split": "train",
            "rows": int(train_rows),
            "rows_pct": round(train_rows / len(df) * 100, 4),
            "fraud_count": int(train_fraud),
            "fraud_rate_pct": round(train_fraud / train_rows * 100, 4),
            "step_min": int(df.loc[df["split"] == "train", "step"].min()),
            "step_max": int(df.loc[df["split"] == "train", "step"].max()),
            "step_threshold": step_threshold,
            "split_method": "time_based_step_quantile_80",
        },
        {
            "split": "test",
            "rows": int(test_rows),
            "rows_pct": round(test_rows / len(df) * 100, 4),
            "fraud_count": int(test_fraud),
            "fraud_rate_pct": round(test_fraud / test_rows * 100, 4),
            "step_min": int(df.loc[df["split"] == "test", "step"].min()),
            "step_max": int(df.loc[df["split"] == "test", "step"].max()),
            "step_threshold": step_threshold,
            "split_method": "time_based_step_quantile_80",
        },
    ])
    split_csv = REPORT_DIR / "train_test_split_summary.csv"
    split_df.to_csv(split_csv, index=False)
    print(f"\n  Saved: {split_csv.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    # 5. Feature metadata
    # ------------------------------------------------------------------
    print(sep("GENERATING FEATURE METADATA"))
    meta_df = build_feature_metadata(df, BASELINE_FEATURES, ALL_EXCLUDED)
    meta_csv = REPORT_DIR / "feature_metadata.csv"
    meta_df.to_csv(meta_csv, index=False)
    print(f"  Saved: {meta_csv.relative_to(PROJECT_ROOT)}")

    role_summary = meta_df["role"].value_counts().to_dict()
    for role, count in sorted(role_summary.items()):
        print(f"    {role:<22}: {count}")

    # ------------------------------------------------------------------
    # 6. Baseline feature list text file
    # ------------------------------------------------------------------
    baseline_txt = REPORT_DIR / "feature_list_model_baseline.txt"
    baseline_txt.write_text(
        "BASELINE FEATURE LIST — fraud_model_features.parquet\n"
        + "=" * 72 + "\n"
        + f"Total baseline features: {len(BASELINE_FEATURES)}\n\n"
        + "\n".join(f"  {i+1:02d}. {f}" for i, f in enumerate(BASELINE_FEATURES))
        + "\n",
        encoding="utf-8",
    )
    print(f"\n  Saved: {baseline_txt.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    # 7. Excluded feature list text file
    # ------------------------------------------------------------------
    excluded_txt = REPORT_DIR / "feature_list_excluded.txt"
    excluded_reasons = {
        **{c: "label — target variable" for c in LABEL_COLS},
        **{c: "rule_flag — existing heuristic rule output" for c in RULE_FLAG_COLS},
        **{c: "identifier — high-cardinality account ID" for c in ID_COLS},
        **{c: "raw_categorical — encoded into OHE columns above" for c in RAW_CATEGORICAL_COLS},
        **{c: "sql_seed — rule-based risk score, proxies label" for c in SQL_SEED_COLS},
        **{c: "raw_balance_error — used to derive _abs/_flag variants" for c in BALANCE_ERROR_RAW_COLS},
        **{c: "sql_seed_ohe — rule-derived tier, excluded to prevent signal leakage" for c in SQL_SEED_TIER_OHE_COLS},
        **{c: "account_aggregate — global stat computed pre-split, risk of leakage" for c in ACCOUNT_AGGREGATE_COLS},
        **{c: "split_marker — administrative column" for c in SPLIT_COLS},
    }
    excluded_lines = [
        "EXCLUDED FEATURE LIST — fraud_model_features.parquet",
        "=" * 72,
        f"Total excluded columns: {len(ALL_EXCLUDED)}",
        "",
    ]
    for col in ALL_EXCLUDED:
        reason = excluded_reasons.get(col, "other")
        excluded_lines.append(f"  {col:<45}  # {reason}")
    excluded_txt.write_text("\n".join(excluded_lines) + "\n", encoding="utf-8")
    print(f"  Saved: {excluded_txt.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    # 8. Save processed parquet
    # ------------------------------------------------------------------
    print(sep("SAVING PROCESSED FEATURE PARQUET"))
    print(f"  Writing {OUTPUT_PARQUET.name} ...", end=" ", flush=True)
    df.to_parquet(OUTPUT_PARQUET, engine="pyarrow", index=False)
    size_mb = OUTPUT_PARQUET.stat().st_size / 1024 / 1024
    print(f"OK ({size_mb:.1f} MB)")
    print(f"  Path: {OUTPUT_PARQUET.relative_to(PROJECT_ROOT)}")
    print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # ------------------------------------------------------------------
    # 9. Validation checks on output
    # ------------------------------------------------------------------
    print(sep("OUTPUT VALIDATION"))
    checks_passed = 0
    checks_total = 0

    def check(label: str, passed: bool) -> None:
        nonlocal checks_passed, checks_total
        checks_total += 1
        status = "PASS" if passed else "FAIL"
        if passed:
            checks_passed += 1
        print(f"  [{status}] {label}")
        if not passed:
            print(f"         ERROR: check failed — {label}", file=sys.stderr)

    check("Row count preserved", df.shape[0] == EXPECTED_INPUT_ROWS)
    check("fraud_label column present", "fraud_label" in df.columns)
    check("isFraud NOT in baseline features", "isFraud" not in BASELINE_FEATURES)
    check("isFlaggedFraud NOT in baseline features", "isFlaggedFraud" not in BASELINE_FEATURES)
    check("nameOrig NOT in baseline features", "nameOrig" not in BASELINE_FEATURES)
    check("split column present", "split" in df.columns)
    check("train/test split coverage", df["split"].isin(["train", "test"]).all())
    check(
        "train rows > test rows",
        split_counts.get("train", 0) > split_counts.get("test", 0),
    )
    check("all baseline features in output", len(missing) == 0)
    check(
        "no nulls in baseline features",
        df[BASELINE_FEATURES].isna().sum().sum() == 0,
    )
    check(
        "amount_squared_log is non-negative",
        (df["amount_squared_log"] >= 0).all(),
    )
    check(
        "ratio_capped features within [0, 100]",
        (df["amount_to_oldbalance_org_ratio_capped"].between(0, RATIO_CAP).all()
         and df["amount_to_oldbalance_dest_ratio_capped"].between(0, RATIO_CAP).all()),
    )
    check(
        "log1p features are non-negative",
        all(
            (df[c] >= 0).all()
            for c in [
                "oldbalanceOrg_log1p", "newbalanceOrig_log1p",
                "oldbalanceDest_log1p", "newbalanceDest_log1p",
                "origin_balance_delta_abs_log1p", "destination_balance_delta_abs_log1p",
            ]
        ),
    )
    check(
        "type OHE columns sum to 1 per row",
        (df[[f"type_{t}" for t in TYPE_VALUES]].sum(axis=1) == 1).all(),
    )
    check(
        "amount band OHE columns sum to 1 per row",
        (df[[f"amount_band_{b}" for b, _ in AMOUNT_BANDS]].sum(axis=1) == 1).all(),
    )

    print(f"\n  Checks passed: {checks_passed} / {checks_total}")
    overall = "PASS" if checks_passed == checks_total else "FAIL"
    print(f"  Overall validation: {overall}")

    # ------------------------------------------------------------------
    # 10. Write feature engineering report
    # ------------------------------------------------------------------
    print(sep("WRITING FEATURE ENGINEERING REPORT"))

    feature_fraud_corr = {}
    for col in BASELINE_FEATURES:
        try:
            corr = df[col].astype(float).corr(df["fraud_label"].astype(float))
            feature_fraud_corr[col] = round(corr, 6)
        except Exception:
            feature_fraud_corr[col] = None

    top_corr = sorted(
        [(k, v) for k, v in feature_fraud_corr.items() if v is not None],
        key=lambda x: abs(x[1]),
        reverse=True,
    )[:15]

    report_lines = [
        "FEATURE ENGINEERING REPORT — Step 6",
        "=" * 72,
        "Project: FinTech Fraud Risk Operations Intelligence Platform",
        "",
        "INPUT",
        "-" * 40,
        f"  Source           : {INPUT_PARQUET.name}",
        f"  Rows             : {EXPECTED_INPUT_ROWS:,}",
        f"  Columns (in)     : {len(cols_before)}",
        "",
        "OUTPUT",
        "-" * 40,
        f"  Destination      : {OUTPUT_PARQUET.name}",
        f"  Size             : {size_mb:.1f} MB",
        f"  Columns (out)    : {df.shape[1]}",
        f"  New columns added: {len(new_cols)}",
        "",
        "NEW COLUMNS ADDED (41)",
        "-" * 40,
    ]
    groups = {
        "B — Time features (6)": [
            "step_normalized", "step_day", "step_hour",
            "is_late_night_step", "is_weekend_proxy",
        ],
        "C — Type one-hot (5)": [f"type_{t}" for t in TYPE_VALUES],
        "D — Amount features (7)": [
            "amount_squared_log",
            "amount_band_0_10k", "amount_band_10k_50k", "amount_band_50k_100k",
            "amount_band_100k_500k", "amount_band_500k_1m", "amount_band_1m_plus",
        ],
        "E — Balance features (8)": [
            "amount_to_oldbalance_org_ratio_capped",
            "amount_to_oldbalance_dest_ratio_capped",
            "oldbalanceOrg_log1p", "newbalanceOrig_log1p",
            "oldbalanceDest_log1p", "newbalanceDest_log1p",
            "origin_balance_delta_abs_log1p", "destination_balance_delta_abs_log1p",
        ],
        "F — SQL seed tier OHE (4, excluded)": SQL_SEED_TIER_OHE_COLS,
        "G — Account aggregates (10, excluded)": ACCOUNT_AGGREGATE_COLS,
        "H — Split markers (2, excluded)": SPLIT_COLS,
    }
    for group_name, cols in groups.items():
        report_lines.append(f"\n  {group_name}")
        for c in cols:
            report_lines.append(f"    - {c}")

    report_lines += [
        "",
        "BASELINE FEATURE SET",
        "-" * 40,
        f"  Count: {len(BASELINE_FEATURES)}",
        "  Groups:",
        "    Time          : 6 features  (step, step_normalized, step_day, step_hour, late_night, weekend_proxy)",
        "    Type OHE      : 5 features  (CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER)",
        "    Type derived  : 1 feature   (is_transfer_or_cashout)",
        "    Amount        : 12 features (amount, log, squared_log, 3 HV flags, 6 band OHE)",
        "    Balance       : 23 features (raw, delta, drain, errors, ratios, logs)",
        "",
        "EXCLUDED COLUMNS",
        "-" * 40,
        f"  Count: {len(ALL_EXCLUDED)}",
        "  Labels           : " + ", ".join(LABEL_COLS),
        "  Rule flags       : " + ", ".join(RULE_FLAG_COLS),
        "  Identifiers      : " + ", ".join(ID_COLS),
        "  Raw categoricals : " + ", ".join(RAW_CATEGORICAL_COLS),
        "  SQL seed score   : " + ", ".join(SQL_SEED_COLS),
        "  Balance error raw: " + ", ".join(BALANCE_ERROR_RAW_COLS),
        "  SQL seed OHE     : " + ", ".join(SQL_SEED_TIER_OHE_COLS),
        "  Account aggs     : " + ", ".join(ACCOUNT_AGGREGATE_COLS),
        "  Split markers    : " + ", ".join(SPLIT_COLS),
        "",
        "TRAIN/TEST SPLIT",
        "-" * 40,
        f"  Method           : time-based step split (step <= {step_threshold} = train)",
        f"  Step threshold   : {step_threshold}  (80th percentile of step)",
        f"  Train rows       : {train_rows:,}  ({train_rows/len(df)*100:.1f}%)",
        f"  Test rows        : {test_rows:,}  ({test_rows/len(df)*100:.1f}%)",
        f"  Train fraud      : {train_fraud:,}  ({train_fraud/train_rows*100:.4f}% of train)",
        f"  Test fraud       : {test_fraud:,}  ({test_fraud/test_rows*100:.4f}% of test)",
        f"  Imbalance ratio  : {int(train_rows - train_fraud):,} non-fraud : {int(train_fraud):,} fraud",
        f"  scale_pos_weight : ~{int((train_rows - train_fraud) / max(train_fraud, 1))}",
        "",
        "TOP 15 FEATURES BY PEARSON CORRELATION WITH FRAUD LABEL",
        "-" * 40,
    ]
    for rank, (col, corr) in enumerate(top_corr, 1):
        report_lines.append(f"  {rank:02d}. {col:<45}  r = {corr:+.6f}")

    report_lines += [
        "",
        "LEAKAGE CONTROLS",
        "-" * 40,
        "  - isFraud and fraud_label excluded from baseline features",
        "  - isFlaggedFraud and existing_rule_flag excluded from baseline features",
        "  - nameOrig and nameDest (raw account IDs) excluded",
        "  - sql_rule_seed_score excluded (proxies rule flag)",
        "  - sql_rule_seed_tier and OHE columns excluded (rule-derived)",
        "  - Account aggregates computed on full dataset — excluded pending",
        "    proper fold-safe re-computation in Step 7 pipeline",
        "",
        "VALIDATION",
        "-" * 40,
        f"  Checks passed    : {checks_passed} / {checks_total}",
        f"  Overall status   : {overall}",
        "",
        f"Safe to proceed to Step 7 (model training): {'yes' if overall == 'PASS' else 'no'}",
    ]

    report_text = "\n".join(report_lines)
    report_path = REPORT_DIR / "feature_engineering_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"  Saved: {report_path.relative_to(PROJECT_ROOT)}")
    print()
    print(report_text)
    print()
    print("Step 6 complete.")


if __name__ == "__main__":
    main()

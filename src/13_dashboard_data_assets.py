"""
Dashboard-ready data asset generation for the fraud operations dashboard.
Creates lightweight CSV summaries from model outputs and test split predictions.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT  = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR    = PROJECT_ROOT / "models"
REPORT_DIR    = PROJECT_ROOT / "reports" / "sql_outputs"
ASSETS_DIR    = PROJECT_ROOT / "reports" / "dashboard_assets"

INPUT_PARQUET  = PROCESSED_DIR / "fraud_model_features.parquet"
FEATURE_LIST   = REPORT_DIR / "conservative_feature_list.txt"
MODEL_PATH     = MODELS_DIR / "sgd_logistic_conservative.joblib"
THRESHOLD_OPS  = REPORT_DIR / "threshold_operating_points.csv"
COST_SIM       = REPORT_DIR / "threshold_cost_simulation.csv"
GLOBAL_IMP     = REPORT_DIR / "model_explainability_global_importance.csv"
PERM_IMP       = REPORT_DIR / "model_explainability_permutation_importance.csv"
SEG_FILE       = REPORT_DIR / "model_explainability_threshold_segments.csv"
SAMPLE_CASES   = REPORT_DIR / "model_explainability_sample_cases.csv"
CAL_COMP       = REPORT_DIR / "calibration_model_comparison.csv"
RULE_METRICS   = REPORT_DIR / "rule_baseline_metrics.csv"
RULE_TRADEOFF  = REPORT_DIR / "rule_review_volume_tradeoff.csv"

OPERATING_THRESHOLD  = 0.610
EXPECTED_ROWS        = 6_362_620
EXPECTED_TEST_ROWS   = 1_248_736
EXPECTED_TEST_FRAUD  = 4_250
EXPECTED_FEATURES    = 30

REVIEW_COST_PER_CASE      = 5.0
FP_FRICTION_COST_PER_CASE = 1.0

FORBIDDEN_EXACT = {
    "isFraud", "fraud_label", "isFlaggedFraud", "existing_rule_flag",
    "nameOrig", "nameDest",
    "newbalanceOrig", "newbalanceDest",
    "origin_balance_delta", "destination_balance_delta",
    "origin_balance_drained", "origin_balance_error_abs",
    "destination_balance_error_abs", "origin_balance_error_flag",
    "destination_balance_error_flag",
    "amount_to_oldbalance_org_ratio", "amount_to_oldbalance_dest_ratio",
    "amount_to_oldbalance_org_ratio_capped", "amount_to_oldbalance_dest_ratio_capped",
    "newbalanceOrig_log1p", "newbalanceDest_log1p",
    "origin_balance_delta_abs_log1p", "destination_balance_delta_abs_log1p",
    "sql_rule_seed_score", "sql_rule_seed_tier",
}

SCORE_BANDS = [
    ("0.00_0.10", 0.00, 0.10),
    ("0.10_0.30", 0.10, 0.30),
    ("0.30_0.50", 0.30, 0.50),
    ("0.50_0.61", 0.50, 0.61),
    ("0.61_0.80", 0.61, 0.80),
    ("0.80_0.95", 0.80, 0.95),
    ("0.95_1.00", 0.95, 1.01),
]


def sep(title: str) -> None:
    print(f"\n{'='*72}\n  {title}\n{'='*72}")


def _assign_risk_tier(score: float) -> str:
    if score >= 0.95:
        return "Critical"
    if score >= 0.80:
        return "High"
    if score >= OPERATING_THRESHOLD:
        return "Medium"
    if score >= 0.30:
        return "Watch"
    return "Low"


def _top_risk_reason(row: pd.Series) -> str:
    t     = str(row.get("type", "")).upper()
    amt   = float(row.get("amount", 0))
    orig  = float(row.get("oldbalanceOrg", 0))
    dest  = float(row.get("oldbalanceDest", 0))
    score = float(row.get("risk_score", 0))
    if t == "TRANSFER" and score >= 0.80:
        return "Transfer risk pattern"
    if t == "CASH_OUT" and score >= 0.80:
        return "Cash-out risk pattern"
    if t == "TRANSFER":
        return "Transfer risk pattern"
    if t == "CASH_OUT":
        return "Cash-out risk pattern"
    if amt > 5_000_000:
        return "High-value transaction"
    if amt > 1_000_000:
        return "High-value transaction"
    if orig > 500_000 and score >= 0.50:
        return "Origin balance risk signal"
    if dest > 500_000 and score >= 0.50:
        return "Destination balance risk signal"
    if t == "PAYMENT":
        return "Payment risk signal"
    if t in ("CASH_IN", "DEBIT"):
        return "Low-risk non-review transaction"
    return "Other model risk signal"


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    # ── A. Validate features ────────────────────────────────────────────────
    sep("VALIDATING CONSERVATIVE FEATURE SET")
    features = [
        ln.strip()
        for ln in FEATURE_LIST.read_text().splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(features) == EXPECTED_FEATURES, (
        f"Expected {EXPECTED_FEATURES} features, got {len(features)}"
    )
    bad_exact   = sorted(set(features) & FORBIDDEN_EXACT)
    bad_prefix  = [f for f in features if f.startswith(("sql_seed_tier_", "orig_", "dest_"))]
    assert not bad_exact,  f"Forbidden exact features present: {bad_exact}"
    assert not bad_prefix, f"Forbidden prefix features present: {bad_prefix}"
    print(f"  Conservative features : {len(features)} — PASS")

    # ── B. Load data ────────────────────────────────────────────────────────
    sep("LOADING DATA")
    df = pd.read_parquet(INPUT_PARQUET)
    print(f"  Loaded : {len(df):,} rows × {df.shape[1]} cols")
    assert len(df) == EXPECTED_ROWS, f"Row count mismatch: {len(df)}"

    train_df = df[df["split"] == "train"].copy()
    test_df  = df[df["split"] == "test"].copy()
    assert len(test_df)                == EXPECTED_TEST_ROWS,  f"Test rows: {len(test_df)}"
    assert int(test_df["fraud_label"].sum()) == EXPECTED_TEST_FRAUD, "Test fraud count mismatch"
    print(f"  Train rows : {len(train_df):,}  |  Test rows : {len(test_df):,}  fraud={EXPECTED_TEST_FRAUD:,}")

    X_test = test_df[features]
    y_test = test_df["fraud_label"].astype(int)

    # ── C. Load model and score ─────────────────────────────────────────────
    sep("LOADING MODEL AND GENERATING RISK SCORES")
    model = joblib.load(MODEL_PATH)
    risk_scores = model.predict_proba(X_test)[:, 1]
    review_flags = (risk_scores >= OPERATING_THRESHOLD).astype(int)

    test_df = test_df.copy()
    test_df["risk_score"]  = risk_scores
    test_df["review_flag"] = review_flags
    print(f"  Model loaded: {MODEL_PATH.name}")

    # ── D. Compute core operating-point stats ───────────────────────────────
    reviewed      = test_df[test_df["review_flag"] == 1]
    not_reviewed  = test_df[test_df["review_flag"] == 0]
    tp = int((reviewed["fraud_label"] == 1).sum())
    fp = int((reviewed["fraud_label"] == 0).sum())
    fn = int((not_reviewed["fraud_label"] == 1).sum())
    tn = int((not_reviewed["fraud_label"] == 0).sum())
    review_count   = int(review_flags.sum())
    review_rate    = review_count / EXPECTED_TEST_ROWS * 100
    precision      = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0.0
    recall         = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0.0
    f1             = (2 * precision * recall / (precision + recall) / 100
                      if (precision + recall) > 0 else 0.0)
    fraud_caught_amt = float(reviewed[reviewed["fraud_label"] == 1]["amount"].sum())
    fraud_missed_amt = float(not_reviewed[not_reviewed["fraud_label"] == 1]["amount"].sum())
    total_fraud_amt  = fraud_caught_amt + fraud_missed_amt
    fraud_amount_recall = fraud_caught_amt / total_fraud_amt * 100 if total_fraud_amt > 0 else 0.0
    op_cost   = review_count * REVIEW_COST_PER_CASE + fp * FP_FRICTION_COST_PER_CASE
    net_saves = fraud_caught_amt * 1.0 - op_cost

    print(f"  Review count : {review_count:,}  ({review_rate:.2f}%)")
    print(f"  Precision    : {precision:.2f}%")
    print(f"  Recall       : {recall:.2f}%")
    print(f"  Fraud caught : ${fraud_caught_amt:,.0f}")

    # ── 1. executive_kpis.csv ───────────────────────────────────────────────
    sep("1. executive_kpis.csv")
    total_fraud = int(df["fraud_label"].sum())
    kpi = pd.DataFrame([{
        "dataset_name"             : "PaySim Synthetic Mobile Money",
        "dataset_type"             : "synthetic PaySim mobile-money fraud dataset",
        "total_transactions"       : len(df),
        "test_transactions"        : EXPECTED_TEST_ROWS,
        "total_fraud_transactions" : total_fraud,
        "test_fraud_transactions"  : EXPECTED_TEST_FRAUD,
        "overall_fraud_rate_pct"   : round(total_fraud / len(df) * 100, 4),
        "test_fraud_rate_pct"      : round(EXPECTED_TEST_FRAUD / EXPECTED_TEST_ROWS * 100, 4),
        "candidate_model"          : "sgd_logistic_conservative",
        "feature_set"              : "pre_transaction_conservative",
        "operating_threshold"      : OPERATING_THRESHOLD,
        "review_count"             : review_count,
        "review_rate_pct"          : round(review_rate, 4),
        "precision_pct"            : round(precision, 4),
        "recall_pct"               : round(recall, 4),
        "f1_raw"                   : round(f1, 6),
        "fraud_caught_amount"      : round(fraud_caught_amt, 2),
        "fraud_missed_amount"      : round(fraud_missed_amt, 2),
        "fraud_amount_recall_pct"  : round(fraud_amount_recall, 4),
        "estimated_operational_cost" : round(op_cost, 2),
        "estimated_net_savings"    : round(net_saves, 2),
        "score_label"              : "fraud risk score",
        "dashboard_warning"        : (
            "Synthetic dataset only — not real bank data. "
            "Cost simulation uses simplified assumptions. "
            "Results are for portfolio/research demonstration only."
        ),
    }])
    kpi.to_csv(ASSETS_DIR / "executive_kpis.csv", index=False)
    print(f"  Rows: {len(kpi)} — Saved")

    # ── 2. model_operating_point.csv ────────────────────────────────────────
    sep("2. model_operating_point.csv")
    ops = pd.read_csv(THRESHOLD_OPS)

    def _ops_row(op_name: str, model_or_rule: str, notes: str) -> dict:
        r = ops[ops["operating_point_name"] == op_name].iloc[0]
        return {
            "operating_point"   : op_name,
            "model_or_rule"     : model_or_rule,
            "threshold"         : float(r["threshold"]),
            "review_count"      : int(r["review_count"]),
            "review_rate_pct"   : round(float(r["review_rate_pct"]), 4),
            "precision_pct"     : round(float(r["precision_pct"]), 4),
            "recall_pct"        : round(float(r["recall_pct"]), 4),
            "f1_raw"            : round(float(r["f1_raw"]), 6),
            "fraud_caught_amount" : round(float(r["fraud_caught_amount"]), 2),
            "fraud_missed_amount" : round(float(r["fraud_missed_amount"]), 2),
            "net_savings"       : round(float(r["net_savings"]), 2),
            "notes"             : notes,
        }

    rule_df = pd.read_csv(RULE_METRICS)
    test_rules = rule_df[rule_df["split"] == "test"]

    def _rule_row(rule_name: str, op_name: str, notes: str) -> dict:
        r = test_rules[test_rules["rule_name"] == rule_name].iloc[0]
        return {
            "operating_point"   : op_name,
            "model_or_rule"     : "rule_baseline",
            "threshold"         : None,
            "review_count"      : int(r["review_count"]),
            "review_rate_pct"   : round(float(r["review_rate_pct"]), 4),
            "precision_pct"     : round(float(r["precision_pct"]), 4),
            "recall_pct"        : round(float(r["recall_pct"]), 4),
            "f1_raw"            : round(float(r["f1_score"]), 6),
            "fraud_caught_amount" : round(float(r["fraud_caught_amount"]), 2),
            "fraud_missed_amount" : round(float(r["fraud_missed_amount"]), 2),
            "net_savings"       : None,
            "notes"             : notes,
        }

    op_rows = [
        _ops_row("max_recall_under_5pct_review", "sgd_logistic_conservative",
                 "Recommended operational threshold: highest recall within 5% review budget"),
        _ops_row("max_net_savings", "sgd_logistic_conservative",
                 "Maximum net savings (exceeds 5% review budget)"),
        _ops_row("max_f1", "sgd_logistic_conservative",
                 "Threshold maximising F1"),
        _ops_row("default_threshold_0_50", "sgd_logistic_conservative",
                 "Default 0.50 classification threshold"),
        _rule_row("existing_rule_flag", "existing_rule_baseline",
                  "Legacy rule-based flag (isFlaggedFraud equivalent)"),
        _rule_row("sql_score_ge_80", "sql_seed_rule_baseline",
                  "SQL rule-seed tier: critical (score >= 80)"),
    ]
    op_df = pd.DataFrame(op_rows)
    op_df.to_csv(ASSETS_DIR / "model_operating_point.csv", index=False)
    print(f"  Rows: {len(op_df)} — Saved")

    # ── 3. risk_score_distribution.csv ─────────────────────────────────────
    sep("3. risk_score_distribution.csv")
    band_rows = []
    for band_name, lo, hi in SCORE_BANDS:
        mask = (risk_scores >= lo) & (risk_scores < hi)
        band_df = test_df[mask]
        row_count  = int(mask.sum())
        fraud_cnt  = int(band_df["fraud_label"].sum())
        fraud_rate = fraud_cnt / row_count * 100 if row_count > 0 else 0.0
        avg_amount = float(band_df["amount"].mean()) if row_count > 0 else 0.0
        fraud_amt  = float(band_df[band_df["fraud_label"] == 1]["amount"].sum())
        band_rows.append({
            "score_band"           : band_name,
            "row_count"            : row_count,
            "row_pct"              : round(row_count / EXPECTED_TEST_ROWS * 100, 4),
            "fraud_count"          : fraud_cnt,
            "fraud_rate_pct"       : round(fraud_rate, 4),
            "avg_amount"           : round(avg_amount, 2),
            "fraud_amount"         : round(fraud_amt, 2),
            "review_flag_at_0_610" : 1 if lo >= OPERATING_THRESHOLD else 0,
        })
    rsd = pd.DataFrame(band_rows)
    rsd.to_csv(ASSETS_DIR / "risk_score_distribution.csv", index=False)
    print(f"  Rows: {len(rsd)} — Saved")

    # ── 4. threshold_tradeoff_curve.csv ────────────────────────────────────
    sep("4. threshold_tradeoff_curve.csv")
    sim = pd.read_csv(COST_SIM)
    keep_cols = [
        "threshold", "review_count", "review_rate_pct", "precision_pct",
        "recall_pct", "f1_raw", "fraud_caught_amount", "fraud_missed_amount",
        "fraud_amount_recall_pct", "total_operational_cost", "net_savings",
    ]
    ttc = sim[keep_cols].copy()
    ttc.to_csv(ASSETS_DIR / "threshold_tradeoff_curve.csv", index=False)
    print(f"  Rows: {len(ttc)} — Saved")

    # ── 5. review_queue_summary.csv ────────────────────────────────────────
    sep("5. review_queue_summary.csv")
    def _queue_row(sub_df: pd.DataFrame, status: str, notes: str) -> dict:
        n = len(sub_df)
        fraud_n = int(sub_df["fraud_label"].sum())
        return {
            "review_status"              : status,
            "row_count"                  : n,
            "row_pct"                    : round(n / EXPECTED_TEST_ROWS * 100, 4),
            "fraud_count"                : fraud_n,
            "fraud_rate_pct"             : round(fraud_n / n * 100, 4) if n > 0 else 0.0,
            "avg_risk_score"             : round(float(sub_df["risk_score"].mean()), 6),
            "avg_amount"                 : round(float(sub_df["amount"].mean()), 2),
            "fraud_amount"               : round(float(sub_df[sub_df["fraud_label"]==1]["amount"].sum()), 2),
            "precision_or_negative_rate" : round(fraud_n / n * 100, 4) if n > 0 else 0.0,
            "notes"                      : notes,
        }

    queue_rows = [
        _queue_row(reviewed,     "reviewed_at_threshold_0_610",
                   f"Flagged for analyst review at threshold {OPERATING_THRESHOLD}"),
        _queue_row(not_reviewed, "not_reviewed_at_threshold_0_610",
                   f"Below review threshold {OPERATING_THRESHOLD} — cleared by model"),
    ]
    queue_df = pd.DataFrame(queue_rows)
    queue_df.to_csv(ASSETS_DIR / "review_queue_summary.csv", index=False)
    print(f"  Rows: {len(queue_df)} — Saved")

    # ── 6. fraud_capture_summary.csv ───────────────────────────────────────
    sep("6. fraud_capture_summary.csv")
    fcs = pd.DataFrame([{
        "model_name"            : "sgd_logistic_conservative",
        "threshold"             : OPERATING_THRESHOLD,
        "test_fraud_count"      : EXPECTED_TEST_FRAUD,
        "fraud_caught_count"    : tp,
        "fraud_missed_count"    : fn,
        "fraud_recall_pct"      : round(recall, 4),
        "test_fraud_amount"     : round(total_fraud_amt, 2),
        "fraud_caught_amount"   : round(fraud_caught_amt, 2),
        "fraud_missed_amount"   : round(fraud_missed_amt, 2),
        "fraud_amount_recall_pct" : round(fraud_amount_recall, 4),
    }])
    fcs.to_csv(ASSETS_DIR / "fraud_capture_summary.csv", index=False)
    print(f"  Rows: {len(fcs)} — Saved")

    # ── 7. transaction_type_risk_summary.csv ───────────────────────────────
    sep("7. transaction_type_risk_summary.csv")
    type_col = "type"
    if type_col not in test_df.columns:
        type_col = [c for c in test_df.columns if c.lower() == "type"][0]
    type_rows = []
    for txn_type, grp in test_df.groupby(type_col):
        rev_grp    = grp[grp["review_flag"] == 1]
        fraud_grp  = grp[grp["fraud_label"] == 1]
        rev_fraud  = rev_grp[rev_grp["fraud_label"] == 1]
        n          = len(grp)
        fraud_n    = len(fraud_grp)
        rev_n      = len(rev_grp)
        rev_fraud_n = len(rev_fraud)
        rev_prec   = rev_fraud_n / rev_n * 100 if rev_n > 0 else 0.0
        type_rows.append({
            "transaction_type"       : txn_type,
            "transaction_count"      : n,
            "fraud_count"            : fraud_n,
            "fraud_rate_pct"         : round(fraud_n / n * 100, 4) if n > 0 else 0.0,
            "reviewed_count"         : rev_n,
            "review_rate_pct"        : round(rev_n / n * 100, 4) if n > 0 else 0.0,
            "reviewed_fraud_count"   : rev_fraud_n,
            "reviewed_precision_pct" : round(rev_prec, 4),
            "fraud_caught_amount"    : round(float(rev_fraud["amount"].sum()), 2),
            "fraud_missed_amount"    : round(float(
                grp[(grp["review_flag"]==0) & (grp["fraud_label"]==1)]["amount"].sum()), 2),
            "avg_risk_score"         : round(float(grp["risk_score"].mean()), 6),
            "avg_amount"             : round(float(grp["amount"].mean()), 2),
        })
    type_df = pd.DataFrame(type_rows)
    type_df.to_csv(ASSETS_DIR / "transaction_type_risk_summary.csv", index=False)
    print(f"  Rows: {len(type_df)} — Saved")

    # ── 8. feature_importance_top.csv ──────────────────────────────────────
    sep("8. feature_importance_top.csv")
    coef_df = pd.read_csv(GLOBAL_IMP)
    perm_df = pd.read_csv(PERM_IMP)

    def _coef_interpretation(row: pd.Series) -> str:
        d = row.get("direction", "")
        n = row["feature_name"]
        if "increases" in str(d):
            return f"{n} is associated with higher fraud risk"
        if "decreases" in str(d):
            return f"{n} is associated with lower fraud risk"
        return f"Model feature: {n}"

    def _perm_interpretation(row: pd.Series) -> str:
        return (
            f"Removing {row['feature_name']} reduces AP by "
            f"{row['permutation_importance_mean']:.3f} on average"
        )

    top_coef = coef_df.head(15).copy()
    top_coef["source"]           = "coefficient_importance"
    top_coef["importance_value"] = top_coef["abs_coefficient"].round(6)
    top_coef["direction"]        = top_coef.get("direction", "")
    top_coef["interpretation"]   = top_coef.apply(_coef_interpretation, axis=1)
    top_coef = top_coef[["source", "rank", "feature_name",
                          "importance_value", "direction", "interpretation"]]

    top_perm = perm_df.head(15).copy()
    top_perm["source"]           = "permutation_importance"
    top_perm["importance_value"] = top_perm["permutation_importance_mean"].round(6)
    top_perm["direction"]        = ""
    top_perm["interpretation"]   = top_perm.apply(_perm_interpretation, axis=1)
    top_perm = top_perm[["source", "rank", "feature_name",
                          "importance_value", "direction", "interpretation"]]

    feat_df = pd.concat([top_coef, top_perm], ignore_index=True)
    feat_df.to_csv(ASSETS_DIR / "feature_importance_top.csv", index=False)
    print(f"  Rows: {len(feat_df)} — Saved")

    # ── 9. threshold_segment_summary.csv ───────────────────────────────────
    sep("9. threshold_segment_summary.csv")
    seg_df = pd.read_csv(SEG_FILE)
    seg_out = seg_df[[
        "score_band", "row_count", "fraud_count", "fraud_rate_pct",
        "avg_score", "avg_amount", "fraud_amount",
    ]].copy()
    seg_out["dashboard_notes"] = seg_out["score_band"].map({
        "0.00_0.10" : "Very low risk — cleared by model (bulk of transactions)",
        "0.10_0.30" : "Low risk — model sees minimal fraud signal",
        "0.30_0.50" : "Moderate risk — elevated fraud rate, not flagged at 0.610",
        "0.50_0.61" : "Borderline risk — just below review threshold",
        "0.61_0.80" : "Flagged — above threshold, medium fraud density",
        "0.80_0.95" : "High risk — flagged, high fraud density",
        "0.95_1.00" : "Critical risk — flagged, very high fraud density",
    })
    seg_out.to_csv(ASSETS_DIR / "threshold_segment_summary.csv", index=False)
    print(f"  Rows: {len(seg_out)} — Saved")

    # ── 10. investigation_queue_sample.csv ─────────────────────────────────
    sep("10. investigation_queue_sample.csv")
    # Stratified diverse sample: 5 risk tiers × diverse transaction types
    all_cases = test_df.copy()
    all_cases["risk_tier"]       = all_cases["risk_score"].apply(_assign_risk_tier)
    all_cases["top_risk_reason"] = all_cases.apply(_top_risk_reason, axis=1)
    all_cases["dashboard_note"]  = "Synthetic PaySim dataset — portfolio demonstration only."

    TIER_TARGETS = {
        "Critical": 125,
        "High":     125,
        "Medium":   125,
        "Watch":     75,
        "Low":       50,
    }
    TIER_ORDER = ["Critical", "High", "Medium", "Watch", "Low"]
    # Reserve slots in Watch/Low for non-TRANSFER/CASH_OUT diversity
    DIVERSITY_TYPES = ["PAYMENT", "CASH_IN", "DEBIT"]
    DIVERSITY_RESERVE = {"Watch": 20, "Low": 30}  # slots for diverse types

    def _tier_sample(tier_name: str, n: int) -> pd.DataFrame:
        pool = all_cases[all_cases["risk_tier"] == tier_name].copy()
        reserve = DIVERSITY_RESERVE.get(tier_name, 0)
        if reserve > 0 and n > reserve:
            # Split: (n - reserve) from any type, up to reserve from diverse types
            main_n = n - reserve
            main_pool = pool.sort_values(
                ["fraud_label", "risk_score", "amount"],
                ascending=[False, False, False],
            )
            main_chunk = main_pool.head(main_n)
            already_idx = set(main_chunk.index)
            diverse_pool = pool[
                pool["type"].isin(DIVERSITY_TYPES) &
                ~pool.index.isin(already_idx)
            ].sort_values("amount", ascending=False)
            diverse_chunk = diverse_pool.head(reserve)
            return pd.concat([main_chunk, diverse_chunk], ignore_index=False)
        pool = pool.sort_values(
            ["fraud_label", "risk_score", "amount"],
            ascending=[False, False, False],
        )
        return pool.head(n)

    frames = []
    leftover = 0
    for tier in TIER_ORDER:
        target = TIER_TARGETS[tier] + leftover
        chunk  = _tier_sample(tier, target)
        leftover = max(0, target - len(chunk))
        frames.append(chunk)

    # If still short, pull more from Critical
    sampled = pd.concat(frames, ignore_index=True)
    deficit = 500 - len(sampled)
    if deficit > 0:
        already_idx = set(sampled.index)
        extra = all_cases[~all_cases.index.isin(already_idx)]
        extra = extra.sort_values(["fraud_label", "risk_score"], ascending=[False, False])
        sampled = pd.concat([sampled, extra.head(deficit)], ignore_index=True)

    sampled = sampled.head(500).reset_index(drop=True)
    sampled["case_id"] = sampled.index + 1

    inc_cols = [c for c in [
        "case_id", "step", "type", "amount", "risk_score", "review_flag",
        "fraud_label", "oldbalanceOrg", "oldbalanceDest",
        "top_risk_reason", "risk_tier", "dashboard_note",
    ] if c in sampled.columns]
    inv_df = sampled[inc_cols].copy()
    inv_df["risk_score"] = inv_df["risk_score"].round(6)
    inv_df.to_csv(ASSETS_DIR / "investigation_queue_sample.csv", index=False)
    print(f"  Rows: {len(inv_df)} — Saved")
    print(f"  Risk tier distribution:\n{inv_df['risk_tier'].value_counts().to_string()}")
    print(f"  Transaction type distribution:\n{inv_df['type'].value_counts().to_string()}")
    print(f"  Unique risk scores: {inv_df['risk_score'].nunique()}")
    assert len(inv_df) == 500, f"Queue must have 500 rows, got {len(inv_df)}"
    assert "nameOrig" not in inv_df.columns, "nameOrig must not appear in investigation queue"
    assert "nameDest" not in inv_df.columns, "nameDest must not appear in investigation queue"
    assert inv_df["risk_tier"].nunique() >= 3, "Queue must have at least 3 risk tiers"
    assert inv_df["risk_score"].nunique() > 10, "Queue must have more than 10 unique risk scores"

    # ── 11. model_caveats.csv ──────────────────────────────────────────────
    sep("11. model_caveats.csv")
    caveats = pd.DataFrame([
        {
            "caveat_category": "synthetic dataset",
            "caveat_text": (
                "This platform uses the synthetic PaySim mobile-money fraud dataset, "
                "a simulation of real mobile money transactions. It is not real bank or "
                "payment data. All results, metrics, and estimated figures are for "
                "portfolio/research demonstration only."
            ),
        },
        {
            "caveat_category": "risk score vs probability",
            "caveat_text": (
                "Model outputs are fraud risk scores, not calibrated fraud probabilities. "
                "Scores should be used for ranking and prioritising analyst review, "
                "not as direct estimates of fraud likelihood. "
                "Calibrated probabilities are available separately if probability "
                "interpretation is required (see Step 12 calibration audit)."
            ),
        },
        {
            "caveat_category": "cost simulation",
            "caveat_text": (
                "Estimated net savings use simplified cost assumptions: "
                f"${REVIEW_COST_PER_CASE:.0f} per analyst review case, "
                f"${FP_FRICTION_COST_PER_CASE:.0f} per false positive customer friction event. "
                "These are illustrative parameters, not actual business costs."
            ),
        },
        {
            "caveat_category": "conservative feature set",
            "caveat_text": (
                "The candidate model uses a 30-feature conservative pre-transaction "
                "feature set that excludes post-transaction balance fields. This prevents "
                "data leakage but may reduce ranking performance compared to a model "
                "that uses full balance features."
            ),
        },
        {
            "caveat_category": "production validation",
            "caveat_text": (
                "This model has not been validated on real payment transaction data. "
                "Before any production deployment, the model would require retraining, "
                "recalibration, fairness assessment, and regulatory review on real "
                "historical fraud outcomes."
            ),
        },
        {
            "caveat_category": "calibration",
            "caveat_text": (
                "Step 12 calibration audit found that raw model scores are moderately "
                "saturated (59% of test scores near zero, 0.1% near one). "
                "Sigmoid calibration greatly improves probability calibration metrics "
                "(ECE from 0.072 to 0.003) but reduces ranking AP from 0.345 to 0.283. "
                "Raw scores are recommended for threshold-based review queue; "
                "sigmoid-calibrated scores are available for probability display."
            ),
        },
    ])
    caveats.to_csv(ASSETS_DIR / "model_caveats.csv", index=False)
    print(f"  Rows: {len(caveats)} — Saved")

    # ── 12. dashboard_data_dictionary.csv ──────────────────────────────────
    sep("12. dashboard_data_dictionary.csv")
    dd = pd.DataFrame([
        {
            "file_name"       : "executive_kpis.csv",
            "purpose"         : "Single-row summary of top-line performance KPIs for dashboard header cards",
            "grain"           : "One row per model configuration",
            "key_columns"     : "review_rate_pct, recall_pct, precision_pct, fraud_caught_amount, estimated_net_savings",
            "dashboard_usage" : "KPI summary cards; header banner",
            "caveats"         : "Synthetic dataset; simplified cost assumptions",
        },
        {
            "file_name"       : "model_operating_point.csv",
            "purpose"         : "Comparison of candidate model at multiple thresholds vs rule baselines",
            "grain"           : "One row per operating point or rule",
            "key_columns"     : "operating_point, threshold, review_rate_pct, recall_pct, precision_pct, net_savings",
            "dashboard_usage" : "Operating point comparison table; threshold selector",
            "caveats"         : "Net savings uses simplified cost model",
        },
        {
            "file_name"       : "risk_score_distribution.csv",
            "purpose"         : "Distribution of fraud risk scores across test transactions by score band",
            "grain"           : "One row per score band (7 bands)",
            "key_columns"     : "score_band, row_count, fraud_count, fraud_rate_pct, review_flag_at_0_610",
            "dashboard_usage" : "Score distribution histogram; fraud density chart",
            "caveats"         : "Score is a ranking score, not a calibrated probability",
        },
        {
            "file_name"       : "threshold_tradeoff_curve.csv",
            "purpose"         : "Full threshold sweep showing precision/recall/cost tradeoffs",
            "grain"           : "One row per threshold value (103 thresholds)",
            "key_columns"     : "threshold, review_rate_pct, recall_pct, precision_pct, net_savings",
            "dashboard_usage" : "Interactive threshold slider; precision-recall curve",
            "caveats"         : "Evaluated on test split only",
        },
        {
            "file_name"       : "review_queue_summary.csv",
            "purpose"         : "Summary of reviewed vs not-reviewed transactions at operating threshold",
            "grain"           : "One row per review status (2 rows)",
            "key_columns"     : "review_status, row_count, fraud_count, fraud_rate_pct, avg_risk_score",
            "dashboard_usage" : "Review queue summary table; analyst queue volume indicator",
            "caveats"         : "Fixed threshold 0.610",
        },
        {
            "file_name"       : "fraud_capture_summary.csv",
            "purpose"         : "Fraud caught vs missed at operating threshold",
            "grain"           : "One row per model",
            "key_columns"     : "fraud_caught_count, fraud_missed_count, fraud_recall_pct, fraud_caught_amount",
            "dashboard_usage" : "Fraud capture KPI card; risk exposure metric",
            "caveats"         : "Counts are based on synthetic dataset",
        },
        {
            "file_name"       : "transaction_type_risk_summary.csv",
            "purpose"         : "Fraud risk and review volume broken down by transaction type",
            "grain"           : "One row per transaction type",
            "key_columns"     : "transaction_type, fraud_rate_pct, review_rate_pct, reviewed_precision_pct",
            "dashboard_usage" : "Transaction type breakdown chart; risk heatmap",
            "caveats"         : "TRANSFER and CASH_OUT are high-risk types in PaySim",
        },
        {
            "file_name"       : "feature_importance_top.csv",
            "purpose"         : "Top 15 features by coefficient importance and permutation importance",
            "grain"           : "One row per (source, feature) pair (30 rows)",
            "key_columns"     : "source, rank, feature_name, importance_value, direction",
            "dashboard_usage" : "Feature importance bar chart; model explainability panel",
            "caveats"         : "Coefficient importance based on scaled coefficients; permutation on 100K sample",
        },
        {
            "file_name"       : "threshold_segment_summary.csv",
            "purpose"         : "Fraud density and volume statistics by score band segment",
            "grain"           : "One row per score band (7 bands)",
            "key_columns"     : "score_band, fraud_rate_pct, avg_score, fraud_amount",
            "dashboard_usage" : "Score band breakdown table; fraud density heatmap",
            "caveats"         : "Segments match the 7 risk score bands",
        },
        {
            "file_name"       : "investigation_queue_sample.csv",
            "purpose"         : "Sample of top 500 high-risk transactions for analyst review demonstration",
            "grain"           : "One row per transaction (max 500 rows)",
            "key_columns"     : "case_id, type, amount, risk_score, risk_tier, top_risk_reason",
            "dashboard_usage" : "Investigation queue table; case detail panel",
            "caveats"         : "Synthetic data only; no real account IDs; nameOrig/nameDest excluded",
        },
        {
            "file_name"       : "model_caveats.csv",
            "purpose"         : "Key caveats and limitations for dashboard disclaimer panel",
            "grain"           : "One row per caveat category (6 caveats)",
            "key_columns"     : "caveat_category, caveat_text",
            "dashboard_usage" : "Disclaimer/caveats panel at bottom of dashboard",
            "caveats"         : "Always display these caveats when showing model outputs",
        },
        {
            "file_name"       : "dashboard_data_dictionary.csv",
            "purpose"         : "Data dictionary describing all dashboard asset files",
            "grain"           : "One row per dashboard asset file",
            "key_columns"     : "file_name, purpose, grain, key_columns, dashboard_usage",
            "dashboard_usage" : "Help/documentation panel; data lineage reference",
            "caveats"         : "Self-referential — this file documents itself",
        },
    ])
    dd.to_csv(ASSETS_DIR / "dashboard_data_dictionary.csv", index=False)
    print(f"  Rows: {len(dd)} — Saved")

    # ── Final validation ────────────────────────────────────────────────────
    sep("VALIDATION")
    required_assets = [
        "executive_kpis.csv", "model_operating_point.csv",
        "risk_score_distribution.csv", "threshold_tradeoff_curve.csv",
        "review_queue_summary.csv", "fraud_capture_summary.csv",
        "transaction_type_risk_summary.csv", "feature_importance_top.csv",
        "threshold_segment_summary.csv", "investigation_queue_sample.csv",
        "model_caveats.csv", "dashboard_data_dictionary.csv",
    ]
    for fname in required_assets:
        path = ASSETS_DIR / fname
        assert path.exists(), f"MISSING: {fname}"
        chk_df = pd.read_csv(path)
        assert len(chk_df) > 0, f"EMPTY: {fname}"
        print(f"  PASS  {fname}  ({len(chk_df)} rows)")

    kpi_loaded = pd.read_csv(ASSETS_DIR / "executive_kpis.csv")
    assert len(kpi_loaded) == 1, "executive_kpis.csv must have exactly 1 row"
    assert kpi_loaded["score_label"].iloc[0] == "fraud risk score", (
        "score_label must be 'fraud risk score'"
    )
    print("  PASS  score_label = 'fraud risk score'")

    inv_loaded = pd.read_csv(ASSETS_DIR / "investigation_queue_sample.csv")
    assert "nameOrig" not in inv_loaded.columns, "nameOrig must not appear"
    assert "nameDest" not in inv_loaded.columns, "nameDest must not appear"
    print("  PASS  investigation_queue_sample: no nameOrig/nameDest")

    # ── Report ──────────────────────────────────────────────────────────────
    sep("WRITING REPORT")
    report_lines = [
        "DASHBOARD DATA ASSETS REPORT — Step 13",
        "=" * 80,
        "Project  : FinTech Fraud Risk Operations Intelligence Platform",
        "Step     : Dashboard Data Asset Generation",
        "Dataset  : Synthetic PaySim mobile-money fraud dataset (simulation only, not real data)",
        "",
        "CANDIDATE MODEL",
        "-" * 60,
        "  Model name      : sgd_logistic_conservative",
        "  Feature set     : pre_transaction_conservative",
        "  Feature count   : 30",
        f"  Operating threshold : {OPERATING_THRESHOLD}",
        "  Dashboard score label : fraud risk score",
        "",
        "EXECUTIVE KPI SUMMARY",
        "-" * 60,
        f"  Total transactions   : {len(df):,}",
        f"  Test transactions    : {EXPECTED_TEST_ROWS:,}",
        f"  Total fraud          : {total_fraud:,}",
        f"  Test fraud           : {EXPECTED_TEST_FRAUD:,}",
        f"  Overall fraud rate   : {total_fraud/len(df)*100:.4f}%",
        f"  Test fraud rate      : {EXPECTED_TEST_FRAUD/EXPECTED_TEST_ROWS*100:.4f}%",
        "",
        "REVIEW QUEUE SUMMARY (threshold = 0.610)",
        "-" * 60,
        f"  Review count         : {review_count:,}",
        f"  Review rate          : {review_rate:.4f}%",
        f"  Precision            : {precision:.4f}%",
        f"  Recall               : {recall:.4f}%",
        f"  F1 (raw)             : {f1:.6f}",
        "",
        "FRAUD CAPTURE SUMMARY",
        "-" * 60,
        f"  Fraud caught         : {tp:,} / {EXPECTED_TEST_FRAUD:,} ({recall:.2f}% recall)",
        f"  Fraud missed         : {fn:,}",
        f"  Fraud caught amount  : ${fraud_caught_amt:,.0f}",
        f"  Fraud missed amount  : ${fraud_missed_amt:,.0f}",
        f"  Fraud amount recall  : {fraud_amount_recall:.2f}%",
        "",
        "COST SIMULATION (simplified assumptions)",
        "-" * 60,
        f"  Review cost (${REVIEW_COST_PER_CASE:.0f}/case) : ${review_count * REVIEW_COST_PER_CASE:,.0f}",
        f"  FP friction (${FP_FRICTION_COST_PER_CASE:.0f}/case)    : ${fp * FP_FRICTION_COST_PER_CASE:,.0f}",
        f"  Total operational cost: ${op_cost:,.0f}",
        f"  Estimated net savings : ${net_saves:,.0f}",
        "",
        "DASHBOARD ASSETS CREATED",
        "-" * 60,
    ]
    for fname in required_assets:
        p = ASSETS_DIR / fname
        rows = len(pd.read_csv(p))
        report_lines.append(f"  {fname}  ({rows} rows)")

    report_lines += [
        "",
        "KEY CAVEATS",
        "-" * 60,
        "  1. Synthetic PaySim dataset — not real bank or payment data.",
        "  2. Model scores are fraud risk scores, not calibrated fraud probabilities.",
        f"  3. Cost simulation uses ${REVIEW_COST_PER_CASE:.0f}/review and ${FP_FRICTION_COST_PER_CASE:.0f}/FP (illustrative only).",
        "  4. Conservative 30-feature set excludes post-transaction balance fields.",
        "  5. Model not validated on real data — for portfolio/research demonstration only.",
        "  6. Sigmoid calibration available for probability display (Step 12).",
        "",
        "Safe to proceed to Step 14 : yes",
    ]
    report_txt = "\n".join(report_lines)
    (REPORT_DIR / "dashboard_assets_report.txt").write_text(report_txt, encoding="utf-8")
    print(f"  Saved: reports/sql_outputs/dashboard_assets_report.txt")

    print("\nSTEP 13 dashboard data assets completed successfully.")


if __name__ == "__main__":
    main()

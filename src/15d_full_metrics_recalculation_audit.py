"""
Step 15D — Full Metrics Recalculation Audit
Loads source data/model, recalculates all metrics from scratch,
and compares against dashboard asset CSVs.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR    = PROJECT_ROOT / "models"
REPORT_DIR    = PROJECT_ROOT / "reports" / "sql_outputs"
ASSETS_DIR    = PROJECT_ROOT / "reports" / "dashboard_assets"

INPUT_PARQUET = PROCESSED_DIR / "fraud_model_features.parquet"
FEATURE_LIST  = REPORT_DIR / "conservative_feature_list.txt"
MODEL_PATH    = MODELS_DIR / "sgd_logistic_conservative.joblib"

AUDIT_TXT  = REPORT_DIR / "step15d_full_metrics_recalculation_audit.txt"
COMPARE_CSV = REPORT_DIR / "step15d_metrics_comparison.csv"

# ── Project constants ──────────────────────────────────────────────────────
EXPECTED_ROWS         = 6_362_620
EXPECTED_FULL_FRAUD   = 8_213
EXPECTED_TEST_ROWS    = 1_248_736
EXPECTED_TEST_FRAUD   = 4_250
EXPECTED_FEATURES     = 30
OPERATING_THRESHOLD   = 0.610

# Cost formula from src/10_threshold_cost_simulation.py
REVIEW_COST_PER_TXN    = 5.00
FP_FRICTION_COST       = 1.00
FRAUD_CAPTURE_RATE     = 1.00   # 100% of caught fraud amount is treated as prevented

# ── Forbidden features ─────────────────────────────────────────────────────
FORBIDDEN_EXACT = {
    "isFraud", "fraud_label", "isFlaggedFraud", "existing_rule_flag",
    "nameOrig", "nameDest",
    "newbalanceOrig", "newbalanceDest",
    "origin_balance_delta", "destination_balance_delta",
    "origin_balance_drained",
    "origin_balance_error_abs", "destination_balance_error_abs",
    "origin_balance_error_flag", "destination_balance_error_flag",
    "amount_to_oldbalance_org_ratio", "amount_to_oldbalance_dest_ratio",
    "amount_to_oldbalance_org_ratio_capped", "amount_to_oldbalance_dest_ratio_capped",
    "newbalanceOrig_log1p", "newbalanceDest_log1p",
    "origin_balance_delta_abs_log1p", "destination_balance_delta_abs_log1p",
    "sql_rule_seed_score", "sql_rule_seed_tier",
}

lines = []
compare_rows = []
all_pass = True


def info(msg: str) -> None:
    print(msg)
    lines.append(msg)


def sep(title: str) -> None:
    bar = "=" * 72
    info(f"\n{bar}\n  {title}\n{bar}")


def chk_assert(label: str, cond: bool, detail: str = "", fatal: bool = False) -> None:
    global all_pass
    status = "PASS" if cond else "FAIL"
    if not cond:
        all_pass = False
    msg = f"  {status}  {label}"
    if detail:
        msg += f"  [{detail}]"
    info(msg)
    if not cond and fatal:
        AUDIT_TXT.parent.mkdir(parents=True, exist_ok=True)
        AUDIT_TXT.write_text("\n".join(lines), encoding="utf-8")
        print(f"\nFATAL: {label}")
        sys.exit(1)


def cmp(metric: str, recalc, dashboard, source: str,
        tol: float = 0, notes: str = "") -> None:
    global all_pass
    try:
        diff = abs(float(recalc) - float(dashboard))
        passed = diff <= tol
    except Exception:
        passed = str(recalc).strip().lower() == str(dashboard).strip().lower()
        diff = 0
    status = "PASS" if passed else "FAIL"
    if not passed:
        all_pass = False
    info(f"  {status}  {metric}  recalc={recalc}  dashboard={dashboard}"
         f"  diff={diff:.6g}  tol={tol}")
    compare_rows.append({
        "metric_name":              metric,
        "recalculated_value":       recalc,
        "dashboard_or_report_value": dashboard,
        "source_file":              source,
        "tolerance":                tol,
        "status":                   status,
        "notes":                    notes,
    })


# ══════════════════════════════════════════════════════════════════════════════
info("STEP 15D — FULL METRICS RECALCULATION AUDIT")
info("=" * 80)
info("Project  : FinTech Fraud Risk Operations Intelligence Platform")
info("Dataset  : Synthetic PaySim mobile-money fraud dataset")
info("Sources  : data/processed/fraud_model_features.parquet")
info("         : models/sgd_logistic_conservative.joblib")
info("         : reports/sql_outputs/conservative_feature_list.txt")
info("")

# ══════════════════════════════════════════════════════════════════════════════
sep("PART A — FEATURE VALIDATION")

features = [
    ln.strip()
    for ln in FEATURE_LIST.read_text().splitlines()
    if ln.strip() and not ln.strip().startswith("#")
]
chk_assert("Feature list exists", FEATURE_LIST.exists(), fatal=True)
chk_assert(f"Feature count = {EXPECTED_FEATURES}",
           len(features) == EXPECTED_FEATURES, f"got {len(features)}", fatal=True)
bad_exact   = sorted(set(features) & FORBIDDEN_EXACT)
bad_prefix  = [f for f in features if f.startswith(("orig_", "dest_", "sql_seed_tier_"))]
chk_assert("No forbidden exact leakage features",
           not bad_exact, f"found: {bad_exact}" if bad_exact else "")
chk_assert("No forbidden prefix leakage features",
           not bad_prefix, f"found: {bad_prefix}" if bad_prefix else "")
info(f"  Conservative features: {features[:5]} ... (30 total)")

# ══════════════════════════════════════════════════════════════════════════════
sep("PART B — DATASET VALIDATION")

info("  Loading parquet (may take a moment)...")
df = pd.read_parquet(INPUT_PARQUET)
info(f"  Loaded: {len(df):,} rows × {df.shape[1]} cols")

chk_assert(f"Full row count = {EXPECTED_ROWS:,}",
           len(df) == EXPECTED_ROWS, f"got {len(df):,}", fatal=True)
chk_assert(f"Full fraud count = {EXPECTED_FULL_FRAUD:,}",
           int(df["fraud_label"].sum()) == EXPECTED_FULL_FRAUD,
           f"got {int(df['fraud_label'].sum()):,}")

train_df = df[df["split"] == "train"].copy()
test_df  = df[df["split"] == "test"].copy()
chk_assert(f"Test row count = {EXPECTED_TEST_ROWS:,}",
           len(test_df) == EXPECTED_TEST_ROWS, f"got {len(test_df):,}", fatal=True)
chk_assert(f"Test fraud count = {EXPECTED_TEST_FRAUD:,}",
           int(test_df["fraud_label"].sum()) == EXPECTED_TEST_FRAUD,
           f"got {int(test_df['fraud_label'].sum()):,}")

# Feature presence and quality
missing_feats = [f for f in features if f not in df.columns]
chk_assert("All conservative features exist in parquet",
           not missing_feats, f"missing: {missing_feats}" if missing_feats else "")

null_feats = [f for f in features if test_df[f].isnull().any()]
chk_assert("No conservative feature has nulls in test split",
           not null_feats, f"nulls in: {null_feats}" if null_feats else "")

non_numeric = [f for f in features if not pd.api.types.is_numeric_dtype(test_df[f])]
chk_assert("All conservative features are numeric",
           not non_numeric, f"non-numeric: {non_numeric}" if non_numeric else "")

# ══════════════════════════════════════════════════════════════════════════════
sep("PART C — MODEL SCORING")

model = joblib.load(MODEL_PATH)
X_test = test_df[features]
y_test = test_df["fraud_label"].astype(int).values
amounts_test = test_df["amount"].values

info("  Scoring test split with saved model...")
risk_scores = model.predict_proba(X_test)[:, 1]

chk_assert("All risk scores in [0, 1]",
           bool((risk_scores >= 0).all() and (risk_scores <= 1).all()))
info(f"  Score range: min={risk_scores.min():.6f}  max={risk_scores.max():.6f}")
info(f"  Score median: {np.median(risk_scores):.6f}")
info(f"  Scores < 0.001: {(risk_scores < 0.001).sum():,}")
info(f"  Scores > 0.999: {(risk_scores > 0.999).sum():,}")

# ── Model-level metrics ────────────────────────────────────────────────────
ap      = average_precision_score(y_test, risk_scores)
roc     = roc_auc_score(y_test, risk_scores)
brier   = brier_score_loss(y_test, risk_scores)
ll      = log_loss(y_test, risk_scores)

info(f"  Average Precision (AP): {ap:.6f}")
info(f"  ROC-AUC              : {roc:.6f}")
info(f"  Brier Score          : {brier:.6f}")
info(f"  Log Loss             : {ll:.6f}")

# Compare against mlflow metrics if available
mlflow_csv = REPORT_DIR / "mlflow_model_metrics.csv"
if mlflow_csv.exists():
    ml_df = pd.read_csv(mlflow_csv)
    # Look for sgd_logistic_conservative row
    sgd_rows = ml_df[ml_df.apply(
        lambda r: "sgd" in str(r).lower() or "logistic" in str(r).lower(), axis=1)]
    if len(sgd_rows):
        # Prefer test split row; fall back to first row if no split column
        if "split" in ml_df.columns:
            test_rows = sgd_rows[sgd_rows["split"].str.lower() == "test"]
            r = test_rows.iloc[0] if len(test_rows) else sgd_rows.iloc[0]
        else:
            r = sgd_rows.iloc[0]
        ap_col = [c for c in ml_df.columns if "average_precision" in c.lower() or "ap" in c.lower()]
        if ap_col:
            ref_ap = float(r[ap_col[0]])
            cmp("average_precision", round(ap, 4), round(ref_ap, 4),
                "mlflow_model_metrics.csv (test split)", tol=0.0001, notes="vs mlflow run")
        else:
            info(f"  (mlflow_model_metrics.csv: AP column not found, skipping comparison)")
    else:
        info("  (mlflow_model_metrics.csv: SGD row not found, skipping comparison)")
else:
    info("  (mlflow_model_metrics.csv not found — skipping model metric comparison)")

# Compare AP against step12 verification if present
step12 = REPORT_DIR / "step12_deep_verification_report.txt"
if step12.exists():
    s12 = step12.read_text()
    # Try to find AP value in step12 report
    import re
    ap_matches = re.findall(r"AP[^0-9]*([0-9]\.[0-9]{3,6})", s12)
    if ap_matches:
        ref_ap12 = float(ap_matches[0])
        cmp("average_precision_vs_step12", round(ap, 4), round(ref_ap12, 4),
            "step12_deep_verification_report.txt", tol=0.0001,
            notes="vs Step 12 uncalibrated AP")
    else:
        info("  (step12 report: no AP value pattern found, skipping)")

# ══════════════════════════════════════════════════════════════════════════════
sep("PART D — THRESHOLD 0.610 OPERATING METRICS RECALCULATION")

# Use same formula as src/10_threshold_cost_simulation.py
y_pred    = (risk_scores >= OPERATING_THRESHOLD).astype(np.int8)
tp        = int(((y_pred == 1) & (y_test == 1)).sum())
fp        = int(((y_pred == 1) & (y_test == 0)).sum())
tn        = int(((y_pred == 0) & (y_test == 0)).sum())
fn        = int(((y_pred == 0) & (y_test == 1)).sum())
n_review  = tp + fp

review_rate_pct    = n_review / EXPECTED_TEST_ROWS * 100
precision_pct      = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0.0
recall_pct         = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0.0
f1_pct             = (2 * precision_pct * recall_pct
                      / (precision_pct + recall_pct)) if (precision_pct + recall_pct) > 0 else 0.0
f1_raw             = f1_pct / 100

fca  = float(amounts_test[(y_pred == 1) & (y_test == 1)].sum())
fma  = float(amounts_test[(y_pred == 0) & (y_test == 1)].sum())
tfa  = fca + fma
fam_recall_pct = fca / tfa * 100 if tfa > 0 else 0.0

review_cost    = n_review * REVIEW_COST_PER_TXN
fp_cost        = fp * FP_FRICTION_COST
total_ops_cost = review_cost + fp_cost
net_savings    = fca * FRAUD_CAPTURE_RATE - total_ops_cost

info(f"  threshold          : {OPERATING_THRESHOLD}")
info(f"  review_count       : {n_review:,}  (TP={tp:,} + FP={fp:,})")
info(f"  review_rate_pct    : {review_rate_pct:.6f}%")
info(f"  precision_pct      : {precision_pct:.6f}%")
info(f"  recall_pct         : {recall_pct:.6f}%")
info(f"  f1_raw             : {f1_raw:.8f}")
info(f"  fraud_caught_amount: ${fca:,.2f}")
info(f"  fraud_missed_amount: ${fma:,.2f}")
info(f"  test_fraud_amount  : ${tfa:,.2f}")
info(f"  fraud_amount_recall: {fam_recall_pct:.6f}%")
info(f"  total_ops_cost     : ${total_ops_cost:,.2f}")
info(f"  net_savings        : ${net_savings:,.2f}")

# ══════════════════════════════════════════════════════════════════════════════
sep("PART E — DASHBOARD ASSET COMPARISON")

# 1. executive_kpis.csv
kpi = pd.read_csv(ASSETS_DIR / "executive_kpis.csv").iloc[0]
info("\n  --- executive_kpis.csv ---")
cmp("kpi.review_count",     n_review, int(kpi["review_count"]),
    "executive_kpis.csv", tol=0, notes="exact count")
cmp("kpi.review_rate_pct",  round(review_rate_pct, 4),
    round(float(kpi["review_rate_pct"]), 4),
    "executive_kpis.csv", tol=0.01)
cmp("kpi.precision_pct",    round(precision_pct, 4),
    round(float(kpi["precision_pct"]), 4),
    "executive_kpis.csv", tol=0.01)
cmp("kpi.recall_pct",       round(recall_pct, 4),
    round(float(kpi["recall_pct"]), 4),
    "executive_kpis.csv", tol=0.01)
cmp("kpi.fraud_caught_amount", round(fca, 2),
    round(float(kpi["fraud_caught_amount"]), 2),
    "executive_kpis.csv", tol=10000)
cmp("kpi.fraud_missed_amount", round(fma, 2),
    round(float(kpi["fraud_missed_amount"]), 2),
    "executive_kpis.csv", tol=10000)
cmp("kpi.estimated_net_savings", round(net_savings, 2),
    round(float(kpi["estimated_net_savings"]), 2),
    "executive_kpis.csv", tol=10000)

# 2. model_operating_point.csv
ops = pd.read_csv(ASSETS_DIR / "model_operating_point.csv")
rec_ops = ops[ops["operating_point"].str.contains(
    "recall_under_5|recommended", case=False, na=False)]
if len(rec_ops):
    rec_row = rec_ops.iloc[0]
    info("\n  --- model_operating_point.csv (recommended) ---")
    cmp("ops.review_count",   n_review, int(rec_row["review_count"]),
        "model_operating_point.csv", tol=0)
    cmp("ops.recall_pct",     round(recall_pct, 4),
        round(float(rec_row["recall_pct"]), 4),
        "model_operating_point.csv", tol=0.01)
    cmp("ops.precision_pct",  round(precision_pct, 4),
        round(float(rec_row["precision_pct"]), 4),
        "model_operating_point.csv", tol=0.01)
else:
    info("  (model_operating_point.csv: recommended row not found)")

# 3. threshold_tradeoff_curve.csv
ttc = pd.read_csv(ASSETS_DIR / "threshold_tradeoff_curve.csv")
ttc_row = ttc[abs(ttc["threshold"] - OPERATING_THRESHOLD) < 0.0001]
if len(ttc_row):
    t = ttc_row.iloc[0]
    info("\n  --- threshold_tradeoff_curve.csv (threshold=0.610) ---")
    cmp("ttc.review_count",   n_review, int(t["review_count"]),
        "threshold_tradeoff_curve.csv", tol=0)
    cmp("ttc.review_rate_pct", round(review_rate_pct, 4),
        round(float(t["review_rate_pct"]), 4),
        "threshold_tradeoff_curve.csv", tol=0.01)
    cmp("ttc.recall_pct",     round(recall_pct, 4),
        round(float(t["recall_pct"]), 4),
        "threshold_tradeoff_curve.csv", tol=0.01)
    cmp("ttc.precision_pct",  round(precision_pct, 4),
        round(float(t["precision_pct"]), 4),
        "threshold_tradeoff_curve.csv", tol=0.01)
    cmp("ttc.net_savings",    round(net_savings, 2),
        round(float(t["net_savings"]), 2),
        "threshold_tradeoff_curve.csv", tol=10000)
else:
    info("  (threshold_tradeoff_curve.csv: row for 0.610 not found)")

# 4. review_queue_summary.csv
rqs = pd.read_csv(ASSETS_DIR / "review_queue_summary.csv")
rev_row = rqs[rqs["review_status"].str.contains("reviewed_at", case=False, na=False)]
if len(rev_row):
    rr = rev_row.iloc[0]
    info("\n  --- review_queue_summary.csv (reviewed at 0.610) ---")
    cmp("rqs.row_count", n_review, int(rr["row_count"]),
        "review_queue_summary.csv", tol=0)
    cmp("rqs.fraud_count", tp, int(rr["fraud_count"]),
        "review_queue_summary.csv", tol=0)
else:
    info("  (review_queue_summary.csv: reviewed row not found)")

# 5. fraud_capture_summary.csv
fcs = pd.read_csv(ASSETS_DIR / "fraud_capture_summary.csv").iloc[0]
info("\n  --- fraud_capture_summary.csv ---")
cmp("fcs.fraud_caught_count",  tp, int(fcs["fraud_caught_count"]),
    "fraud_capture_summary.csv", tol=0)
cmp("fcs.fraud_missed_count",  fn, int(fcs["fraud_missed_count"]),
    "fraud_capture_summary.csv", tol=0)
cmp("fcs.fraud_recall_pct",    round(recall_pct, 4),
    round(float(fcs["fraud_recall_pct"]), 4),
    "fraud_capture_summary.csv", tol=0.01)
cmp("fcs.fraud_caught_amount", round(fca, 2),
    round(float(fcs["fraud_caught_amount"]), 2),
    "fraud_capture_summary.csv", tol=10000)

# 6. risk_score_distribution.csv — total row_count sum must equal test rows
rsd = pd.read_csv(ASSETS_DIR / "risk_score_distribution.csv")
total_rsd = rsd["row_count"].sum()
info("\n  --- risk_score_distribution.csv ---")
cmp("rsd.total_row_count", EXPECTED_TEST_ROWS, total_rsd,
    "risk_score_distribution.csv", tol=0,
    notes="sum of all bands must equal test rows")

# 7. app.py hardcoded values check
app_src = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
info("\n  --- app.py hardcoded value check ---")
# Only OPERATING_THRESHOLD should be hardcoded; KPIs should come from CSV
hardcoded_61383 = "61383" in app_src
hardcoded_61384 = "61384" in app_src
chk_assert("app.py does NOT hardcode review_count (61383)",
           not hardcoded_61383, "found '61383' in app.py" if hardcoded_61383 else "")
chk_assert("app.py does NOT hardcode review_count (61384)",
           not hardcoded_61384, "found '61384' in app.py" if hardcoded_61384 else "")
chk_assert("app.py hardcodes OPERATING_THRESHOLD = 0.610",
           "0.610" in app_src or "OPERATING_THRESHOLD = 0.610" in app_src)

# ══════════════════════════════════════════════════════════════════════════════
sep("PART F — MISMATCH DIAGNOSIS")

fail_rows = [r for r in compare_rows if r["status"] == "FAIL"]
if fail_rows:
    info(f"\n  {len(fail_rows)} MISMATCH(ES) FOUND:")
    for r in fail_rows:
        info(f"    {r['metric_name']}: recalc={r['recalculated_value']} "
             f"dashboard={r['dashboard_or_report_value']} "
             f"source={r['source_file']}")
    info("")
    info("  DIAGNOSIS:")
    info(f"  True review_count at threshold {OPERATING_THRESHOLD}: {n_review:,}")
    info("  Possible cause: floating-point comparison '>= 0.610' may yield")
    info("  different counts if scores are stored/rounded differently between")
    info("  Step 10 (threshold_tradeoff_curve) and Step 13 (executive_kpis).")
    info("  The recalculated value from fresh model.predict_proba() is authoritative.")
    info(f"  FIX REQUIRED: Align all dashboard assets to review_count = {n_review:,}")
else:
    info("\n  No mismatches found — all dashboard assets match recalculation.")
    info("  No fixes required.")

# ══════════════════════════════════════════════════════════════════════════════
sep("PART G — SUMMARY")

total_cmp = len(compare_rows)
pass_cmp  = sum(1 for r in compare_rows if r["status"] == "PASS")
fail_cmp  = total_cmp - pass_cmp

info(f"  Total comparisons : {total_cmp}")
info(f"  Passed            : {pass_cmp}")
info(f"  Failed            : {fail_cmp}")
info("")
info(f"  Recalculated review_count at threshold 0.610: {n_review:,}")
info(f"  Recalculated recall_pct                     : {recall_pct:.6f}%")
info(f"  Recalculated precision_pct                  : {precision_pct:.6f}%")
info(f"  Recalculated net_savings                    : ${net_savings:,.2f}")
info(f"  Average Precision (AP)                      : {ap:.6f}")
info(f"  ROC-AUC                                     : {roc:.6f}")
info("")
info(f"  OVERALL STATUS: {'PASS' if all_pass else 'FAIL'}")
info(f"  Safe to proceed to screenshot QA: {'yes' if all_pass else 'no — fix mismatches first'}")

# ══════════════════════════════════════════════════════════════════════════════
# Write outputs
compare_df = pd.DataFrame(compare_rows)
compare_df.to_csv(COMPARE_CSV, index=False)
AUDIT_TXT.write_text("\n".join(lines), encoding="utf-8")
print(f"\nAudit report : {AUDIT_TXT.relative_to(PROJECT_ROOT)}")
print(f"Comparison   : {COMPARE_CSV.relative_to(PROJECT_ROOT)}")

if fail_cmp > 0:
    sys.exit(1)

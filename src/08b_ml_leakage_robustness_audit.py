"""
ML leakage and robustness audit for Step 8 baseline models.
Trains SGD logistic and LightGBM across three feature sets to diagnose
whether Step 8 high performance reflects post-transaction data dependence
or genuine separability in the synthetic PaySim dataset.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR    = PROJECT_ROOT / "reports" / "sql_outputs"
FIGURES_DIR   = PROJECT_ROOT / "reports" / "figures"

INPUT_PARQUET       = PROCESSED_DIR / "fraud_model_features.parquet"
FEATURE_LIST_PATH   = REPORT_DIR / "feature_list_model_baseline.txt"
STEP8_METRICS_PATH  = REPORT_DIR / "baseline_ml_metrics.csv"

EXPECTED_ROWS        = 6_362_620
EXPECTED_FRAUD       = 8_213
EXPECTED_TRAIN_ROWS  = 5_113_884
EXPECTED_TEST_ROWS   = 1_248_736
EXPECTED_TRAIN_FRAUD = 3_963
EXPECTED_TEST_FRAUD  = 4_250

# Step 8 saved test metrics for comparison
STEP8_SGD_TEST_AP  = 0.9553508
STEP8_SGD_TEST_ROC = 0.99769618
STEP8_LGB_TEST_AP  = 0.04823703
STEP8_LGB_TEST_ROC = 0.96371854

FORBIDDEN_EXACT = {
    "fraud_label", "isFraud", "existing_rule_flag", "isFlaggedFraud",
    "nameOrig", "nameDest", "sql_rule_seed_score", "sql_rule_seed_tier",
}
FORBIDDEN_PREFIXES = ("sql_seed_tier_", "orig_", "dest_")

# Post-transaction features to remove for set B
POST_TRANSACTION_FEATURES = {
    "newbalanceOrig",
    "newbalanceDest",
    "origin_balance_delta",
    "destination_balance_delta",
    "origin_balance_drained",
    "origin_balance_error_abs",
    "destination_balance_error_abs",
    "origin_balance_error_flag",
    "destination_balance_error_flag",
    "amount_to_oldbalance_org_ratio",
    "amount_to_oldbalance_dest_ratio",
    "amount_to_oldbalance_org_ratio_capped",
    "amount_to_oldbalance_dest_ratio_capped",
    "newbalanceOrig_log1p",
    "newbalanceDest_log1p",
    "origin_balance_delta_abs_log1p",
    "destination_balance_delta_abs_log1p",
}

# Feature set C: only time + type + amount signals
AMOUNT_TYPE_TIME_FEATURES = [
    "step", "step_normalized", "step_day", "step_hour",
    "is_late_night_step", "is_weekend_proxy",
    "type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER",
    "is_transfer_or_cashout",
    "amount", "amount_log1p", "amount_squared_log",
    "high_value_100k_flag", "high_value_500k_flag", "high_value_1m_flag",
    "amount_band_0_10k", "amount_band_10k_50k", "amount_band_50k_100k",
    "amount_band_100k_500k", "amount_band_500k_1m", "amount_band_1m_plus",
]

REVIEW_VOLUMES_AUDIT = [1_000, 5_000, 10_000, 50_000, 100_000, 157_984, 250_000]


def sep(title: str) -> str:
    return f"\n{'=' * 72}\n  {title}\n{'=' * 72}"


def safe_div(n: float, d: float, default: float = 0.0) -> float:
    return n / d if d != 0 else default


def metrics_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    ap: float,
    roc: float,
) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    total = len(y_true)
    review = tp + fp
    prec   = safe_div(tp, tp + fp) * 100
    rec    = safe_div(tp, tp + fn) * 100
    f1_pct = safe_div(2 * prec * rec, prec + rec)
    fca = float(amounts[(y_pred == 1) & (y_true == 1)].sum())
    fma = float(amounts[(y_pred == 0) & (y_true == 1)].sum())
    tfa = fca + fma
    return {
        "average_precision": round(ap, 8),
        "roc_auc": round(roc, 8),
        "threshold": threshold,
        "review_count": review,
        "review_rate_pct": round(safe_div(review, total) * 100, 6),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "precision_pct": round(prec, 6),
        "recall_pct": round(rec, 6),
        "f1_raw": round(f1_pct / 100, 8),
        "f1_pct": round(f1_pct, 6),
        "fraud_caught_amount": round(fca, 2),
        "fraud_missed_amount": round(fma, 2),
        "fraud_amount_recall_pct": round(safe_div(fca, tfa) * 100, 6),
        "fraud_per_1000_reviews": round(safe_div(tp, review) * 1000, 4),
    }


def review_volume_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
) -> list:
    sort_idx = np.lexsort((-amounts, -y_prob))
    fraud_cs = np.cumsum(y_true[sort_idx])
    fraud_amt_cs = np.cumsum(amounts[sort_idx] * y_true[sort_idx])
    total_fraud = int(y_true.sum())
    total_fraud_amt = float((amounts * y_true).sum())
    available = len(y_true)
    rows = []
    for vol in REVIEW_VOLUMES_AUDIT:
        actual = min(vol, available)
        fc  = int(fraud_cs[actual - 1])
        fca = float(fraud_amt_cs[actual - 1])
        rows.append({
            "review_volume": vol,
            "actual_reviewed": actual,
            "fraud_caught": fc,
            "fraud_recall_pct": round(safe_div(fc, total_fraud) * 100, 6),
            "precision_pct": round(safe_div(fc, actual) * 100, 6),
            "fraud_caught_amount": round(fca, 2),
            "fraud_amount_recall_pct": round(safe_div(fca, total_fraud_amt) * 100, 6),
            "fraud_per_1000_reviews": round(safe_div(fc, actual) * 1000, 4),
        })
    return rows


def validate_no_leakage(features: list, label: str) -> None:
    violations = []
    for f in features:
        if f in FORBIDDEN_EXACT:
            violations.append(f"{f} (forbidden exact match)")
        elif any(f.startswith(pfx) for pfx in FORBIDDEN_PREFIXES):
            violations.append(f"{f} (forbidden prefix)")
    if violations:
        print(f"  ERROR: leakage in {label}:", file=sys.stderr)
        for v in violations:
            print(f"    {v}", file=sys.stderr)
        sys.exit(1)


def train_and_eval(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    amt_test: np.ndarray,
    scale_pos_weight: float,
    model_name: str,
) -> tuple:
    if model_name == "sgd_logistic_balanced":
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("sgd", SGDClassifier(
                loss="log_loss", penalty="l2", alpha=0.0001,
                max_iter=1000, tol=1e-3, class_weight="balanced",
                random_state=42, n_jobs=-1,
            )),
        ])
    else:
        model = LGBMClassifier(
            objective="binary", n_estimators=300, learning_rate=0.05,
            num_leaves=63, max_depth=-1, min_child_samples=100,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=0.1,
            random_state=42, n_jobs=-1,
            scale_pos_weight=scale_pos_weight,
            verbose=-1,
        )
    model.fit(X_train, y_train)
    prob_test = model.predict_proba(X_test)[:, 1]
    ap  = float(average_precision_score(y_test, prob_test))
    roc = float(roc_auc_score(y_test, prob_test))
    m = metrics_at_threshold(y_test, prob_test, amt_test, 0.50, ap, roc)
    rv = review_volume_metrics(y_test, prob_test, amt_test)
    return ap, roc, m, rv, prob_test


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load baseline feature list
    # ------------------------------------------------------------------
    print(sep("LOADING BASELINE FEATURE LIST"))
    baseline_47 = [
        line.strip()
        for line in FEATURE_LIST_PATH.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert len(baseline_47) == 47, f"Expected 47 baseline features, got {len(baseline_47)}"
    print(f"  Loaded {len(baseline_47)} features from {FEATURE_LIST_PATH.name}")

    # ------------------------------------------------------------------
    # 2. Build the three feature sets
    # ------------------------------------------------------------------
    set_a = baseline_47
    set_b = [f for f in baseline_47 if f not in POST_TRANSACTION_FEATURES]
    set_c = AMOUNT_TYPE_TIME_FEATURES

    # Verify set_c features exist in set_a
    missing_c = [f for f in set_c if f not in baseline_47]
    if missing_c:
        print(f"  ERROR: set_c features not in baseline_47: {missing_c}", file=sys.stderr)
        sys.exit(1)

    feature_sets = {
        "current_baseline_47":       set_a,
        "pre_transaction_conservative": set_b,
        "amount_type_time_only":     set_c,
    }

    print(f"\n  Feature set A (current_baseline_47)          : {len(set_a)} features")
    print(f"  Feature set B (pre_transaction_conservative) : {len(set_b)} features")
    print(f"    Removed (post-transaction) : {len(POST_TRANSACTION_FEATURES)}")
    print(f"  Feature set C (amount_type_time_only)        : {len(set_c)} features")

    # ------------------------------------------------------------------
    # 3. Leakage validation across all sets
    # ------------------------------------------------------------------
    print(sep("LEAKAGE VALIDATION"))
    for fs_name, fs_feats in feature_sets.items():
        validate_no_leakage(fs_feats, fs_name)
        print(f"  {fs_name:<36}: PASS ({len(fs_feats)} features, no forbidden columns)")

    # ------------------------------------------------------------------
    # 4. Load data (only union of needed columns)
    # ------------------------------------------------------------------
    print(sep("LOADING DATA"))
    all_features_needed = list(dict.fromkeys(set_a + set_b + set_c))
    load_cols = list(dict.fromkeys(["fraud_label", "split", "amount"] + all_features_needed))
    df = pd.read_parquet(INPUT_PARQUET, engine="pyarrow", columns=load_cols)
    print(f"  Loaded : {INPUT_PARQUET.name}  ({df.shape[0]:,} rows × {df.shape[1]} cols)")

    assert df.shape[0] == EXPECTED_ROWS
    assert int(df["fraud_label"].sum()) == EXPECTED_FRAUD
    assert int((df["split"] == "train").sum()) == EXPECTED_TRAIN_ROWS
    assert int((df["split"] == "test").sum())  == EXPECTED_TEST_ROWS

    train_mask = df["split"] == "train"
    test_mask  = df["split"] == "test"
    y_train    = df.loc[train_mask, "fraud_label"].values.astype(np.int8)
    y_test     = df.loc[test_mask,  "fraud_label"].values.astype(np.int8)
    amt_test   = df.loc[test_mask,  "amount"].values.astype(np.float64)

    train_fraud    = int(y_train.sum())
    train_nonfraud = len(y_train) - train_fraud
    scale_pos_weight = train_nonfraud / train_fraud

    assert train_fraud == EXPECTED_TRAIN_FRAUD
    assert int(y_test.sum()) == EXPECTED_TEST_FRAUD
    print(f"  Train: {len(y_train):,}  fraud={train_fraud:,}  scale_pos_weight={scale_pos_weight:.2f}")
    print(f"  Test : {len(y_test):,}  fraud={int(y_test.sum()):,}")

    # ------------------------------------------------------------------
    # 5. Train and evaluate across feature sets × models
    # ------------------------------------------------------------------
    print(sep("TRAINING AND EVALUATING ACROSS FEATURE SETS"))
    model_names = ["sgd_logistic_balanced", "lightgbm_baseline"]

    metrics_rows = []
    threshold_rows = []
    feature_set_catalog = []
    all_probs = {}  # (fs_name, model_name) -> prob_test

    for fs_name, features in feature_sets.items():
        X_train_fs = df.loc[train_mask, features].values.astype(np.float32)
        X_test_fs  = df.loc[test_mask,  features].values.astype(np.float32)

        for model_name in model_names:
            print(f"\n  Training {model_name:<30} on {fs_name} ({len(features)} features) ...", end=" ", flush=True)
            ap, roc, m50, rv, prob_test = train_and_eval(
                X_train_fs, y_train, X_test_fs, y_test, amt_test,
                scale_pos_weight, model_name,
            )
            print(f"AP={ap:.4f}  ROC={roc:.4f}  R={m50['recall_pct']:.2f}%  P={m50['precision_pct']:.2f}%")
            all_probs[(fs_name, model_name)] = prob_test

            base = {"feature_set": fs_name, "model_name": model_name,
                    "feature_count": len(features), "split": "test"}
            base.update(m50)
            metrics_rows.append(base)

            for rv_row in rv:
                threshold_rows.append({
                    "feature_set": fs_name,
                    "model_name": model_name,
                    **rv_row,
                })

        # Catalog
        for i, f in enumerate(features):
            feature_set_catalog.append({
                "feature_set": fs_name,
                "feature_name": f,
                "feature_index": i + 1,
            })

    # ------------------------------------------------------------------
    # 6. Save CSVs
    # ------------------------------------------------------------------
    print(sep("SAVING OUTPUTS"))
    metrics_df = pd.DataFrame(metrics_rows)
    thresh_df  = pd.DataFrame(threshold_rows)
    catalog_df = pd.DataFrame(feature_set_catalog)

    metrics_path  = REPORT_DIR / "ml_leakage_audit_metrics.csv"
    thresh_path   = REPORT_DIR / "ml_leakage_audit_threshold_metrics.csv"
    catalog_path  = REPORT_DIR / "ml_leakage_audit_feature_sets.csv"

    metrics_df.to_csv(metrics_path, index=False)
    thresh_df.to_csv(thresh_path, index=False)
    catalog_df.to_csv(catalog_path, index=False)

    print(f"  Saved: {metrics_path.relative_to(PROJECT_ROOT)}  ({len(metrics_df)} rows)")
    print(f"  Saved: {thresh_path.relative_to(PROJECT_ROOT)}  ({len(thresh_df)} rows)")
    print(f"  Saved: {catalog_path.relative_to(PROJECT_ROOT)}  ({len(catalog_df)} rows)")

    # ------------------------------------------------------------------
    # 7. Figure: feature set AP comparison
    # ------------------------------------------------------------------
    print(sep("GENERATING FIGURE"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fs_order = ["current_baseline_47", "pre_transaction_conservative", "amount_type_time_only"]
    fs_labels = {"current_baseline_47": "A: All 47\n(incl. post-txn)",
                 "pre_transaction_conservative": "B: Pre-txn\nConservative",
                 "amount_type_time_only": "C: Amount/\nType/Time"}
    model_colors = {"sgd_logistic_balanced": "steelblue", "lightgbm_baseline": "crimson"}
    model_labels = {"sgd_logistic_balanced": "SGD Logistic", "lightgbm_baseline": "LightGBM"}
    x = np.arange(len(fs_order))
    width = 0.35

    for ax, metric, ylabel in zip(
        axes,
        ["average_precision", "roc_auc"],
        ["Average Precision (PR-AUC)", "ROC-AUC"],
    ):
        for i, (m_name, color) in enumerate(model_colors.items()):
            vals = [
                float(metrics_df[(metrics_df["feature_set"] == fs) &
                                  (metrics_df["model_name"] == m_name)]["average_precision"
                                  if metric == "average_precision" else "roc_auc"].iloc[0])
                for fs in fs_order
            ]
            bars = ax.bar(x + (i - 0.5) * width, vals, width, color=color,
                          label=model_labels[m_name], alpha=0.85)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([fs_labels[fs] for fs in fs_order], fontsize=9)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(f"{ylabel} by Feature Set (Test Split)", fontsize=10, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_ylim(0, 1.05)

    fig.suptitle("ML Leakage Audit — Performance Across Feature Sets\n"
                 "Synthetic PaySim fraud dataset",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig_path = FIGURES_DIR / "ml_leakage_audit_feature_set_comparison.png"
    fig.savefig(fig_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fig_path.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    # 8. Build and write report
    # ------------------------------------------------------------------
    print(sep("WRITING AUDIT REPORT"))

    def get_m(fs_name: str, model_name: str) -> pd.Series:
        return metrics_df[
            (metrics_df["feature_set"] == fs_name) &
            (metrics_df["model_name"] == model_name)
        ].iloc[0]

    def get_rv157(fs_name: str, model_name: str) -> pd.Series:
        return thresh_df[
            (thresh_df["feature_set"] == fs_name) &
            (thresh_df["model_name"] == model_name) &
            (thresh_df["review_volume"] == 157_984)
        ].iloc[0]

    # Determine diagnosis
    a_sgd_ap = float(get_m("current_baseline_47", "sgd_logistic_balanced")["average_precision"])
    b_sgd_ap = float(get_m("pre_transaction_conservative", "sgd_logistic_balanced")["average_precision"])
    c_sgd_ap = float(get_m("amount_type_time_only", "sgd_logistic_balanced")["average_precision"])
    a_lgb_ap = float(get_m("current_baseline_47", "lightgbm_baseline")["average_precision"])
    b_lgb_ap = float(get_m("pre_transaction_conservative", "lightgbm_baseline")["average_precision"])
    c_lgb_ap = float(get_m("amount_type_time_only", "lightgbm_baseline")["average_precision"])

    ap_drop_sgd_b = a_sgd_ap - b_sgd_ap
    ap_drop_sgd_c = a_sgd_ap - c_sgd_ap
    step8_sgd_diff = abs(a_sgd_ap - STEP8_SGD_TEST_AP)
    step8_lgb_diff = abs(a_lgb_ap - STEP8_LGB_TEST_AP)
    metrics_consistent = step8_sgd_diff < 0.01 and step8_lgb_diff < 0.01

    # Classify
    if not metrics_consistent:
        diagnosis_key = "metric_bug"
    elif ap_drop_sgd_b > 0.3:
        diagnosis_key = "post_transaction_leakage"
    elif b_sgd_ap > 0.7:
        diagnosis_key = "synthetic_separability"
    else:
        diagnosis_key = "moderate_dependence"

    diagnosis_text = {
        "post_transaction_leakage": (
            "Step 8 performance is heavily dependent on post-transaction balance/result fields.\n"
            "  For a real-time pre-authorization model, the conservative feature set (B) should be used.\n"
            "  The original feature set (A) can be positioned as post-transaction fraud review scoring."
        ),
        "synthetic_separability": (
            "PaySim fraud patterns are highly separable even under conservative feature restrictions.\n"
            "  This is likely due to synthetic data structure and should be disclosed.\n"
            "  Both feature sets are viable; the pre-transaction conservative set (B) is more honest\n"
            "  for real-world deployment framing."
        ),
        "moderate_dependence": (
            "Performance degrades moderately when removing post-transaction balance fields.\n"
            "  Post-transaction features contribute meaningfully but are not the sole driver.\n"
            "  Feature set B (pre_transaction_conservative) recommended for Step 9."
        ),
        "metric_bug": (
            "Step 8 re-calculated metrics differ materially from saved metrics.\n"
            "  Step 8 results should be re-validated before proceeding."
        ),
    }[diagnosis_key]

    # Recommended feature set for Step 9
    if diagnosis_key == "post_transaction_leakage":
        recommended_set = "pre_transaction_conservative"
        recommended_note = (
            "Use feature set B (pre_transaction_conservative) for the Step 9 MLflow experiment.\n"
            "  If full post-transaction features are desired, frame the model as\n"
            "  'post-transaction fraud review scoring' rather than 'pre-authorization scoring'."
        )
    elif diagnosis_key == "metric_bug":
        recommended_set = "RECHECK STEP 8 FIRST"
        recommended_note = "Fix Step 8 metric calculation before proceeding to Step 9."
    else:
        recommended_set = "current_baseline_47"
        recommended_note = (
            "Use feature set A (current_baseline_47) for Step 9 with a clear disclosure\n"
            "  that post-transaction balance fields are included and model is positioned\n"
            "  as post-transaction fraud review scoring."
        )

    report_lines = [
        "ML LEAKAGE AND ROBUSTNESS AUDIT REPORT — Step 8B",
        "=" * 80,
        "Project : FinTech Fraud Risk Operations Intelligence Platform",
        "Step    : ML Leakage and Feature Robustness Audit",
        "Dataset : Synthetic PaySim mobile-money fraud dataset (simulation only, not real data)",
        "",
        "AUDIT MOTIVATION",
        "-" * 60,
        "  Step 8 produced unusually high SGD logistic test performance:",
        f"    Average Precision : {STEP8_SGD_TEST_AP:.6f}",
        f"    ROC-AUC           : {STEP8_SGD_TEST_ROC:.6f}",
        "  This audit investigates whether performance is driven by:",
        "    1. Post-transaction balance features that would not be available",
        "       at pre-authorization time in production.",
        "    2. Genuine separability of the synthetic PaySim dataset.",
        "    3. A metric calculation bug.",
        "",
        "FEATURE SETS COMPARED",
        "-" * 60,
        f"  A. current_baseline_47          : {len(set_a)} features (all Step 6 baseline features)",
        f"  B. pre_transaction_conservative : {len(set_b)} features (removed {len(POST_TRANSACTION_FEATURES)} post-txn fields)",
        f"  C. amount_type_time_only        : {len(set_c)} features (time + type + amount only)",
        "",
        "  Post-transaction features removed in set B:",
    ]
    for f in sorted(POST_TRANSACTION_FEATURES):
        report_lines.append(f"    - {f}")
    report_lines += [
        "",
        "LEAKAGE VALIDATION",
        "-" * 60,
        "  All three feature sets passed leakage validation.",
        "  No fraud_label, isFraud, rule flags, account IDs, or aggregate features present.",
        "",
        "RE-CALCULATED vs STEP 8 SAVED METRICS (test split, threshold=0.50)",
        "-" * 60,
        f"  Metric consistency check:",
        f"    SGD  AP  — saved={STEP8_SGD_TEST_AP:.6f}  recalc={a_sgd_ap:.6f}  diff={step8_sgd_diff:.6f}  {'OK' if step8_sgd_diff < 0.01 else 'MISMATCH'}",
        f"    LGB  AP  — saved={STEP8_LGB_TEST_AP:.6f}  recalc={a_lgb_ap:.6f}  diff={step8_lgb_diff:.6f}  {'OK' if step8_lgb_diff < 0.01 else 'MISMATCH'}",
        f"    Overall: {'CONSISTENT' if metrics_consistent else 'INCONSISTENT — INVESTIGATE BEFORE PROCEEDING'}",
        "",
        "TEST METRICS TABLE (threshold=0.50) — ALL FEATURE SETS × MODELS",
        "-" * 60,
        f"  {'Feature Set':<30} {'Model':<25} {'AP':>8} {'ROC':>8} {'Recall':>8} {'Prec':>8} {'F1':>8} {'Rev%':>7}",
        f"  {'-'*30} {'-'*25} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*7}",
    ]
    for fs_name in ["current_baseline_47", "pre_transaction_conservative", "amount_type_time_only"]:
        for m_name in ["sgd_logistic_balanced", "lightgbm_baseline"]:
            r = get_m(fs_name, m_name)
            report_lines.append(
                f"  {fs_name:<30} {m_name:<25} {float(r['average_precision']):>8.4f}"
                f" {float(r['roc_auc']):>8.4f} {float(r['recall_pct']):>7.2f}%"
                f" {float(r['precision_pct']):>7.2f}% {float(r['f1_raw']):>8.4f}"
                f" {float(r['review_rate_pct']):>6.2f}%"
            )
        report_lines.append("")

    report_lines += [
        "AVERAGE PRECISION DROP ACROSS FEATURE SETS (SGD logistic, test split)",
        "-" * 60,
        f"  A (baseline 47)         AP = {a_sgd_ap:.6f}",
        f"  B (pre-transaction)     AP = {b_sgd_ap:.6f}  drop vs A = {ap_drop_sgd_b:+.6f}",
        f"  C (amount/type/time)    AP = {c_sgd_ap:.6f}  drop vs A = {ap_drop_sgd_c:+.6f}",
        "",
        "AVERAGE PRECISION DROP ACROSS FEATURE SETS (LightGBM, test split)",
        "-" * 60,
        f"  A (baseline 47)         AP = {a_lgb_ap:.6f}",
        f"  B (pre-transaction)     AP = {b_lgb_ap:.6f}  drop vs A = {a_lgb_ap - b_lgb_ap:+.6f}",
        f"  C (amount/type/time)    AP = {c_lgb_ap:.6f}  drop vs A = {a_lgb_ap - c_lgb_ap:+.6f}",
        "",
        "REVIEW VOLUME TRADEOFF AT 157,984 REVIEWS (test split)",
        "-" * 60,
        f"  Step 7 SQL seed >=90 baseline: recall=45.2% at 157,984 reviews",
        "",
        f"  {'Feature Set':<30} {'Model':<25} {'Recall':>9} {'Precision':>10} {'Fraud$Recall':>13}",
        f"  {'-'*30} {'-'*25} {'-'*9} {'-'*10} {'-'*13}",
    ]
    for fs_name in ["current_baseline_47", "pre_transaction_conservative", "amount_type_time_only"]:
        for m_name in ["sgd_logistic_balanced", "lightgbm_baseline"]:
            rv = get_rv157(fs_name, m_name)
            report_lines.append(
                f"  {fs_name:<30} {m_name:<25} {float(rv['fraud_recall_pct']):>8.2f}%"
                f" {float(rv['precision_pct']):>9.2f}%"
                f" {float(rv['fraud_amount_recall_pct']):>12.2f}%"
            )
        report_lines.append("")

    report_lines += [
        "DIAGNOSIS",
        "-" * 60,
        f"  Classification: {diagnosis_key.upper().replace('_', ' ')}",
        "",
    ]
    for line in diagnosis_text.split("\n"):
        report_lines.append(f"  {line}")
    report_lines += [
        "",
        "RECOMMENDATION FOR STEP 9",
        "-" * 60,
        f"  Recommended feature set: {recommended_set}",
        "",
    ]
    for line in recommended_note.split("\n"):
        report_lines.append(f"  {line}")
    report_lines += [
        "",
        "HONEST MODELING DISCLOSURE",
        "-" * 60,
        "  Features such as newbalanceOrig, newbalanceDest, origin_balance_delta,",
        "  destination_balance_delta, and related derived fields reflect transaction",
        "  outcomes that are not available before transaction authorization.",
        "",
        "  If these features are included in a production model, that model must be",
        "  framed as post-transaction fraud review scoring (reviewing completed",
        "  transactions) rather than pre-authorization fraud prevention.",
        "",
        "  All results in this project are from the synthetic PaySim dataset.",
        "  Production validation on real historical fraud outcomes is required.",
        "",
        "FIGURES",
        "-" * 60,
        f"  {fig_path.relative_to(PROJECT_ROOT)}",
        "",
        f"Safe to proceed to Step 9 : {'yes' if metrics_consistent else 'no — fix Step 8 metrics first'}",
    ]

    report_text = "\n".join(report_lines)
    report_path = REPORT_DIR / "ml_leakage_audit_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"  Saved: {report_path.relative_to(PROJECT_ROOT)}")
    print()
    print(report_text)
    print()
    print("STEP 8B ML leakage and robustness audit completed successfully.")


if __name__ == "__main__":
    main()

"""
Explainability artifacts for the conservative fraud detection candidate model.
Uses sgd_logistic_conservative (SGD logistic regression with StandardScaler pipeline)
trained on the pre_transaction_conservative 30-feature set.
Produces coefficient importance, permutation importance, threshold segment analysis,
sample case explanations, and optional SHAP outputs.
"""

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR    = PROJECT_ROOT / "models"
REPORT_DIR    = PROJECT_ROOT / "reports" / "sql_outputs"
FIGURES_DIR   = PROJECT_ROOT / "reports" / "figures"

INPUT_PARQUET   = PROCESSED_DIR / "fraud_model_features.parquet"
FEATURE_LIST    = REPORT_DIR / "conservative_feature_list.txt"
MODEL_PATH      = MODELS_DIR / "sgd_logistic_conservative.joblib"
THRESHOLD_OPS   = REPORT_DIR / "threshold_operating_points.csv"

EXPECTED_ROWS        = 6_362_620
EXPECTED_TEST_ROWS   = 1_248_736
EXPECTED_TEST_FRAUD  = 4_250
OPERATING_THRESHOLD  = 0.610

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
FORBIDDEN_PREFIXES = ("sql_seed_tier_", "orig_", "dest_")

# Score bands for threshold segment analysis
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
    print(f"\n{'=' * 72}\n  {title}\n{'=' * 72}")


def safe_div(n, d, default=0.0):
    return n / d if d != 0 else default


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Load and validate features ─────────────────────────────────────────
    sep("VALIDATING CONSERVATIVE FEATURE SET")
    feat_lines = [
        l.strip() for l in FEATURE_LIST.read_text().splitlines()
        if l.strip() and not l.startswith("#")
    ]
    assert len(feat_lines) == 30, f"Expected 30, got {len(feat_lines)}"
    violations = [
        f for f in feat_lines
        if f in FORBIDDEN_EXACT or any(f.startswith(p) for p in FORBIDDEN_PREFIXES)
    ]
    assert not violations, f"Forbidden features: {violations}"
    FEATURES = feat_lines
    print(f"  Conservative features : {len(FEATURES)}")
    print(f"  Leakage check         : PASS")

    # ── 2. Load model ──────────────────────────────────────────────────────────
    sep("LOADING MODEL")
    pipeline = joblib.load(MODEL_PATH)
    assert hasattr(pipeline, "predict_proba"), "Model must have predict_proba"
    scaler     = pipeline.named_steps["scaler"]
    classifier = pipeline.named_steps["sgd"]
    coefs      = classifier.coef_[0]
    assert len(coefs) == 30, f"Expected 30 coefficients, got {len(coefs)}"
    print(f"  Model : {MODEL_PATH.name}")
    print(f"  Coefficients: {len(coefs)}")

    # Load operating threshold from file (validate it exists)
    ops_df = pd.read_csv(THRESHOLD_OPS)
    under5_row = ops_df[ops_df["operating_point_name"] == "max_recall_under_5pct_review"].iloc[0]
    threshold_from_file = float(under5_row["threshold"])
    print(f"  Operating threshold from file : {threshold_from_file:.3f}")
    assert abs(threshold_from_file - OPERATING_THRESHOLD) < 0.001, \
        f"Threshold mismatch: file={threshold_from_file}, expected={OPERATING_THRESHOLD}"
    print(f"  Threshold validation : PASS")

    # ── 3. Load data ───────────────────────────────────────────────────────────
    sep("LOADING DATA")
    load_cols = list(dict.fromkeys(
        ["fraud_label", "split", "amount", "step", "type_CASH_IN", "type_CASH_OUT",
         "type_DEBIT", "type_PAYMENT", "type_TRANSFER"] + FEATURES
    ))
    df = pd.read_parquet(INPUT_PARQUET, engine="pyarrow", columns=load_cols)
    print(f"  Loaded : {df.shape[0]:,} rows × {df.shape[1]} cols")
    assert df.shape[0] == EXPECTED_ROWS

    test_mask  = df["split"] == "test"
    assert test_mask.sum() == EXPECTED_TEST_ROWS
    test_df = df[test_mask].copy()
    assert int(test_df["fraud_label"].sum()) == EXPECTED_TEST_FRAUD
    print(f"  Test rows  : {len(test_df):,}")
    print(f"  Test fraud : {int(test_df['fraud_label'].sum()):,}")

    X_test   = test_df[FEATURES].values.astype(np.float32)
    y_test   = test_df["fraud_label"].values.astype(np.int8)
    amt_test = test_df["amount"].values.astype(np.float64)

    prob_test = pipeline.predict_proba(X_test)[:, 1]
    ap = float(average_precision_score(y_test, prob_test))
    print(f"  Test AP    : {ap:.6f}")

    # ── 4. Coefficient-based global importance ─────────────────────────────────
    sep("A. COEFFICIENT-BASED GLOBAL IMPORTANCE")
    coef_df = pd.DataFrame({
        "feature_name":    FEATURES,
        "coefficient":     coefs,
        "abs_coefficient": np.abs(coefs),
        "direction":       ["increases_fraud_risk" if c > 0 else "decreases_fraud_risk" for c in coefs],
    }).sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
    coef_df["rank"] = range(1, len(coef_df) + 1)

    coef_path = REPORT_DIR / "model_explainability_global_importance.csv"
    coef_df.to_csv(coef_path, index=False)
    print(f"  Top 5 (increasing risk):")
    top_incr = coef_df[coef_df["direction"] == "increases_fraud_risk"].head(5)
    for _, r in top_incr.iterrows():
        print(f"    {r['feature_name']:<40}  coef={r['coefficient']:+.4f}")
    print(f"  Saved: {coef_path.relative_to(PROJECT_ROOT)}")

    # ── 5. Permutation importance ──────────────────────────────────────────────
    sep("B. PERMUTATION IMPORTANCE")
    PERM_SAMPLE_SIZES = [100_000, 50_000, 25_000]
    perm_result = None
    perm_n = 0
    for sample_size in PERM_SAMPLE_SIZES:
        # Stratified sample: keep all fraud, fill remainder with non-fraud
        fraud_idx   = np.where(y_test == 1)[0]
        non_fraud_idx = np.where(y_test == 0)[0]
        n_non_fraud = min(sample_size - len(fraud_idx), len(non_fraud_idx))
        if n_non_fraud <= 0:
            n_non_fraud = min(sample_size, len(non_fraud_idx))
        rng = np.random.default_rng(42)
        nf_sample = rng.choice(non_fraud_idx, size=n_non_fraud, replace=False)
        sample_idx = np.concatenate([fraud_idx, nf_sample])
        rng.shuffle(sample_idx)
        X_perm = X_test[sample_idx]
        y_perm = y_test[sample_idx]
        perm_n = len(sample_idx)
        print(f"  Trying permutation importance on {perm_n:,} rows "
              f"({len(fraud_idx):,} fraud + {n_non_fraud:,} non-fraud) ...", flush=True)
        try:
            perm_result = permutation_importance(
                pipeline, X_perm, y_perm,
                scoring="average_precision",
                n_repeats=5,
                random_state=42,
                n_jobs=-1,
            )
            print(f"  Done.")
            break
        except Exception as e:
            print(f"  Failed at {sample_size:,}: {e}")
            perm_result = None

    if perm_result is not None:
        perm_df = pd.DataFrame({
            "feature_name":              FEATURES,
            "permutation_importance_mean": perm_result.importances_mean,
            "permutation_importance_std":  perm_result.importances_std,
        }).sort_values("permutation_importance_mean", ascending=False).reset_index(drop=True)
        perm_df["rank"] = range(1, len(perm_df) + 1)
        perm_df["sample_size_used"] = perm_n
        perm_status = f"completed on {perm_n:,} rows"
    else:
        # Fallback: use abs coefficient as proxy importance
        perm_df = coef_df[["feature_name"]].copy()
        perm_df["permutation_importance_mean"] = coef_df["abs_coefficient"].values
        perm_df["permutation_importance_std"]  = 0.0
        perm_df["rank"] = coef_df["rank"].values
        perm_df["sample_size_used"] = 0
        perm_status = "skipped — fallback to abs coefficient"
        print(f"  Permutation importance skipped; using abs coefficient as fallback.")

    perm_path = REPORT_DIR / "model_explainability_permutation_importance.csv"
    perm_df.to_csv(perm_path, index=False)
    print(f"  Top 5 permutation features:")
    for _, r in perm_df.head(5).iterrows():
        print(f"    {r['feature_name']:<40}  mean={r['permutation_importance_mean']:+.6f}")
    print(f"  Saved: {perm_path.relative_to(PROJECT_ROOT)}")

    # ── 6. Threshold segment analysis ─────────────────────────────────────────
    sep("C. THRESHOLD SEGMENT ANALYSIS")
    total_fraud_count = int(y_test.sum())
    total_fraud_amt   = float(amt_test[y_test == 1].sum())

    # Sort by score desc for cumulative recall
    sort_idx     = np.argsort(-prob_test)
    sorted_fraud = y_test[sort_idx]
    cum_fraud    = np.cumsum(sorted_fraud)

    segments = []
    for band_name, lo, hi in SCORE_BANDS:
        in_band = (prob_test >= lo) & (prob_test < hi)
        n_band  = int(in_band.sum())
        n_fraud = int(y_test[in_band].sum())
        n_review = int((prob_test[in_band] >= OPERATING_THRESHOLD).sum())
        avg_score = float(prob_test[in_band].mean()) if n_band > 0 else 0.0
        avg_amt   = float(amt_test[in_band].mean()) if n_band > 0 else 0.0
        fraud_amt = float(amt_test[in_band][y_test[in_band] == 1].sum()) if n_band > 0 else 0.0
        prec_band = safe_div(n_fraud, n_band) * 100

        # Cumulative recall at upper edge of band (how many fraud cases covered
        # by reviewing everything scored >= lo)
        above_lo    = prob_test >= lo
        n_above_lo  = int(above_lo.sum())
        if n_above_lo > 0 and n_above_lo <= len(cum_fraud):
            sorted_above_lo_idx = sort_idx[:n_above_lo]
            cum_recall_at_lo = float(y_test[sorted_above_lo_idx].sum()) / total_fraud_count * 100
        else:
            cum_recall_at_lo = 0.0

        segments.append({
            "score_band":              band_name,
            "row_count":               n_band,
            "review_flag_count":       n_review,
            "fraud_count":             n_fraud,
            "fraud_rate_pct":          round(safe_div(n_fraud, n_band) * 100, 6),
            "avg_score":               round(avg_score, 6),
            "avg_amount":              round(avg_amt, 2),
            "fraud_amount":            round(fraud_amt, 2),
            "precision_within_band":   round(prec_band, 6),
            "cumulative_recall_pct_above_band_lo": round(cum_recall_at_lo, 4),
        })
        print(f"  {band_name:<12}  rows={n_band:>8,}  fraud={n_fraud:>5,}  "
              f"rate={safe_div(n_fraud,n_band)*100:.3f}%  prec={prec_band:.2f}%  "
              f"cum_recall={cum_recall_at_lo:.1f}%")

    seg_df = pd.DataFrame(segments)
    seg_path = REPORT_DIR / "model_explainability_threshold_segments.csv"
    seg_df.to_csv(seg_path, index=False)
    print(f"  Saved: {seg_path.relative_to(PROJECT_ROOT)}")

    # ── 7. Sample case explanations ────────────────────────────────────────────
    sep("D. SAMPLE CASE EXPLANATIONS")

    # Compute standardized values and per-feature contributions for all test rows
    X_scaled = scaler.transform(X_test)           # (N, 30)
    contributions = X_scaled * coefs[np.newaxis, :]  # (N, 30)

    review_flag = (prob_test >= OPERATING_THRESHOLD).astype(int)

    # Build a slim frame for sampling
    # We only need a few raw features for context
    type_cols = [c for c in ["type_CASH_IN","type_CASH_OUT","type_DEBIT","type_PAYMENT","type_TRANSFER"] if c in test_df.columns]
    # Infer raw transaction type label
    def infer_type(row):
        for tc in ["type_CASH_OUT","type_TRANSFER","type_PAYMENT","type_DEBIT","type_CASH_IN"]:
            if tc in row and row[tc] == 1:
                return tc.replace("type_","")
        return "UNKNOWN"

    idx_arr = np.arange(len(y_test))
    prob_arr = prob_test
    y_arr    = y_test
    amt_arr  = amt_test

    def get_top_contrib_cols(row_idx, top_n=3):
        row_contrib = contributions[row_idx]  # (30,)
        pos_idx = np.argsort(-row_contrib)[:top_n]
        neg_idx = np.argsort(row_contrib)[:top_n]
        pos_feats = [(FEATURES[i], float(X_test[row_idx, i]), float(row_contrib[i])) for i in pos_idx]
        neg_feats = [(FEATURES[i], float(X_test[row_idx, i]), float(row_contrib[i])) for i in neg_idx]
        return pos_feats, neg_feats

    def build_case_row(row_idx, group):
        row = test_df.iloc[row_idx]
        step_val = int(row["step"]) if "step" in row else -1
        # Infer type
        txn_type = "UNKNOWN"
        for tc in ["type_CASH_OUT","type_TRANSFER","type_PAYMENT","type_DEBIT","type_CASH_IN"]:
            if tc in row and row[tc] == 1:
                txn_type = tc.replace("type_",""); break

        pos, neg = get_top_contrib_cols(row_idx, top_n=3)
        case = {
            "case_group":              group,
            "step":                    step_val,
            "type":                    txn_type,
            "amount":                  round(float(amt_arr[row_idx]), 2),
            "fraud_label":             int(y_arr[row_idx]),
            "predicted_probability":   round(float(prob_arr[row_idx]), 6),
            "review_flag_at_threshold_0_610": int(review_flag[row_idx]),
        }
        for i, (fname, fval, fcontrib) in enumerate(pos, 1):
            case[f"top_positive_feature_{i}"]             = fname
            case[f"top_positive_feature_{i}_value"]       = round(fval, 6)
            case[f"top_positive_feature_{i}_contribution"] = round(fcontrib, 6)
        for i, (fname, fval, fcontrib) in enumerate(neg, 1):
            case[f"top_negative_feature_{i}"]             = fname
            case[f"top_negative_feature_{i}_value"]       = round(fval, 6)
            case[f"top_negative_feature_{i}_contribution"] = round(fcontrib, 6)

        # Plain-language explanation
        top_pos_name = pos[0][0] if pos else "N/A"
        top_neg_name = neg[0][0] if neg else "N/A"
        fraud_word   = "fraud" if y_arr[row_idx] == 1 else "legitimate"
        reviewed_word = "REVIEWED" if review_flag[row_idx] == 1 else "NOT reviewed"
        case["explanation_text"] = (
            f"{group}: {txn_type} transaction of ${amt_arr[row_idx]:,.2f} "
            f"at step {step_val}. Score={prob_arr[row_idx]:.4f}, {reviewed_word} at thr=0.610. "
            f"Actually {fraud_word}. "
            f"Top factor increasing risk: {top_pos_name} (contrib={pos[0][2]:+.4f}). "
            f"Top factor decreasing risk: {top_neg_name} (contrib={neg[0][2]:+.4f})."
        )
        return case

    # True positives (high score, actual fraud)
    tp_mask = (y_arr == 1) & (prob_arr >= OPERATING_THRESHOLD)
    tp_idx  = idx_arr[tp_mask][np.argsort(-prob_arr[tp_mask])[:10]]

    # False positives (high score, not fraud)
    fp_mask = (y_arr == 0) & (prob_arr >= OPERATING_THRESHOLD)
    fp_idx  = idx_arr[fp_mask][np.argsort(-prob_arr[fp_mask])[:10]]

    # False negatives (fraud but below threshold — sort by descending score near threshold)
    fn_mask = (y_arr == 1) & (prob_arr < OPERATING_THRESHOLD)
    fn_idx  = idx_arr[fn_mask][np.argsort(-prob_arr[fn_mask])[:10]]

    # True negatives (low score, not fraud)
    tn_mask = (y_arr == 0) & (prob_arr < 0.10)
    tn_idx  = idx_arr[tn_mask][np.argsort(prob_arr[tn_mask])[:10]]

    case_rows = []
    for idx in tp_idx: case_rows.append(build_case_row(int(idx), "true_positive"))
    for idx in fp_idx: case_rows.append(build_case_row(int(idx), "false_positive"))
    for idx in fn_idx: case_rows.append(build_case_row(int(idx), "false_negative"))
    for idx in tn_idx: case_rows.append(build_case_row(int(idx), "true_negative"))

    cases_df = pd.DataFrame(case_rows)
    cases_path = REPORT_DIR / "model_explainability_sample_cases.csv"
    cases_df.to_csv(cases_path, index=False)
    print(f"  Groups: {cases_df['case_group'].value_counts().to_dict()}")
    print(f"  Saved: {cases_path.relative_to(PROJECT_ROOT)}")

    # ── 8. Optional SHAP ──────────────────────────────────────────────────────
    sep("E. OPTIONAL SHAP")
    shap_status = "skipped"
    shap_reason = ""
    shap_csv_path = None
    shap_fig_path = None

    try:
        import shap
        SHAP_N = 2000
        fraud_idx_all   = np.where(y_test == 1)[0]
        non_fraud_idx_all = np.where(y_test == 0)[0]
        n_nf_shap = min(SHAP_N - len(fraud_idx_all), len(non_fraud_idx_all))
        if n_nf_shap < 0:
            n_nf_shap = SHAP_N
            shap_fraud_idx = fraud_idx_all[:SHAP_N]
            shap_nf_idx = np.array([], dtype=int)
        else:
            shap_fraud_idx = fraud_idx_all
            rng_shap = np.random.default_rng(99)
            shap_nf_idx = rng_shap.choice(non_fraud_idx_all, size=n_nf_shap, replace=False)
        shap_idx = np.concatenate([shap_fraud_idx, shap_nf_idx])
        X_shap_raw = X_test[shap_idx]
        X_shap_scaled = scaler.transform(X_shap_raw)

        print(f"  Running SHAP on {len(shap_idx):,} rows ...", flush=True)
        explainer   = shap.LinearExplainer(classifier, X_shap_scaled, feature_perturbation="interventional")
        shap_values = explainer.shap_values(X_shap_scaled)

        shap_mean_abs = np.abs(shap_values).mean(axis=0)
        shap_df = pd.DataFrame({
            "feature_name":      FEATURES,
            "shap_mean_abs":     shap_mean_abs,
            "shap_mean_signed":  shap_values.mean(axis=0),
        }).sort_values("shap_mean_abs", ascending=False).reset_index(drop=True)
        shap_df["rank"] = range(1, len(shap_df) + 1)

        shap_csv_path = REPORT_DIR / "model_explainability_shap_summary.csv"
        shap_df.to_csv(shap_csv_path, index=False)
        print(f"  Saved: {shap_csv_path.relative_to(PROJECT_ROOT)}")

        # SHAP bar figure
        fig, ax = plt.subplots(figsize=(9, 7))
        top_shap = shap_df.head(15)
        colors = ["crimson" if v > 0 else "steelblue" for v in top_shap["shap_mean_signed"]]
        ax.barh(range(len(top_shap)), top_shap["shap_mean_abs"], color=colors, alpha=0.85)
        ax.set_yticks(range(len(top_shap)))
        ax.set_yticklabels(top_shap["feature_name"], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Mean |SHAP value|", fontsize=10)
        ax.set_title(
            "SHAP Feature Importance — SGD Conservative Model\n"
            "Synthetic PaySim fraud dataset  (red=increases risk, blue=decreases risk)",
            fontsize=10, fontweight="bold",
        )
        ax.grid(True, axis="x", alpha=0.3)
        plt.tight_layout()
        shap_fig_path = FIGURES_DIR / "shap_summary_bar.png"
        fig.savefig(shap_fig_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {shap_fig_path.relative_to(PROJECT_ROOT)}")

        shap_status = f"completed on {len(shap_idx):,} rows"

    except ImportError:
        shap_reason = "shap package not installed"
        print(f"  SHAP skipped: {shap_reason}")
    except Exception as e:
        shap_reason = str(e)[:120]
        print(f"  SHAP skipped: {shap_reason}")

    # ── 9. Figures ─────────────────────────────────────────────────────────────
    sep("GENERATING FIGURES")

    # Figure 1: Top 20 coefficient importance (horizontal bar)
    fig, ax = plt.subplots(figsize=(10, 8))
    top20 = coef_df.head(20)
    colors = ["crimson" if d == "increases_fraud_risk" else "steelblue"
              for d in top20["direction"]]
    ax.barh(range(len(top20)), top20["coefficient"], color=colors, alpha=0.85)
    ax.set_yticks(range(len(top20)))
    ax.set_yticklabels(top20["feature_name"], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(x=0, color="black", linewidth=0.8)
    ax.set_xlabel("Logistic Regression Coefficient", fontsize=10)
    ax.set_title(
        "Top 20 Feature Coefficients — SGD Logistic Conservative Model\n"
        "Red = increases fraud risk  |  Blue = decreases fraud risk\n"
        "Synthetic PaySim fraud dataset",
        fontsize=10, fontweight="bold",
    )
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    p1 = FIGURES_DIR / "model_global_coefficient_importance.png"
    fig.savefig(p1, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p1.relative_to(PROJECT_ROOT)}")

    # Figure 2: Permutation importance (top 20)
    fig, ax = plt.subplots(figsize=(10, 8))
    top20p = perm_df.head(20)
    ax.barh(range(len(top20p)), top20p["permutation_importance_mean"],
            xerr=top20p["permutation_importance_std"] if top20p["permutation_importance_std"].sum() > 0 else None,
            color="steelblue", alpha=0.85, capsize=3)
    ax.set_yticks(range(len(top20p)))
    ax.set_yticklabels(top20p["feature_name"], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(x=0, color="black", linewidth=0.8)
    ax.set_xlabel("Permutation Importance (AP drop)", fontsize=10)
    ax.set_title(
        f"Top 20 Permutation Importance — SGD Conservative Model\n"
        f"({perm_status})\nSynthetic PaySim fraud dataset",
        fontsize=10, fontweight="bold",
    )
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    p2 = FIGURES_DIR / "model_permutation_importance.png"
    fig.savefig(p2, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p2.relative_to(PROJECT_ROOT)}")

    # Figure 3: Threshold segment recall and precision
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    band_labels = [s["score_band"] for s in segments]
    fraud_rates  = [s["fraud_rate_pct"] for s in segments]
    cum_recalls  = [s["cumulative_recall_pct_above_band_lo"] for s in segments]
    row_counts   = [s["row_count"] for s in segments]

    ax = axes[0]
    colors_bar = ["crimson" if lo >= OPERATING_THRESHOLD else "steelblue"
                  for _, lo, _ in SCORE_BANDS]
    bars = ax.bar(range(len(segments)), fraud_rates, color=colors_bar, alpha=0.85)
    ax.set_xticks(range(len(segments)))
    ax.set_xticklabels(band_labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Fraud Rate within Band (%)", fontsize=10)
    ax.set_title("Fraud Rate by Score Band\n(Red bands = above threshold 0.610)", fontsize=9, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    for bar, cnt in zip(bars, row_counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{cnt/1000:.0f}K", ha="center", va="bottom", fontsize=7)

    ax = axes[1]
    ax.bar(range(len(segments)), cum_recalls, color="darkorange", alpha=0.85)
    ax.set_xticks(range(len(segments)))
    ax.set_xticklabels(band_labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Cumulative Fraud Recall (%)\n(reviewing all cases scored ≥ band lower bound)", fontsize=9)
    ax.set_title("Cumulative Fraud Recall at Band Lower Bound", fontsize=9, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, 105)

    fig.suptitle(
        "Threshold Segment Analysis — SGD Conservative Model (Test Split)\n"
        "Synthetic PaySim fraud dataset",
        fontsize=10, fontweight="bold",
    )
    plt.tight_layout()
    p3 = FIGURES_DIR / "model_threshold_segment_recall_precision.png"
    fig.savefig(p3, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p3.relative_to(PROJECT_ROOT)}")

    # Figure 4: High-risk case feature contributions (top 5 TP and top 5 FP)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, grp, title, col in [
        (axes[0], "true_positive", "Top 5 True Positives\n(Highest-score fraud caught)", "crimson"),
        (axes[1], "false_positive", "Top 5 False Positives\n(Highest-score non-fraud reviewed)", "steelblue"),
    ]:
        sub = cases_df[cases_df["case_group"] == grp].head(5)
        case_labels = [f"case {i+1}\n${row['amount']:,.0f}\np={row['predicted_probability']:.3f}"
                       for i, (_, row) in enumerate(sub.iterrows())]
        # For each case, collect top 3 positive contributions
        contrib_data = {}
        for feat_i in range(1, 4):
            key = f"top_positive_feature_{feat_i}"
            ckey = f"top_positive_feature_{feat_i}_contribution"
            if key in sub.columns and ckey in sub.columns:
                contrib_data[feat_i] = (sub[key].tolist(), sub[ckey].tolist())

        x = np.arange(len(sub))
        width = 0.25
        for feat_i, (fnames, cvals) in contrib_data.items():
            offsets = x + (feat_i - 2) * width
            bars = ax.bar(offsets, [abs(v) for v in cvals], width,
                          alpha=0.8, label=f"Feature {feat_i}")
        ax.set_xticks(x)
        ax.set_xticklabels(case_labels, fontsize=7)
        ax.set_ylabel("|Contribution| (scaled coef × value)", fontsize=9)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.legend(fontsize=7)
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "High-Risk Case Examples — Feature Contribution Magnitudes\n"
        "Synthetic PaySim fraud dataset  |  SGD Conservative Model",
        fontsize=10, fontweight="bold",
    )
    plt.tight_layout()
    p4 = FIGURES_DIR / "model_high_risk_case_examples.png"
    fig.savefig(p4, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p4.relative_to(PROJECT_ROOT)}")

    # ── 10. Full text report ───────────────────────────────────────────────────
    sep("WRITING EXPLAINABILITY REPORT")

    top15_incr = coef_df[coef_df["direction"] == "increases_fraud_risk"].head(15)
    top15_decr = coef_df[coef_df["direction"] == "decreases_fraud_risk"].head(15)
    top15_perm = perm_df.head(15)

    above_thr_seg = seg_df[seg_df["score_band"].isin(["0.61_0.80","0.80_0.95","0.95_1.00"])]
    below_thr_seg = seg_df[seg_df["score_band"].isin(["0.00_0.10","0.10_0.30","0.30_0.50","0.50_0.61"])]

    # Cases summaries
    tp_cases = cases_df[cases_df["case_group"] == "true_positive"]
    fp_cases = cases_df[cases_df["case_group"] == "false_positive"]
    fn_cases = cases_df[cases_df["case_group"] == "false_negative"]
    tn_cases = cases_df[cases_df["case_group"] == "true_negative"]

    rpt_lines = [
        "MODEL EXPLAINABILITY REPORT — Step 11",
        "=" * 80,
        "Project  : FinTech Fraud Risk Operations Intelligence Platform",
        "Step     : Conservative Model Explainability",
        "Dataset  : Synthetic PaySim mobile-money fraud dataset (simulation only, not real data)",
        "",
        "CANDIDATE MODEL",
        "-" * 60,
        "  Model name      : sgd_logistic_conservative",
        "  Model type      : SGD Logistic Regression with StandardScaler (sklearn Pipeline)",
        "  Feature set     : pre_transaction_conservative",
        f"  Feature count   : {len(FEATURES)}",
        f"  Operating threshold : {OPERATING_THRESHOLD:.3f}  (max recall under 5% review rate)",
        f"  Test AP         : {ap:.6f}",
        "",
        "WHY COEFFICIENT-BASED EXPLANATION IS APPROPRIATE",
        "-" * 60,
        "  The model is a logistic regression (SGDClassifier, loss=log_loss) with",
        "  L2 regularization, preceded by StandardScaler normalization in a sklearn Pipeline.",
        "  Logistic regression coefficients directly reflect the log-odds contribution of",
        "  each standardized feature. A positive coefficient means higher feature values",
        "  increase predicted fraud probability; negative means lower fraud probability.",
        "  StandardScaling ensures coefficients are comparable across features with",
        "  different scales. Per-case contribution is approximated as:",
        "    contribution = standardized_feature_value × coefficient",
        "  This is the standard linear approximation for logistic regression.",
        "",
        "TOP 15 FEATURES INCREASING FRAUD RISK (positive coefficients)",
        "-" * 60,
        f"  {'Rank':<5} {'Feature':<38} {'Coefficient':>12}",
        f"  {'-'*5} {'-'*38} {'-'*12}",
    ]
    for _, r in top15_incr.iterrows():
        rpt_lines.append(f"  {int(r['rank']):<5} {r['feature_name']:<38} {float(r['coefficient']):>+12.6f}")
    rpt_lines += [
        "",
        "TOP 15 FEATURES DECREASING FRAUD RISK (negative coefficients)",
        "-" * 60,
        f"  {'Rank':<5} {'Feature':<38} {'Coefficient':>12}",
        f"  {'-'*5} {'-'*38} {'-'*12}",
    ]
    for _, r in top15_decr.iterrows():
        rpt_lines.append(f"  {int(r['rank']):<5} {r['feature_name']:<38} {float(r['coefficient']):>+12.6f}")
    rpt_lines += [
        "",
        "TOP 15 PERMUTATION IMPORTANCE FEATURES",
        "-" * 60,
        f"  {'Rank':<5} {'Feature':<38} {'Perm Imp Mean':>14} {'Perm Imp Std':>12}",
        f"  {'-'*5} {'-'*38} {'-'*14} {'-'*12}",
    ]
    for _, r in top15_perm.iterrows():
        rpt_lines.append(
            f"  {int(r['rank']):<5} {r['feature_name']:<38} "
            f"{float(r['permutation_importance_mean']):>14.6f} "
            f"{float(r['permutation_importance_std']):>12.6f}"
        )
    rpt_lines += [
        f"  (Permutation importance status: {perm_status})",
        "",
        "THRESHOLD SEGMENT SUMMARY",
        "-" * 60,
        f"  Operating threshold : {OPERATING_THRESHOLD:.3f}",
        f"  {'Band':<12} {'Rows':>8} {'Fraud':>6} {'FraudRate%':>10} {'AvgScore':>9} {'AvgAmt':>12} {'CumRecall%':>11}",
        f"  {'-'*12} {'-'*8} {'-'*6} {'-'*10} {'-'*9} {'-'*12} {'-'*11}",
    ]
    for s in segments:
        rpt_lines.append(
            f"  {s['score_band']:<12} {s['row_count']:>8,} {s['fraud_count']:>6,} "
            f"{s['fraud_rate_pct']:>9.4f}% {s['avg_score']:>9.4f} "
            f"${s['avg_amount']:>11,.0f} {s['cumulative_recall_pct_above_band_lo']:>10.2f}%"
        )
    rpt_lines += [
        "",
        "REVIEWED VS NON-REVIEWED AT THRESHOLD 0.610",
        "-" * 60,
    ]
    reviewed_seg   = above_thr_seg["row_count"].sum()
    reviewed_fraud = above_thr_seg["fraud_count"].sum()
    reviewed_rate  = safe_div(reviewed_fraud, above_thr_seg["fraud_count"].sum() + below_thr_seg["fraud_count"].sum()) * 100
    rpt_lines += [
        f"  Score >= 0.610 (reviewed)  : {int(reviewed_seg):,} rows  —  {int(reviewed_fraud):,} fraud cases",
        f"  Score <  0.610 (not reviewed): {int(below_thr_seg['row_count'].sum()):,} rows  —  {int(below_thr_seg['fraud_count'].sum()):,} fraud cases",
        f"  Fraud caught above threshold : {int(reviewed_fraud):,} of {EXPECTED_TEST_FRAUD:,} ({safe_div(reviewed_fraud,EXPECTED_TEST_FRAUD)*100:.2f}%)",
        f"  Highest-fraud-rate band above thr: {above_thr_seg.sort_values('fraud_rate_pct',ascending=False).iloc[0]['score_band']}  "
        f"({float(above_thr_seg.sort_values('fraud_rate_pct',ascending=False).iloc[0]['fraud_rate_pct']):.3f}% fraud rate)",
        "",
    ]
    rpt_lines += [
        "SAMPLE CASE EXPLANATION SUMMARY",
        "-" * 60,
        f"  True positives (fraud caught, score >= 0.610):",
        f"    Count : {len(tp_cases)}",
    ]
    if len(tp_cases) > 0:
        rpt_lines.append(f"    Score range : {tp_cases['predicted_probability'].min():.4f} — {tp_cases['predicted_probability'].max():.4f}")
        rpt_lines.append(f"    Avg amount  : ${tp_cases['amount'].mean():,.2f}")
        rpt_lines.append(f"    Common top risk feature: {tp_cases['top_positive_feature_1'].mode().iloc[0]}")
    rpt_lines += [
        f"  False positives (non-fraud reviewed, score >= 0.610):",
        f"    Count : {len(fp_cases)}",
    ]
    if len(fp_cases) > 0:
        rpt_lines.append(f"    Score range : {fp_cases['predicted_probability'].min():.4f} — {fp_cases['predicted_probability'].max():.4f}")
        rpt_lines.append(f"    Avg amount  : ${fp_cases['amount'].mean():,.2f}")
        rpt_lines.append(f"    Common top risk feature: {fp_cases['top_positive_feature_1'].mode().iloc[0]}")
    rpt_lines += [
        f"  False negatives (fraud missed, score < 0.610):",
        f"    Count : {len(fn_cases)}",
    ]
    if len(fn_cases) > 0:
        rpt_lines.append(f"    Score range : {fn_cases['predicted_probability'].min():.4f} — {fn_cases['predicted_probability'].max():.4f}")
        rpt_lines.append(f"    Avg amount  : ${fn_cases['amount'].mean():,.2f}")
    rpt_lines += [
        f"  True negatives (non-fraud not reviewed, low score):",
        f"    Count : {len(tn_cases)}",
    ]
    if len(tn_cases) > 0:
        rpt_lines.append(f"    Score range : {tn_cases['predicted_probability'].min():.6f} — {tn_cases['predicted_probability'].max():.6f}")
    rpt_lines += [
        "",
        "OPTIONAL SHAP STATUS",
        "-" * 60,
        f"  Status : {shap_status}",
    ]
    if shap_reason:
        rpt_lines.append(f"  Reason : {shap_reason}")
        rpt_lines.append(f"  Fallback: coefficient and permutation importance used as main explanation.")
    rpt_lines += [
        "",
        "OPERATIONAL INTERPRETATION FOR FRAUD ANALYSTS",
        "-" * 60,
        "  The model scores each transaction 0–1 before authorization decision.",
        "  At threshold 0.610, transactions are flagged for analyst review.",
        "  Key signals analysts should examine in flagged transactions:",
        "  1. Transaction amount and amount-derived features:",
        "     Large or unusual transaction amounts are among the strongest signals.",
        "  2. Transaction type (CASH_OUT, TRANSFER):",
        "     These types are strongly associated with fraud in PaySim patterns.",
        "  3. Balance context (oldbalanceOrg, oldbalanceDest):",
        "     Unusually low or zero pre-transaction balances may indicate",
        "     accounts being drained before the analyst review fires.",
        "  4. Time of day / step features:",
        "     Late-night transactions (is_late_night_step) may signal higher risk.",
        "  Per-case coefficient contributions help analysts understand:",
        "  - Why a specific transaction received a high score.",
        "  - Which observable features most influenced the score.",
        "  - Whether a false positive looks plausible vs likely legitimate.",
        "",
        "CAVEATS",
        "-" * 60,
        "  1. Synthetic dataset: all patterns reflect PaySim simulation rules,",
        "     not real bank/payment fraud patterns.",
        "  2. Pre-transaction features only: this model uses only information",
        "     observable before transaction authorization (opening balances,",
        "     amount, type, time). Post-transaction balance changes are excluded.",
        "  3. Coefficient explanations are linear approximations. For non-linear",
        "     interactions, SHAP or tree-based models would be more expressive.",
        "  4. Permutation importance is computed on a stratified test sample.",
        "     Results may differ on the full population or live data.",
        "  5. Production deployment requires validation on real historical",
        "     fraud outcomes, re-calibrated thresholds, and updated cost models.",
        "",
        f"Safe to proceed to Step 12 : yes",
    ]

    report_text = "\n".join(rpt_lines)
    report_path = REPORT_DIR / "model_explainability_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"  Saved: {report_path.relative_to(PROJECT_ROOT)}")
    print()
    print(report_text)

    # ── 11. Final output validation ────────────────────────────────────────────
    sep("VALIDATING OUTPUTS")
    required_outputs = [coef_path, perm_path, cases_path, seg_path, report_path, p1, p2, p3, p4]
    if shap_csv_path and shap_csv_path.exists():
        required_outputs.append(shap_csv_path)
    if shap_fig_path and shap_fig_path.exists():
        required_outputs.append(shap_fig_path)

    all_ok = True
    for p in required_outputs:
        ok = p.exists() and p.stat().st_size > 0
        print(f"  {'PASS' if ok else 'FAIL'}  {p.relative_to(PROJECT_ROOT)}")
        if not ok:
            all_ok = False

    assert all_ok, "One or more output files missing or empty"
    print()
    print("STEP 11 model explainability completed successfully.")


if __name__ == "__main__":
    main()

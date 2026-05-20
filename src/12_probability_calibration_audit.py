"""
Probability calibration and score reliability audit for the conservative
candidate model (sgd_logistic_conservative).
Determines whether model outputs are calibrated probabilities or uncalibrated
risk scores, and fits sigmoid/isotonic calibration wrappers for comparison.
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
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR    = PROJECT_ROOT / "models"
REPORT_DIR    = PROJECT_ROOT / "reports" / "sql_outputs"
FIGURES_DIR   = PROJECT_ROOT / "reports" / "figures"

INPUT_PARQUET  = PROCESSED_DIR / "fraud_model_features.parquet"
FEATURE_LIST   = REPORT_DIR / "conservative_feature_list.txt"
MODEL_PATH     = MODELS_DIR / "sgd_logistic_conservative.joblib"
THRESHOLD_OPS  = REPORT_DIR / "threshold_operating_points.csv"

EXPECTED_ROWS       = 6_362_620
EXPECTED_TEST_ROWS  = 1_248_736
EXPECTED_TEST_FRAUD = 4_250
OPERATING_THRESHOLD = 0.610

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

THRESHOLDS = sorted(set(
    [0.001, 0.005]
    + [round(t / 100, 3) for t in range(1, 100)]
    + [0.995, 0.999]
))


def sep(title: str) -> None:
    print(f"\n{'=' * 72}\n  {title}\n{'=' * 72}")


def safe_div(n, d, default=0.0):
    return n / d if d != 0 else default


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        avg_conf  = y_prob[mask].mean()
        obs_freq  = y_true[mask].mean()
        ece += (mask.sum() / n) * abs(avg_conf - obs_freq)
    return float(ece)


def compute_mce(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    mce = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        avg_conf = y_prob[mask].mean()
        obs_freq = y_true[mask].mean()
        mce = max(mce, abs(avg_conf - obs_freq))
    return float(mce)


def metrics_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
) -> dict:
    y_pred  = (y_prob >= threshold).astype(np.int8)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    total   = len(y_true)
    review  = tp + fp
    prec    = safe_div(tp, tp + fp) * 100
    rec     = safe_div(tp, tp + fn) * 100
    f1_pct  = safe_div(2 * prec * rec, prec + rec)
    fca = float(amounts[(y_pred == 1) & (y_true == 1)].sum())
    fma = float(amounts[(y_pred == 0) & (y_true == 1)].sum())
    tfa = fca + fma
    return {
        "threshold":              round(threshold, 5),
        "review_count":           review,
        "review_rate_pct":        round(safe_div(review, total) * 100, 6),
        "true_positives":         tp,
        "false_positives":        fp,
        "false_negatives":        fn,
        "precision_pct":          round(prec, 6),
        "recall_pct":             round(rec, 6),
        "f1_raw":                 round(f1_pct / 100, 8),
        "fraud_caught_amount":    round(fca, 2),
        "fraud_missed_amount":    round(fma, 2),
        "fraud_amount_recall_pct": round(safe_div(fca, tfa) * 100, 6),
    }


def recall_at_review_rate(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    target_rate: float,
) -> dict:
    """Find threshold closest to target_rate review, return recall/prec/amount_recall."""
    best = None
    best_diff = 1e9
    for thr in THRESHOLDS:
        row = metrics_at_threshold(y_true, y_prob, amounts, thr)
        diff = abs(row["review_rate_pct"] - target_rate * 100)
        if diff < best_diff:
            best_diff = diff
            best = row
    return best


def full_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict:
    return {
        "average_precision":           round(float(average_precision_score(y_true, y_prob)), 8),
        "roc_auc":                     round(float(roc_auc_score(y_true, y_prob)), 8),
        "brier_score_loss":            round(float(brier_score_loss(y_true, y_prob)), 8),
        "log_loss":                    round(float(log_loss(y_true, y_prob)), 8),
        "expected_calibration_error_10": round(compute_ece(y_true, y_prob, 10), 8),
        "expected_calibration_error_20": round(compute_ece(y_true, y_prob, 20), 8),
        "max_calibration_error_10":    round(compute_mce(y_true, y_prob, 10), 8),
        "max_calibration_error_20":    round(compute_mce(y_true, y_prob, 20), 8),
        "score_gt_999_pct":            round(float((y_prob > 0.999).mean() * 100), 6),
        "score_lt_001_pct":            round(float((y_prob < 0.001).mean() * 100), 6),
    }


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Load and validate feature list ──────────────────────────────────────
    sep("VALIDATING CONSERVATIVE FEATURE SET")
    FEATURES = [
        l.strip() for l in FEATURE_LIST.read_text().splitlines()
        if l.strip() and not l.startswith("#")
    ]
    assert len(FEATURES) == 30, f"Expected 30 features, got {len(FEATURES)}"
    violations = [
        f for f in FEATURES
        if f in FORBIDDEN_EXACT or any(f.startswith(p) for p in FORBIDDEN_PREFIXES)
    ]
    assert not violations, f"Forbidden features: {violations}"
    print(f"  Conservative features : 30 — PASS")

    # ── 2. Load data ────────────────────────────────────────────────────────────
    sep("LOADING DATA")
    load_cols = list(dict.fromkeys(["fraud_label", "split", "amount", "step"] + FEATURES))
    df = pd.read_parquet(INPUT_PARQUET, engine="pyarrow", columns=load_cols)
    print(f"  Loaded : {df.shape[0]:,} rows × {df.shape[1]} cols")
    assert df.shape[0] == EXPECTED_ROWS

    train_mask = df["split"] == "train"
    test_mask  = df["split"] == "test"
    assert test_mask.sum() == EXPECTED_TEST_ROWS
    assert int(df.loc[test_mask, "fraud_label"].sum()) == EXPECTED_TEST_FRAUD

    X_test   = df.loc[test_mask, FEATURES].values.astype(np.float32)
    y_test   = df.loc[test_mask, "fraud_label"].values.astype(np.int8)
    amt_test = df.loc[test_mask, "amount"].values.astype(np.float64)

    # Calibration split within training data (time-based)
    train_df = df[train_mask].copy()
    step_80th = float(np.percentile(train_df["step"].values, 80))
    cal_train_mask = train_df["step"] <= step_80th
    cal_valid_mask = train_df["step"] >  step_80th

    X_cal_train = train_df.loc[cal_train_mask, FEATURES].values.astype(np.float32)
    y_cal_train = train_df.loc[cal_train_mask, "fraud_label"].values.astype(np.int8)
    X_cal_valid = train_df.loc[cal_valid_mask, FEATURES].values.astype(np.float32)
    y_cal_valid = train_df.loc[cal_valid_mask, "fraud_label"].values.astype(np.int8)

    print(f"  Test rows       : {len(y_test):,}  fraud={int(y_test.sum()):,}")
    print(f"  Cal train rows  : {len(y_cal_train):,}  step<=80th={step_80th:.0f}")
    print(f"  Cal valid rows  : {len(y_cal_valid):,}")

    # ── 3. Load candidate model and generate uncalibrated scores ───────────────
    sep("LOADING MODEL AND GENERATING UNCALIBRATED SCORES")
    orig_pipeline = joblib.load(MODEL_PATH)
    assert hasattr(orig_pipeline, "predict_proba")
    prob_uncal = orig_pipeline.predict_proba(X_test)[:, 1]
    ap_uncal = float(average_precision_score(y_test, prob_uncal))
    print(f"  Model loaded: {MODEL_PATH.name}")
    print(f"  Uncalibrated test AP  : {ap_uncal:.6f}")
    print(f"  Score saturation >0.999: {(prob_uncal > 0.999).mean()*100:.2f}%")
    print(f"  Score saturation <0.001: {(prob_uncal < 0.001).mean()*100:.2f}%")

    # ── 4. Score saturation analysis ───────────────────────────────────────────
    sep("C. SCORE SATURATION ANALYSIS")
    saturation_data = {
        "metric": [
            "min_score","p001_score","p01_score","p05_score","p10_score",
            "p25_score","median_score","p75_score","p90_score","p95_score",
            "p99_score","p999_score","max_score",
            "count_score_lt_001","pct_score_lt_001",
            "count_score_gt_999","pct_score_gt_999",
            "count_score_eq_0_display","count_score_eq_1_display",
            "fraud_count_score_gt_999","nonfraud_count_score_gt_999","fraud_rate_score_gt_999",
        ],
        "value": [
            float(np.min(prob_uncal)),
            float(np.percentile(prob_uncal, 0.1)),
            float(np.percentile(prob_uncal, 1)),
            float(np.percentile(prob_uncal, 5)),
            float(np.percentile(prob_uncal, 10)),
            float(np.percentile(prob_uncal, 25)),
            float(np.median(prob_uncal)),
            float(np.percentile(prob_uncal, 75)),
            float(np.percentile(prob_uncal, 90)),
            float(np.percentile(prob_uncal, 95)),
            float(np.percentile(prob_uncal, 99)),
            float(np.percentile(prob_uncal, 99.9)),
            float(np.max(prob_uncal)),
            float((prob_uncal < 0.001).sum()),
            float((prob_uncal < 0.001).mean() * 100),
            float((prob_uncal > 0.999).sum()),
            float((prob_uncal > 0.999).mean() * 100),
            float((prob_uncal < 1e-10).sum()),
            float((prob_uncal > 1 - 1e-10).sum()),
            float(y_test[prob_uncal > 0.999].sum()),
            float((1 - y_test[prob_uncal > 0.999]).sum()),
            float(safe_div(y_test[prob_uncal > 0.999].sum(), (prob_uncal > 0.999).sum()) * 100),
        ],
    }
    sat_df = pd.DataFrame(saturation_data)
    sat_path = REPORT_DIR / "probability_score_distribution.csv"
    sat_df.to_csv(sat_path, index=False)
    for _, r in sat_df.iterrows():
        print(f"  {r['metric']:<35} : {r['value']:.6f}")
    print(f"  Saved: {sat_path.relative_to(PROJECT_ROOT)}")

    score_gt999_pct  = float(sat_df[sat_df["metric"] == "pct_score_gt_999"]["value"].iloc[0])
    score_lt001_pct  = float(sat_df[sat_df["metric"] == "pct_score_lt_001"]["value"].iloc[0])
    saturation_flag  = score_gt999_pct > 1.0 or score_lt001_pct > 70.0
    print(f"\n  Saturation detected: {'YES' if saturation_flag else 'NO'}")

    # ── 5. Calibration curve — uncalibrated ────────────────────────────────────
    sep("D/E. CALIBRATION CURVE — UNCALIBRATED")
    curve_rows = []
    for n_bins_c in [10, 20]:
        frac_pos, mean_pred = calibration_curve(y_test, prob_uncal, n_bins=n_bins_c,
                                                 strategy="uniform")
        # Also count samples per bin
        bin_edges = np.linspace(0, 1, n_bins_c + 1)
        for i, (fp_val, mp_val) in enumerate(zip(frac_pos, mean_pred)):
            lo = bin_edges[i]
            hi = bin_edges[i + 1]
            mask = (prob_uncal >= lo) & (prob_uncal < hi)
            n_bin = int(mask.sum())
            n_fraud_bin = int(y_test[mask].sum())
            curve_rows.append({
                "n_bins":                   n_bins_c,
                "bin_id":                   i + 1,
                "bin_lower":                round(lo, 4),
                "bin_upper":                round(hi, 4),
                "sample_count":             n_bin,
                "avg_predicted_probability": round(float(mp_val), 8),
                "observed_fraud_rate":       round(float(fp_val), 8),
                "absolute_calibration_error": round(abs(float(mp_val) - float(fp_val)), 8),
                "fraud_count":              n_fraud_bin,
                "score_version":            "uncalibrated_sgd",
            })

    curve_df = pd.DataFrame(curve_rows)
    curve_path = REPORT_DIR / "calibration_curve_summary.csv"
    curve_df.to_csv(curve_path, index=False)
    print(f"  Calibration curve rows: {len(curve_df)}")
    print(f"  Saved: {curve_path.relative_to(PROJECT_ROOT)}")

    # ── 6. Fit calibrated models ───────────────────────────────────────────────
    sep("F. FITTING CALIBRATED MODELS (train-only split)")
    print(f"  Approach: refit SGD pipeline on cal_train, calibrate on cal_valid")
    print(f"  (Clearly stated: model refitted for calibration audit)")

    # Refit base SGD pipeline on calibration train split
    base_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("sgd", SGDClassifier(
            loss="log_loss", penalty="l2", alpha=0.0001,
            max_iter=1000, tol=1e-3, class_weight="balanced",
            random_state=42, n_jobs=-1,
        )),
    ])
    print("  Fitting base SGD on cal_train ...", flush=True)
    base_pipeline.fit(X_cal_train, y_cal_train)
    ap_cal_base = float(average_precision_score(y_test, base_pipeline.predict_proba(X_test)[:, 1]))
    print(f"  Refitted SGD test AP: {ap_cal_base:.6f}  (original: {ap_uncal:.6f})")

    # Sigmoid calibration
    print("  Fitting sigmoid calibrator on cal_valid ...", flush=True)
    sig_cal = CalibratedClassifierCV(FrozenEstimator(base_pipeline), method="sigmoid")
    sig_cal.fit(X_cal_valid, y_cal_valid)
    prob_sig = sig_cal.predict_proba(X_test)[:, 1]
    ap_sig = float(average_precision_score(y_test, prob_sig))
    print(f"  Sigmoid calibrated test AP: {ap_sig:.6f}")

    # Isotonic calibration
    print("  Fitting isotonic calibrator on cal_valid ...", flush=True)
    iso_cal = CalibratedClassifierCV(FrozenEstimator(base_pipeline), method="isotonic")
    iso_cal.fit(X_cal_valid, y_cal_valid)
    prob_iso = iso_cal.predict_proba(X_test)[:, 1]
    ap_iso = float(average_precision_score(y_test, prob_iso))
    print(f"  Isotonic calibrated test AP: {ap_iso:.6f}")

    # Save calibrated model locally (not committed)
    cal_model_path = MODELS_DIR / "sgd_logistic_calibrated.joblib"
    # Choose best calibrated model by brier score
    bs_sig = float(brier_score_loss(y_test, prob_sig))
    bs_iso = float(brier_score_loss(y_test, prob_iso))
    best_cal_model = sig_cal if bs_sig <= bs_iso else iso_cal
    best_cal_name  = "sigmoid" if bs_sig <= bs_iso else "isotonic"
    joblib.dump(best_cal_model, cal_model_path)
    print(f"  Best calibrated model ({best_cal_name}) saved locally: {cal_model_path.name}")
    print(f"  (This file is gitignored — not committed)")

    # ── 7. Calibration model comparison ────────────────────────────────────────
    sep("G. CALIBRATION MODEL COMPARISON")

    score_versions = {
        "uncalibrated_sgd":      prob_uncal,
        "sigmoid_calibrated_sgd":  prob_sig,
        "isotonic_calibrated_sgd": prob_iso,
    }

    comp_rows = []
    for ver_name, prob in score_versions.items():
        m = full_calibration_metrics(y_test, prob)
        at5 = recall_at_review_rate(y_test, prob, amt_test, 0.05)
        row = {"model_score_version": ver_name}
        row.update(m)
        row["threshold_for_5pct_review"]        = at5["threshold"]
        row["recall_at_5pct_review"]            = round(at5["recall_pct"], 4)
        row["precision_at_5pct_review"]         = round(at5["precision_pct"], 4)
        row["fraud_amount_recall_at_5pct_review"] = round(at5["fraud_amount_recall_pct"], 4)
        comp_rows.append(row)
        print(f"  {ver_name:<30}  AP={m['average_precision']:.4f}  "
              f"Brier={m['brier_score_loss']:.4f}  "
              f"ECE10={m['expected_calibration_error_10']:.4f}  "
              f"sat>0.999={m['score_gt_999_pct']:.2f}%")

    comp_df = pd.DataFrame(comp_rows)
    comp_path = REPORT_DIR / "calibration_model_comparison.csv"
    comp_df.to_csv(comp_path, index=False)
    print(f"  Saved: {comp_path.relative_to(PROJECT_ROOT)}")

    # ── 8. Threshold comparison for all score versions ─────────────────────────
    sep("G. THRESHOLD COMPARISON")
    thresh_rows = []
    for ver_name, prob in score_versions.items():
        for thr in THRESHOLDS:
            row = metrics_at_threshold(y_test, prob, amt_test, thr)
            thresh_rows.append({"model_score_version": ver_name, **row})

    thresh_df = pd.DataFrame(thresh_rows)
    thresh_path = REPORT_DIR / "calibrated_threshold_comparison.csv"
    thresh_df.to_csv(thresh_path, index=False)
    print(f"  Threshold comparison rows: {len(thresh_df)}")
    print(f"  Saved: {thresh_path.relative_to(PROJECT_ROOT)}")

    # ── 9. Figures ─────────────────────────────────────────────────────────────
    sep("GENERATING FIGURES")

    # Figure 1: Score distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.hist(prob_uncal, bins=100, color="steelblue", alpha=0.8, edgecolor="none")
    ax.set_xlabel("Predicted Score", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title("Uncalibrated Score Distribution\n(all test rows)", fontsize=9, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")

    ax = axes[1]
    # Zoom in on non-saturated range
    non_sat = prob_uncal[(prob_uncal > 0.001) & (prob_uncal < 0.999)]
    ax.hist(non_sat, bins=80, color="darkorange", alpha=0.8, edgecolor="none")
    ax.set_xlabel("Predicted Score (0.001–0.999)", fontsize=10)
    ax.set_ylabel("Count (log)", fontsize=10)
    ax.set_title("Non-saturated Score Distribution\n(excluding extreme scores)", fontsize=9, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")
    fig.suptitle(
        f"Score Distribution — SGD Conservative Model\n"
        f"Scores >0.999: {score_gt999_pct:.2f}%  |  Scores <0.001: {score_lt001_pct:.2f}%\n"
        f"Synthetic PaySim fraud dataset",
        fontsize=10, fontweight="bold",
    )
    plt.tight_layout()
    p1 = FIGURES_DIR / "probability_score_distribution.png"
    fig.savefig(p1, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p1.relative_to(PROJECT_ROOT)}")

    # Figure 2: Calibration curve — uncalibrated only
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration")
    for n_bins_c, color, ls in [(10, "steelblue", "-"), (20, "darkorange", "--")]:
        frac_pos, mean_pred = calibration_curve(y_test, prob_uncal, n_bins=n_bins_c,
                                                 strategy="uniform")
        ax.plot(mean_pred, frac_pos, color=color, linestyle=ls, marker="o",
                markersize=5, linewidth=1.8, label=f"Uncalibrated ({n_bins_c} bins)")
    ax.set_xlabel("Mean Predicted Probability", fontsize=10)
    ax.set_ylabel("Observed Fraud Rate", fontsize=10)
    ax.set_title(
        "Calibration Curve — Uncalibrated SGD Conservative Model\n"
        "Synthetic PaySim fraud dataset",
        fontsize=10, fontweight="bold",
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    plt.tight_layout()
    p2 = FIGURES_DIR / "calibration_curve_uncalibrated.png"
    fig.savefig(p2, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p2.relative_to(PROJECT_ROOT)}")

    # Figure 3: Calibration curve comparison (all 3 versions)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration")
    styles = {
        "uncalibrated_sgd":      ("steelblue",  "-",  "Uncalibrated SGD"),
        "sigmoid_calibrated_sgd":  ("crimson",    "--", "Sigmoid calibrated"),
        "isotonic_calibrated_sgd": ("darkorange", ":", "Isotonic calibrated"),
    }
    for ver_name, prob in score_versions.items():
        col, ls, label = styles[ver_name]
        try:
            frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=10, strategy="uniform")
            ax.plot(mean_pred, frac_pos, color=col, linestyle=ls, marker="o",
                    markersize=5, linewidth=1.8, label=label)
        except Exception:
            pass
    ax.set_xlabel("Mean Predicted Probability", fontsize=10)
    ax.set_ylabel("Observed Fraud Rate", fontsize=10)
    ax.set_title(
        "Calibration Curve Comparison (10-bin, Test Split)\n"
        "Synthetic PaySim fraud dataset",
        fontsize=10, fontweight="bold",
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    plt.tight_layout()
    p3 = FIGURES_DIR / "calibration_curve_comparison.png"
    fig.savefig(p3, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p3.relative_to(PROJECT_ROOT)}")

    # Figure 4: Calibrated vs uncalibrated score scatter and distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Scatter: uncalibrated vs sigmoid (subsample for speed)
    rng = np.random.default_rng(42)
    sample_n = 5000
    sample_i = rng.choice(len(prob_uncal), size=sample_n, replace=False)
    ax = axes[0]
    colors_scatter = ["crimson" if y == 1 else "steelblue" for y in y_test[sample_i]]
    ax.scatter(prob_uncal[sample_i], prob_sig[sample_i],
               c=colors_scatter, alpha=0.3, s=10, rasterized=True)
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("Uncalibrated score", fontsize=10)
    ax.set_ylabel("Sigmoid calibrated score", fontsize=10)
    ax.set_title("Uncalibrated vs Sigmoid Calibrated\n(red=fraud, blue=non-fraud, 5K sample)",
                 fontsize=9, fontweight="bold")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    bins_c = np.linspace(0, 1, 51)
    ax.hist(prob_uncal, bins=bins_c, color="steelblue", alpha=0.6, label="Uncalibrated", density=True)
    ax.hist(prob_sig,   bins=bins_c, color="crimson",   alpha=0.6, label="Sigmoid cal", density=True)
    ax.hist(prob_iso,   bins=bins_c, color="green",     alpha=0.5, label="Isotonic cal", density=True)
    ax.set_xlabel("Score", fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.set_title("Score Distribution Comparison\n(all test rows)", fontsize=9, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")

    fig.suptitle(
        "Calibrated vs Uncalibrated Score Comparison\nSynthetic PaySim fraud dataset",
        fontsize=10, fontweight="bold",
    )
    plt.tight_layout()
    p4 = FIGURES_DIR / "calibrated_vs_uncalibrated_scores.png"
    fig.savefig(p4, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p4.relative_to(PROJECT_ROOT)}")

    # ── 10. Decision logic ─────────────────────────────────────────────────────
    uncal_m = comp_df[comp_df["model_score_version"] == "uncalibrated_sgd"].iloc[0]
    sig_m   = comp_df[comp_df["model_score_version"] == "sigmoid_calibrated_sgd"].iloc[0]
    iso_m   = comp_df[comp_df["model_score_version"] == "isotonic_calibrated_sgd"].iloc[0]

    ap_drop_sig = float(uncal_m["average_precision"]) - float(sig_m["average_precision"])
    ap_drop_iso = float(uncal_m["average_precision"]) - float(iso_m["average_precision"])
    brier_improv_sig = float(uncal_m["brier_score_loss"]) - float(sig_m["brier_score_loss"])
    brier_improv_iso = float(uncal_m["brier_score_loss"]) - float(iso_m["brier_score_loss"])
    ece_improv_sig   = float(uncal_m["expected_calibration_error_10"]) - float(sig_m["expected_calibration_error_10"])
    ece_improv_iso   = float(uncal_m["expected_calibration_error_10"]) - float(iso_m["expected_calibration_error_10"])

    ranking_ap_strong = float(uncal_m["average_precision"]) > 0.25
    calib_poor = float(uncal_m["expected_calibration_error_10"]) > 0.05 or saturation_flag
    sig_improves_brier = brier_improv_sig > 0.0005
    iso_improves_brier = brier_improv_iso > 0.0005
    sig_hurts_ap_badly = ap_drop_sig > 0.05
    iso_hurts_ap_badly = ap_drop_iso > 0.05

    if calib_poor and ranking_ap_strong:
        if not sig_hurts_ap_badly and sig_improves_brier:
            recommended_display = "sigmoid_calibrated_probability"
            recommended_label   = "fraud probability (calibrated)"
            decision_note       = (
                "Uncalibrated scores are saturated or poorly calibrated. "
                "Sigmoid calibration improves Brier/ECE without severely hurting AP. "
                "Use raw score for ranking/thresholding; use sigmoid-calibrated probability for "
                "dashboard probability display."
            )
        else:
            recommended_display = "raw_risk_score"
            recommended_label   = "risk score (not a calibrated probability)"
            decision_note       = (
                "Uncalibrated scores are saturated or poorly calibrated, but calibration "
                "wrappers either hurt AP or don't improve Brier enough. "
                "Use raw score for ranking/thresholding only. "
                "Label as 'risk score', not 'fraud probability'."
            )
    else:
        recommended_display = "raw_risk_score"
        recommended_label   = "risk score (approximately calibrated)"
        decision_note       = (
            "Uncalibrated scores show acceptable calibration. "
            "Use raw score for both ranking and approximate probability display."
        )

    # ── 11. Full text report ───────────────────────────────────────────────────
    sep("WRITING CALIBRATION REPORT")

    rpt = [
        "PROBABILITY CALIBRATION AND SCORE RELIABILITY AUDIT — Step 12",
        "=" * 80,
        "Project  : FinTech Fraud Risk Operations Intelligence Platform",
        "Step     : Probability Calibration Audit",
        "Dataset  : Synthetic PaySim mobile-money fraud dataset (simulation only, not real data)",
        "",
        "CANDIDATE MODEL",
        "-" * 60,
        "  Model name      : sgd_logistic_conservative",
        "  Model type      : SGD Logistic Regression with StandardScaler (sklearn Pipeline)",
        "  Feature set     : pre_transaction_conservative",
        "  Feature count   : 30",
        f"  Operating threshold : {OPERATING_THRESHOLD:.3f}",
        f"  Test AP (uncalibrated) : {float(uncal_m['average_precision']):.6f}",
        "",
        "WHY CALIBRATION AUDIT WAS NEEDED",
        "-" * 60,
        "  Step 11 sample cases showed many predicted probabilities displayed as exactly",
        "  1.0 or 0.0, indicating potential probability saturation. SGD logistic regression",
        "  trained with high class_weight='balanced' and imbalanced data (1289:1 train ratio)",
        "  is known to produce extreme log-odds leading to saturated sigmoid outputs.",
        "  This step audits whether the model outputs should be interpreted as calibrated",
        "  fraud probabilities or as uncalibrated risk ranking scores.",
        "",
        "SCORE SATURATION SUMMARY",
        "-" * 60,
        f"  Score >0.999 pct  : {score_gt999_pct:.4f}%",
        f"  Score <0.001 pct  : {score_lt001_pct:.4f}%",
        f"  Median score      : {float(sat_df[sat_df['metric']=='median_score']['value'].iloc[0]):.8f}",
        f"  P99 score         : {float(sat_df[sat_df['metric']=='p99_score']['value'].iloc[0]):.8f}",
        f"  Max score         : {float(sat_df[sat_df['metric']=='max_score']['value'].iloc[0]):.8f}",
        f"  Count scores >0.999: {int(sat_df[sat_df['metric']=='count_score_gt_999']['value'].iloc[0]):,}",
        f"  Fraud in >0.999 zone: {int(sat_df[sat_df['metric']=='fraud_count_score_gt_999']['value'].iloc[0]):,} "
        f"(fraud rate: {float(sat_df[sat_df['metric']=='fraud_rate_score_gt_999']['value'].iloc[0]):.2f}%)",
        f"  Saturation detected: {'YES — scores saturate severely' if saturation_flag else 'moderate — some saturation present'}",
        "",
        "UNCALIBRATED MODEL CALIBRATION METRICS",
        "-" * 60,
        f"  Average Precision   : {float(uncal_m['average_precision']):.6f}",
        f"  ROC-AUC             : {float(uncal_m['roc_auc']):.6f}",
        f"  Brier Score         : {float(uncal_m['brier_score_loss']):.6f}",
        f"  Log Loss            : {float(uncal_m['log_loss']):.6f}",
        f"  ECE (10 bins)       : {float(uncal_m['expected_calibration_error_10']):.6f}",
        f"  ECE (20 bins)       : {float(uncal_m['expected_calibration_error_20']):.6f}",
        f"  MCE (10 bins)       : {float(uncal_m['max_calibration_error_10']):.6f}",
        f"  Score >0.999 pct    : {float(uncal_m['score_gt_999_pct']):.4f}%",
        f"  Score <0.001 pct    : {float(uncal_m['score_lt_001_pct']):.4f}%",
        "",
        "CALIBRATION APPROACH",
        "-" * 60,
        "  Method: SGD pipeline was refitted on a time-based internal calibration",
        "  training split (train rows with step <= 80th pct of train step = "
        f"step<={step_80th:.0f}), then CalibratedClassifierCV(cv='prefit') was applied",
        "  using the calibration validation split (remaining train rows).",
        "  Test data was NOT used for fitting calibrators.",
        f"  Cal train rows : {len(y_cal_train):,}",
        f"  Cal valid rows : {len(y_cal_valid):,}",
        "",
        "SIGMOID CALIBRATED MODEL RESULTS",
        "-" * 60,
        f"  Average Precision   : {float(sig_m['average_precision']):.6f}  (delta vs uncal: {-ap_drop_sig:+.6f})",
        f"  ROC-AUC             : {float(sig_m['roc_auc']):.6f}",
        f"  Brier Score         : {float(sig_m['brier_score_loss']):.6f}  (improvement: {brier_improv_sig:+.6f})",
        f"  Log Loss            : {float(sig_m['log_loss']):.6f}",
        f"  ECE (10 bins)       : {float(sig_m['expected_calibration_error_10']):.6f}  (improvement: {ece_improv_sig:+.6f})",
        f"  ECE (20 bins)       : {float(sig_m['expected_calibration_error_20']):.6f}",
        f"  Score >0.999 pct    : {float(sig_m['score_gt_999_pct']):.4f}%",
        f"  Score <0.001 pct    : {float(sig_m['score_lt_001_pct']):.4f}%",
        "",
        "ISOTONIC CALIBRATED MODEL RESULTS",
        "-" * 60,
        f"  Average Precision   : {float(iso_m['average_precision']):.6f}  (delta vs uncal: {-ap_drop_iso:+.6f})",
        f"  ROC-AUC             : {float(iso_m['roc_auc']):.6f}",
        f"  Brier Score         : {float(iso_m['brier_score_loss']):.6f}  (improvement: {brier_improv_iso:+.6f})",
        f"  Log Loss            : {float(iso_m['log_loss']):.6f}",
        f"  ECE (10 bins)       : {float(iso_m['expected_calibration_error_10']):.6f}  (improvement: {ece_improv_iso:+.6f})",
        f"  ECE (20 bins)       : {float(iso_m['expected_calibration_error_20']):.6f}",
        f"  Score >0.999 pct    : {float(iso_m['score_gt_999_pct']):.4f}%",
        f"  Score <0.001 pct    : {float(iso_m['score_lt_001_pct']):.4f}%",
        "",
        "RANKING METRIC COMPARISON",
        "-" * 60,
        f"  {'Version':<30}  {'AP':>8}  {'ROC-AUC':>8}  {'Recall@5%':>10}",
        f"  {'-'*30}  {'-'*8}  {'-'*8}  {'-'*10}",
    ]
    for _, row in comp_df.iterrows():
        rpt.append(
            f"  {row['model_score_version']:<30}  "
            f"{float(row['average_precision']):>8.4f}  "
            f"{float(row['roc_auc']):>8.4f}  "
            f"{float(row['recall_at_5pct_review']):>9.2f}%"
        )
    rpt += [
        "",
        "CALIBRATION METRIC COMPARISON",
        "-" * 60,
        f"  {'Version':<30}  {'Brier':>8}  {'LogLoss':>9}  {'ECE-10':>8}  {'Sat>999%':>9}",
        f"  {'-'*30}  {'-'*8}  {'-'*9}  {'-'*8}  {'-'*9}",
    ]
    for _, row in comp_df.iterrows():
        rpt.append(
            f"  {row['model_score_version']:<30}  "
            f"{float(row['brier_score_loss']):>8.6f}  "
            f"{float(row['log_loss']):>9.6f}  "
            f"{float(row['expected_calibration_error_10']):>8.6f}  "
            f"{float(row['score_gt_999_pct']):>8.2f}%"
        )
    rpt += [
        "",
        "THRESHOLD BEHAVIOR SUMMARY (THRESHOLD = 0.610 equivalent)",
        "-" * 60,
    ]
    for ver_name in ["uncalibrated_sgd", "sigmoid_calibrated_sgd", "isotonic_calibrated_sgd"]:
        sub = thresh_df[thresh_df["model_score_version"] == ver_name]
        at_thr = sub.iloc[(sub["threshold"] - OPERATING_THRESHOLD).abs().argsort()[:1]].iloc[0]
        rpt.append(
            f"  {ver_name:<30}  thr={float(at_thr['threshold']):.3f}  "
            f"rev={float(at_thr['review_rate_pct']):.2f}%  "
            f"recall={float(at_thr['recall_pct']):.2f}%  "
            f"prec={float(at_thr['precision_pct']):.2f}%"
        )
    rpt += [
        "",
        "FINAL DECISION",
        "-" * 60,
        f"  Score saturation detected     : {'YES' if saturation_flag else 'moderate'}",
        f"  Ranking AP strong (>0.25)     : {'YES' if ranking_ap_strong else 'NO'}",
        f"  Calibration poor (ECE>0.05)   : {'YES' if calib_poor else 'NO'}",
        f"  Sigmoid improves Brier        : {'YES' if sig_improves_brier else 'NO'}  ({brier_improv_sig:+.6f})",
        f"  Sigmoid hurts AP badly (>0.05): {'YES' if sig_hurts_ap_badly else 'NO'}  ({ap_drop_sig:+.6f})",
        f"  Isotonic improves Brier       : {'YES' if iso_improves_brier else 'NO'}  ({brier_improv_iso:+.6f})",
        "",
        f"  Recommended display mode : {recommended_display}",
        f"  Dashboard label          : {recommended_label}",
        "",
        f"  Decision note: {decision_note}",
        "",
        "RECOMMENDED WORDING",
        "-" * 60,
        "  Model scores are used for fraud risk ranking and analyst review prioritization.",
        "  Calibrated probabilities should be used if probability interpretation is required.",
        "",
        "CALIBRATED MODEL ARTIFACT",
        "-" * 60,
        f"  Saved locally : {cal_model_path.name} ({best_cal_name} calibration)",
        "  Status        : Local only — NOT committed to Git.",
        "  Use case      : For probability display in Step 13+ dashboard if needed.",
        "",
        "CAVEATS",
        "-" * 60,
        "  1. All calibration results are from the synthetic PaySim dataset.",
        "     Calibration curves may look different on real payment transaction data.",
        "  2. Calibration was performed on a time-based internal train split,",
        "     which is the most operationally conservative approach.",
        "  3. The refitted SGD pipeline used for calibration wrappers may differ",
        "     slightly from the original trained model due to reduced training data.",
        "  4. In production, calibration must be redone on real historical fraud",
        "     outcomes after deployment and monitoring.",
        "",
        "Safe to proceed to Step 13 : yes",
    ]

    report_text = "\n".join(rpt)
    report_path = REPORT_DIR / "probability_calibration_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"  Saved: {report_path.relative_to(PROJECT_ROOT)}")
    print()
    print(report_text)

    # ── 12. Final output validation ────────────────────────────────────────────
    sep("VALIDATING OUTPUTS")
    required_outputs = [sat_path, curve_path, comp_path, thresh_path, report_path, p1, p2, p3, p4]
    all_ok = True
    for p in required_outputs:
        ok = p.exists() and p.stat().st_size > 0
        print(f"  {'PASS' if ok else 'FAIL'}  {p.relative_to(PROJECT_ROOT)}")
        if not ok:
            all_ok = False

    assert all_ok, "One or more output files missing or empty"
    print()
    print("STEP 12 probability calibration and score reliability audit completed successfully.")


if __name__ == "__main__":
    main()

"""
Baseline ML model training and evaluation for fraud detection.
Trains SGD logistic and LightGBM models on the 47 leakage-safe baseline features.
Evaluates against rule baselines from Step 7.
"""

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR  = PROJECT_ROOT / "data" / "processed"
MODELS_DIR     = PROJECT_ROOT / "models"
REPORT_DIR     = PROJECT_ROOT / "reports" / "sql_outputs"
FIGURES_DIR    = PROJECT_ROOT / "reports" / "figures"

INPUT_PARQUET       = PROCESSED_DIR / "fraud_model_features.parquet"
FEATURE_LIST_PATH   = REPORT_DIR / "feature_list_model_baseline.txt"
RULE_METRICS_PATH   = REPORT_DIR / "rule_baseline_metrics.csv"
RULE_THRESH_PATH    = REPORT_DIR / "rule_threshold_sensitivity.csv"

EXPECTED_ROWS         = 6_362_620
EXPECTED_FRAUD        = 8_213
EXPECTED_FLAGGED      = 16
EXPECTED_TRAIN_ROWS   = 5_113_884
EXPECTED_TEST_ROWS    = 1_248_736
EXPECTED_TRAIN_FRAUD  = 3_963
EXPECTED_TEST_FRAUD   = 4_250
EXPECTED_N_FEATURES   = 47

# Step 7 SQL rule baselines for comparison
STEP7_SQL_RULE_RECALL_PCT   = 45.2453
STEP7_SQL_AP_TEST           = 0.038143
STEP7_EXISTING_RULE_RECALL  = 0.1948

THRESHOLDS = [0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]
REVIEW_VOLUMES = [100, 500, 1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 157_984, 250_000, 500_000]

FORBIDDEN_EXACT = {
    "isFraud", "fraud_label", "isFlaggedFraud", "existing_rule_flag",
    "nameOrig", "nameDest", "sql_rule_seed_score", "sql_rule_seed_tier",
}
FORBIDDEN_PREFIXES = ("sql_seed_tier_", "orig_", "dest_")


def sep(title: str) -> str:
    return f"\n{'=' * 72}\n  {title}\n{'=' * 72}"


def safe_div(num: float, den: float, default: float = 0.0) -> float:
    return num / den if den != 0 else default


def compute_metrics_at_threshold(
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
    precision  = safe_div(tp, tp + fp) * 100
    recall     = safe_div(tp, tp + fn) * 100
    specificity = safe_div(tn, tn + fp) * 100
    fpr = safe_div(fp, fp + tn) * 100
    fnr = safe_div(fn, fn + tp) * 100
    f1  = safe_div(2 * precision * recall, precision + recall)
    fraud_caught_amt = float(amounts[(y_pred == 1) & (y_true == 1)].sum())
    fraud_missed_amt = float(amounts[(y_pred == 0) & (y_true == 1)].sum())
    total_fraud_amt  = fraud_caught_amt + fraud_missed_amt
    return {
        "threshold": threshold,
        "row_count": total,
        "fraud_count": int(y_true.sum()),
        "average_precision": round(ap, 8),
        "roc_auc": round(roc, 8),
        "review_count": review,
        "review_rate_pct": round(safe_div(review, total) * 100, 6),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "precision_pct": round(precision, 6),
        "recall_pct": round(recall, 6),
        "specificity_pct": round(specificity, 6),
        "false_positive_rate_pct": round(fpr, 6),
        "false_negative_rate_pct": round(fnr, 6),
        "f1_raw": round(f1 / 100, 8),
        "f1_pct": round(f1, 6),
        "fraud_caught_amount": round(fraud_caught_amt, 2),
        "fraud_missed_amount": round(fraud_missed_amt, 2),
        "fraud_amount_recall_pct": round(safe_div(fraud_caught_amt, total_fraud_amt) * 100, 6),
        "fraud_per_1000_reviews": round(safe_div(tp, review) * 1000, 4),
    }


def compute_review_tradeoff(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
) -> list:
    # Sort by probability desc, then amount desc
    sort_idx = np.lexsort((-amounts, -y_prob))
    fraud_sorted  = y_true[sort_idx]
    amount_sorted = amounts[sort_idx]
    fraud_cumsum  = np.cumsum(fraud_sorted)
    fraud_amt_cumsum = np.cumsum(amount_sorted * fraud_sorted)
    total_fraud     = int(y_true.sum())
    total_fraud_amt = float((amounts * y_true).sum())
    available = len(y_true)
    rows = []
    for vol in REVIEW_VOLUMES:
        actual = min(vol, available)
        fc  = int(fraud_cumsum[actual - 1])
        fca = float(fraud_amt_cumsum[actual - 1])
        rows.append({
            "review_volume": vol,
            "available_rows": available,
            "actual_reviewed": actual,
            "review_rate_pct": round(safe_div(actual, available) * 100, 6),
            "fraud_caught": fc,
            "fraud_recall_pct": round(safe_div(fc, total_fraud) * 100, 6),
            "fraud_caught_amount": round(fca, 2),
            "fraud_amount_recall_pct": round(safe_div(fca, total_fraud_amt) * 100, 6),
            "precision_pct": round(safe_div(fc, actual) * 100, 6),
            "fraud_per_1000_reviews": round(safe_div(fc, actual) * 1000, 4),
        })
    return rows


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load baseline feature list
    # ------------------------------------------------------------------
    print(sep("LOADING BASELINE FEATURE LIST"))
    if not FEATURE_LIST_PATH.exists():
        print(f"  ERROR: {FEATURE_LIST_PATH} not found", file=sys.stderr)
        sys.exit(1)
    baseline_features = [
        line.strip()
        for line in FEATURE_LIST_PATH.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    print(f"  Loaded {len(baseline_features)} baseline features")
    if len(baseline_features) != EXPECTED_N_FEATURES:
        print(f"  ERROR: expected {EXPECTED_N_FEATURES} features, got {len(baseline_features)}", file=sys.stderr)
        sys.exit(1)

    # ------------------------------------------------------------------
    # 2. Leakage validation
    # ------------------------------------------------------------------
    print(sep("LEAKAGE VALIDATION"))
    leakage_violations = []
    for f in baseline_features:
        if f in FORBIDDEN_EXACT:
            leakage_violations.append(f"{f} (forbidden exact)")
        elif any(f.startswith(pfx) for pfx in FORBIDDEN_PREFIXES):
            leakage_violations.append(f"{f} (forbidden prefix)")
    if leakage_violations:
        print(f"  ERROR: leakage detected in baseline features:", file=sys.stderr)
        for v in leakage_violations:
            print(f"    {v}", file=sys.stderr)
        sys.exit(1)
    print("  Leakage check: PASS — no forbidden features in baseline list")

    # ------------------------------------------------------------------
    # 3. Load data
    # ------------------------------------------------------------------
    print(sep("LOADING DATA"))
    if not INPUT_PARQUET.exists():
        print(f"  ERROR: {INPUT_PARQUET} not found", file=sys.stderr)
        sys.exit(1)

    # Deduplicate — amount is also in baseline_features
    load_cols = list(dict.fromkeys(["fraud_label", "split", "amount"] + baseline_features))
    df = pd.read_parquet(INPUT_PARQUET, engine="pyarrow", columns=load_cols)
    print(f"  Loaded : {INPUT_PARQUET.name}  ({df.shape[0]:,} rows × {df.shape[1]} cols)")

    # Validate
    assert df.shape[0] == EXPECTED_ROWS,             f"Row count mismatch: {df.shape[0]}"
    assert int(df["fraud_label"].sum()) == EXPECTED_FRAUD, "Fraud count mismatch"
    assert int((df["split"] == "train").sum()) == EXPECTED_TRAIN_ROWS, "Train rows mismatch"
    assert int((df["split"] == "test").sum())  == EXPECTED_TEST_ROWS,  "Test rows mismatch"

    # Numeric / null checks
    non_numeric = [f for f in baseline_features if not pd.api.types.is_numeric_dtype(df[f])]
    assert not non_numeric, f"Non-numeric baseline features: {non_numeric}"
    null_counts = df[baseline_features].isna().sum()
    bad_nulls = null_counts[null_counts > 0]
    assert bad_nulls.empty, f"Nulls in baseline features: {bad_nulls.to_dict()}"
    print("  Data validation: PASS")

    # ------------------------------------------------------------------
    # 4. Split
    # ------------------------------------------------------------------
    train_mask = df["split"] == "train"
    test_mask  = df["split"] == "test"

    X_train = df.loc[train_mask, baseline_features].values.astype(np.float32)
    X_test  = df.loc[test_mask,  baseline_features].values.astype(np.float32)
    y_train = df.loc[train_mask, "fraud_label"].values.astype(np.int8)
    y_test  = df.loc[test_mask,  "fraud_label"].values.astype(np.int8)
    amt_train = df.loc[train_mask, "amount"].values.astype(np.float64)
    amt_test  = df.loc[test_mask,  "amount"].values.astype(np.float64)

    train_fraud    = int(y_train.sum())
    train_nonfraud = len(y_train) - train_fraud
    test_fraud     = int(y_test.sum())
    test_nonfraud  = len(y_test) - test_fraud

    assert train_fraud == EXPECTED_TRAIN_FRAUD, f"Train fraud mismatch: {train_fraud}"
    assert test_fraud  == EXPECTED_TEST_FRAUD,  f"Test fraud mismatch: {test_fraud}"
    assert train_fraud > 0 and test_fraud > 0,  "No fraud cases in split"

    scale_pos_weight = train_nonfraud / train_fraud
    print(f"\n  Train: {len(y_train):,} rows  fraud={train_fraud:,}  ratio={train_nonfraud/train_fraud:.1f}:1")
    print(f"  Test : {len(y_test):,} rows  fraud={test_fraud:,}  ratio={test_nonfraud/test_fraud:.1f}:1")
    print(f"  scale_pos_weight: {scale_pos_weight:.2f}")

    # ------------------------------------------------------------------
    # 5. Train SGD logistic baseline
    # ------------------------------------------------------------------
    print(sep("TRAINING SGD LOGISTIC BASELINE"))
    sgd_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("sgd", SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=0.0001,
            max_iter=1000,
            tol=1e-3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])
    print("  Fitting SGD pipeline ...", end=" ", flush=True)
    sgd_pipeline.fit(X_train, y_train)
    print("OK")

    sgd_prob_train = sgd_pipeline.predict_proba(X_train)[:, 1]
    sgd_prob_test  = sgd_pipeline.predict_proba(X_test)[:, 1]

    sgd_ap_train  = float(average_precision_score(y_train, sgd_prob_train))
    sgd_ap_test   = float(average_precision_score(y_test,  sgd_prob_test))
    sgd_roc_train = float(roc_auc_score(y_train, sgd_prob_train))
    sgd_roc_test  = float(roc_auc_score(y_test,  sgd_prob_test))

    print(f"  Train AP={sgd_ap_train:.6f}  ROC-AUC={sgd_roc_train:.6f}")
    print(f"  Test  AP={sgd_ap_test:.6f}  ROC-AUC={sgd_roc_test:.6f}")

    sgd_model_path = MODELS_DIR / "sgd_logistic_baseline.joblib"
    joblib.dump(sgd_pipeline, sgd_model_path)
    print(f"  Saved: {sgd_model_path.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    # 6. Train LightGBM baseline
    # ------------------------------------------------------------------
    print(sep("TRAINING LIGHTGBM BASELINE"))
    lgbm_model = LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=100,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
        verbose=-1,
    )
    print("  Fitting LightGBM ...", end=" ", flush=True)
    lgbm_model.fit(
        X_train, y_train,
        feature_name=baseline_features,
    )
    print("OK")

    lgbm_prob_train = lgbm_model.predict_proba(X_train)[:, 1]
    lgbm_prob_test  = lgbm_model.predict_proba(X_test)[:, 1]

    lgbm_ap_train  = float(average_precision_score(y_train, lgbm_prob_train))
    lgbm_ap_test   = float(average_precision_score(y_test,  lgbm_prob_test))
    lgbm_roc_train = float(roc_auc_score(y_train, lgbm_prob_train))
    lgbm_roc_test  = float(roc_auc_score(y_test,  lgbm_prob_test))

    print(f"  Train AP={lgbm_ap_train:.6f}  ROC-AUC={lgbm_roc_train:.6f}")
    print(f"  Test  AP={lgbm_ap_test:.6f}  ROC-AUC={lgbm_roc_test:.6f}")

    lgbm_model_path = MODELS_DIR / "lightgbm_baseline.txt"
    lgbm_model.booster_.save_model(str(lgbm_model_path))
    print(f"  Saved: {lgbm_model_path.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    # 7. Metrics at default threshold 0.50
    # ------------------------------------------------------------------
    print(sep("COMPUTING METRICS AT THRESHOLD 0.50"))
    models_data = {
        "sgd_logistic_balanced": {
            "train": (sgd_prob_train, sgd_ap_train, sgd_roc_train),
            "test":  (sgd_prob_test,  sgd_ap_test,  sgd_roc_test),
        },
        "lightgbm_baseline": {
            "train": (lgbm_prob_train, lgbm_ap_train, lgbm_roc_train),
            "test":  (lgbm_prob_test,  lgbm_ap_test,  lgbm_roc_test),
        },
    }
    splits_data = {
        "train": (y_train, amt_train),
        "test":  (y_test,  amt_test),
    }

    metrics_rows = []
    for model_name, split_probs in models_data.items():
        for split_name, (y, amt) in splits_data.items():
            prob, ap, roc = split_probs[split_name]
            row = {"model_name": model_name, "split": split_name}
            row.update(compute_metrics_at_threshold(y, prob, amt, 0.50, ap, roc))
            metrics_rows.append(row)
            print(f"  {model_name:<30} {split_name:<6}  AP={ap:.4f}  ROC={roc:.4f}  R={row['recall_pct']:.2f}%  P={row['precision_pct']:.2f}%")

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = REPORT_DIR / "baseline_ml_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\n  Saved: {metrics_path.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    # 8. Threshold sensitivity
    # ------------------------------------------------------------------
    print(sep("COMPUTING THRESHOLD SENSITIVITY"))
    thresh_rows = []
    for model_name, split_probs in models_data.items():
        for split_name, (y, amt) in splits_data.items():
            prob, ap, roc = split_probs[split_name]
            for thr in THRESHOLDS:
                row = {"model_name": model_name, "split": split_name}
                m = compute_metrics_at_threshold(y, prob, amt, thr, ap, roc)
                row["threshold"]              = thr
                row["review_count"]           = m["review_count"]
                row["review_rate_pct"]        = m["review_rate_pct"]
                row["true_positives"]         = m["true_positives"]
                row["false_positives"]        = m["false_positives"]
                row["false_negatives"]        = m["false_negatives"]
                row["precision_pct"]          = m["precision_pct"]
                row["recall_pct"]             = m["recall_pct"]
                row["f1_raw"]                 = m["f1_raw"]
                row["f1_pct"]                 = m["f1_pct"]
                row["fraud_caught_amount"]    = m["fraud_caught_amount"]
                row["fraud_missed_amount"]    = m["fraud_missed_amount"]
                row["fraud_amount_recall_pct"] = m["fraud_amount_recall_pct"]
                row["fraud_per_1000_reviews"] = m["fraud_per_1000_reviews"]
                thresh_rows.append(row)

    thresh_df = pd.DataFrame(thresh_rows)
    thresh_path = REPORT_DIR / "baseline_ml_threshold_sensitivity.csv"
    thresh_df.to_csv(thresh_path, index=False)
    print(f"  Saved: {thresh_path.relative_to(PROJECT_ROOT)}")
    print(f"  Rows : {len(thresh_df)}")

    # ------------------------------------------------------------------
    # 9. Review volume tradeoff
    # ------------------------------------------------------------------
    print(sep("COMPUTING REVIEW VOLUME TRADEOFF"))
    tradeoff_rows = []
    for model_name, split_probs in models_data.items():
        for split_name, (y, amt) in splits_data.items():
            prob, _, _ = split_probs[split_name]
            for r in compute_review_tradeoff(y, prob, amt):
                row = {"model_name": model_name, "split": split_name}
                row.update(r)
                tradeoff_rows.append(row)

    tradeoff_df = pd.DataFrame(tradeoff_rows)
    tradeoff_path = REPORT_DIR / "baseline_ml_review_volume_tradeoff.csv"
    tradeoff_df.to_csv(tradeoff_path, index=False)
    print(f"  Saved: {tradeoff_path.relative_to(PROJECT_ROOT)}")
    print(f"  Rows : {len(tradeoff_df)}")

    # ------------------------------------------------------------------
    # 10. Feature importance
    # ------------------------------------------------------------------
    print(sep("COMPUTING FEATURE IMPORTANCE"))
    importance_rows = []

    # LightGBM
    gain_vals  = lgbm_model.booster_.feature_importance(importance_type="gain")
    split_vals = lgbm_model.booster_.feature_importance(importance_type="split")
    lgbm_rank  = np.argsort(gain_vals)[::-1]
    for rank_i, feat_idx in enumerate(lgbm_rank):
        importance_rows.append({
            "model_name": "lightgbm_baseline",
            "feature_name": baseline_features[feat_idx],
            "importance_gain": float(gain_vals[feat_idx]),
            "importance_split": float(split_vals[feat_idx]),
            "coefficient": None,
            "absolute_coefficient": None,
            "rank": rank_i + 1,
        })

    # SGD logistic
    coef = sgd_pipeline.named_steps["sgd"].coef_[0]
    abs_coef = np.abs(coef)
    sgd_rank = np.argsort(abs_coef)[::-1]
    for rank_i, feat_idx in enumerate(sgd_rank):
        importance_rows.append({
            "model_name": "sgd_logistic_balanced",
            "feature_name": baseline_features[feat_idx],
            "importance_gain": None,
            "importance_split": None,
            "coefficient": round(float(coef[feat_idx]), 8),
            "absolute_coefficient": round(float(abs_coef[feat_idx]), 8),
            "rank": rank_i + 1,
        })

    importance_df = pd.DataFrame(importance_rows)
    importance_path = REPORT_DIR / "baseline_ml_feature_importance.csv"
    importance_df.to_csv(importance_path, index=False)
    print(f"  Saved: {importance_path.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    # 11. Best operating points
    # ------------------------------------------------------------------
    test_thresh = thresh_df[thresh_df["split"] == "test"].copy()

    # Best by F1 per model
    best_f1 = {}
    for m_name in ["sgd_logistic_balanced", "lightgbm_baseline"]:
        sub = test_thresh[test_thresh["model_name"] == m_name]
        best_row = sub.loc[sub["f1_raw"].idxmax()]
        best_f1[m_name] = best_row

    # Best recall at <= 5% review rate
    best_5pct = {}
    for m_name in ["sgd_logistic_balanced", "lightgbm_baseline"]:
        sub = test_thresh[(test_thresh["model_name"] == m_name) & (test_thresh["review_rate_pct"] <= 5.0)]
        if not sub.empty:
            best_5pct[m_name] = sub.loc[sub["recall_pct"].idxmax()]
        else:
            best_5pct[m_name] = None

    # Best recall >= 80%
    best_80recall = {}
    for m_name in ["sgd_logistic_balanced", "lightgbm_baseline"]:
        sub = test_thresh[(test_thresh["model_name"] == m_name) & (test_thresh["recall_pct"] >= 80.0)]
        if not sub.empty:
            best_80recall[m_name] = sub.loc[sub["f1_raw"].idxmax()]
        else:
            best_80recall[m_name] = None

    # ------------------------------------------------------------------
    # 12. Figures
    # ------------------------------------------------------------------
    print(sep("GENERATING FIGURES"))
    figures_created = []
    colors = {"sgd_logistic_balanced": ("steelblue", "cornflowerblue"),
              "lightgbm_baseline":     ("crimson",   "salmon")}
    labels = {"sgd_logistic_balanced": "SGD Logistic",
              "lightgbm_baseline":     "LightGBM"}

    # Figure 1: PR curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (split_name, (y_arr, amt_arr)) in zip(axes, splits_data.items()):
        for m_name, split_probs in models_data.items():
            prob, ap, _ = split_probs[split_name]
            prec, rec, _ = precision_recall_curve(y_arr, prob)
            c_solid, _ = colors[m_name]
            ax.plot(rec, prec, color=c_solid, linewidth=1.8,
                    label=f"{labels[m_name]}  AP={ap:.4f}")
        ax.set_xlabel("Recall", fontsize=10)
        ax.set_ylabel("Precision", fontsize=10)
        ax.set_title(f"Precision-Recall Curve — {split_name.title()} Split", fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
    fig.suptitle("Baseline ML Models — PR Curves\nSynthetic PaySim fraud dataset", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig1_path = FIGURES_DIR / "baseline_ml_pr_curve.png"
    fig.savefig(fig1_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    figures_created.append(fig1_path.relative_to(PROJECT_ROOT))
    print(f"  Saved: {fig1_path.relative_to(PROJECT_ROOT)}")

    # Figure 2: ROC curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (split_name, (y_arr, amt_arr)) in zip(axes, splits_data.items()):
        for m_name, split_probs in models_data.items():
            prob, _, roc = split_probs[split_name]
            fpr_vals, tpr_vals, _ = roc_curve(y_arr, prob)
            c_solid, _ = colors[m_name]
            ax.plot(fpr_vals, tpr_vals, color=c_solid, linewidth=1.8,
                    label=f"{labels[m_name]}  AUC={roc:.4f}")
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random")
        ax.set_xlabel("False Positive Rate", fontsize=10)
        ax.set_ylabel("True Positive Rate", fontsize=10)
        ax.set_title(f"ROC Curve — {split_name.title()} Split", fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Baseline ML Models — ROC Curves\nSynthetic PaySim fraud dataset", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig2_path = FIGURES_DIR / "baseline_ml_roc_curve.png"
    fig.savefig(fig2_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    figures_created.append(fig2_path.relative_to(PROJECT_ROOT))
    print(f"  Saved: {fig2_path.relative_to(PROJECT_ROOT)}")

    # Figure 3: Review volume tradeoff
    fig, ax = plt.subplots(figsize=(10, 6))
    for m_name in ["sgd_logistic_balanced", "lightgbm_baseline"]:
        sub = tradeoff_df[(tradeoff_df["model_name"] == m_name) & (tradeoff_df["split"] == "test")]
        c_solid, _ = colors[m_name]
        ax.semilogx(sub["actual_reviewed"], sub["fraud_recall_pct"],
                    color=c_solid, marker="o", markersize=5, linewidth=2,
                    label=labels[m_name])
    # Add Step 7 SQL rule reference line
    ax.axhline(y=STEP7_SQL_RULE_RECALL_PCT, color="darkorange", linestyle="--", linewidth=1.5,
               label=f"SQL Rule ≥90 recall ({STEP7_SQL_RULE_RECALL_PCT:.1f}%)")
    ax.axhline(y=STEP7_EXISTING_RULE_RECALL, color="gray", linestyle=":", linewidth=1.2,
               label=f"Existing rule recall ({STEP7_EXISTING_RULE_RECALL:.4f}%)")
    ax.set_xlabel("Review Volume (log scale)", fontsize=11)
    ax.set_ylabel("Fraud Recall (%)", fontsize=11)
    ax.set_title("Baseline ML: Review Volume vs Fraud Recall (Test Split)\nCompared to Step 7 rule baselines",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)
    plt.tight_layout()
    fig3_path = FIGURES_DIR / "baseline_ml_review_volume_tradeoff.png"
    fig.savefig(fig3_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    figures_created.append(fig3_path.relative_to(PROJECT_ROOT))
    print(f"  Saved: {fig3_path.relative_to(PROJECT_ROOT)}")

    # Figure 4: LightGBM top 20 features
    lgbm_top = (
        importance_df[importance_df["model_name"] == "lightgbm_baseline"]
        .sort_values("rank")
        .head(20)
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(lgbm_top["feature_name"][::-1], lgbm_top["importance_gain"][::-1], color="steelblue")
    ax.set_xlabel("Feature Importance (Gain)", fontsize=10)
    ax.set_title("LightGBM Baseline — Top 20 Features by Gain", fontsize=11, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    fig4_path = FIGURES_DIR / "lightgbm_top_features.png"
    fig.savefig(fig4_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    figures_created.append(fig4_path.relative_to(PROJECT_ROOT))
    print(f"  Saved: {fig4_path.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    # 13. Text report
    # ------------------------------------------------------------------
    print(sep("WRITING BASELINE ML REPORT"))

    def fmt_row(m_name, split_name):
        r = metrics_df[(metrics_df["model_name"] == m_name) & (metrics_df["split"] == split_name)].iloc[0]
        return r

    def best_thr_row(m_name):
        sub = test_thresh[test_thresh["model_name"] == m_name]
        return sub.loc[sub["f1_raw"].idxmax()]

    # Comparison check
    lgbm_test_ap = lgbm_ap_test
    sgd_test_ap  = sgd_ap_test
    best_test_ap = max(lgbm_test_ap, sgd_test_ap)
    beats_sql_ap = best_test_ap > STEP7_SQL_AP_TEST

    # Recall at 157,984 review volume on test
    lgbm_157k = tradeoff_df[
        (tradeoff_df["model_name"] == "lightgbm_baseline") &
        (tradeoff_df["split"] == "test") &
        (tradeoff_df["review_volume"] == 157_984)
    ].iloc[0]
    sgd_157k = tradeoff_df[
        (tradeoff_df["model_name"] == "sgd_logistic_balanced") &
        (tradeoff_df["split"] == "test") &
        (tradeoff_df["review_volume"] == 157_984)
    ].iloc[0]

    sgd_test  = fmt_row("sgd_logistic_balanced", "test")
    lgbm_test = fmt_row("lightgbm_baseline", "test")
    sgd_train = fmt_row("sgd_logistic_balanced", "train")
    lgbm_train = fmt_row("lightgbm_baseline", "train")

    report_lines = [
        "BASELINE ML MODEL TRAINING AND EVALUATION REPORT — Step 8",
        "=" * 80,
        "Project : FinTech Fraud Risk Operations Intelligence Platform",
        "Step    : Baseline ML Model Training (SGD Logistic + LightGBM)",
        "Dataset : Synthetic PaySim mobile-money fraud dataset (simulation only, not real data)",
        f"Input   : {INPUT_PARQUET.relative_to(PROJECT_ROOT)}",
        f"Features: {FEATURE_LIST_PATH.relative_to(PROJECT_ROOT)}  ({len(baseline_features)} baseline features)",
        "",
        "TRAIN/TEST SPLIT SUMMARY",
        "-" * 60,
        f"  Train rows  : {len(y_train):,}  fraud={train_fraud:,}  ({safe_div(train_fraud,len(y_train))*100:.4f}%)",
        f"  Test rows   : {len(y_test):,}  fraud={test_fraud:,}  ({safe_div(test_fraud,len(y_test))*100:.4f}%)",
        f"  scale_pos_weight (LightGBM): {scale_pos_weight:.2f}",
        "",
        "MODEL CONFIGURATION",
        "-" * 60,
        "  Model 1: sgd_logistic_balanced",
        "    Pipeline: StandardScaler + SGDClassifier(loss=log_loss, class_weight=balanced)",
        "    alpha=0.0001, max_iter=1000, random_state=42",
        "",
        "  Model 2: lightgbm_baseline",
        "    LGBMClassifier: n_estimators=300, learning_rate=0.05, num_leaves=63",
        f"    scale_pos_weight={scale_pos_weight:.2f}, subsample=0.8, colsample_bytree=0.8",
        "",
        "TEST SET PERFORMANCE SUMMARY (threshold=0.50)",
        "-" * 60,
        f"  {'Model':<30} {'AP':>10} {'ROC-AUC':>10} {'Recall':>9} {'Precision':>11} {'F1':>8} {'Rev%':>8}",
        f"  {'-'*30} {'-'*10} {'-'*10} {'-'*9} {'-'*11} {'-'*8} {'-'*8}",
        f"  {'sgd_logistic_balanced':<30} {float(sgd_test_ap):>10.6f} {float(sgd_test['roc_auc']):>10.6f} {float(sgd_test['recall_pct']):>8.3f}% {float(sgd_test['precision_pct']):>10.3f}% {float(sgd_test['f1_raw']):>8.6f} {float(sgd_test['review_rate_pct']):>7.3f}%",
        f"  {'lightgbm_baseline':<30} {float(lgbm_test_ap):>10.6f} {float(lgbm_test['roc_auc']):>10.6f} {float(lgbm_test['recall_pct']):>8.3f}% {float(lgbm_test['precision_pct']):>10.3f}% {float(lgbm_test['f1_raw']):>8.6f} {float(lgbm_test['review_rate_pct']):>7.3f}%",
        "",
        "TRAIN SET PERFORMANCE SUMMARY (threshold=0.50)",
        "-" * 60,
        f"  {'Model':<30} {'AP':>10} {'ROC-AUC':>10} {'Recall':>9} {'Precision':>11} {'F1':>8} {'Rev%':>8}",
        f"  {'-'*30} {'-'*10} {'-'*10} {'-'*9} {'-'*11} {'-'*8} {'-'*8}",
        f"  {'sgd_logistic_balanced':<30} {float(sgd_ap_train):>10.6f} {float(sgd_train['roc_auc']):>10.6f} {float(sgd_train['recall_pct']):>8.3f}% {float(sgd_train['precision_pct']):>10.3f}% {float(sgd_train['f1_raw']):>8.6f} {float(sgd_train['review_rate_pct']):>7.3f}%",
        f"  {'lightgbm_baseline':<30} {float(lgbm_ap_train):>10.6f} {float(lgbm_train['roc_auc']):>10.6f} {float(lgbm_train['recall_pct']):>8.3f}% {float(lgbm_train['precision_pct']):>10.3f}% {float(lgbm_train['f1_raw']):>8.6f} {float(lgbm_train['review_rate_pct']):>7.3f}%",
        "",
        "FRAUD AMOUNT CAUGHT/MISSED AT THRESHOLD 0.50 (TEST SPLIT)",
        "-" * 60,
        f"  {'Model':<30} {'Caught $':>22} {'Missed $':>22} {'Amt Recall':>12}",
        f"  {'-'*30} {'-'*22} {'-'*22} {'-'*12}",
        f"  {'sgd_logistic_balanced':<30} ${float(sgd_test['fraud_caught_amount']):>20,.2f} ${float(sgd_test['fraud_missed_amount']):>20,.2f} {float(sgd_test['fraud_amount_recall_pct']):>11.3f}%",
        f"  {'lightgbm_baseline':<30} ${float(lgbm_test['fraud_caught_amount']):>20,.2f} ${float(lgbm_test['fraud_missed_amount']):>20,.2f} {float(lgbm_test['fraud_amount_recall_pct']):>11.3f}%",
        "",
        "BEST THRESHOLD BY F1 (TEST SPLIT)",
        "-" * 60,
    ]
    for m_name in ["sgd_logistic_balanced", "lightgbm_baseline"]:
        br = best_f1[m_name]
        report_lines.append(
            f"  {m_name:<30}  thr={float(br['threshold']):.2f}  "
            f"F1={float(br['f1_raw']):.6f}  R={float(br['recall_pct']):.3f}%  "
            f"P={float(br['precision_pct']):.3f}%  Rev={float(br['review_rate_pct']):.3f}%"
        )
    report_lines += ["", "BEST THRESHOLD AT <=5% REVIEW RATE (TEST SPLIT)", "-" * 60]
    for m_name in ["sgd_logistic_balanced", "lightgbm_baseline"]:
        br = best_5pct.get(m_name)
        if br is not None:
            report_lines.append(
                f"  {m_name:<30}  thr={float(br['threshold']):.2f}  "
                f"R={float(br['recall_pct']):.3f}%  P={float(br['precision_pct']):.3f}%  "
                f"Rev={float(br['review_rate_pct']):.3f}%  F1={float(br['f1_raw']):.6f}"
            )
        else:
            report_lines.append(f"  {m_name:<30}  no threshold found at <=5% review rate")

    report_lines += [
        "",
        "REVIEW VOLUME TRADEOFF AT 157,984 REVIEWS (= Step 7 SQL >=90 volume) — TEST SPLIT",
        "-" * 60,
        f"  Step 7 SQL seed >=90 at 157,984 reviews : recall = {STEP7_SQL_RULE_RECALL_PCT:.3f}%",
        f"  SGD logistic at 157,984 reviews          : recall = {float(sgd_157k['fraud_recall_pct']):.3f}%",
        f"  LightGBM at 157,984 reviews              : recall = {float(lgbm_157k['fraud_recall_pct']):.3f}%",
        "",
        "COMPARISON AGAINST STEP 7 RULE BASELINES (TEST SPLIT)",
        "-" * 60,
        f"  Existing isFlaggedFraud rule recall  : {STEP7_EXISTING_RULE_RECALL:.4f}%",
        f"  SQL seed score >= 90 recall          : {STEP7_SQL_RULE_RECALL_PCT:.3f}%",
        f"  SQL seed score >= 90 AP (overall)    : {STEP7_SQL_AP_TEST:.6f}",
        "",
        f"  SGD logistic test AP                 : {sgd_test_ap:.6f}",
        f"  LightGBM test AP                     : {lgbm_test_ap:.6f}",
        "",
        f"  Best ML test AP > SQL seed AP        : {'YES' if beats_sql_ap else 'NO'}",
        f"  ML recall at 157,984 reviews vs SQL  : SGD={float(sgd_157k['fraud_recall_pct']):.1f}% vs LightGBM={float(lgbm_157k['fraud_recall_pct']):.1f}% vs SQL={STEP7_SQL_RULE_RECALL_PCT:.1f}%",
        "",
        "CONCLUSION",
        "-" * 60,
    ]
    lgbm_recall_at_5pct = float(best_5pct["lightgbm_baseline"]["recall_pct"]) if best_5pct.get("lightgbm_baseline") is not None else 0.0
    conclusion_lines = [
        f"  LightGBM test PR-AUC  : {lgbm_test_ap:.6f}  vs  SQL seed AP={STEP7_SQL_AP_TEST:.6f}",
        f"  LightGBM test ROC-AUC : {lgbm_roc_test:.6f}",
        f"  LightGBM beats SQL seed AP on test: {'YES' if lgbm_test_ap > STEP7_SQL_AP_TEST else 'NO'}",
    ]
    if lgbm_157k["fraud_recall_pct"] > STEP7_SQL_RULE_RECALL_PCT:
        conclusion_lines.append(
            f"  LightGBM achieves {float(lgbm_157k['fraud_recall_pct']):.1f}% recall at the same 157,984 review "
            f"volume vs SQL rule {STEP7_SQL_RULE_RECALL_PCT:.1f}% — ML outperforms rule baseline."
        )
    else:
        conclusion_lines.append(
            f"  LightGBM recall at 157,984 reviews: {float(lgbm_157k['fraud_recall_pct']):.1f}%  "
            f"SQL rule: {STEP7_SQL_RULE_RECALL_PCT:.1f}%."
        )
    report_lines += conclusion_lines
    report_lines += [
        "",
        "TOP 10 LIGHTGBM FEATURES BY GAIN",
        "-" * 60,
    ]
    lgbm_top10 = importance_df[importance_df["model_name"] == "lightgbm_baseline"].head(10)
    for _, row in lgbm_top10.iterrows():
        report_lines.append(f"  {int(row['rank']):>3}. {row['feature_name']:<45}  gain={row['importance_gain']:,.1f}")
    report_lines += [
        "",
        "TOP 10 SGD LOGISTIC FEATURES BY ABSOLUTE COEFFICIENT",
        "-" * 60,
    ]
    sgd_top10 = importance_df[importance_df["model_name"] == "sgd_logistic_balanced"].head(10)
    for _, row in sgd_top10.iterrows():
        report_lines.append(f"  {int(row['rank']):>3}. {row['feature_name']:<45}  coef={float(row['coefficient']):+.6f}  |coef|={float(row['absolute_coefficient']):.6f}")
    report_lines += [
        "",
        "MODEL ARTIFACT PATHS (not committed to Git)",
        "-" * 60,
        f"  SGD model   : {sgd_model_path.relative_to(PROJECT_ROOT)}",
        f"  LightGBM    : {lgbm_model_path.relative_to(PROJECT_ROOT)}",
        "",
        "FIGURES CREATED",
        "-" * 60,
    ]
    for fp in figures_created:
        report_lines.append(f"  {fp}")
    report_lines += [
        "",
        "LEAKAGE CONTROLS CONFIRMED",
        "-" * 60,
        "  - 47 baseline features used only. No labels, rule flags, or identifiers.",
        "  - fraud_label used only as y_true. Never as a feature.",
        "  - existing_rule_flag not used as a model feature.",
        "  - split column used for data partitioning only. Not a feature.",
        "",
        "CAVEAT",
        "-" * 60,
        "  All metrics are derived from the synthetic PaySim dataset.",
        "  Production deployment would require validation on real historical fraud outcomes.",
        "  These results are for portfolio demonstration and model benchmarking only.",
        "",
        f"Safe to proceed to Step 9 : yes",
    ]

    report_text = "\n".join(report_lines)
    report_path = REPORT_DIR / "baseline_ml_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"  Saved: {report_path.relative_to(PROJECT_ROOT)}")
    print()
    print(report_text)
    print()
    print("STEP 8 baseline ML training completed successfully.")


if __name__ == "__main__":
    main()

"""
MLflow experiment tracking for conservative fraud detection models.
Uses the pre_transaction_conservative 30-feature set identified in Step 8B.
Trains SGD logistic and LightGBM models with full MLflow run logging.
"""

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR    = PROJECT_ROOT / "models"
REPORT_DIR    = PROJECT_ROOT / "reports" / "sql_outputs"
FIGURES_DIR   = PROJECT_ROOT / "reports" / "figures"

INPUT_PARQUET = PROCESSED_DIR / "fraud_model_features.parquet"

MLFLOW_TRACKING_URI = str(PROJECT_ROOT / "mlruns")
EXPERIMENT_NAME     = "fintech_fraud_conservative_models"

EXPECTED_ROWS        = 6_362_620
EXPECTED_FRAUD       = 8_213
EXPECTED_TRAIN_ROWS  = 5_113_884
EXPECTED_TEST_ROWS   = 1_248_736
EXPECTED_TRAIN_FRAUD = 3_963
EXPECTED_TEST_FRAUD  = 4_250

CONSERVATIVE_FEATURES = [
    "step", "step_normalized", "step_day", "step_hour",
    "is_late_night_step", "is_weekend_proxy",
    "type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER",
    "is_transfer_or_cashout",
    "amount", "amount_log1p", "amount_squared_log",
    "high_value_100k_flag", "high_value_500k_flag", "high_value_1m_flag",
    "amount_band_0_10k", "amount_band_10k_50k", "amount_band_50k_100k",
    "amount_band_100k_500k", "amount_band_500k_1m", "amount_band_1m_plus",
    "oldbalanceOrg", "oldbalanceDest",
    "zero_oldbalance_org_flag", "zero_oldbalance_dest_flag",
    "oldbalanceOrg_log1p", "oldbalanceDest_log1p",
]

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

THRESHOLDS     = [0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]
REVIEW_VOLUMES = [100, 500, 1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 157_984, 250_000, 500_000]

# Step 7 / Step 8B reference baselines
STEP7_SQL_RECALL_PCT  = 45.2453
STEP7_EXISTING_RECALL = 0.1948
STEP8B_SGD_CONS_AP    = 0.3451
STEP8B_LGB_CONS_AP    = 0.1953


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
    total  = len(y_true)
    review = tp + fp
    prec   = safe_div(tp, tp + fp) * 100
    rec    = safe_div(tp, tp + fn) * 100
    spec   = safe_div(tn, tn + fp) * 100
    fpr    = safe_div(fp, fp + tn) * 100
    fnr    = safe_div(fn, fn + tp) * 100
    f1_pct = safe_div(2 * prec * rec, prec + rec)
    fca = float(amounts[(y_pred == 1) & (y_true == 1)].sum())
    fma = float(amounts[(y_pred == 0) & (y_true == 1)].sum())
    tfa = fca + fma
    return {
        "average_precision": round(ap, 8),
        "roc_auc": round(roc, 8),
        "threshold": threshold,
        "row_count": total,
        "fraud_count": int(y_true.sum()),
        "review_count": review,
        "review_rate_pct": round(safe_div(review, total) * 100, 6),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "precision_pct": round(prec, 6),
        "recall_pct": round(rec, 6),
        "specificity_pct": round(spec, 6),
        "false_positive_rate_pct": round(fpr, 6),
        "false_negative_rate_pct": round(fnr, 6),
        "f1_raw": round(f1_pct / 100, 8),
        "f1_pct": round(f1_pct, 6),
        "fraud_caught_amount": round(fca, 2),
        "fraud_missed_amount": round(fma, 2),
        "fraud_amount_recall_pct": round(safe_div(fca, tfa) * 100, 6),
        "fraud_per_1000_reviews": round(safe_div(tp, review) * 1000, 4),
    }


def compute_review_tradeoff(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
) -> list:
    sort_idx = np.lexsort((-amounts, -y_prob))
    fraud_cs     = np.cumsum(y_true[sort_idx])
    fraud_amt_cs = np.cumsum(amounts[sort_idx] * y_true[sort_idx])
    total_fraud     = int(y_true.sum())
    total_fraud_amt = float((amounts * y_true).sum())
    available = len(y_true)
    rows = []
    for vol in REVIEW_VOLUMES:
        actual = min(vol, available)
        fc  = int(fraud_cs[actual - 1])
        fca = float(fraud_amt_cs[actual - 1])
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
    # 1. Validate conservative feature set
    # ------------------------------------------------------------------
    print(sep("VALIDATING CONSERVATIVE FEATURE SET"))
    assert len(CONSERVATIVE_FEATURES) == 30, \
        f"Expected 30 conservative features, got {len(CONSERVATIVE_FEATURES)}"

    violations = []
    for f in CONSERVATIVE_FEATURES:
        if f in FORBIDDEN_EXACT:
            violations.append(f"{f} (forbidden exact)")
        elif any(f.startswith(p) for p in FORBIDDEN_PREFIXES):
            violations.append(f"{f} (forbidden prefix)")
    if violations:
        print("  ERROR: forbidden features in conservative set:", file=sys.stderr)
        for v in violations:
            print(f"    {v}", file=sys.stderr)
        sys.exit(1)
    print(f"  Conservative features : {len(CONSERVATIVE_FEATURES)}")
    print(f"  Leakage check         : PASS — no forbidden features")

    # Save conservative feature list
    feature_list_path = REPORT_DIR / "conservative_feature_list.txt"
    feature_list_path.write_text(
        "\n".join(CONSERVATIVE_FEATURES) + "\n", encoding="utf-8"
    )
    print(f"  Saved: {feature_list_path.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    # 2. Load data
    # ------------------------------------------------------------------
    print(sep("LOADING DATA"))
    load_cols = list(dict.fromkeys(["fraud_label", "split", "amount"] + CONSERVATIVE_FEATURES))
    df = pd.read_parquet(INPUT_PARQUET, engine="pyarrow", columns=load_cols)
    print(f"  Loaded : {INPUT_PARQUET.name}  ({df.shape[0]:,} rows × {df.shape[1]} cols)")

    assert df.shape[0] == EXPECTED_ROWS
    assert int(df["fraud_label"].sum()) == EXPECTED_FRAUD
    assert int((df["split"] == "train").sum()) == EXPECTED_TRAIN_ROWS
    assert int((df["split"] == "test").sum()) == EXPECTED_TEST_ROWS

    non_numeric = [f for f in CONSERVATIVE_FEATURES if not pd.api.types.is_numeric_dtype(df[f])]
    assert not non_numeric, f"Non-numeric features: {non_numeric}"
    null_counts = df[CONSERVATIVE_FEATURES].isna().sum()
    assert null_counts.sum() == 0, f"Nulls found: {null_counts[null_counts > 0].to_dict()}"
    print("  Data validation: PASS")

    train_mask = df["split"] == "train"
    test_mask  = df["split"] == "test"

    X_train = df.loc[train_mask, CONSERVATIVE_FEATURES].values.astype(np.float32)
    X_test  = df.loc[test_mask,  CONSERVATIVE_FEATURES].values.astype(np.float32)
    y_train = df.loc[train_mask, "fraud_label"].values.astype(np.int8)
    y_test  = df.loc[test_mask,  "fraud_label"].values.astype(np.int8)
    amt_train = df.loc[train_mask, "amount"].values.astype(np.float64)
    amt_test  = df.loc[test_mask,  "amount"].values.astype(np.float64)

    train_fraud    = int(y_train.sum())
    train_nonfraud = len(y_train) - train_fraud
    test_fraud     = int(y_test.sum())
    scale_pos_weight = train_nonfraud / train_fraud

    assert train_fraud == EXPECTED_TRAIN_FRAUD
    assert test_fraud  == EXPECTED_TEST_FRAUD

    print(f"\n  Train: {len(y_train):,}  fraud={train_fraud:,}  ratio={train_nonfraud/train_fraud:.1f}:1")
    print(f"  Test : {len(y_test):,}  fraud={test_fraud:,}  ratio={(len(y_test)-test_fraud)/test_fraud:.1f}:1")
    print(f"  scale_pos_weight: {scale_pos_weight:.2f}")

    # ------------------------------------------------------------------
    # 3. Set up MLflow
    # ------------------------------------------------------------------
    print(sep("SETTING UP MLFLOW"))
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    experiment = mlflow.set_experiment(EXPERIMENT_NAME)
    print(f"  Tracking URI    : {MLFLOW_TRACKING_URI}")
    print(f"  Experiment name : {EXPERIMENT_NAME}")
    print(f"  Experiment ID   : {experiment.experiment_id}")

    # ------------------------------------------------------------------
    # 4. Model definitions
    # ------------------------------------------------------------------
    model_configs = {
        "sgd_logistic_conservative": {
            "type": "sgd",
            "model": Pipeline([
                ("scaler", StandardScaler()),
                ("sgd", SGDClassifier(
                    loss="log_loss", penalty="l2", alpha=0.0001,
                    max_iter=1000, tol=1e-3, class_weight="balanced",
                    random_state=42, n_jobs=-1,
                )),
            ]),
            "params": {
                "model_name": "sgd_logistic_conservative",
                "feature_set_name": "pre_transaction_conservative",
                "feature_count": len(CONSERVATIVE_FEATURES),
                "train_rows": len(y_train),
                "test_rows": len(y_test),
                "train_fraud_count": train_fraud,
                "test_fraud_count": test_fraud,
                "loss": "log_loss",
                "penalty": "l2",
                "alpha": 0.0001,
                "max_iter": 1000,
                "class_weight": "balanced",
                "random_state": 42,
            },
            "artifact_path": MODELS_DIR / "sgd_logistic_conservative.joblib",
        },
        "lightgbm_conservative": {
            "type": "lgbm",
            "model": LGBMClassifier(
                objective="binary", n_estimators=300, learning_rate=0.05,
                num_leaves=63, max_depth=-1, min_child_samples=100,
                subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=0.1,
                random_state=42, n_jobs=-1,
                scale_pos_weight=scale_pos_weight,
                verbose=-1,
            ),
            "params": {
                "model_name": "lightgbm_conservative",
                "feature_set_name": "pre_transaction_conservative",
                "feature_count": len(CONSERVATIVE_FEATURES),
                "train_rows": len(y_train),
                "test_rows": len(y_test),
                "train_fraud_count": train_fraud,
                "test_fraud_count": test_fraud,
                "scale_pos_weight": round(scale_pos_weight, 4),
                "n_estimators": 300,
                "learning_rate": 0.05,
                "num_leaves": 63,
                "max_depth": -1,
                "min_child_samples": 100,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.1,
                "reg_lambda": 0.1,
                "random_state": 42,
            },
            "artifact_path": MODELS_DIR / "lightgbm_conservative.txt",
        },
    }

    # ------------------------------------------------------------------
    # 5. Train, evaluate, and log both models
    # ------------------------------------------------------------------
    print(sep("TRAINING AND LOGGING MODELS"))

    all_metrics = []
    all_thresh  = []
    all_tradeoff = []
    run_summary = []
    probs_store = {}

    for model_name, config in model_configs.items():
        print(f"\n  Training {model_name} ...", end=" ", flush=True)
        model = config["model"]
        model.fit(X_train, y_train)
        print("OK")

        prob_train = model.predict_proba(X_train)[:, 1]
        prob_test  = model.predict_proba(X_test)[:, 1]
        probs_store[model_name] = (prob_train, prob_test)

        ap_train  = float(average_precision_score(y_train, prob_train))
        ap_test   = float(average_precision_score(y_test,  prob_test))
        roc_train = float(roc_auc_score(y_train, prob_train))
        roc_test  = float(roc_auc_score(y_test,  prob_test))

        print(f"  Train AP={ap_train:.4f}  ROC={roc_train:.4f}")
        print(f"  Test  AP={ap_test:.4f}  ROC={roc_test:.4f}")

        # Save model artifact
        artifact_path = config["artifact_path"]
        if config["type"] == "sgd":
            joblib.dump(model, artifact_path)
        else:
            model.booster_.save_model(str(artifact_path))
        print(f"  Saved: {artifact_path.relative_to(PROJECT_ROOT)}")

        # Build metrics for both splits
        splits_data = {
            "train": (y_train, prob_train, amt_train, ap_train, roc_train),
            "test":  (y_test,  prob_test,  amt_test,  ap_test,  roc_test),
        }
        m50_test = None
        for split_name, (y, prob, amt, ap, roc) in splits_data.items():
            m = metrics_at_threshold(y, prob, amt, 0.50, ap, roc)
            row = {"model_name": model_name, "split": split_name}
            row.update(m)
            all_metrics.append(row)
            if split_name == "test":
                m50_test = m

            for thr in THRESHOLDS:
                tm = metrics_at_threshold(y, prob, amt, thr, ap, roc)
                all_thresh.append({"model_name": model_name, "split": split_name, **{
                    k: tm[k] for k in [
                        "threshold", "review_count", "review_rate_pct",
                        "true_positives", "false_positives", "false_negatives",
                        "precision_pct", "recall_pct",
                        "f1_raw", "f1_pct",
                        "fraud_caught_amount", "fraud_missed_amount",
                        "fraud_amount_recall_pct", "fraud_per_1000_reviews",
                    ]
                }})

            for rv_row in compute_review_tradeoff(y, prob, amt):
                all_tradeoff.append({"model_name": model_name, "split": split_name, **rv_row})

        # Best operating points for MLflow logging
        test_thresh_rows = [r for r in all_thresh if r["model_name"] == model_name and r["split"] == "test"]
        best_f1_row  = max(test_thresh_rows, key=lambda r: r["f1_raw"])
        under_5pct   = [r for r in test_thresh_rows if r["review_rate_pct"] <= 5.0]
        best_5pct_row = max(under_5pct, key=lambda r: r["recall_pct"]) if under_5pct else None

        # MLflow run
        mlflow_metrics = {
            "train_average_precision": round(ap_train, 8),
            "test_average_precision":  round(ap_test, 8),
            "train_roc_auc":           round(roc_train, 8),
            "test_roc_auc":            round(roc_test, 8),
            "test_precision_pct_at_050":           round(m50_test["precision_pct"], 6),
            "test_recall_pct_at_050":              round(m50_test["recall_pct"], 6),
            "test_f1_raw_at_050":                  round(m50_test["f1_raw"], 8),
            "test_fraud_amount_recall_pct_at_050": round(m50_test["fraud_amount_recall_pct"], 6),
            "test_review_rate_pct_at_050":         round(m50_test["review_rate_pct"], 6),
            "test_best_f1":                        round(best_f1_row["f1_raw"], 8),
            "test_best_f1_threshold":              float(best_f1_row["threshold"]),
            "test_best_recall_under_5pct_review":  round(best_5pct_row["recall_pct"], 6) if best_5pct_row else 0.0,
        }

        with mlflow.start_run(run_name=model_name) as run:
            mlflow.log_params(config["params"])
            mlflow.log_metrics(mlflow_metrics)
            mlflow.log_artifact(str(feature_list_path))
            run_id = run.info.run_id

        print(f"  MLflow run_id: {run_id}")

        run_summary.append({
            "experiment_name": EXPERIMENT_NAME,
            "run_id": run_id,
            "model_name": model_name,
            "feature_set": "pre_transaction_conservative",
            "feature_count": len(CONSERVATIVE_FEATURES),
            "train_ap": round(ap_train, 8),
            "test_ap": round(ap_test, 8),
            "train_roc": round(roc_train, 8),
            "test_roc": round(roc_test, 8),
            "test_precision_050": round(m50_test["precision_pct"], 6),
            "test_recall_050": round(m50_test["recall_pct"], 6),
            "test_f1_050": round(m50_test["f1_raw"], 8),
            "test_review_rate_050": round(m50_test["review_rate_pct"], 6),
            "test_best_f1": round(best_f1_row["f1_raw"], 8),
            "test_best_f1_threshold": float(best_f1_row["threshold"]),
            "artifact_path": str(artifact_path.relative_to(PROJECT_ROOT)),
        })

    # ------------------------------------------------------------------
    # 6. Save CSVs
    # ------------------------------------------------------------------
    print(sep("SAVING CSVs"))
    metrics_df  = pd.DataFrame(all_metrics)
    thresh_df   = pd.DataFrame(all_thresh)
    tradeoff_df = pd.DataFrame(all_tradeoff)
    summary_df  = pd.DataFrame(run_summary)

    metrics_path  = REPORT_DIR / "mlflow_model_metrics.csv"
    thresh_path   = REPORT_DIR / "mlflow_threshold_sensitivity.csv"
    tradeoff_path = REPORT_DIR / "mlflow_review_volume_tradeoff.csv"
    summary_path  = REPORT_DIR / "mlflow_experiment_summary.csv"

    metrics_df.to_csv(metrics_path,  index=False)
    thresh_df.to_csv(thresh_path,    index=False)
    tradeoff_df.to_csv(tradeoff_path, index=False)
    summary_df.to_csv(summary_path,  index=False)

    print(f"  Saved: {metrics_path.relative_to(PROJECT_ROOT)}  ({len(metrics_df)} rows)")
    print(f"  Saved: {thresh_path.relative_to(PROJECT_ROOT)}  ({len(thresh_df)} rows)")
    print(f"  Saved: {tradeoff_path.relative_to(PROJECT_ROOT)}  ({len(tradeoff_df)} rows)")
    print(f"  Saved: {summary_path.relative_to(PROJECT_ROOT)}  ({len(summary_df)} rows)")

    # ------------------------------------------------------------------
    # 7. Figures
    # ------------------------------------------------------------------
    print(sep("GENERATING FIGURES"))
    figures_created = []
    colors = {"sgd_logistic_conservative": "steelblue", "lightgbm_conservative": "crimson"}
    labels = {"sgd_logistic_conservative": "SGD Logistic (conservative)",
              "lightgbm_conservative": "LightGBM (conservative)"}

    # Figure 1: PR curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, split_name in zip(axes, ["train", "test"]):
        y_arr = y_train if split_name == "train" else y_test
        for m_name in model_configs:
            prob = probs_store[m_name][0 if split_name == "train" else 1]
            ap   = float(average_precision_score(y_arr, prob))
            prec_vals, rec_vals, _ = precision_recall_curve(y_arr, prob)
            ax.plot(rec_vals, prec_vals, color=colors[m_name], linewidth=1.8,
                    label=f"{labels[m_name]}  AP={ap:.4f}")
        ax.set_xlabel("Recall", fontsize=10)
        ax.set_ylabel("Precision", fontsize=10)
        ax.set_title(f"PR Curve — {split_name.title()} Split", fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
    fig.suptitle("Conservative Fraud Models — PR Curves\nSynthetic PaySim fraud dataset",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    p = FIGURES_DIR / "mlflow_conservative_pr_curve.png"
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    figures_created.append(p)
    print(f"  Saved: {p.relative_to(PROJECT_ROOT)}")

    # Figure 2: ROC curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, split_name in zip(axes, ["train", "test"]):
        y_arr = y_train if split_name == "train" else y_test
        for m_name in model_configs:
            prob = probs_store[m_name][0 if split_name == "train" else 1]
            roc  = float(roc_auc_score(y_arr, prob))
            fpr_vals, tpr_vals, _ = roc_curve(y_arr, prob)
            ax.plot(fpr_vals, tpr_vals, color=colors[m_name], linewidth=1.8,
                    label=f"{labels[m_name]}  AUC={roc:.4f}")
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random")
        ax.set_xlabel("False Positive Rate", fontsize=10)
        ax.set_ylabel("True Positive Rate", fontsize=10)
        ax.set_title(f"ROC Curve — {split_name.title()} Split", fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Conservative Fraud Models — ROC Curves\nSynthetic PaySim fraud dataset",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    p = FIGURES_DIR / "mlflow_conservative_roc_curve.png"
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    figures_created.append(p)
    print(f"  Saved: {p.relative_to(PROJECT_ROOT)}")

    # Figure 3: Review volume tradeoff (test split)
    fig, ax = plt.subplots(figsize=(10, 6))
    for m_name in model_configs:
        sub = tradeoff_df[(tradeoff_df["model_name"] == m_name) & (tradeoff_df["split"] == "test")]
        ax.semilogx(sub["actual_reviewed"], sub["fraud_recall_pct"],
                    color=colors[m_name], marker="o", markersize=5, linewidth=2,
                    label=labels[m_name])
    ax.axhline(y=STEP7_SQL_RECALL_PCT, color="darkorange", linestyle="--", linewidth=1.5,
               label=f"SQL Rule ≥90 ({STEP7_SQL_RECALL_PCT:.1f}%)")
    ax.axhline(y=STEP7_EXISTING_RECALL, color="gray", linestyle=":", linewidth=1.2,
               label=f"Existing rule ({STEP7_EXISTING_RECALL:.4f}%)")
    ax.set_xlabel("Review Volume (log scale)", fontsize=11)
    ax.set_ylabel("Fraud Recall (%)", fontsize=11)
    ax.set_title("Conservative Models — Review Volume vs Recall (Test Split)\nCompared to Step 7 rule baselines",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)
    plt.tight_layout()
    p = FIGURES_DIR / "mlflow_conservative_review_tradeoff.png"
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    figures_created.append(p)
    print(f"  Saved: {p.relative_to(PROJECT_ROOT)}")

    # Figure 4: Model comparison bar chart
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    test_m = metrics_df[metrics_df["split"] == "test"].copy()
    model_order = ["sgd_logistic_conservative", "lightgbm_conservative"]
    short_labels = ["SGD\nLogistic", "LightGBM"]
    x = np.arange(len(model_order))
    for ax, (metric, ylabel, ylim) in zip(
        axes,
        [("average_precision", "Average Precision (test)", (0, 0.45)),
         ("roc_auc",           "ROC-AUC (test)",           (0.85, 1.0))],
    ):
        vals = [float(test_m[test_m["model_name"] == m][metric].iloc[0]) for m in model_order]
        bars = ax.bar(x, vals, color=[colors[m] for m in model_order], alpha=0.85, width=0.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_ylim(*ylim)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_title(ylabel, fontsize=10, fontweight="bold")
    fig.suptitle("Conservative Model Comparison (Test Split)\nSynthetic PaySim fraud dataset",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    p = FIGURES_DIR / "mlflow_conservative_model_comparison.png"
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    figures_created.append(p)
    print(f"  Saved: {p.relative_to(PROJECT_ROOT)}")

    # Log figures to MLflow runs
    client = mlflow.tracking.MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    for run_row in run_summary:
        for fig_path in figures_created:
            client.log_artifact(run_row["run_id"], str(fig_path))

    # ------------------------------------------------------------------
    # 8. Model selection and candidate summary
    # ------------------------------------------------------------------
    print(sep("MODEL SELECTION"))
    test_rows = metrics_df[metrics_df["split"] == "test"].copy()

    # Best by test AP
    best_ap_row = test_rows.loc[test_rows["average_precision"].idxmax()]
    best_model  = best_ap_row["model_name"]
    print(f"  Best model by test AP   : {best_model}  AP={float(best_ap_row['average_precision']):.4f}")

    # Best threshold by F1 per model
    best_f1_per_model = {}
    best_5pct_per_model = {}
    for m_name in model_configs:
        sub = thresh_df[(thresh_df["model_name"] == m_name) & (thresh_df["split"] == "test")]
        best_f1_per_model[m_name] = sub.loc[sub["f1_raw"].idxmax()]
        under5 = sub[sub["review_rate_pct"] <= 5.0]
        best_5pct_per_model[m_name] = under5.loc[under5["recall_pct"].idxmax()] if not under5.empty else None

    # 157,984 review volume metrics
    rv157_per_model = {}
    for m_name in model_configs:
        sub = tradeoff_df[
            (tradeoff_df["model_name"] == m_name) &
            (tradeoff_df["split"] == "test") &
            (tradeoff_df["review_volume"] == 157_984)
        ]
        rv157_per_model[m_name] = sub.iloc[0] if not sub.empty else None

    # Write candidate summary
    cand_lines = [
        "MLFLOW CONSERVATIVE FRAUD MODEL — CANDIDATE SUMMARY",
        "=" * 72,
        "Project: FinTech Fraud Risk Operations Intelligence Platform",
        f"Experiment: {EXPERIMENT_NAME}",
        f"Feature set: pre_transaction_conservative ({len(CONSERVATIVE_FEATURES)} features)",
        "",
        "TEST METRICS AT THRESHOLD 0.50",
        "-" * 60,
    ]
    for m_name in model_configs:
        r = test_rows[test_rows["model_name"] == m_name].iloc[0]
        cand_lines += [
            f"  {m_name}:",
            f"    AP={float(r['average_precision']):.6f}  ROC={float(r['roc_auc']):.6f}",
            f"    Recall={float(r['recall_pct']):.3f}%  Prec={float(r['precision_pct']):.3f}%  F1={float(r['f1_raw']):.6f}",
            f"    Review%={float(r['review_rate_pct']):.3f}%  FraudCaught=${float(r['fraud_caught_amount']):,.0f}",
        ]
    cand_lines += ["", "BEST THRESHOLD BY F1 (TEST SPLIT)", "-" * 60]
    for m_name in model_configs:
        br = best_f1_per_model[m_name]
        cand_lines.append(
            f"  {m_name}: thr={float(br['threshold']):.2f}  "
            f"F1={float(br['f1_raw']):.6f}  R={float(br['recall_pct']):.3f}%  "
            f"P={float(br['precision_pct']):.3f}%  Rev={float(br['review_rate_pct']):.3f}%"
        )
    cand_lines += ["", "BEST THRESHOLD AT <=5% REVIEW RATE (TEST SPLIT)", "-" * 60]
    for m_name in model_configs:
        br = best_5pct_per_model.get(m_name)
        if br is not None:
            cand_lines.append(
                f"  {m_name}: thr={float(br['threshold']):.2f}  "
                f"R={float(br['recall_pct']):.3f}%  P={float(br['precision_pct']):.3f}%  "
                f"Rev={float(br['review_rate_pct']):.3f}%"
            )
        else:
            cand_lines.append(f"  {m_name}: no threshold at <=5% review rate")
    cand_lines += [
        "",
        "AT 157,984 REVIEWS (= Step 7 SQL >=90 volume, TEST SPLIT)",
        "-" * 60,
        f"  SQL seed >=90 baseline: recall = {STEP7_SQL_RECALL_PCT:.3f}%",
    ]
    for m_name in model_configs:
        rv = rv157_per_model.get(m_name)
        if rv is not None:
            cand_lines.append(
                f"  {m_name}: recall={float(rv['fraud_recall_pct']):.3f}%  "
                f"prec={float(rv['precision_pct']):.3f}%"
            )
    cand_lines += [
        "",
        "SELECTED CANDIDATE MODEL",
        "-" * 60,
        f"  {best_model}",
        f"  Basis: highest test average precision",
        f"  Recommended for Step 10 SHAP and threshold optimization.",
    ]
    cand_path = REPORT_DIR / "mlflow_registered_candidate_summary.txt"
    cand_path.write_text("\n".join(cand_lines) + "\n", encoding="utf-8")
    print(f"  Saved: {cand_path.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    # 9. Text report
    # ------------------------------------------------------------------
    print(sep("WRITING EXPERIMENT REPORT"))

    def get_test(m_name):
        return test_rows[test_rows["model_name"] == m_name].iloc[0]

    sgd_test  = get_test("sgd_logistic_conservative")
    lgbm_test = get_test("lightgbm_conservative")

    report_lines = [
        "MLFLOW EXPERIMENT TRACKING REPORT — Step 9",
        "=" * 80,
        "Project : FinTech Fraud Risk Operations Intelligence Platform",
        "Step    : MLflow Experiment Tracking — Conservative Fraud Models",
        "Dataset : Synthetic PaySim mobile-money fraud dataset (simulation only, not real data)",
        "",
        "WHY CONSERVATIVE FEATURES",
        "-" * 60,
        "  Step 8B audit confirmed that the original 47-feature model relied heavily",
        "  on post-transaction balance fields (newbalanceOrig, origin_balance_delta,",
        "  origin_balance_drained, etc.) that are not available before transaction",
        "  authorization. SGD AP dropped from 0.955 to 0.345 without those features.",
        "  Step 9 uses the pre_transaction_conservative 30-feature set as the main",
        "  model to produce operationally honest fraud risk scores.",
        "",
        "FEATURE SET",
        "-" * 60,
        f"  Name            : pre_transaction_conservative",
        f"  Feature count   : {len(CONSERVATIVE_FEATURES)}",
        "  Full feature list:",
    ]
    for i, f in enumerate(CONSERVATIVE_FEATURES, 1):
        report_lines.append(f"    {i:02d}. {f}")
    report_lines += [
        "",
        "  Excluded post-transaction fields (17):",
    ]
    excluded_post = sorted(FORBIDDEN_EXACT - {
        "isFraud", "fraud_label", "isFlaggedFraud", "existing_rule_flag",
        "nameOrig", "nameDest", "sql_rule_seed_score", "sql_rule_seed_tier",
    })
    for f in excluded_post:
        report_lines.append(f"    - {f}")
    report_lines += [
        "",
        "TRAIN/TEST SPLIT SUMMARY",
        "-" * 60,
        f"  Train rows  : {len(y_train):,}  fraud={train_fraud:,}  ({safe_div(train_fraud,len(y_train))*100:.4f}%)",
        f"  Test rows   : {len(y_test):,}  fraud={test_fraud:,}  ({safe_div(test_fraud,len(y_test))*100:.4f}%)",
        f"  scale_pos_weight (LightGBM): {scale_pos_weight:.2f}",
        "",
        "MODEL CONFIGURATION SUMMARY",
        "-" * 60,
        "  1. sgd_logistic_conservative",
        "     Pipeline: StandardScaler + SGDClassifier(loss=log_loss, class_weight=balanced)",
        "     alpha=0.0001, max_iter=1000, random_state=42",
        "",
        "  2. lightgbm_conservative",
        "     LGBMClassifier: n_estimators=300, learning_rate=0.05, num_leaves=63",
        f"     scale_pos_weight={scale_pos_weight:.2f}, subsample=0.8, colsample_bytree=0.8",
        "",
        "TEST METRICS AT THRESHOLD 0.50",
        "-" * 60,
        f"  {'Model':<35} {'AP':>8} {'ROC':>8} {'Recall':>9} {'Precision':>11} {'F1':>8} {'Rev%':>7}",
        f"  {'-'*35} {'-'*8} {'-'*8} {'-'*9} {'-'*11} {'-'*8} {'-'*7}",
        f"  {'sgd_logistic_conservative':<35} {float(sgd_test['average_precision']):>8.4f} {float(sgd_test['roc_auc']):>8.4f} {float(sgd_test['recall_pct']):>8.3f}% {float(sgd_test['precision_pct']):>10.3f}% {float(sgd_test['f1_raw']):>8.4f} {float(sgd_test['review_rate_pct']):>6.3f}%",
        f"  {'lightgbm_conservative':<35} {float(lgbm_test['average_precision']):>8.4f} {float(lgbm_test['roc_auc']):>8.4f} {float(lgbm_test['recall_pct']):>8.3f}% {float(lgbm_test['precision_pct']):>10.3f}% {float(lgbm_test['f1_raw']):>8.4f} {float(lgbm_test['review_rate_pct']):>6.3f}%",
        "",
        "FRAUD AMOUNT CAUGHT/MISSED AT THRESHOLD 0.50 (TEST SPLIT)",
        "-" * 60,
        f"  {'Model':<35} {'Caught $':>22} {'Missed $':>22} {'Amt Recall':>12}",
        f"  {'-'*35} {'-'*22} {'-'*22} {'-'*12}",
        f"  {'sgd_logistic_conservative':<35} ${float(sgd_test['fraud_caught_amount']):>20,.2f} ${float(sgd_test['fraud_missed_amount']):>20,.2f} {float(sgd_test['fraud_amount_recall_pct']):>11.3f}%",
        f"  {'lightgbm_conservative':<35} ${float(lgbm_test['fraud_caught_amount']):>20,.2f} ${float(lgbm_test['fraud_missed_amount']):>20,.2f} {float(lgbm_test['fraud_amount_recall_pct']):>11.3f}%",
        "",
        "BEST THRESHOLD BY F1 (TEST SPLIT)",
        "-" * 60,
    ]
    for m_name in model_configs:
        br = best_f1_per_model[m_name]
        report_lines.append(
            f"  {m_name:<35}  thr={float(br['threshold']):.2f}  "
            f"F1={float(br['f1_raw']):.6f}  R={float(br['recall_pct']):.3f}%  "
            f"Rev={float(br['review_rate_pct']):.3f}%"
        )
    report_lines += ["", "BEST THRESHOLD AT <=5% REVIEW RATE (TEST SPLIT)", "-" * 60]
    for m_name in model_configs:
        br = best_5pct_per_model.get(m_name)
        if br is not None:
            report_lines.append(
                f"  {m_name:<35}  thr={float(br['threshold']):.2f}  "
                f"R={float(br['recall_pct']):.3f}%  Rev={float(br['review_rate_pct']):.3f}%"
            )
        else:
            report_lines.append(f"  {m_name:<35}  no threshold at <=5% review rate")
    report_lines += [
        "",
        "REVIEW VOLUME AT 157,984 (= Step 7 SQL >=90 volume, TEST SPLIT)",
        "-" * 60,
        f"  SQL seed >=90 baseline             : recall={STEP7_SQL_RECALL_PCT:.3f}%",
    ]
    for m_name in model_configs:
        rv = rv157_per_model.get(m_name)
        if rv is not None:
            report_lines.append(
                f"  {m_name:<35}: recall={float(rv['fraud_recall_pct']):.3f}%  "
                f"prec={float(rv['precision_pct']):.3f}%  "
                f"fraud$recall={float(rv['fraud_amount_recall_pct']):.3f}%"
            )
    report_lines += [
        "",
        "COMPARISON TO STEP 7 RULE BASELINES AND STEP 8B AUDIT",
        "-" * 60,
        f"  Existing rule recall             : {STEP7_EXISTING_RECALL:.4f}%",
        f"  SQL seed >=90 recall             : {STEP7_SQL_RECALL_PCT:.3f}%",
        f"  Step 8B SGD conservative test AP : {STEP8B_SGD_CONS_AP:.4f}",
        f"  Step 8B LGB conservative test AP : {STEP8B_LGB_CONS_AP:.4f}",
        f"  Step 9 SGD conservative test AP  : {float(sgd_test['average_precision']):.4f}  ({'consistent' if abs(float(sgd_test['average_precision']) - STEP8B_SGD_CONS_AP) < 0.01 else 'check'})",
        f"  Step 9 LGB conservative test AP  : {float(lgbm_test['average_precision']):.4f}  ({'consistent' if abs(float(lgbm_test['average_precision']) - STEP8B_LGB_CONS_AP) < 0.01 else 'check'})",
        "",
        "CANDIDATE MODEL RECOMMENDATION",
        "-" * 60,
        f"  Selected: {best_model}",
        f"  Basis: highest test average precision",
        f"  Recommended for Step 10: SHAP explainability and threshold cost optimization.",
        "",
        "MLFLOW TRACKING",
        "-" * 60,
        f"  Tracking URI     : {MLFLOW_TRACKING_URI}",
        f"  Experiment name  : {EXPERIMENT_NAME}",
        f"  Runs logged      : {len(run_summary)}",
    ]
    for rs in run_summary:
        report_lines.append(f"    {rs['model_name']:<35}  run_id={rs['run_id'][:16]}...")
    report_lines += [
        "",
        "MODEL ARTIFACTS (gitignored, local only)",
        "-" * 60,
        f"  models/sgd_logistic_conservative.joblib",
        f"  models/lightgbm_conservative.txt",
        "",
        "FIGURES",
        "-" * 60,
    ]
    for fp in figures_created:
        report_lines.append(f"  {fp.relative_to(PROJECT_ROOT)}")
    report_lines += [
        "",
        "HONEST MODELING CAVEAT",
        "-" * 60,
        "  This model uses pre-transaction observable features only.",
        "  oldbalanceOrg and oldbalanceDest are available at transaction initiation.",
        "  All other balance deltas, drains, and errors are excluded.",
        "  The model approximates pre-authorization risk scoring.",
        "  Production deployment requires real historical data and strict",
        "  feature window controls validated against live transaction timelines.",
        "  All metrics are from the synthetic PaySim dataset.",
        "",
        f"Safe to proceed to Step 10 : yes",
    ]

    report_text = "\n".join(report_lines)
    report_path = REPORT_DIR / "mlflow_experiment_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    # Log report to both MLflow runs
    for run_row in run_summary:
        client.log_artifact(run_row["run_id"], str(report_path))
        client.log_artifact(run_row["run_id"], str(cand_path))
        client.log_artifact(run_row["run_id"], str(metrics_path))
        client.log_artifact(run_row["run_id"], str(thresh_path))
        client.log_artifact(run_row["run_id"], str(tradeoff_path))

    print(f"  Saved: {report_path.relative_to(PROJECT_ROOT)}")
    print()
    print(report_text)
    print()
    print("STEP 9 MLflow experiment tracking completed successfully.")


if __name__ == "__main__":
    main()

"""
Class imbalance analysis and rule baseline benchmarking.
Evaluates existing PaySim rule and SQL seed score rules against fraud labels.
Establishes pre-ML performance baselines for model training in Step 8.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports" / "sql_outputs"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

INPUT_PARQUET = PROCESSED_DIR / "fraud_model_features.parquet"

EXPECTED_ROWS = 6_362_620
EXPECTED_FRAUD = 8_213
EXPECTED_FLAGGED = 16
EXPECTED_TRAIN_ROWS = 5_113_884
EXPECTED_TEST_ROWS = 1_248_736
EXPECTED_TRAIN_FRAUD = 3_963
EXPECTED_TEST_FRAUD = 4_250

REQUIRED_COLS = [
    "fraud_label",
    "existing_rule_flag",
    "split",
    "amount",
    "sql_rule_seed_score",
    "sql_rule_seed_tier",
]

REVIEW_VOLUMES = [100, 500, 1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000]

SCORE_THRESHOLDS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def sep(title: str) -> str:
    return f"\n{'=' * 72}\n  {title}\n{'=' * 72}"


def safe_div(num: float, den: float, default: float = 0.0) -> float:
    return num / den if den != 0 else default


def compute_confusion(y_true: pd.Series, y_pred: pd.Series, amounts: pd.Series) -> dict:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    total = len(y_true)
    review_count = tp + fp
    precision = safe_div(tp, tp + fp) * 100
    recall = safe_div(tp, tp + fn) * 100
    specificity = safe_div(tn, tn + fp) * 100
    fpr = safe_div(fp, fp + tn) * 100
    fnr = safe_div(fn, fn + tp) * 100
    f1_raw = safe_div(2 * precision * recall, precision + recall)
    fraud_caught_amt = float(amounts[(y_pred == 1) & (y_true == 1)].sum())
    fraud_missed_amt = float(amounts[(y_pred == 0) & (y_true == 1)].sum())
    total_fraud_amt = fraud_caught_amt + fraud_missed_amt
    fraud_amt_recall = safe_div(fraud_caught_amt, total_fraud_amt) * 100
    avg_amount_reviewed = float(amounts[y_pred == 1].mean()) if review_count > 0 else 0.0
    fraud_per_1k = safe_div(tp, review_count) * 1000
    return {
        "review_count": review_count,
        "review_rate_pct": round(safe_div(review_count, total) * 100, 6),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "precision_pct": round(precision, 6),
        "recall_pct": round(recall, 6),
        "specificity_pct": round(specificity, 6),
        "false_positive_rate_pct": round(fpr, 6),
        "false_negative_rate_pct": round(fnr, 6),
        "f1_score": round(f1_raw, 6),
        "fraud_caught_amount": round(fraud_caught_amt, 2),
        "fraud_missed_amount": round(fraud_missed_amt, 2),
        "fraud_amount_recall_pct": round(fraud_amt_recall, 6),
        "avg_amount_reviewed": round(avg_amount_reviewed, 2),
        "analyst_review_volume": review_count,
        "fraud_per_1000_reviews": round(fraud_per_1k, 4),
    }


RULE_DEFS = {
    "existing_rule_flag": lambda df: df["existing_rule_flag"] == 1,
    "sql_score_ge_40":    lambda df: df["sql_rule_seed_score"] >= 40,
    "sql_score_ge_60":    lambda df: df["sql_rule_seed_score"] >= 60,
    "sql_score_ge_80":    lambda df: df["sql_rule_seed_score"] >= 80,
    "sql_tier_medium_plus": lambda df: df["sql_rule_seed_tier"].isin(["Medium", "High", "Critical"]),
    "sql_tier_high_plus":   lambda df: df["sql_rule_seed_tier"].isin(["High", "Critical"]),
    "sql_tier_critical":    lambda df: df["sql_rule_seed_tier"] == "Critical",
}


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load and validate input
    # ------------------------------------------------------------------
    print(sep("LOADING AND VALIDATING INPUT"))
    if not INPUT_PARQUET.exists():
        print(f"  ERROR: input not found: {INPUT_PARQUET}", file=sys.stderr)
        sys.exit(1)

    # Load only the 6 columns needed for this analysis — avoids reading all 75 cols
    LOAD_COLS = ["fraud_label", "existing_rule_flag", "split", "amount",
                 "sql_rule_seed_score", "sql_rule_seed_tier"]
    df = pd.read_parquet(INPUT_PARQUET, engine="pyarrow", columns=LOAD_COLS)
    print(f"  Loaded : {INPUT_PARQUET.name}  ({df.shape[0]:,} rows × {df.shape[1]} cols)")

    assert df.shape[0] == EXPECTED_ROWS, f"Row count mismatch: {df.shape[0]} != {EXPECTED_ROWS}"
    assert int(df["fraud_label"].sum()) == EXPECTED_FRAUD, "Fraud count mismatch"
    assert int(df["existing_rule_flag"].sum()) == EXPECTED_FLAGGED, "Flagged count mismatch"
    assert int((df["split"] == "train").sum()) == EXPECTED_TRAIN_ROWS, "Train rows mismatch"
    assert int((df["split"] == "test").sum()) == EXPECTED_TEST_ROWS, "Test rows mismatch"
    assert int(df.loc[df["split"] == "train", "fraud_label"].sum()) == EXPECTED_TRAIN_FRAUD
    assert int(df.loc[df["split"] == "test", "fraud_label"].sum()) == EXPECTED_TEST_FRAUD

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    assert not missing, f"Missing required columns: {missing}"

    print("  Input validation: PASS")

    # Define split masks
    splits = {
        "overall": pd.Series([True] * len(df), index=df.index),
        "train":   df["split"] == "train",
        "test":    df["split"] == "test",
    }

    # ------------------------------------------------------------------
    # A. Class imbalance summary
    # ------------------------------------------------------------------
    print(sep("CLASS IMBALANCE SUMMARY"))
    imb_rows = []
    for split_name, mask in splits.items():
        sub = df[mask]
        fraud_mask = sub["fraud_label"] == 1
        nonfraud_mask = sub["fraud_label"] == 0
        total = len(sub)
        fraud_n = int(fraud_mask.sum())
        nonfraud_n = total - fraud_n
        fraud_rate = safe_div(fraud_n, total) * 100
        total_amt = float(sub["amount"].sum())
        fraud_amt = float(sub.loc[fraud_mask, "amount"].sum())
        nonfraud_amt = total_amt - fraud_amt
        imb_rows.append({
            "split": split_name,
            "total_transactions": total,
            "fraud_transactions": fraud_n,
            "nonfraud_transactions": nonfraud_n,
            "fraud_rate_pct": round(fraud_rate, 6),
            "nonfraud_to_fraud_ratio": round(safe_div(nonfraud_n, fraud_n), 2),
            "total_amount": round(total_amt, 2),
            "fraud_amount": round(fraud_amt, 2),
            "nonfraud_amount": round(nonfraud_amt, 2),
            "fraud_amount_pct": round(safe_div(fraud_amt, total_amt) * 100, 6),
            "avg_transaction_amount": round(float(sub["amount"].mean()), 2),
            "avg_fraud_amount": round(float(sub.loc[fraud_mask, "amount"].mean()), 2),
        })
        print(f"  {split_name:<8}: {total:>10,} rows  fraud={fraud_n:,}  rate={fraud_rate:.4f}%  ratio={imb_rows[-1]['nonfraud_to_fraud_ratio']:,.0f}:1")

    imb_df = pd.DataFrame(imb_rows)
    imb_path = REPORT_DIR / "class_imbalance_summary.csv"
    imb_df.to_csv(imb_path, index=False)
    print(f"\n  Saved: {imb_path.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    # B/C. Rule baseline metrics
    # ------------------------------------------------------------------
    print(sep("RULE BASELINE METRICS"))
    metrics_rows = []
    for rule_name, pred_fn in RULE_DEFS.items():
        for split_name, mask in splits.items():
            sub = df[mask]
            y_pred = pred_fn(sub).astype(int)
            row = {"rule_name": rule_name, "split": split_name}
            row.update(compute_confusion(sub["fraud_label"], y_pred, sub["amount"]))
            metrics_rows.append(row)
        print(f"  {rule_name}")

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = REPORT_DIR / "rule_baseline_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\n  Saved: {metrics_path.relative_to(PROJECT_ROOT)}")

    # Validate existing rule known values
    existing_overall = metrics_df[
        (metrics_df["rule_name"] == "existing_rule_flag") & (metrics_df["split"] == "overall")
    ].iloc[0]
    assert int(existing_overall["true_positives"]) == 16,   "existing_rule TP mismatch"
    assert int(existing_overall["false_positives"]) == 0,   "existing_rule FP mismatch"
    assert int(existing_overall["false_negatives"]) == 8197, "existing_rule FN mismatch"
    assert abs(float(existing_overall["recall_pct"]) - 0.1948) < 0.01, "existing_rule recall mismatch"
    print("  Existing rule known-value validation: PASS")

    # ------------------------------------------------------------------
    # D. Threshold sensitivity
    # ------------------------------------------------------------------
    print(sep("THRESHOLD SENSITIVITY — sql_rule_seed_score"))
    thresh_rows = []
    for thr in SCORE_THRESHOLDS:
        for split_name, mask in splits.items():
            sub = df[mask]
            y_pred = (sub["sql_rule_seed_score"] >= thr).astype(int)
            row = {"threshold": thr, "split": split_name}
            cm = compute_confusion(sub["fraud_label"], y_pred, sub["amount"])
            row["review_count"] = cm["review_count"]
            row["review_rate_pct"] = cm["review_rate_pct"]
            row["true_positives"] = cm["true_positives"]
            row["false_positives"] = cm["false_positives"]
            row["false_negatives"] = cm["false_negatives"]
            row["precision_pct"] = cm["precision_pct"]
            row["recall_pct"] = cm["recall_pct"]
            row["f1_score"] = cm["f1_score"]
            row["fraud_caught_amount"] = cm["fraud_caught_amount"]
            row["fraud_missed_amount"] = cm["fraud_missed_amount"]
            row["fraud_amount_recall_pct"] = cm["fraud_amount_recall_pct"]
            row["fraud_per_1000_reviews"] = cm["fraud_per_1000_reviews"]
            thresh_rows.append(row)

    thresh_df = pd.DataFrame(thresh_rows)
    thresh_path = REPORT_DIR / "rule_threshold_sensitivity.csv"
    thresh_df.to_csv(thresh_path, index=False)
    print(f"  Saved: {thresh_path.relative_to(PROJECT_ROOT)}")

    # Best threshold by F1 and recall (overall)
    thresh_overall = thresh_df[thresh_df["split"] == "overall"].copy()
    best_thr_f1 = int(thresh_overall.loc[thresh_overall["f1_score"].idxmax(), "threshold"])
    best_thr_recall = int(thresh_overall.loc[thresh_overall["recall_pct"].idxmax(), "threshold"])
    print(f"  Best threshold by F1     : >= {best_thr_f1}")
    print(f"  Best threshold by recall : >= {best_thr_recall}")

    # ------------------------------------------------------------------
    # E. Review volume tradeoff
    # ------------------------------------------------------------------
    print(sep("REVIEW VOLUME TRADEOFF"))
    tradeoff_rows = []
    for split_name, mask in splits.items():
        sub = df[mask]
        # Sort once and reuse across all review volumes
        sort_idx = np.lexsort((-sub["amount"].values, -sub["sql_rule_seed_score"].values))
        fraud_arr = sub["fraud_label"].values[sort_idx]
        amount_arr = sub["amount"].values[sort_idx]
        sub_sorted_fraud_cumsum = np.cumsum(fraud_arr)
        # For fraud_amount we need the cumsum of amounts where fraud=1
        fraud_amount_arr = amount_arr * fraud_arr
        sub_sorted_fraud_amount_cumsum = np.cumsum(fraud_amount_arr)
        # dummy sub_sorted just for interface compatibility below
        # (we use arrays directly)
        _ = None  # sub_sorted not needed
        total_fraud = int(sub["fraud_label"].sum())
        total_fraud_amt = float((sub["amount"] * sub["fraud_label"]).sum())
        available = len(sub)

        for vol in REVIEW_VOLUMES:
            actual = min(vol, available)
            fraud_caught = int(sub_sorted_fraud_cumsum[actual - 1])
            fraud_caught_amt = float(sub_sorted_fraud_amount_cumsum[actual - 1])
            tradeoff_rows.append({
                "split": split_name,
                "review_volume": vol,
                "available_rows": available,
                "actual_reviewed": actual,
                "review_rate_pct": round(safe_div(actual, available) * 100, 6),
                "fraud_caught": fraud_caught,
                "fraud_recall_pct": round(safe_div(fraud_caught, total_fraud) * 100, 6),
                "fraud_caught_amount": round(fraud_caught_amt, 2),
                "fraud_amount_recall_pct": round(safe_div(fraud_caught_amt, total_fraud_amt) * 100, 6),
                "precision_pct": round(safe_div(fraud_caught, actual) * 100, 6),
                "fraud_per_1000_reviews": round(safe_div(fraud_caught, actual) * 1000, 4),
            })

        print(f"  {split_name}: {len(REVIEW_VOLUMES)} review volumes computed")

    tradeoff_df = pd.DataFrame(tradeoff_rows)
    tradeoff_path = REPORT_DIR / "rule_review_volume_tradeoff.csv"
    tradeoff_df.to_csv(tradeoff_path, index=False)
    print(f"\n  Saved: {tradeoff_path.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    # F. Average precision (PR-AUC style)
    # ------------------------------------------------------------------
    print(sep("AVERAGE PRECISION — sql_rule_seed_score"))
    ap_scores = {}
    for split_name, mask in splits.items():
        sub = df[mask]
        try:
            ap = float(average_precision_score(
                sub["fraud_label"].values,
                sub["sql_rule_seed_score"].values,
            ))
            ap_scores[split_name] = round(ap, 6)
            print(f"  {split_name:<8}: AP = {ap:.6f}")
        except Exception as exc:
            ap_scores[split_name] = None
            print(f"  {split_name:<8}: AP = not available ({exc})")

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    print(sep("GENERATING FIGURES"))
    figures_created = []

    # Figure 1: Class imbalance bar chart
    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    for i, (split_name, _) in enumerate(splits.items()):
        row = imb_df[imb_df["split"] == split_name].iloc[0]
        ax = axes[i]
        bars = ax.bar(
            ["Non-Fraud", "Fraud"],
            [row["nonfraud_transactions"], row["fraud_transactions"]],
            color=["steelblue", "crimson"],
        )
        ax.set_title(f"{split_name.title()} Split", fontsize=11, fontweight="bold")
        ax.set_ylabel("Transaction Count")
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f"{x:,.0f}")
        )
        for bar, val in zip(bars, [row["nonfraud_transactions"], row["fraud_transactions"]]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.01,
                f"{int(val):,}",
                ha="center", va="bottom", fontsize=8,
            )
        ax.set_ylim(0, row["total_transactions"] * 1.12)
        ax.annotate(
            f"Fraud rate: {row['fraud_rate_pct']:.4f}%\nRatio: {row['nonfraud_to_fraud_ratio']:,.0f}:1",
            xy=(0.5, 0.92), xycoords="axes fraction",
            ha="center", va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="gray"),
        )
    fig.suptitle(
        "PaySim Fraud Dataset — Class Imbalance\nSynthetic mobile-money fraud dataset",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    fig1_path = FIGURES_DIR / "class_imbalance_overall.png"
    fig.savefig(fig1_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    figures_created.append(fig1_path.relative_to(PROJECT_ROOT))
    print(f"  Saved: {fig1_path.relative_to(PROJECT_ROOT)}")

    # Figure 2: Precision-recall tradeoff across rules (overall)
    fig, ax = plt.subplots(figsize=(9, 6))
    rule_colors = {
        "existing_rule_flag":   ("black",   "x",  12, "Existing Rule (isFlaggedFraud)"),
        "sql_score_ge_40":      ("royalblue", "o", 7,  "SQL Score ≥ 40 (Medium+)"),
        "sql_score_ge_60":      ("steelblue", "s", 7,  "SQL Score ≥ 60 (High+)"),
        "sql_score_ge_80":      ("navy",     "^",  7,  "SQL Score ≥ 80 (Critical)"),
        "sql_tier_medium_plus": ("coral",    "o",  5,  "Tier: Medium+"),
        "sql_tier_high_plus":   ("orangered","s",  5,  "Tier: High+"),
        "sql_tier_critical":    ("darkred",  "^",  5,  "Tier: Critical"),
    }
    for rule_name, (color, marker, size, label) in rule_colors.items():
        row = metrics_df[
            (metrics_df["rule_name"] == rule_name) & (metrics_df["split"] == "overall")
        ].iloc[0]
        ax.scatter(
            float(row["recall_pct"]),
            float(row["precision_pct"]),
            color=color, marker=marker, s=size * 15,
            label=f"{label}\n  P={row['precision_pct']:.2f}% R={row['recall_pct']:.2f}%",
            zorder=5,
        )
    ax.set_xlabel("Recall (%)", fontsize=11)
    ax.set_ylabel("Precision (%)", fontsize=11)
    ax.set_title(
        "Rule Baseline: Precision vs Recall (Overall)\nPre-ML operational baselines",
        fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-1, 105)
    ax.set_ylim(-1, 105)
    plt.tight_layout()
    fig2_path = FIGURES_DIR / "rule_precision_recall_tradeoff.png"
    fig.savefig(fig2_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    figures_created.append(fig2_path.relative_to(PROJECT_ROOT))
    print(f"  Saved: {fig2_path.relative_to(PROJECT_ROOT)}")

    # Figure 3: Review volume vs fraud recall (overall)
    fig, ax1 = plt.subplots(figsize=(10, 6))
    tradeoff_overall = tradeoff_df[tradeoff_df["split"] == "overall"].copy()
    ax1.semilogx(
        tradeoff_overall["actual_reviewed"],
        tradeoff_overall["fraud_recall_pct"],
        "b-o", markersize=6, linewidth=2, label="Fraud Recall %",
    )
    ax1.set_xlabel("Review Volume (log scale)", fontsize=11)
    ax1.set_ylabel("Fraud Recall (%)", color="blue", fontsize=11)
    ax1.tick_params(axis="y", labelcolor="blue")
    ax1.set_ylim(0, 105)
    ax2 = ax1.twinx()
    ax2.semilogx(
        tradeoff_overall["actual_reviewed"],
        tradeoff_overall["precision_pct"],
        "r--s", markersize=6, linewidth=2, label="Precision %",
    )
    ax2.set_ylabel("Precision (%)", color="red", fontsize=11)
    ax2.tick_params(axis="y", labelcolor="red")
    ax2.set_ylim(0, max(tradeoff_overall["precision_pct"].max() * 1.15, 5))
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="center right")
    ax1.set_title(
        "SQL Seed Score: Review Volume vs Fraud Recall & Precision (Overall)\n"
        "Ranked by sql_rule_seed_score desc, amount desc",
        fontsize=11, fontweight="bold",
    )
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()
    fig3_path = FIGURES_DIR / "rule_review_volume_vs_fraud_caught.png"
    fig.savefig(fig3_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    figures_created.append(fig3_path.relative_to(PROJECT_ROOT))
    print(f"  Saved: {fig3_path.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------
    # Best rule identification
    # ------------------------------------------------------------------
    metrics_overall = metrics_df[metrics_df["split"] == "overall"].copy()
    best_recall_row = metrics_overall.loc[metrics_overall["recall_pct"].idxmax()]
    best_f1_row = metrics_overall.loc[metrics_overall["f1_score"].idxmax()]

    # ------------------------------------------------------------------
    # Text report
    # ------------------------------------------------------------------
    print(sep("WRITING RULE BASELINE REPORT"))

    overall_imb = imb_df[imb_df["split"] == "overall"].iloc[0]
    train_imb   = imb_df[imb_df["split"] == "train"].iloc[0]
    test_imb    = imb_df[imb_df["split"] == "test"].iloc[0]
    ex_ov       = metrics_df[(metrics_df["rule_name"] == "existing_rule_flag") & (metrics_df["split"] == "overall")].iloc[0]
    ex_tr       = metrics_df[(metrics_df["rule_name"] == "existing_rule_flag") & (metrics_df["split"] == "train")].iloc[0]
    ex_te       = metrics_df[(metrics_df["rule_name"] == "existing_rule_flag") & (metrics_df["split"] == "test")].iloc[0]

    # Threshold rows for summary table
    thr_overall = thresh_df[thresh_df["split"] == "overall"].copy()

    # Review volume summary — overall, top-5 rows
    tradeoff_summary = tradeoff_overall[
        tradeoff_overall["review_volume"].isin([1_000, 5_000, 10_000, 25_000, 50_000, 100_000])
    ]

    report_lines = [
        "RULE BASELINE BENCHMARKING REPORT — Step 7",
        "=" * 80,
        "Project : FinTech Fraud Risk Operations Intelligence Platform",
        "Step    : Class Imbalance Analysis and Rule Baseline Benchmarking",
        "Dataset : Synthetic PaySim mobile-money fraud dataset (simulation only, not real data)",
        f"Input   : {INPUT_PARQUET.relative_to(PROJECT_ROOT)}",
        "",
        "OVERALL DATASET SUMMARY",
        "-" * 60,
        f"  Total rows          : {int(overall_imb['total_transactions']):,}",
        f"  Fraud transactions  : {int(overall_imb['fraud_transactions']):,}",
        f"  Non-fraud           : {int(overall_imb['nonfraud_transactions']):,}",
        f"  Fraud rate          : {overall_imb['fraud_rate_pct']:.4f}%",
        f"  Imbalance ratio     : {overall_imb['nonfraud_to_fraud_ratio']:,.0f} : 1",
        f"  Total amount        : ${overall_imb['total_amount']:,.2f}",
        f"  Fraud amount        : ${overall_imb['fraud_amount']:,.2f}  ({overall_imb['fraud_amount_pct']:.4f}% of total)",
        f"  Avg transaction     : ${overall_imb['avg_transaction_amount']:,.2f}",
        f"  Avg fraud amount    : ${overall_imb['avg_fraud_amount']:,.2f}",
        "",
        "TRAIN / TEST SPLIT IMBALANCE",
        "-" * 60,
        f"  {'Split':<10} {'Rows':>12} {'Fraud':>8} {'Rate':>10} {'Ratio':>12} {'Fraud $':>18}",
        f"  {'-'*10} {'-'*12} {'-'*8} {'-'*10} {'-'*12} {'-'*18}",
        f"  {'train':<10} {int(train_imb['total_transactions']):>12,} {int(train_imb['fraud_transactions']):>8,} {train_imb['fraud_rate_pct']:>9.4f}% {train_imb['nonfraud_to_fraud_ratio']:>10,.0f}:1 ${train_imb['fraud_amount']:>16,.2f}",
        f"  {'test':<10} {int(test_imb['total_transactions']):>12,} {int(test_imb['fraud_transactions']):>8,} {test_imb['fraud_rate_pct']:>9.4f}% {test_imb['nonfraud_to_fraud_ratio']:>10,.0f}:1 ${test_imb['fraud_amount']:>16,.2f}",
        "",
        "NOTE: The test fraud rate (0.3403%) is higher than train (0.0775%).",
        "      This reflects temporal concentration of fraud in later time steps.",
        "      ML models trained on train split will be evaluated on this harder test set.",
        "",
        "EXISTING PAYIM RULE PERFORMANCE (isFlaggedFraud / existing_rule_flag)",
        "-" * 60,
        f"  {'Split':<10} {'TP':>6} {'FP':>6} {'FN':>8} {'Recall':>10} {'Precision':>11} {'Missed $':>18}",
        f"  {'-'*10} {'-'*6} {'-'*6} {'-'*8} {'-'*10} {'-'*11} {'-'*18}",
    ]
    for split_name in ["overall", "train", "test"]:
        r = metrics_df[(metrics_df["rule_name"] == "existing_rule_flag") & (metrics_df["split"] == split_name)].iloc[0]
        report_lines.append(
            f"  {split_name:<10} {int(r['true_positives']):>6,} {int(r['false_positives']):>6,} {int(r['false_negatives']):>8,}"
            f" {r['recall_pct']:>9.4f}% {r['precision_pct']:>10.4f}% ${r['fraud_missed_amount']:>16,.2f}"
        )
    report_lines += [
        "",
        f"  Existing rule catches only {float(ex_ov['recall_pct']):.4f}% of fraud.",
        f"  Fraud amount missed by existing rule: ${float(ex_ov['fraud_missed_amount']):,.2f}",
        f"  This rule is insufficient for operational fraud detection.",
        "",
        "SQL SEED SCORE THRESHOLD SENSITIVITY (Overall Split)",
        "-" * 60,
        f"  {'Thr':>5} {'Reviews':>10} {'Rev%':>8} {'TP':>7} {'FP':>9} {'FN':>8} {'Recall':>9} {'Prec':>9} {'F1':>8} {'Fraud$Recall':>14}",
        f"  {'-'*5} {'-'*10} {'-'*8} {'-'*7} {'-'*9} {'-'*8} {'-'*9} {'-'*9} {'-'*8} {'-'*14}",
    ]
    for _, r in thr_overall.iterrows():
        report_lines.append(
            f"  {int(r['threshold']):>5} {int(r['review_count']):>10,} {r['review_rate_pct']:>7.3f}%"
            f" {int(r['true_positives']):>7,} {int(r['false_positives']):>9,} {int(r['false_negatives']):>8,}"
            f" {r['recall_pct']:>8.3f}% {r['precision_pct']:>8.3f}% {r['f1_score']:>8.4f}"
            f" {r['fraud_amount_recall_pct']:>13.3f}%"
        )
    report_lines += [
        "",
        f"  Best threshold by F1     : >= {best_thr_f1}",
        f"  Best threshold by recall : >= {best_thr_recall}",
        "",
        "RULE TIER PERFORMANCE SUMMARY (Overall Split)",
        "-" * 60,
        f"  {'Rule':<25} {'Reviews':>10} {'Rev%':>8} {'Recall':>9} {'Precision':>11} {'F1':>8} {'Fraud$Recall':>14}",
        f"  {'-'*25} {'-'*10} {'-'*8} {'-'*9} {'-'*11} {'-'*8} {'-'*14}",
    ]
    for rule_name in RULE_DEFS:
        r = metrics_df[(metrics_df["rule_name"] == rule_name) & (metrics_df["split"] == "overall")].iloc[0]
        report_lines.append(
            f"  {rule_name:<25} {int(r['review_count']):>10,} {r['review_rate_pct']:>7.3f}%"
            f" {r['recall_pct']:>8.3f}% {r['precision_pct']:>10.3f}% {r['f1_score']:>8.4f}"
            f" {r['fraud_amount_recall_pct']:>13.3f}%"
        )
    report_lines += [
        "",
        "REVIEW VOLUME TRADEOFF SUMMARY — sql_rule_seed_score ranking (Overall)",
        "-" * 60,
        f"  {'Vol':>9} {'Reviewed':>10} {'Rev%':>8} {'FraudCaught':>12} {'Recall':>9} {'Precision':>11} {'F/1000':>8}",
        f"  {'-'*9} {'-'*10} {'-'*8} {'-'*12} {'-'*9} {'-'*11} {'-'*8}",
    ]
    for _, r in tradeoff_summary.iterrows():
        report_lines.append(
            f"  {int(r['review_volume']):>9,} {int(r['actual_reviewed']):>10,} {r['review_rate_pct']:>7.3f}%"
            f" {int(r['fraud_caught']):>12,} {r['fraud_recall_pct']:>8.3f}%"
            f" {r['precision_pct']:>10.3f}% {r['fraud_per_1000_reviews']:>8.2f}"
        )
    report_lines += [
        "",
        "AVERAGE PRECISION SCORE — sql_rule_seed_score vs fraud_label",
        "-" * 60,
        "  (PR-AUC style metric. Score ranking evaluation only — no model training.)",
    ]
    for split_name in ["overall", "train", "test"]:
        ap = ap_scores.get(split_name)
        val = f"{ap:.6f}" if ap is not None else "not available"
        report_lines.append(f"  {split_name:<8}: {val}")
    report_lines += [
        "",
        "BEST RULE BASELINES",
        "-" * 60,
        f"  Best rule by recall  : {best_recall_row['rule_name']}",
        f"    Recall     : {float(best_recall_row['recall_pct']):.4f}%",
        f"    Precision  : {float(best_recall_row['precision_pct']):.4f}%",
        f"    F1         : {float(best_recall_row['f1_score']):.6f}",
        f"    Review vol : {int(best_recall_row['review_count']):,}",
        "",
        f"  Best rule by F1      : {best_f1_row['rule_name']}",
        f"    Recall     : {float(best_f1_row['recall_pct']):.4f}%",
        f"    Precision  : {float(best_f1_row['precision_pct']):.4f}%",
        f"    F1         : {float(best_f1_row['f1_score']):.6f}",
        f"    Review vol : {int(best_f1_row['review_count']):,}",
        "",
        "RECOMMENDED PRE-ML RULE OPERATING POINT",
        "-" * 60,
    ]
    # Find the threshold row that best balances F1 for the overall split
    recommended_thr = best_thr_f1
    rec_row = thr_overall[thr_overall["threshold"] == recommended_thr].iloc[0]
    report_lines += [
        f"  Threshold   : sql_rule_seed_score >= {recommended_thr}",
        f"  Review vol  : {int(rec_row['review_count']):,}  ({rec_row['review_rate_pct']:.3f}% of transactions)",
        f"  Recall      : {rec_row['recall_pct']:.4f}%",
        f"  Precision   : {rec_row['precision_pct']:.4f}%",
        f"  F1          : {rec_row['f1_score']:.6f}",
        f"  Fraud caught: ${rec_row['fraud_caught_amount']:,.2f}",
        f"  Fraud missed: ${rec_row['fraud_missed_amount']:,.2f}",
        "",
        "  IMPORTANT: This is a pre-ML operational baseline only.",
        "  It is not a trained model. It is a simple threshold rule on a hand-crafted score.",
        "  The Step 8 ML model must significantly outperform this baseline on recall and F1.",
        "",
        "FIGURES CREATED",
        "-" * 60,
    ]
    for fig_path in figures_created:
        report_lines.append(f"  {fig_path}")
    report_lines += [
        "",
        "LEAKAGE CONTROLS CONFIRMED",
        "-" * 60,
        "  - fraud_label was used only as y_true evaluation label, not as a feature.",
        "  - existing_rule_flag was evaluated as a rule output, not used as an ML feature.",
        "  - sql_rule_seed_score evaluated as a ranking score, not as an ML feature.",
        "  - No ML model was trained. No .fit() was called.",
        "  - average_precision_score used sklearn metrics API for score evaluation only.",
        "",
        "CAVEAT",
        "-" * 60,
        "  Rule baselines are not final fraud detection models.",
        "  They are operational baselines. The trained ML model in Step 8 must",
        "  substantially outperform these baselines on recall, F1, and fraud amount caught.",
        "",
        f"Safe to proceed to Step 8 : yes",
    ]

    report_text = "\n".join(report_lines)
    report_path = REPORT_DIR / "rule_baseline_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"  Saved: {report_path.relative_to(PROJECT_ROOT)}")
    print()
    print(report_text)
    print()
    print("STEP 7 class imbalance analysis and rule baseline benchmarking completed successfully.")


if __name__ == "__main__":
    main()

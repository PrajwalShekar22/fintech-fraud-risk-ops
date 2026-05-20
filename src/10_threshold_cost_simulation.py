"""
Threshold tuning and cost-sensitive fraud loss simulation for the
conservative candidate model (sgd_logistic_conservative).
Uses the pre_transaction_conservative 30-feature set from Step 9.
Evaluates a fine-grained threshold grid and identifies operational
operating points using configurable cost assumptions.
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
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR    = PROJECT_ROOT / "models"
REPORT_DIR    = PROJECT_ROOT / "reports" / "sql_outputs"
FIGURES_DIR   = PROJECT_ROOT / "reports" / "figures"

INPUT_PARQUET  = PROCESSED_DIR / "fraud_model_features.parquet"
FEATURE_LIST   = REPORT_DIR / "conservative_feature_list.txt"
MODEL_PATH     = MODELS_DIR / "sgd_logistic_conservative.joblib"

# ── Expected dimensions ────────────────────────────────────────────────────────
EXPECTED_ROWS        = 6_362_620
EXPECTED_FRAUD       = 8_213
EXPECTED_TEST_ROWS   = 1_248_736
EXPECTED_TEST_FRAUD  = 4_250

# ── Cost assumptions (all configurable) ───────────────────────────────────────
ANALYST_REVIEW_COST_PER_TXN         = 5.00
FRAUD_LOSS_CAPTURE_RATE             = 1.00
FALSE_POSITIVE_FRICTION_COST        = 1.00

# ── Step 7 / 8B reference baselines ───────────────────────────────────────────
STEP7_EXISTING_RECALL_PCT   = 0.1948
STEP7_EXISTING_PRECISION    = 100.0
STEP7_EXISTING_FN           = 8197
STEP7_SQL_GTE90_RECALL_PCT  = 45.2453
STEP7_SQL_GTE90_VOLUME      = 157_984
STEP9_SGD_TEST_AP           = 0.3451

# ── Forbidden feature guard ────────────────────────────────────────────────────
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

# ── Threshold grid ─────────────────────────────────────────────────────────────
THRESHOLDS = sorted(set(
    [0.001, 0.005]
    + [round(t / 100, 3) for t in range(1, 100)]
    + [0.995, 0.999]
))

# ── Cost sensitivity grid ──────────────────────────────────────────────────────
COST_REVIEW_VALUES     = [1.0, 2.5, 5.0, 10.0, 25.0]
COST_CAPTURE_RATES     = [0.25, 0.50, 0.75, 1.00]


def sep(title: str) -> None:
    print(f"\n{'=' * 72}\n  {title}\n{'=' * 72}")


def safe_div(n: float, d: float, default: float = 0.0) -> float:
    return n / d if d != 0 else default


def compute_row(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    review_cost_per_txn: float,
    capture_rate: float,
    fp_friction_cost: float,
) -> dict:
    y_pred = (y_prob >= threshold).astype(np.int8)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    total    = len(y_true)
    n_review = tp + fp

    prec = safe_div(tp, tp + fp) * 100
    rec  = safe_div(tp, tp + fn) * 100
    spec = safe_div(tn, tn + fp) * 100
    fpr  = safe_div(fp, fp + tn) * 100
    fnr  = safe_div(fn, fn + tp) * 100
    f1_pct = safe_div(2 * prec * rec, prec + rec)

    fca = float(amounts[(y_pred == 1) & (y_true == 1)].sum())
    fma = float(amounts[(y_pred == 0) & (y_true == 1)].sum())
    tfa = fca + fma

    review_cost     = n_review * review_cost_per_txn
    fp_cost         = fp * fp_friction_cost
    total_ops_cost  = review_cost + fp_cost
    fraud_prevented = fca * capture_rate
    net_sav         = fraud_prevented - total_ops_cost

    return {
        "threshold":                          round(threshold, 5),
        "review_count":                       n_review,
        "review_rate_pct":                    round(safe_div(n_review, total) * 100, 6),
        "true_positives":                     tp,
        "false_positives":                    fp,
        "true_negatives":                     tn,
        "false_negatives":                    fn,
        "precision_pct":                      round(prec, 6),
        "recall_pct":                         round(rec, 6),
        "specificity_pct":                    round(spec, 6),
        "false_positive_rate_pct":            round(fpr, 6),
        "false_negative_rate_pct":            round(fnr, 6),
        "f1_raw":                             round(f1_pct / 100, 8),
        "f1_pct":                             round(f1_pct, 6),
        "fraud_caught_amount":                round(fca, 2),
        "fraud_missed_amount":                round(fma, 2),
        "fraud_amount_recall_pct":            round(safe_div(fca, tfa) * 100, 6),
        "fraud_per_1000_reviews":             round(safe_div(tp, n_review) * 1000, 4),
        "analyst_review_cost":                round(review_cost, 2),
        "false_positive_customer_friction_cost": round(fp_cost, 2),
        "total_operational_cost":             round(total_ops_cost, 2),
        "fraud_loss_prevented":               round(fraud_prevented, 2),
        "missed_fraud_loss":                  round(fma, 2),
        "net_savings":                        round(net_sav, 2),
    }


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Load and validate conservative features ─────────────────────────────
    sep("VALIDATING CONSERVATIVE FEATURE SET")
    feat_lines = [
        l.strip() for l in FEATURE_LIST.read_text().splitlines()
        if l.strip() and not l.startswith("#")
    ]
    assert len(feat_lines) == 30, f"Expected 30 features, got {len(feat_lines)}"
    violations = [
        f for f in feat_lines
        if f in FORBIDDEN_EXACT or any(f.startswith(p) for p in FORBIDDEN_PREFIXES)
    ]
    assert not violations, f"Forbidden features: {violations}"
    CONSERVATIVE_FEATURES = feat_lines
    print(f"  Conservative features : {len(CONSERVATIVE_FEATURES)}")
    print(f"  Leakage check         : PASS — no forbidden features")

    # ── 2. Load data ────────────────────────────────────────────────────────────
    sep("LOADING DATA")
    load_cols = list(dict.fromkeys(["fraud_label", "split", "amount"] + CONSERVATIVE_FEATURES))
    df = pd.read_parquet(INPUT_PARQUET, engine="pyarrow", columns=load_cols)
    print(f"  Loaded : {INPUT_PARQUET.name}  ({df.shape[0]:,} rows × {df.shape[1]} cols)")

    assert df.shape[0] == EXPECTED_ROWS, f"Row count mismatch: {df.shape[0]}"
    assert int(df["fraud_label"].sum()) == EXPECTED_FRAUD

    test_mask  = df["split"] == "test"
    train_mask = df["split"] == "train"
    assert test_mask.sum() == EXPECTED_TEST_ROWS
    assert int(df.loc[test_mask, "fraud_label"].sum()) == EXPECTED_TEST_FRAUD
    print("  Data validation: PASS")

    X_test   = df.loc[test_mask, CONSERVATIVE_FEATURES].values.astype(np.float32)
    y_test   = df.loc[test_mask, "fraud_label"].values.astype(np.int8)
    amt_test = df.loc[test_mask, "amount"].values.astype(np.float64)

    total_fraud_amount = float((amt_test * y_test).sum())
    print(f"\n  Test rows          : {len(y_test):,}")
    print(f"  Test fraud count   : {int(y_test.sum()):,}")
    print(f"  Test fraud amount  : ${total_fraud_amount:,.2f}")

    # ── 3. Load model ───────────────────────────────────────────────────────────
    sep("LOADING MODEL")
    model = joblib.load(MODEL_PATH)
    print(f"  Model   : {MODEL_PATH.name}")
    prob_test = model.predict_proba(X_test)[:, 1]
    ap  = float(average_precision_score(y_test, prob_test))
    roc = float(roc_auc_score(y_test, prob_test))
    print(f"  Test AP : {ap:.6f}  (Step 9 reference: {STEP9_SGD_TEST_AP:.4f})")
    print(f"  Test ROC: {roc:.6f}")
    assert abs(ap - STEP9_SGD_TEST_AP) < 0.02, \
        f"AP drift: expected ~{STEP9_SGD_TEST_AP}, got {ap:.4f}"
    print(f"  AP consistency check : PASS")

    # ── 4. Threshold grid simulation ────────────────────────────────────────────
    sep("RUNNING THRESHOLD GRID SIMULATION")
    print(f"  Thresholds evaluated : {len(THRESHOLDS)}")
    print(f"  Cost assumptions     : review=${ANALYST_REVIEW_COST_PER_TXN}/txn, "
          f"capture={FRAUD_LOSS_CAPTURE_RATE*100:.0f}%, fp_friction=${FALSE_POSITIVE_FRICTION_COST}/fp")

    sim_rows = []
    for thr in THRESHOLDS:
        row = compute_row(
            y_test, prob_test, amt_test, thr,
            ANALYST_REVIEW_COST_PER_TXN,
            FRAUD_LOSS_CAPTURE_RATE,
            FALSE_POSITIVE_FRICTION_COST,
        )
        sim_rows.append(row)

    sim_df = pd.DataFrame(sim_rows)
    sim_path = REPORT_DIR / "threshold_cost_simulation.csv"
    sim_df.to_csv(sim_path, index=False)
    print(f"  Saved: {sim_path.relative_to(PROJECT_ROOT)}  ({len(sim_df)} rows)")

    # ── 5. Operating points ─────────────────────────────────────────────────────
    sep("IDENTIFYING OPERATING POINTS")

    def best_row(df: pd.DataFrame, mask, sort_col: str, ascending: bool = False) -> pd.Series:
        sub = df[mask] if mask is not None else df
        if sub.empty:
            return None
        return sub.sort_values(sort_col, ascending=ascending).iloc[0]

    ops_list = []

    def add_op(name: str, row: pd.Series | None, reason: str) -> None:
        if row is None:
            print(f"  WARNING: {name} — no qualifying rows found")
            return
        ops_list.append({
            "operating_point_name":  name,
            "threshold":             row["threshold"],
            "review_count":          row["review_count"],
            "review_rate_pct":       row["review_rate_pct"],
            "true_positives":        row["true_positives"],
            "false_positives":       row["false_positives"],
            "false_negatives":       row["false_negatives"],
            "precision_pct":         row["precision_pct"],
            "recall_pct":            row["recall_pct"],
            "f1_raw":                row["f1_raw"],
            "fraud_caught_amount":   row["fraud_caught_amount"],
            "fraud_missed_amount":   row["fraud_missed_amount"],
            "fraud_amount_recall_pct": row["fraud_amount_recall_pct"],
            "total_operational_cost": row["total_operational_cost"],
            "fraud_loss_prevented":  row["fraud_loss_prevented"],
            "net_savings":           row["net_savings"],
            "reason_selected":       reason,
        })
        print(f"  {name:<35}  thr={row['threshold']:.3f}  "
              f"recall={row['recall_pct']:.2f}%  prec={row['precision_pct']:.2f}%  "
              f"rev={row['review_rate_pct']:.2f}%  net_savings=${row['net_savings']:,.0f}")

    # 1. max_net_savings
    add_op("max_net_savings",
           best_row(sim_df, None, "net_savings"),
           "Threshold maximizing net_savings = fraud_loss_prevented - total_operational_cost")

    # 2. max_f1
    add_op("max_f1",
           best_row(sim_df, None, "f1_raw"),
           "Threshold maximizing F1 score on test split")

    # 3. max_recall_under_5pct_review
    add_op("max_recall_under_5pct_review",
           best_row(sim_df, sim_df["review_rate_pct"] <= 5.0, "recall_pct"),
           "Highest recall with review rate <= 5%")

    # 4. max_recall_under_2pct_review
    add_op("max_recall_under_2pct_review",
           best_row(sim_df, sim_df["review_rate_pct"] <= 2.0, "recall_pct"),
           "Highest recall with review rate <= 2%")

    # 5. max_recall_under_1pct_review
    add_op("max_recall_under_1pct_review",
           best_row(sim_df, sim_df["review_rate_pct"] <= 1.0, "recall_pct"),
           "Highest recall with review rate <= 1%")

    # 6. max_precision_with_recall_at_least_50pct
    add_op("max_precision_with_recall_at_least_50pct",
           best_row(sim_df, sim_df["recall_pct"] >= 50.0, "precision_pct"),
           "Highest precision with recall >= 50%")

    # 7. max_precision_with_recall_at_least_80pct
    add_op("max_precision_with_recall_at_least_80pct",
           best_row(sim_df, sim_df["recall_pct"] >= 80.0, "precision_pct"),
           "Highest precision with recall >= 80%")

    # 8. default_threshold_0_50
    default_row = sim_df[sim_df["threshold"] == 0.5]
    if default_row.empty:
        default_row = sim_df.iloc[(sim_df["threshold"] - 0.5).abs().argsort()[:1]]
    add_op("default_threshold_0_50",
           default_row.iloc[0],
           "Default classification threshold at 0.50")

    ops_df = pd.DataFrame(ops_list)
    ops_path = REPORT_DIR / "threshold_operating_points.csv"
    ops_df.to_csv(ops_path, index=False)
    print(f"\n  Saved: {ops_path.relative_to(PROJECT_ROOT)}  ({len(ops_df)} rows)")

    # ── 6. Cost sensitivity analysis ────────────────────────────────────────────
    sep("RUNNING COST SENSITIVITY ANALYSIS")
    cost_rows = []
    for rc in COST_REVIEW_VALUES:
        for cr in COST_CAPTURE_RATES:
            crows = []
            for thr in THRESHOLDS:
                r = compute_row(y_test, prob_test, amt_test, thr, rc, cr, FALSE_POSITIVE_FRICTION_COST)
                crows.append(r)
            best_idx = max(range(len(crows)), key=lambda i: crows[i]["net_savings"])
            br = crows[best_idx]
            cost_rows.append({
                "review_cost_per_txn":      rc,
                "fraud_loss_capture_rate":  cr,
                "selected_threshold":       br["threshold"],
                "review_rate_pct":          br["review_rate_pct"],
                "precision_pct":            br["precision_pct"],
                "recall_pct":              br["recall_pct"],
                "fraud_amount_recall_pct":  br["fraud_amount_recall_pct"],
                "total_operational_cost":   br["total_operational_cost"],
                "fraud_loss_prevented":     br["fraud_loss_prevented"],
                "net_savings":              br["net_savings"],
            })
            print(f"  rc=${rc:>5.1f}  cap={cr*100:.0f}%  "
                  f"→ thr={br['threshold']:.3f}  "
                  f"recall={br['recall_pct']:.1f}%  net=${br['net_savings']:,.0f}")

    cost_df = pd.DataFrame(cost_rows)
    cost_path = REPORT_DIR / "cost_sensitivity_analysis.csv"
    cost_df.to_csv(cost_path, index=False)
    print(f"\n  Saved: {cost_path.relative_to(PROJECT_ROOT)}  ({len(cost_df)} rows)")

    # ── 7. Select recommended threshold ─────────────────────────────────────────
    sep("SELECTING RECOMMENDED THRESHOLD")
    max_ns_row  = ops_df[ops_df["operating_point_name"] == "max_net_savings"].iloc[0]
    max_f1_row  = ops_df[ops_df["operating_point_name"] == "max_f1"].iloc[0]
    con5_row    = ops_df[ops_df["operating_point_name"] == "max_recall_under_5pct_review"].iloc[0]
    default_row = ops_df[ops_df["operating_point_name"] == "default_threshold_0_50"].iloc[0]

    primary_threshold    = float(max_ns_row["threshold"])
    primary_review_rate  = float(max_ns_row["review_rate_pct"])

    # If max-net-savings has >5% review rate, also suggest constrained threshold
    if primary_review_rate > 5.0:
        constrained_threshold = float(con5_row["threshold"])
        constrained_note = (
            f"max_net_savings threshold ({primary_threshold:.3f}) generates "
            f"{primary_review_rate:.2f}% review rate — exceeds 5% operational budget. "
            f"Constrained threshold at <= 5% review rate: {constrained_threshold:.3f}"
        )
        use_constrained = True
    else:
        constrained_threshold = primary_threshold
        constrained_note = (
            f"max_net_savings threshold ({primary_threshold:.3f}) generates "
            f"{primary_review_rate:.2f}% review rate — within 5% operational budget."
        )
        use_constrained = False

    rec_threshold = primary_threshold
    rec_row = max_ns_row

    print(f"  Primary recommendation  : threshold={primary_threshold:.3f}  "
          f"review={primary_review_rate:.2f}%  "
          f"net_savings=${float(max_ns_row['net_savings']):,.0f}")
    if use_constrained:
        print(f"  Constrained (<=5% rev)  : threshold={constrained_threshold:.3f}  "
              f"review={float(con5_row['review_rate_pct']):.2f}%  "
              f"net_savings=${float(con5_row['net_savings']):,.0f}")
    print(f"\n  {constrained_note}")

    # Summary file
    summary_lines = [
        "STEP 10 SELECTED THRESHOLD SUMMARY",
        "=" * 72,
        f"Candidate model     : sgd_logistic_conservative",
        f"Feature set         : pre_transaction_conservative (30 features)",
        f"Cost assumptions    : review=${ANALYST_REVIEW_COST_PER_TXN}/txn, "
        f"capture={FRAUD_LOSS_CAPTURE_RATE*100:.0f}%, fp_friction=${FALSE_POSITIVE_FRICTION_COST}/fp",
        "",
        "RECOMMENDED BUSINESS THRESHOLD (max_net_savings)",
        "-" * 60,
        f"  threshold              : {float(max_ns_row['threshold']):.3f}",
        f"  review_count           : {int(max_ns_row['review_count']):,}",
        f"  review_rate_pct        : {float(max_ns_row['review_rate_pct']):.4f}%",
        f"  precision_pct          : {float(max_ns_row['precision_pct']):.4f}%",
        f"  recall_pct             : {float(max_ns_row['recall_pct']):.4f}%",
        f"  f1_raw                 : {float(max_ns_row['f1_raw']):.6f}",
        f"  fraud_caught_amount    : ${float(max_ns_row['fraud_caught_amount']):,.2f}",
        f"  fraud_missed_amount    : ${float(max_ns_row['fraud_missed_amount']):,.2f}",
        f"  fraud_amount_recall_pct: {float(max_ns_row['fraud_amount_recall_pct']):.4f}%",
        f"  total_operational_cost : ${float(max_ns_row['total_operational_cost']):,.2f}",
        f"  fraud_loss_prevented   : ${float(max_ns_row['fraud_loss_prevented']):,.2f}",
        f"  net_savings            : ${float(max_ns_row['net_savings']):,.2f}",
        "",
    ]
    if use_constrained:
        summary_lines += [
            "CONSTRAINED THRESHOLD (max_recall_under_5pct_review)",
            "-" * 60,
            f"  threshold              : {float(con5_row['threshold']):.3f}",
            f"  review_count           : {int(con5_row['review_count']):,}",
            f"  review_rate_pct        : {float(con5_row['review_rate_pct']):.4f}%",
            f"  precision_pct          : {float(con5_row['precision_pct']):.4f}%",
            f"  recall_pct             : {float(con5_row['recall_pct']):.4f}%",
            f"  f1_raw                 : {float(con5_row['f1_raw']):.6f}",
            f"  fraud_caught_amount    : ${float(con5_row['fraud_caught_amount']):,.2f}",
            f"  fraud_missed_amount    : ${float(con5_row['fraud_missed_amount']):,.2f}",
            f"  fraud_amount_recall_pct: {float(con5_row['fraud_amount_recall_pct']):.4f}%",
            f"  total_operational_cost : ${float(con5_row['total_operational_cost']):,.2f}",
            f"  fraud_loss_prevented   : ${float(con5_row['fraud_loss_prevented']):,.2f}",
            f"  net_savings            : ${float(con5_row['net_savings']):,.2f}",
            "",
        ]
    summary_lines += [
        "OPERATIONAL NOTE",
        "-" * 60,
        f"  {constrained_note}",
        "",
        "MAX F1 OPERATING POINT",
        "-" * 60,
        f"  threshold   : {float(max_f1_row['threshold']):.3f}",
        f"  f1_raw      : {float(max_f1_row['f1_raw']):.6f}",
        f"  recall_pct  : {float(max_f1_row['recall_pct']):.4f}%",
        f"  precision_pct: {float(max_f1_row['precision_pct']):.4f}%",
        f"  review_rate : {float(max_f1_row['review_rate_pct']):.4f}%",
        "",
        "COMPARISON TO BASELINES",
        "-" * 60,
        f"  Existing rule (isFlaggedFraud)  : recall={STEP7_EXISTING_RECALL_PCT:.4f}%  "
        f"prec={STEP7_EXISTING_PRECISION:.1f}%  FN={STEP7_EXISTING_FN:,}",
        f"  SQL seed >=90                  : recall≈{STEP7_SQL_GTE90_RECALL_PCT:.2f}%  "
        f"volume≈{STEP7_SQL_GTE90_VOLUME:,}",
        f"  SGD conservative (this model)  : recall={float(max_ns_row['recall_pct']):.2f}%  "
        f"@ thr={float(max_ns_row['threshold']):.3f}",
        "",
        "CAVEAT",
        "-" * 60,
        "  Cost assumptions are simplified and should be calibrated with real",
        "  analyst cost, chargeback recovery, fraud loss recovery, and customer",
        "  friction data in production.",
        "  All metrics are from the synthetic PaySim dataset.",
    ]
    summary_path = REPORT_DIR / "selected_threshold_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"\n  Saved: {summary_path.relative_to(PROJECT_ROOT)}")

    # ── 8. Figures ───────────────────────────────────────────────────────────────
    sep("GENERATING FIGURES")

    # Figure 1: Net savings vs threshold
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(sim_df["threshold"], sim_df["net_savings"] / 1e6,
            color="steelblue", linewidth=2, label="Net savings ($M)")
    ax.axvline(x=primary_threshold, color="crimson", linestyle="--", linewidth=1.5,
               label=f"Max net savings threshold ({primary_threshold:.3f})")
    if use_constrained:
        ax.axvline(x=constrained_threshold, color="darkorange", linestyle=":", linewidth=1.5,
                   label=f"Constrained threshold ({constrained_threshold:.3f})")
    ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Threshold", fontsize=11)
    ax.set_ylabel("Net Savings ($M)", fontsize=11)
    ax.set_title(
        "Threshold vs Net Savings (Test Split)\n"
        "Net savings = fraud loss prevented − analyst review cost − FP friction cost\n"
        "Synthetic PaySim fraud dataset",
        fontsize=10, fontweight="bold",
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.1f}M"))
    plt.tight_layout()
    p1 = FIGURES_DIR / "threshold_cost_net_savings.png"
    fig.savefig(p1, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p1.relative_to(PROJECT_ROOT)}")

    # Figure 2: Review volume vs recall
    fig, ax = plt.subplots(figsize=(11, 5))
    ax2 = ax.twinx()
    ax.plot(sim_df["threshold"], sim_df["recall_pct"],
            color="steelblue", linewidth=2, label="Recall (%)")
    ax2.plot(sim_df["threshold"], sim_df["review_count"] / 1000,
             color="crimson", linewidth=1.5, linestyle="--", label="Review count (K)")
    ax.axvline(x=primary_threshold, color="darkgreen", linestyle="--", linewidth=1.5,
               label=f"Recommended thr ({primary_threshold:.3f})")
    ax.axhline(y=STEP7_SQL_GTE90_RECALL_PCT, color="darkorange", linestyle=":",
               linewidth=1.2, label=f"SQL >=90 recall ({STEP7_SQL_GTE90_RECALL_PCT:.1f}%)")
    ax.set_xlabel("Threshold", fontsize=11)
    ax.set_ylabel("Recall (%)", fontsize=11, color="steelblue")
    ax2.set_ylabel("Review Count (thousands)", fontsize=11, color="crimson")
    ax.set_title(
        "Threshold vs Recall and Review Volume (Test Split)\nSynthetic PaySim fraud dataset",
        fontsize=10, fontweight="bold",
    )
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)
    plt.tight_layout()
    p2 = FIGURES_DIR / "threshold_review_volume_vs_recall.png"
    fig.savefig(p2, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p2.relative_to(PROJECT_ROOT)}")

    # Figure 3: Precision-recall tradeoff across thresholds
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.plot(sim_df["threshold"], sim_df["precision_pct"],
            color="darkorange", linewidth=2, label="Precision (%)")
    ax.plot(sim_df["threshold"], sim_df["recall_pct"],
            color="steelblue", linewidth=2, label="Recall (%)")
    ax.plot(sim_df["threshold"], sim_df["f1_pct"],
            color="green", linewidth=1.5, linestyle="--", label="F1 (%)")
    ax.axvline(x=primary_threshold, color="crimson", linestyle="--", linewidth=1.2,
               label=f"Recommended ({primary_threshold:.3f})")
    ax.set_xlabel("Threshold", fontsize=10)
    ax.set_ylabel("Metric (%)", fontsize=10)
    ax.set_title("Precision / Recall / F1 vs Threshold", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)

    ax = axes[1]
    ax.plot(sim_df["recall_pct"], sim_df["precision_pct"],
            color="steelblue", linewidth=2)
    best_recall = float(rec_row["recall_pct"])
    best_prec   = float(rec_row["precision_pct"])
    ax.scatter([best_recall], [best_prec], color="crimson", zorder=5, s=80,
               label=f"Recommended thr={primary_threshold:.3f}  R={best_recall:.1f}%  P={best_prec:.2f}%")
    ax.set_xlabel("Recall (%)", fontsize=10)
    ax.set_ylabel("Precision (%)", fontsize=10)
    ax.set_title("Precision-Recall Tradeoff Curve", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 105)
    ax.set_ylim(0, max(sim_df["precision_pct"].max() * 1.1, 5))
    fig.suptitle(
        "Conservative Model Threshold Tradeoffs (Test Split)\nSynthetic PaySim fraud dataset",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    p3 = FIGURES_DIR / "threshold_precision_recall_tradeoff.png"
    fig.savefig(p3, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p3.relative_to(PROJECT_ROOT)}")

    # Figure 4: Cost sensitivity heatmap
    pivot_ns = cost_df.pivot(
        index="review_cost_per_txn",
        columns="fraud_loss_capture_rate",
        values="net_savings",
    ) / 1e6
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(pivot_ns.values, cmap="RdYlGn", aspect="auto")
    plt.colorbar(im, ax=ax, label="Net Savings ($M) at max-net-savings threshold")
    ax.set_xticks(range(len(pivot_ns.columns)))
    ax.set_xticklabels([f"{c*100:.0f}%" for c in pivot_ns.columns], fontsize=9)
    ax.set_yticks(range(len(pivot_ns.index)))
    ax.set_yticklabels([f"${c:.1f}" for c in pivot_ns.index], fontsize=9)
    ax.set_xlabel("Fraud Loss Capture Rate", fontsize=10)
    ax.set_ylabel("Analyst Review Cost / txn ($)", fontsize=10)
    ax.set_title(
        "Cost Sensitivity Heatmap — Net Savings at Optimal Threshold\nSynthetic PaySim fraud dataset",
        fontsize=10, fontweight="bold",
    )
    for i in range(pivot_ns.shape[0]):
        for j in range(pivot_ns.shape[1]):
            val = pivot_ns.iloc[i, j]
            ax.text(j, i, f"${val:.1f}M", ha="center", va="center",
                    fontsize=8, color="black", fontweight="bold")
    plt.tight_layout()
    p4 = FIGURES_DIR / "cost_sensitivity_heatmap.png"
    fig.savefig(p4, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p4.relative_to(PROJECT_ROOT)}")

    # ── 9. Full text report ──────────────────────────────────────────────────────
    sep("WRITING THRESHOLD COST REPORT")

    # Operating points for report use
    ns_thr  = float(max_ns_row["threshold"])
    f1_thr  = float(max_f1_row["threshold"])
    con5_thr = float(con5_row["threshold"])

    con2_rows = ops_df[ops_df["operating_point_name"] == "max_recall_under_2pct_review"]
    con1_rows = ops_df[ops_df["operating_point_name"] == "max_recall_under_1pct_review"]
    con2_row  = con2_rows.iloc[0] if not con2_rows.empty else None
    con1_row  = con1_rows.iloc[0] if not con1_rows.empty else None

    report_lines = [
        "THRESHOLD TUNING AND COST-SENSITIVE FRAUD LOSS SIMULATION — Step 10",
        "=" * 80,
        "Project  : FinTech Fraud Risk Operations Intelligence Platform",
        "Step     : Threshold Tuning and Cost-Sensitive Fraud Loss Simulation",
        "Dataset  : Synthetic PaySim mobile-money fraud dataset (simulation only, not real data)",
        "",
        "CANDIDATE MODEL",
        "-" * 60,
        "  Model name      : sgd_logistic_conservative",
        "  Feature set     : pre_transaction_conservative",
        f"  Feature count   : {len(CONSERVATIVE_FEATURES)}",
        f"  Test AP (Step 9): {STEP9_SGD_TEST_AP:.4f}",
        f"  Test AP (now)   : {ap:.6f}",
        "",
        "COST ASSUMPTIONS",
        "-" * 60,
        f"  analyst_review_cost_per_transaction      : ${ANALYST_REVIEW_COST_PER_TXN:.2f}",
        f"  fraud_loss_capture_rate                  : {FRAUD_LOSS_CAPTURE_RATE*100:.0f}%",
        f"  false_positive_customer_friction_cost    : ${FALSE_POSITIVE_FRICTION_COST:.2f}",
        "",
        "  Formulae:",
        "    fraud_loss_prevented = fraud_caught_amount × capture_rate",
        "    review_cost          = review_count × analyst_review_cost",
        "    false_positive_cost  = false_positives × fp_friction_cost",
        "    total_ops_cost       = review_cost + false_positive_cost",
        "    net_savings          = fraud_loss_prevented − total_ops_cost",
        "    missed_fraud_loss    = fraud_missed_amount",
        "",
        "TEST SET SUMMARY",
        "-" * 60,
        f"  Test rows          : {len(y_test):,}",
        f"  Test fraud count   : {int(y_test.sum()):,}",
        f"  Test fraud amount  : ${total_fraud_amount:,.2f}",
        f"  Fraud rate         : {int(y_test.sum())/len(y_test)*100:.4f}%",
        "",
        "THRESHOLD GRID",
        "-" * 60,
        f"  Thresholds evaluated : {len(THRESHOLDS)}",
        f"  Range               : {THRESHOLDS[0]:.3f} — {THRESHOLDS[-1]:.3f}",
        f"  Step                : 0.01 (plus 0.001, 0.005, 0.995, 0.999 endpoints)",
        "",
        "OPERATING POINTS",
        "-" * 60,
        f"  {'Operating Point':<42} {'Thr':>5} {'Recall':>7} {'Prec':>6} {'Rev%':>5} {'Net_savings':>14}",
        f"  {'-'*42} {'-'*5} {'-'*7} {'-'*6} {'-'*5} {'-'*14}",
    ]
    for _, r in ops_df.iterrows():
        report_lines.append(
            f"  {r['operating_point_name']:<42} "
            f"{float(r['threshold']):>5.3f} "
            f"{float(r['recall_pct']):>6.2f}% "
            f"{float(r['precision_pct']):>5.2f}% "
            f"{float(r['review_rate_pct']):>4.2f}% "
            f"${float(r['net_savings']):>13,.0f}"
        )
    report_lines += [
        "",
        "RECOMMENDED OPERATING THRESHOLD",
        "-" * 60,
        f"  recommended_business_threshold    : {ns_thr:.3f}  (max net savings)",
    ]
    if use_constrained:
        report_lines.append(
            f"  recommended_constrained_threshold : {con5_thr:.3f}  "
            f"(max recall under 5% review rate)"
        )
    report_lines += [
        "",
        f"  Operational note: {constrained_note}",
        "",
        "METRICS AT RECOMMENDED THRESHOLD",
        "-" * 60,
        f"  Threshold              : {float(max_ns_row['threshold']):.3f}",
        f"  Review count           : {int(max_ns_row['review_count']):,}",
        f"  Review rate            : {float(max_ns_row['review_rate_pct']):.4f}%",
        f"  Precision              : {float(max_ns_row['precision_pct']):.4f}%",
        f"  Recall                 : {float(max_ns_row['recall_pct']):.4f}%",
        f"  F1                     : {float(max_ns_row['f1_raw']):.6f}",
        f"  Fraud caught           : {int(max_ns_row['true_positives']):,} of {EXPECTED_TEST_FRAUD:,} ({float(max_ns_row['recall_pct']):.2f}%)",
        f"  Fraud missed           : {int(max_ns_row['false_negatives']):,}",
        f"  Fraud caught amount    : ${float(max_ns_row['fraud_caught_amount']):,.2f}",
        f"  Fraud missed amount    : ${float(max_ns_row['fraud_missed_amount']):,.2f}",
        f"  Fraud amount recall    : {float(max_ns_row['fraud_amount_recall_pct']):.4f}%",
        f"  Total operational cost : ${float(max_ns_row['total_operational_cost']):,.2f}",
        f"  Fraud loss prevented   : ${float(max_ns_row['fraud_loss_prevented']):,.2f}",
        f"  Net savings            : ${float(max_ns_row['net_savings']):,.2f}",
        "",
    ]
    if use_constrained:
        report_lines += [
            "METRICS AT CONSTRAINED THRESHOLD (<= 5% REVIEW RATE)",
            "-" * 60,
            f"  Threshold              : {float(con5_row['threshold']):.3f}",
            f"  Review count           : {int(con5_row['review_count']):,}",
            f"  Review rate            : {float(con5_row['review_rate_pct']):.4f}%",
            f"  Precision              : {float(con5_row['precision_pct']):.4f}%",
            f"  Recall                 : {float(con5_row['recall_pct']):.4f}%",
            f"  F1                     : {float(con5_row['f1_raw']):.6f}",
            f"  Fraud caught amount    : ${float(con5_row['fraud_caught_amount']):,.2f}",
            f"  Fraud missed amount    : ${float(con5_row['fraud_missed_amount']):,.2f}",
            f"  Fraud amount recall    : {float(con5_row['fraud_amount_recall_pct']):.4f}%",
            f"  Total operational cost : ${float(con5_row['total_operational_cost']):,.2f}",
            f"  Fraud loss prevented   : ${float(con5_row['fraud_loss_prevented']):,.2f}",
            f"  Net savings            : ${float(con5_row['net_savings']):,.2f}",
            "",
        ]
    report_lines += [
        "BEST THRESHOLD BY F1",
        "-" * 60,
        f"  Threshold   : {float(max_f1_row['threshold']):.3f}",
        f"  F1          : {float(max_f1_row['f1_raw']):.6f}  ({float(max_f1_row['f1_raw'])*100:.4f}%)",
        f"  Recall      : {float(max_f1_row['recall_pct']):.4f}%",
        f"  Precision   : {float(max_f1_row['precision_pct']):.4f}%",
        f"  Review rate : {float(max_f1_row['review_rate_pct']):.4f}%",
        f"  Net savings : ${float(max_f1_row['net_savings']):,.2f}",
        "",
        "COMPARISON TO BASELINES",
        "-" * 60,
        f"  Baseline                          Recall       Prec    Net Savings Note",
        f"  {'─'*30} {'─'*12} {'─'*6} {'─'*20}",
        f"  Existing rule (isFlaggedFraud)    {STEP7_EXISTING_RECALL_PCT:>9.4f}%  {STEP7_EXISTING_PRECISION:>5.1f}%   [no ML cost model]",
        f"  SQL seed >=90                  ~{STEP7_SQL_GTE90_RECALL_PCT:>9.2f}%    n/a    [no ML cost model]",
        f"  SGD @ max_net_savings thr         {float(max_ns_row['recall_pct']):>9.4f}%  {float(max_ns_row['precision_pct']):>5.3f}%   ${float(max_ns_row['net_savings']):>12,.0f}",
        f"  SGD @ max_f1 thr                  {float(max_f1_row['recall_pct']):>9.4f}%  {float(max_f1_row['precision_pct']):>5.3f}%   ${float(max_f1_row['net_savings']):>12,.0f}",
    ]
    if use_constrained:
        report_lines.append(
            f"  SGD @ <=5% review thr             "
            f"{float(con5_row['recall_pct']):>9.4f}%  "
            f"{float(con5_row['precision_pct']):>5.3f}%   "
            f"${float(con5_row['net_savings']):>12,.0f}"
        )
    report_lines += [
        "",
        "COST SENSITIVITY SUMMARY (optimal threshold per scenario)",
        "-" * 60,
        f"  {'Review$/txn':>11}  {'Capture%':>9}  {'Thr':>5}  {'Recall':>7}  {'NetSavings':>14}",
        f"  {'-'*11}  {'-'*9}  {'-'*5}  {'-'*7}  {'-'*14}",
    ]
    for _, cr in cost_df.iterrows():
        report_lines.append(
            f"  ${float(cr['review_cost_per_txn']):>9.2f}  "
            f"{float(cr['fraud_loss_capture_rate'])*100:>8.0f}%  "
            f"{float(cr['selected_threshold']):>5.3f}  "
            f"{float(cr['recall_pct']):>6.2f}%  "
            f"${float(cr['net_savings']):>13,.0f}"
        )
    report_lines += [
        "",
        "BUSINESS CAVEAT",
        "-" * 60,
        "  Cost assumptions are simplified and should be calibrated with real",
        "  analyst cost, chargeback recovery, fraud loss recovery, and customer",
        "  friction data in production.",
        "  All metrics are from the synthetic PaySim dataset.",
        "  The PaySim dataset is a synthetic simulation of mobile money transactions.",
        "  Production deployment requires real historical data, live feature window",
        "  controls, and validated cost models.",
        "",
        f"Safe to proceed to Step 11 : yes",
    ]

    report_text = "\n".join(report_lines)
    report_path = REPORT_DIR / "threshold_cost_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"  Saved: {report_path.relative_to(PROJECT_ROOT)}")
    print()
    print(report_text)

    # ── 10. Final output validation ──────────────────────────────────────────────
    sep("VALIDATING OUTPUTS")
    required_outputs = [
        sim_path, ops_path, cost_path, summary_path, report_path,
        p1, p2, p3, p4,
    ]
    all_ok = True
    for p in required_outputs:
        exists_ok = p.exists() and p.stat().st_size > 0
        status = "PASS" if exists_ok else "FAIL"
        print(f"  {status}  {p.relative_to(PROJECT_ROOT)}")
        if not exists_ok:
            all_ok = False

    assert all_ok, "One or more output files missing or empty"
    print()
    print("STEP 10 threshold tuning and cost-sensitive fraud loss simulation completed successfully.")


if __name__ == "__main__":
    main()

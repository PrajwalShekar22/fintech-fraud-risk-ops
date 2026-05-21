"""
FinTech Fraud Risk Operations Intelligence Platform
Local Dash dashboard — loads only from reports/dashboard_assets/
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dash_table, dcc, html

# ── Paths ──────────────────────────────────────────────────────────────────
BASE     = Path(__file__).resolve().parent
ASSETS   = BASE / "reports" / "dashboard_assets"

# ── Load dashboard assets ──────────────────────────────────────────────────
kpi_df     = pd.read_csv(ASSETS / "executive_kpis.csv")
ops_df     = pd.read_csv(ASSETS / "model_operating_point.csv")
rsd_df     = pd.read_csv(ASSETS / "risk_score_distribution.csv")
ttc_df     = pd.read_csv(ASSETS / "threshold_tradeoff_curve.csv")
queue_df   = pd.read_csv(ASSETS / "review_queue_summary.csv")
capture_df = pd.read_csv(ASSETS / "fraud_capture_summary.csv")
txn_df     = pd.read_csv(ASSETS / "transaction_type_risk_summary.csv")
feat_df    = pd.read_csv(ASSETS / "feature_importance_top.csv")
seg_df     = pd.read_csv(ASSETS / "threshold_segment_summary.csv")
inv_df     = pd.read_csv(ASSETS / "investigation_queue_sample.csv")
cav_df     = pd.read_csv(ASSETS / "model_caveats.csv")
dd_df      = pd.read_csv(ASSETS / "dashboard_data_dictionary.csv")

kpi = kpi_df.iloc[0]
cap = capture_df.iloc[0]

# ── Colour palette ──────────────────────────────────────────────────────────
C_BLUE   = "#2563EB"
C_RED    = "#DC2626"
C_GREEN  = "#16A34A"
C_AMBER  = "#D97706"
C_GREY   = "#6B7280"
C_LIGHT  = "#F3F4F6"
C_WHITE  = "#FFFFFF"
C_DARK   = "#111827"

# ── Shared styles ──────────────────────────────────────────────────────────
SECTION_STYLE = {
    "backgroundColor": C_WHITE,
    "borderRadius": "8px",
    "padding": "20px 24px",
    "marginBottom": "24px",
    "boxShadow": "0 1px 4px rgba(0,0,0,0.08)",
}
SECTION_TITLE = {
    "fontSize": "16px",
    "fontWeight": "700",
    "color": C_DARK,
    "marginBottom": "14px",
    "borderBottom": f"2px solid {C_BLUE}",
    "paddingBottom": "6px",
}
CAVEAT_BOX = {
    "backgroundColor": "#FEF3C7",
    "border": "1px solid #FCD34D",
    "borderRadius": "6px",
    "padding": "10px 14px",
    "marginBottom": "6px",
    "fontSize": "13px",
    "color": "#78350F",
}
TABLE_STYLE = {
    "style_table": {"overflowX": "auto"},
    "style_header": {
        "backgroundColor": C_BLUE,
        "color": C_WHITE,
        "fontWeight": "700",
        "fontSize": "12px",
        "padding": "8px",
    },
    "style_cell": {
        "fontSize": "12px",
        "padding": "7px 10px",
        "textAlign": "left",
        "border": "1px solid #E5E7EB",
        "whiteSpace": "normal",
        "maxWidth": "260px",
        "overflow": "hidden",
        "textOverflow": "ellipsis",
    },
    "style_data_conditional": [
        {"if": {"row_index": "odd"}, "backgroundColor": C_LIGHT},
    ],
}


def fmt_dollar(val: float) -> str:
    if val >= 1e9:
        return f"${val/1e9:.2f}B"
    if val >= 1e6:
        return f"${val/1e6:.1f}M"
    if val >= 1e3:
        return f"${val/1e3:.0f}K"
    return f"${val:.0f}"


def fmt_pct(val: float, decimals: int = 2) -> str:
    return f"{float(val):.{decimals}f}%"


def kpi_card(label: str, value: str, colour: str = C_BLUE) -> html.Div:
    return html.Div(
        [
            html.Div(label, style={"fontSize": "11px", "color": C_GREY,
                                   "fontWeight": "600", "textTransform": "uppercase",
                                   "letterSpacing": "0.05em", "marginBottom": "6px"}),
            html.Div(value, style={"fontSize": "22px", "fontWeight": "800",
                                   "color": colour, "lineHeight": "1.1"}),
        ],
        style={
            "backgroundColor": C_WHITE,
            "border": f"1px solid #E5E7EB",
            "borderTop": f"3px solid {colour}",
            "borderRadius": "6px",
            "padding": "14px 16px",
            "minWidth": "140px",
            "flex": "1",
            "boxShadow": "0 1px 3px rgba(0,0,0,0.06)",
        },
    )


# ── A. Header ──────────────────────────────────────────────────────────────
header = html.Div(
    [
        html.H1(
            "FinTech Fraud Risk Operations Intelligence Platform",
            style={"fontSize": "22px", "fontWeight": "800",
                   "color": C_WHITE, "margin": "0 0 4px 0"},
        ),
        html.P(
            "Synthetic PaySim mobile-money fraud dataset  ·  "
            "Conservative fraud risk scoring  ·  Analyst review prioritization",
            style={"fontSize": "13px", "color": "#BFDBFE", "margin": "0 0 8px 0"},
        ),
        html.Div(
            "⚠  Model outputs are fraud risk scores for ranking and review prioritization, "
            "not calibrated fraud probabilities.",
            style={"fontSize": "12px", "color": "#FEF3C7",
                   "backgroundColor": "rgba(0,0,0,0.25)",
                   "display": "inline-block", "padding": "4px 10px",
                   "borderRadius": "4px"},
        ),
    ],
    style={
        "backgroundColor": C_BLUE,
        "padding": "20px 32px",
        "marginBottom": "24px",
    },
)


# ── B. KPI Cards ───────────────────────────────────────────────────────────
kpi_row = html.Div(
    [
        html.H2("Executive KPIs", style=SECTION_TITLE),
        html.Div(
            [
                kpi_card("Test Transactions",
                         f"{int(kpi['test_transactions']):,}"),
                kpi_card("Test Fraud Cases",
                         f"{int(kpi['test_fraud_transactions']):,}", C_RED),
                kpi_card("Review Count",
                         f"{int(kpi['review_count']):,}", C_AMBER),
                kpi_card("Review Rate",
                         fmt_pct(kpi["review_rate_pct"]), C_AMBER),
                kpi_card("Precision",
                         fmt_pct(kpi["precision_pct"]), C_GREEN),
                kpi_card("Recall",
                         fmt_pct(kpi["recall_pct"]), C_GREEN),
                kpi_card("Fraud Caught",
                         fmt_dollar(float(kpi["fraud_caught_amount"])), C_GREEN),
                kpi_card("Fraud Missed",
                         fmt_dollar(float(kpi["fraud_missed_amount"])), C_RED),
                kpi_card("Est. Net Savings*",
                         fmt_dollar(float(kpi["estimated_net_savings"])), C_BLUE),
                kpi_card("Operating Threshold",
                         str(kpi["operating_threshold"]), C_BLUE),
            ],
            style={"display": "flex", "flexWrap": "wrap", "gap": "12px"},
        ),
        html.P(
            "* Estimated net savings use simplified cost assumptions ($5/review, $1/FP). "
            "Synthetic PaySim dataset only — not actual financial figures.",
            style={"fontSize": "11px", "color": C_GREY, "marginTop": "8px"},
        ),
    ],
    style=SECTION_STYLE,
)


# ── C. Operating Point Comparison ─────────────────────────────────────────
ops_label_map = {
    "recommended_constrained_threshold": "Recommended (≤5% review)",
    "max_net_savings":                   "Max Net Savings",
    "max_f1":                            "Max F1",
    "default_threshold_0_50":            "Default 0.50",
    "existing_rule_baseline":            "Rule: existing flag",
    "sql_seed_rule_baseline":            "Rule: SQL seed ≥80",
}
ops_df["label"] = ops_df["operating_point"].map(ops_label_map).fillna(ops_df["operating_point"])

ops_bar = go.Figure()
for col, name, colour in [
    ("recall_pct",     "Recall %",      C_BLUE),
    ("precision_pct",  "Precision %",   C_GREEN),
    ("review_rate_pct","Review Rate %", C_AMBER),
]:
    ops_bar.add_trace(go.Bar(
        name=name,
        x=ops_df["label"],
        y=ops_df[col],
        marker_color=colour,
    ))
ops_bar.update_layout(
    barmode="group",
    xaxis_title="",
    yaxis_title="Percentage (%)",
    legend=dict(orientation="h", y=1.08),
    margin=dict(l=10, r=10, t=40, b=60),
    plot_bgcolor=C_WHITE,
    paper_bgcolor=C_WHITE,
    font=dict(size=11),
    xaxis=dict(tickangle=-20),
)

ops_table_cols = ["label", "threshold", "review_rate_pct",
                  "precision_pct", "recall_pct", "f1_raw", "net_savings"]
ops_table_df = ops_df[[c for c in ops_table_cols if c in ops_df.columns]].copy()
ops_table_df.columns = [c.replace("_", " ").title() for c in ops_table_df.columns]

operating_section = html.Div(
    [
        html.H2("Model Operating Points vs Rule Baselines", style=SECTION_TITLE),
        dcc.Graph(figure=ops_bar, config={"displayModeBar": False},
                  style={"height": "320px"}),
        html.Br(),
        dash_table.DataTable(
            data=ops_table_df.to_dict("records"),
            columns=[{"name": c, "id": c} for c in ops_table_df.columns],
            **TABLE_STYLE,
        ),
    ],
    style=SECTION_STYLE,
)


# ── D. Risk Score Distribution ─────────────────────────────────────────────
rsd_fig = go.Figure()
rsd_fig.add_trace(go.Bar(
    x=rsd_df["score_band"],
    y=rsd_df["row_count"],
    name="Transaction Count",
    marker_color=C_BLUE,
    opacity=0.85,
    yaxis="y",
))
rsd_fig.add_trace(go.Scatter(
    x=rsd_df["score_band"],
    y=rsd_df["fraud_rate_pct"],
    name="Fraud Rate %",
    mode="lines+markers",
    marker=dict(color=C_RED, size=8),
    line=dict(color=C_RED, width=2),
    yaxis="y2",
))
rsd_fig.update_layout(
    xaxis_title="Fraud Risk Score Band",
    yaxis=dict(title=dict(text="Transaction Count", font=dict(color=C_BLUE)),
               tickfont=dict(color=C_BLUE)),
    yaxis2=dict(title=dict(text="Fraud Rate (%)", font=dict(color=C_RED)),
                tickfont=dict(color=C_RED), overlaying="y", side="right"),
    legend=dict(orientation="h", y=1.08),
    margin=dict(l=10, r=10, t=40, b=10),
    plot_bgcolor=C_WHITE,
    paper_bgcolor=C_WHITE,
    font=dict(size=11),
)

rsd_section = html.Div(
    [
        html.H2("Fraud Risk Score Distribution", style=SECTION_TITLE),
        html.P(
            "Bars: transaction count per score band  ·  Red line: fraud rate within band",
            style={"fontSize": "12px", "color": C_GREY, "marginBottom": "8px"},
        ),
        dcc.Graph(figure=rsd_fig, config={"displayModeBar": False},
                  style={"height": "320px"}),
    ],
    style=SECTION_STYLE,
)


# ── E. Threshold Tradeoff Curve ────────────────────────────────────────────
ttc_fig = go.Figure()
for col, name, colour, dash_style in [
    ("recall_pct",      "Recall %",      C_GREEN,  "solid"),
    ("precision_pct",   "Precision %",   C_BLUE,   "solid"),
    ("review_rate_pct", "Review Rate %", C_AMBER,  "dash"),
]:
    ttc_fig.add_trace(go.Scatter(
        x=ttc_df["threshold"],
        y=ttc_df[col],
        mode="lines",
        name=name,
        line=dict(color=colour, width=2, dash=dash_style),
    ))
# Vertical line at operating threshold
ttc_fig.add_vline(x=0.610, line_color=C_RED, line_dash="dot", line_width=1.5,
                  annotation_text="0.610", annotation_position="top right",
                  annotation_font_color=C_RED)
ttc_fig.update_layout(
    xaxis_title="Fraud Risk Score Threshold",
    yaxis_title="Percentage (%)",
    legend=dict(orientation="h", y=1.08),
    margin=dict(l=10, r=10, t=40, b=10),
    plot_bgcolor=C_WHITE,
    paper_bgcolor=C_WHITE,
    font=dict(size=11),
    xaxis=dict(range=[0, 1]),
)

tradeoff_section = html.Div(
    [
        html.H2("Threshold Tradeoff Curve", style=SECTION_TITLE),
        html.P(
            "Red dotted line marks the selected operating threshold (0.610).",
            style={"fontSize": "12px", "color": C_GREY, "marginBottom": "8px"},
        ),
        dcc.Graph(figure=ttc_fig, config={"displayModeBar": False},
                  style={"height": "320px"}),
    ],
    style=SECTION_STYLE,
)


# ── F. Review Queue Summary ────────────────────────────────────────────────
queue_df["label"] = queue_df["review_status"].map({
    "reviewed_at_threshold_0_610":     "Reviewed",
    "not_reviewed_at_threshold_0_610": "Not Reviewed",
}).fillna(queue_df["review_status"])

q_count_fig = px.bar(
    queue_df, x="label", y="row_count",
    color="label",
    color_discrete_map={"Reviewed": C_AMBER, "Not Reviewed": C_GREY},
    text="row_count",
    labels={"row_count": "Transaction Count", "label": ""},
)
q_count_fig.update_traces(texttemplate="%{text:,}", textposition="outside")
q_count_fig.update_layout(
    showlegend=False,
    margin=dict(l=10, r=10, t=20, b=10),
    plot_bgcolor=C_WHITE, paper_bgcolor=C_WHITE, font=dict(size=11),
    yaxis_title="Transactions",
)

q_fraud_fig = px.bar(
    queue_df, x="label", y="fraud_rate_pct",
    color="label",
    color_discrete_map={"Reviewed": C_RED, "Not Reviewed": C_GREY},
    text="fraud_rate_pct",
    labels={"fraud_rate_pct": "Fraud Rate (%)", "label": ""},
)
q_fraud_fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
q_fraud_fig.update_layout(
    showlegend=False,
    margin=dict(l=10, r=10, t=20, b=10),
    plot_bgcolor=C_WHITE, paper_bgcolor=C_WHITE, font=dict(size=11),
    yaxis_title="Fraud Rate (%)",
)

review_section = html.Div(
    [
        html.H2("Review Queue Summary  (threshold = 0.610)", style=SECTION_TITLE),
        html.Div(
            [
                html.Div(
                    [html.P("Transaction Volume", style={"fontSize":"12px","color":C_GREY}),
                     dcc.Graph(figure=q_count_fig, config={"displayModeBar": False},
                               style={"height": "240px"})],
                    style={"flex": "1"},
                ),
                html.Div(
                    [html.P("Fraud Rate", style={"fontSize":"12px","color":C_GREY}),
                     dcc.Graph(figure=q_fraud_fig, config={"displayModeBar": False},
                               style={"height": "240px"})],
                    style={"flex": "1"},
                ),
            ],
            style={"display": "flex", "gap": "16px"},
        ),
        dash_table.DataTable(
            data=queue_df[["label","row_count","fraud_count","fraud_rate_pct",
                           "avg_risk_score","avg_amount","fraud_amount"]].to_dict("records"),
            columns=[
                {"name": "Status",          "id": "label"},
                {"name": "Transactions",    "id": "row_count",     "type": "numeric", "format": {"specifier": ","}},
                {"name": "Fraud Cases",     "id": "fraud_count",   "type": "numeric"},
                {"name": "Fraud Rate %",    "id": "fraud_rate_pct","type": "numeric", "format": {"specifier": ".4f"}},
                {"name": "Avg Risk Score",  "id": "avg_risk_score","type": "numeric", "format": {"specifier": ".4f"}},
                {"name": "Avg Amount",      "id": "avg_amount",    "type": "numeric", "format": {"specifier": ",.0f"}},
                {"name": "Fraud Amount",    "id": "fraud_amount",  "type": "numeric", "format": {"specifier": ",.0f"}},
            ],
            **TABLE_STYLE,
        ),
    ],
    style=SECTION_STYLE,
)


# ── G. Fraud Capture Summary ───────────────────────────────────────────────
caught_fig = go.Figure(go.Bar(
    x=["Fraud Caught", "Fraud Missed"],
    y=[int(cap["fraud_caught_count"]), int(cap["fraud_missed_count"])],
    marker_color=[C_GREEN, C_RED],
    text=[int(cap["fraud_caught_count"]), int(cap["fraud_missed_count"])],
    textposition="auto",
))
caught_fig.update_layout(
    yaxis_title="Fraud Cases",
    margin=dict(l=10, r=10, t=20, b=10),
    plot_bgcolor=C_WHITE, paper_bgcolor=C_WHITE, font=dict(size=11),
    showlegend=False,
)

amount_fig = go.Figure(go.Bar(
    x=["Fraud Caught Amount", "Fraud Missed Amount"],
    y=[float(cap["fraud_caught_amount"]), float(cap["fraud_missed_amount"])],
    marker_color=[C_GREEN, C_RED],
    text=[fmt_dollar(float(cap["fraud_caught_amount"])),
          fmt_dollar(float(cap["fraud_missed_amount"]))],
    textposition="auto",
))
amount_fig.update_layout(
    yaxis_title="Amount ($)",
    margin=dict(l=10, r=10, t=20, b=10),
    plot_bgcolor=C_WHITE, paper_bgcolor=C_WHITE, font=dict(size=11),
    showlegend=False,
)

capture_section = html.Div(
    [
        html.H2("Fraud Capture Summary", style=SECTION_TITLE),
        html.Div(
            [
                html.Div(
                    [
                        html.P("Fraud Cases: Caught vs Missed",
                               style={"fontSize":"12px","color":C_GREY}),
                        dcc.Graph(figure=caught_fig,
                                  config={"displayModeBar": False},
                                  style={"height": "240px"}),
                    ],
                    style={"flex": "1"},
                ),
                html.Div(
                    [
                        html.P("Fraud Amount: Caught vs Missed",
                               style={"fontSize":"12px","color":C_GREY}),
                        dcc.Graph(figure=amount_fig,
                                  config={"displayModeBar": False},
                                  style={"height": "240px"}),
                    ],
                    style={"flex": "1"},
                ),
            ],
            style={"display": "flex", "gap": "16px"},
        ),
        html.Div(
            [
                kpi_card("Fraud Recall",
                         fmt_pct(float(cap["fraud_recall_pct"])), C_GREEN),
                kpi_card("Fraud Amount Recall",
                         fmt_pct(float(cap["fraud_amount_recall_pct"])), C_GREEN),
                kpi_card("Cases Caught",
                         f"{int(cap['fraud_caught_count']):,}", C_GREEN),
                kpi_card("Cases Missed",
                         f"{int(cap['fraud_missed_count']):,}", C_RED),
            ],
            style={"display": "flex", "gap": "12px", "marginTop": "12px"},
        ),
    ],
    style=SECTION_STYLE,
)


# ── H. Transaction Type Risk ───────────────────────────────────────────────
txn_fig = px.bar(
    txn_df.sort_values("fraud_rate_pct", ascending=False),
    x="transaction_type",
    y=["fraud_rate_pct", "review_rate_pct", "reviewed_precision_pct"],
    barmode="group",
    color_discrete_map={
        "fraud_rate_pct":           C_RED,
        "review_rate_pct":          C_AMBER,
        "reviewed_precision_pct":   C_GREEN,
    },
    labels={
        "value": "Percentage (%)",
        "transaction_type": "Transaction Type",
        "variable": "Metric",
    },
)
txn_fig.update_layout(
    legend=dict(orientation="h", y=1.08),
    margin=dict(l=10, r=10, t=40, b=10),
    plot_bgcolor=C_WHITE, paper_bgcolor=C_WHITE, font=dict(size=11),
)

txn_section = html.Div(
    [
        html.H2("Transaction Type Risk Profile", style=SECTION_TITLE),
        dcc.Graph(figure=txn_fig, config={"displayModeBar": False},
                  style={"height": "320px"}),
        html.Br(),
        dash_table.DataTable(
            data=txn_df[[
                "transaction_type", "transaction_count", "fraud_count",
                "fraud_rate_pct", "reviewed_count", "review_rate_pct",
                "reviewed_precision_pct", "fraud_caught_amount", "fraud_missed_amount",
            ]].to_dict("records"),
            columns=[
                {"name": "Type",            "id": "transaction_type"},
                {"name": "Transactions",    "id": "transaction_count",     "type": "numeric", "format": {"specifier": ","}},
                {"name": "Fraud",           "id": "fraud_count",           "type": "numeric"},
                {"name": "Fraud Rate %",    "id": "fraud_rate_pct",        "type": "numeric", "format": {"specifier": ".4f"}},
                {"name": "Reviewed",        "id": "reviewed_count",        "type": "numeric", "format": {"specifier": ","}},
                {"name": "Review Rate %",   "id": "review_rate_pct",       "type": "numeric", "format": {"specifier": ".4f"}},
                {"name": "Precision %",     "id": "reviewed_precision_pct","type": "numeric", "format": {"specifier": ".4f"}},
                {"name": "Caught ($)",      "id": "fraud_caught_amount",   "type": "numeric", "format": {"specifier": ",.0f"}},
                {"name": "Missed ($)",      "id": "fraud_missed_amount",   "type": "numeric", "format": {"specifier": ",.0f"}},
            ],
            **TABLE_STYLE,
        ),
    ],
    style=SECTION_STYLE,
)


# ── I. Feature Importance ──────────────────────────────────────────────────
coef_df = feat_df[feat_df["source"] == "coefficient_importance"].head(15).copy()
perm_df_top = feat_df[feat_df["source"] == "permutation_importance"].head(15).copy()

coef_df["colour"] = coef_df["direction"].apply(
    lambda d: C_RED if "increases" in str(d) else C_BLUE
)
coef_fig = go.Figure(go.Bar(
    x=coef_df["importance_value"],
    y=coef_df["feature_name"],
    orientation="h",
    marker_color=coef_df["colour"].tolist(),
    text=coef_df["importance_value"].round(2),
    textposition="auto",
))
coef_fig.update_layout(
    xaxis_title="|Coefficient| (scaled)",
    yaxis=dict(autorange="reversed"),
    margin=dict(l=10, r=10, t=20, b=10),
    plot_bgcolor=C_WHITE, paper_bgcolor=C_WHITE, font=dict(size=11),
    height=380,
)

perm_fig = go.Figure(go.Bar(
    x=perm_df_top["importance_value"],
    y=perm_df_top["feature_name"],
    orientation="h",
    marker_color=C_BLUE,
    text=perm_df_top["importance_value"].round(3),
    textposition="auto",
))
perm_fig.update_layout(
    xaxis_title="Permutation Importance (AP drop)",
    yaxis=dict(autorange="reversed"),
    margin=dict(l=10, r=10, t=20, b=10),
    plot_bgcolor=C_WHITE, paper_bgcolor=C_WHITE, font=dict(size=11),
    height=380,
)

feat_section = html.Div(
    [
        html.H2("Feature Importance & Explainability", style=SECTION_TITLE),
        html.P(
            "Red bars increase fraud risk signal · Blue bars decrease fraud risk signal",
            style={"fontSize": "12px", "color": C_GREY, "marginBottom": "8px"},
        ),
        html.Div(
            [
                html.Div(
                    [html.P("Coefficient Importance (Top 15)",
                            style={"fontSize":"12px","color":C_GREY,"fontWeight":"600"}),
                     dcc.Graph(figure=coef_fig, config={"displayModeBar": False})],
                    style={"flex": "1"},
                ),
                html.Div(
                    [html.P("Permutation Importance (Top 15)",
                            style={"fontSize":"12px","color":C_GREY,"fontWeight":"600"}),
                     dcc.Graph(figure=perm_fig, config={"displayModeBar": False})],
                    style={"flex": "1"},
                ),
            ],
            style={"display": "flex", "gap": "16px"},
        ),
    ],
    style=SECTION_STYLE,
)


# ── J. Investigation Queue ─────────────────────────────────────────────────
RISK_COLOUR = {
    "Critical": C_RED,
    "High":     C_AMBER,
    "Medium":   C_BLUE,
    "Low":      C_GREY,
}
inv_cols = [c for c in [
    "case_id", "step", "type", "amount", "risk_score",
    "review_flag", "fraud_label", "top_risk_reason", "risk_tier", "dashboard_note",
] if c in inv_df.columns]

inv_section = html.Div(
    [
        html.H2("Investigation Queue Sample  (Top 500 by Risk Score)", style=SECTION_TITLE),
        html.P(
            "Showing top 500 transactions by fraud risk score. "
            "Synthetic PaySim dataset — no real account identifiers.",
            style={"fontSize": "12px", "color": C_GREY, "marginBottom": "10px"},
        ),
        dash_table.DataTable(
            id="inv-table",
            data=inv_df[inv_cols].head(200).to_dict("records"),
            columns=[{"name": c.replace("_", " ").title(), "id": c} for c in inv_cols],
            page_size=25,
            filter_action="native",
            sort_action="native",
            style_data_conditional=[
                {"if": {"filter_query": '{risk_tier} = "Critical"'},
                 "backgroundColor": "#FEE2E2", "color": C_RED, "fontWeight": "700"},
                {"if": {"filter_query": '{risk_tier} = "High"'},
                 "backgroundColor": "#FEF3C7", "color": C_AMBER},
                {"if": {"filter_query": '{fraud_label} = 1'},
                 "fontWeight": "700"},
            ],
            **{k: v for k, v in TABLE_STYLE.items()
               if k != "style_data_conditional"},
        ),
        html.P("Showing first 200 rows. Filter/sort available.",
               style={"fontSize": "11px", "color": C_GREY, "marginTop": "6px"}),
    ],
    style=SECTION_STYLE,
)


# ── K. Caveats ─────────────────────────────────────────────────────────────
cav_items = []
for _, row in cav_df.iterrows():
    cav_items.append(
        html.Div(
            [
                html.Span(row["caveat_category"].upper(),
                          style={"fontWeight": "700", "marginRight": "8px"}),
                row["caveat_text"],
            ],
            style=CAVEAT_BOX,
        )
    )

caveats_section = html.Div(
    [
        html.H2("Caveats & Limitations", style=SECTION_TITLE),
        html.Div(cav_items),
    ],
    style=SECTION_STYLE,
)


# ── L. Data Dictionary ─────────────────────────────────────────────────────
dd_section = html.Div(
    [
        html.H2("Dashboard Data Dictionary", style=SECTION_TITLE),
        dash_table.DataTable(
            data=dd_df.to_dict("records"),
            columns=[{"name": c.replace("_", " ").title(), "id": c}
                     for c in dd_df.columns],
            page_size=12,
            style_table={"overflowX": "auto"},
            style_header=TABLE_STYLE["style_header"],
            style_cell={**TABLE_STYLE["style_cell"], "maxWidth": "320px"},
            style_data_conditional=TABLE_STYLE["style_data_conditional"],
        ),
    ],
    style=SECTION_STYLE,
)


# ── App layout ─────────────────────────────────────────────────────────────
app = Dash(
    __name__,
    title="Fraud Risk Ops Dashboard",
    suppress_callback_exceptions=True,
)

app.layout = html.Div(
    [
        header,
        html.Div(
            [
                kpi_row,
                operating_section,
                html.Div(
                    [rsd_section, tradeoff_section],
                    style={"display": "flex", "gap": "24px"},
                ),
                html.Div(
                    [review_section, capture_section],
                    style={"display": "flex", "gap": "24px"},
                ),
                txn_section,
                feat_section,
                inv_section,
                caveats_section,
                dd_section,
                html.Footer(
                    "FinTech Fraud Risk Operations Intelligence Platform  ·  "
                    "Synthetic PaySim mobile-money fraud dataset  ·  "
                    "For portfolio/research demonstration only.",
                    style={"fontSize": "11px", "color": C_GREY,
                           "textAlign": "center", "padding": "16px 0 24px"},
                ),
            ],
            style={"maxWidth": "1400px", "margin": "0 auto", "padding": "0 24px"},
        ),
    ],
    style={"backgroundColor": C_LIGHT, "fontFamily": "'Segoe UI', Arial, sans-serif",
           "minHeight": "100vh"},
)


if __name__ == "__main__":
    app.run(debug=False, port=8050)

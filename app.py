"""
FinTech Fraud Risk Operations Intelligence Platform
Professional Dash dashboard — loads only from reports/dashboard_assets/
"""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dash_table, dcc, html

BASE   = Path(__file__).resolve().parent
ASSETS = BASE / "reports" / "dashboard_assets"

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
OPERATING_THRESHOLD = 0.610

# ── Colour palette — professional light fintech SaaS ──────────────────────
BG       = "#F8FAFC"
CARD     = "#FFFFFF"
CARD2    = "#F8FAFC"
BORDER   = "#E2E8F0"
SHADOW   = "0 1px 6px rgba(15,23,42,0.07)"
BLUE     = "#2563EB"
BLUE_LT  = "#3B82F6"
BLUE_BG  = "#EFF6FF"
GREEN    = "#059669"
GREEN_LT = "#10B981"
GREEN_BG = "#ECFDF5"
RED      = "#DC2626"
RED_LT   = "#EF4444"
RED_BG   = "#FEF2F2"
AMBER    = "#D97706"
AMBER_LT = "#F59E0B"
AMBER_BG = "#FFFBEB"
CYAN     = "#0891B2"
PURPLE   = "#7C3AED"
TEXT_PRI = "#1E293B"
TEXT_SEC = "#64748B"
TEXT_MUT = "#94A3B8"
FONT     = "'Inter','Segoe UI',-apple-system,BlinkMacSystemFont,sans-serif"

# ── Shared chart base layout ───────────────────────────────────────────────
def _chart(fig: go.Figure, title: str = "", height: int = 320) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(color=TEXT_PRI, size=13, family=FONT),
            x=0, xanchor="left", pad=dict(l=0),
        ) if title else {},
        plot_bgcolor=CARD,
        paper_bgcolor=CARD,
        font=dict(color=TEXT_SEC, size=11, family=FONT),
        margin=dict(l=12, r=12, t=48 if title else 16, b=20),
        height=height,
        legend=dict(
            orientation="h", y=1.12,
            font=dict(size=11, color=TEXT_SEC),
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(
            bgcolor=CARD, font_color=TEXT_PRI,
            bordercolor=BORDER,
            font_size=12, font_family=FONT,
        ),
        xaxis=dict(
            gridcolor=BORDER, linecolor=BORDER,
            tickfont=dict(color=TEXT_SEC, size=11),
            showgrid=True,
        ),
        yaxis=dict(
            gridcolor=BORDER, linecolor=BORDER,
            tickfont=dict(color=TEXT_SEC, size=11),
            showgrid=True,
        ),
    )
    return fig

# ── Component styles ───────────────────────────────────────────────────────
CARD_S = {
    "backgroundColor": CARD,
    "borderRadius": "12px",
    "padding": "20px 24px",
    "border": f"1px solid {BORDER}",
    "boxShadow": SHADOW,
    "marginBottom": "20px",
}
SECTION_H = {
    "fontSize": "11px",
    "fontWeight": "700",
    "color": BLUE,
    "letterSpacing": "0.06em",
    "textTransform": "uppercase",
    "marginBottom": "16px",
    "paddingBottom": "8px",
    "borderBottom": f"2px solid {BORDER}",
}
LABEL_S = {
    "fontSize": "11px", "color": TEXT_MUT, "fontWeight": "600",
    "textTransform": "uppercase", "letterSpacing": "0.05em", "marginBottom": "4px",
}
VAL_S   = {"fontSize": "22px", "fontWeight": "700", "lineHeight": "1.1", "marginBottom": "2px"}
HINT_S  = {"fontSize": "10px", "color": TEXT_MUT, "marginTop": "2px"}
DD_S    = {
    "backgroundColor": CARD, "color": TEXT_PRI,
    "border": f"1px solid {BORDER}",
    "borderRadius": "8px", "fontSize": "13px",
}

TABLE_S = {
    "style_table": {"overflowX": "auto", "borderRadius": "8px", "border": f"1px solid {BORDER}"},
    "style_header": {
        "backgroundColor": CARD2, "color": TEXT_PRI,
        "fontWeight": "700", "fontSize": "11px", "padding": "10px 14px",
        "borderBottom": f"2px solid {BORDER}",
        "textTransform": "uppercase", "letterSpacing": "0.04em",
    },
    "style_cell": {
        "backgroundColor": CARD, "color": TEXT_SEC,
        "fontSize": "12px", "padding": "9px 14px",
        "textAlign": "left", "border": f"1px solid {BORDER}",
        "whiteSpace": "normal", "maxWidth": "280px",
        "overflow": "hidden", "textOverflow": "ellipsis",
        "fontFamily": FONT,
    },
    "style_data_conditional": [
        {"if": {"row_index": "odd"}, "backgroundColor": CARD2},
    ],
}
TAB_S = {
    "backgroundColor": "transparent", "color": TEXT_SEC,
    "borderTop": "none", "borderLeft": "none", "borderRight": "none",
    "borderBottom": "2px solid transparent",
    "padding": "13px 20px", "fontWeight": "500", "fontSize": "13px", "fontFamily": FONT,
}
TAB_SEL_S = {
    "backgroundColor": "transparent", "color": BLUE,
    "borderTop": "none", "borderLeft": "none", "borderRight": "none",
    "borderBottom": f"2px solid {BLUE}",
    "padding": "13px 20px", "fontWeight": "700", "fontSize": "13px", "fontFamily": FONT,
}

# ── Formatters ─────────────────────────────────────────────────────────────
def fmt_dollar(v: float) -> str:
    v = float(v)
    if v >= 1e9: return f"${v/1e9:.2f}B"
    if v >= 1e6: return f"${v/1e6:.1f}M"
    if v >= 1e3: return f"${v/1e3:.0f}K"
    return f"${v:.0f}"

def fmt_pct(v, d: int = 2) -> str:
    return f"{float(v):.{d}f}%"

def fmt_num(v) -> str:
    return f"{int(v):,}"


# ── Investigation queue display formatter ──────────────────────────────────
_INV_DISPLAY_COLS = [
    "case_id", "step", "type", "amount_display", "risk_score_display",
    "review_status", "fraud_status", "top_risk_reason", "risk_tier",
]

def _fmt_inv_display(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["amount_display"]    = d["amount"].apply(
        lambda v: f"${float(v):,.0f}" if pd.notna(v) else "—"
    )
    d["risk_score_display"] = d["risk_score"].apply(
        lambda v: f"{float(v):.4f}" if pd.notna(v) else "—"
    )
    d["review_status"] = d["review_flag"].map({1: "Reviewed", 0: "Not Reviewed"}).fillna("—")
    d["fraud_status"]  = d["fraud_label"].map({1: "Fraud",    0: "Legitimate"}).fillna("—")
    avail = [c for c in _INV_DISPLAY_COLS if c in d.columns]
    return d[avail]


# ── KPI card ───────────────────────────────────────────────────────────────
def kpi_card(label: str, value: str, hint: str = "", colour: str = BLUE,
             card_id: str = "", bg: str = "") -> html.Div:
    bg_c = bg or CARD
    val_div = (html.Div(value, id=card_id, style={**VAL_S, "color": colour})
               if card_id else html.Div(value, style={**VAL_S, "color": colour}))
    return html.Div(
        [
            html.Div(label, style=LABEL_S),
            val_div,
            html.Div(hint, style=HINT_S) if hint else html.Span(),
        ],
        style={
            "backgroundColor": bg_c,
            "borderRadius": "10px",
            "padding": "16px 18px",
            "border": f"1px solid {BORDER}",
            "borderTop": f"3px solid {colour}",
            "flex": "1",
            "minWidth": "140px",
            "boxShadow": SHADOW,
        },
    )


def badge(text: str, colour: str = BLUE, bg: str = "") -> html.Span:
    bg_c = bg or f"{colour}14"
    return html.Span(
        text,
        style={
            "backgroundColor": bg_c,
            "color": colour,
            "border": f"1px solid {colour}33",
            "borderRadius": "6px",
            "padding": "3px 10px",
            "fontSize": "11px",
            "fontWeight": "600",
            "marginRight": "8px",
            "marginBottom": "4px",
            "display": "inline-block",
        },
    )


def section_card(*children, title: str = "") -> html.Div:
    inner = ([html.Div(title, style=SECTION_H)] if title else []) + list(children)
    return html.Div(inner, style=CARD_S)


# ── Threshold options ──────────────────────────────────────────────────────
THRESH_OPTS = [
    {"label": f"{float(r['threshold']):.3f}  —  {float(r['review_rate_pct']):.1f}% review  ·  {float(r['recall_pct']):.1f}% recall",
     "value": float(r["threshold"])}
    for _, r in ttc_df.sort_values("threshold").iterrows()
]

# ── Charts ─────────────────────────────────────────────────────────────────
def make_ops_chart() -> go.Figure:
    ops_label = {
        "recommended_constrained_threshold": "Recommended (≤5%)",
        "max_recall_under_5pct_review":      "Recommended (≤5%)",
        "max_net_savings":                   "Max Net Savings",
        "max_f1":                            "Max F1",
        "default_threshold_0_50":            "Default 0.50",
        "existing_rule_baseline":            "Existing Rule",
        "sql_seed_rule_baseline":            "SQL Rule",
    }
    df = ops_df.copy()
    df["label"] = df["operating_point"].map(ops_label).fillna(df["operating_point"])
    fig = go.Figure()
    for col, name, colour in [
        ("recall_pct",      "Recall %",      BLUE),
        ("precision_pct",   "Precision %",   GREEN),
        ("review_rate_pct", "Review Rate %", AMBER),
    ]:
        fig.add_trace(go.Bar(
            name=name, x=df["label"], y=df[col],
            marker_color=colour, opacity=0.85,
            hovertemplate=f"<b>%{{x}}</b><br>{name}: <b>%{{y:.2f}}%</b><extra></extra>",
        ))
    fig.update_layout(
        barmode="group",
        xaxis=dict(tickangle=-15),
        yaxis=dict(title=dict(text="(%)", font=dict(color=TEXT_SEC))),
    )
    return _chart(fig, "Operating Point Comparison: Model vs Rule Baselines", 340)


def make_rsd_chart() -> go.Figure:
    bands = [float(b.split("_")[0]) for b in rsd_df["score_band"]]
    colours = [GREEN if b >= OPERATING_THRESHOLD else BLUE_LT for b in bands]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=rsd_df["score_band"], y=rsd_df["row_count"],
        name="Transactions", marker_color=colours, opacity=0.8,
        hovertemplate="<b>Band %{x}</b><br>Transactions: <b>%{y:,}</b><extra></extra>",
        yaxis="y",
    ))
    fig.add_trace(go.Scatter(
        x=rsd_df["score_band"], y=rsd_df["fraud_rate_pct"],
        name="Fraud Rate %", mode="lines+markers",
        line=dict(color=RED, width=2.5),
        marker=dict(color=RED, size=7, symbol="circle",
                    line=dict(color=CARD, width=1.5)),
        hovertemplate="<b>Band %{x}</b><br>Fraud Rate: <b>%{y:.2f}%</b><extra></extra>",
        yaxis="y2",
    ))
    fig.update_layout(
        xaxis=dict(title=dict(text="Fraud Risk Score Band", font=dict(color=TEXT_SEC))),
        yaxis=dict(
            title=dict(text="Transaction Count", font=dict(color=BLUE_LT)),
            tickfont=dict(color=BLUE_LT), gridcolor=BORDER,
        ),
        yaxis2=dict(
            title=dict(text="Fraud Rate (%)", font=dict(color=RED)),
            tickfont=dict(color=RED), overlaying="y", side="right",
            gridcolor="rgba(0,0,0,0)",
        ),
        annotations=[dict(
            x=5.5, y=0.98, xref="x", yref="paper",
            text="▲ Threshold 0.610", showarrow=False,
            font=dict(color=AMBER, size=10), xanchor="left",
        )],
    )
    return _chart(fig, "Fraud Risk Score Distribution", 320)


def make_ttc_chart() -> go.Figure:
    fig = go.Figure()
    for col, name, colour, dash in [
        ("recall_pct",      "Recall %",      GREEN, "solid"),
        ("precision_pct",   "Precision %",   BLUE,  "solid"),
        ("review_rate_pct", "Review Rate %", AMBER, "dash"),
    ]:
        fig.add_trace(go.Scatter(
            x=ttc_df["threshold"], y=ttc_df[col],
            name=name, mode="lines",
            line=dict(color=colour, width=2.5, dash=dash),
            hovertemplate=(
                f"Threshold: <b>%{{x:.3f}}</b><br>"
                f"{name}: <b>%{{y:.2f}}%</b><extra></extra>"
            ),
        ))
    fig.add_vline(
        x=OPERATING_THRESHOLD, line_color=AMBER, line_dash="dot", line_width=2,
        annotation_text="Selected 0.610",
        annotation_font=dict(color=AMBER, size=11),
        annotation_position="top right",
    )
    fig.update_layout(
        xaxis=dict(title=dict(text="Threshold", font=dict(color=TEXT_SEC)), range=[0, 1]),
        yaxis=dict(title=dict(text="(%)", font=dict(color=TEXT_SEC))),
    )
    return _chart(fig, "Threshold Tradeoff — Recall · Precision · Review Rate", 340)


def make_capture_chart() -> go.Figure:
    fig = go.Figure(go.Bar(
        x=["Fraud Caught", "Fraud Missed"],
        y=[int(cap["fraud_caught_count"]), int(cap["fraud_missed_count"])],
        marker_color=[GREEN, RED_LT],
        opacity=0.85,
        text=[fmt_num(int(cap["fraud_caught_count"])), fmt_num(int(cap["fraud_missed_count"]))],
        textfont=dict(color=TEXT_PRI, size=12),
        textposition="auto",
        hovertemplate="<b>%{x}</b><br>Count: <b>%{y:,}</b><extra></extra>",
    ))
    fig.update_layout(
        showlegend=False,
        yaxis=dict(title=dict(text="Fraud Cases", font=dict(color=TEXT_SEC))),
    )
    return _chart(fig, "Fraud Cases: Caught vs Missed", 260)


def make_amount_chart() -> go.Figure:
    fig = go.Figure(go.Bar(
        x=["Fraud Caught", "Fraud Missed"],
        y=[float(cap["fraud_caught_amount"]), float(cap["fraud_missed_amount"])],
        marker_color=[GREEN, RED_LT],
        opacity=0.85,
        text=[fmt_dollar(float(cap["fraud_caught_amount"])),
              fmt_dollar(float(cap["fraud_missed_amount"]))],
        textfont=dict(color=TEXT_PRI, size=12),
        textposition="auto",
        hovertemplate=(
            "<b>%{x}</b><br>Amount: <b>$%{y:,.0f}</b><extra></extra>"
        ),
    ))
    fig.update_layout(
        showlegend=False,
        yaxis=dict(title=dict(text="Amount (USD)", font=dict(color=TEXT_SEC))),
    )
    return _chart(fig, "Fraud Value: Caught vs Missed", 260)


def make_txn_chart() -> go.Figure:
    df = txn_df.sort_values("fraud_rate_pct", ascending=False)
    fig = go.Figure()
    for col, name, colour in [
        ("fraud_rate_pct",         "Fraud Rate %",  RED),
        ("review_rate_pct",        "Review Rate %", AMBER),
        ("reviewed_precision_pct", "Precision %",   GREEN),
    ]:
        fig.add_trace(go.Bar(
            name=name, x=df["transaction_type"], y=df[col],
            marker_color=colour, opacity=0.82,
            hovertemplate=(
                f"<b>%{{x}}</b><br>{name}: <b>%{{y:.2f}}%</b><extra></extra>"
            ),
        ))
    fig.update_layout(
        barmode="group",
        yaxis=dict(title=dict(text="(%)", font=dict(color=TEXT_SEC))),
    )
    return _chart(fig, "Transaction Type: Fraud Rate · Review Rate · Precision", 300)


def make_coef_chart() -> go.Figure:
    df = feat_df[feat_df["source"] == "coefficient_importance"].head(15)
    colours = [RED if "increases" in str(d) else BLUE for d in df["direction"]]
    fig = go.Figure(go.Bar(
        x=df["importance_value"], y=df["feature_name"],
        orientation="h", marker_color=colours, opacity=0.82,
        text=df["importance_value"].round(1),
        textfont=dict(color=TEXT_PRI, size=10),
        textposition="auto",
        hovertemplate=(
            "<b>%{y}</b><br>|Coefficient|: <b>%{x:.3f}</b><extra></extra>"
        ),
    ))
    fig.update_layout(
        xaxis=dict(title=dict(text="|Coefficient| (scaled)", font=dict(color=TEXT_SEC))),
        yaxis=dict(autorange="reversed", tickfont=dict(color=TEXT_SEC, size=10)),
    )
    return _chart(fig, "Coefficient Importance", 380)


def make_perm_chart() -> go.Figure:
    df = feat_df[feat_df["source"] == "permutation_importance"].head(15)
    fig = go.Figure(go.Bar(
        x=df["importance_value"], y=df["feature_name"],
        orientation="h", marker_color=CYAN, opacity=0.82,
        text=df["importance_value"].round(3),
        textfont=dict(color=TEXT_PRI, size=10),
        textposition="auto",
        hovertemplate=(
            "<b>%{y}</b><br>AP drop: <b>%{x:.4f}</b><extra></extra>"
        ),
    ))
    fig.update_layout(
        xaxis=dict(title=dict(text="AP Drop (permutation importance)", font=dict(color=TEXT_SEC))),
        yaxis=dict(autorange="reversed", tickfont=dict(color=TEXT_SEC, size=10)),
    )
    return _chart(fig, "Permutation Importance", 380)


# ── Tab content builders ───────────────────────────────────────────────────

def tab_overview() -> html.Div:
    kpis = html.Div(
        [
            kpi_card("Test Transactions",  fmt_num(int(kpi["test_transactions"])),
                     "total test-split transactions", BLUE),
            kpi_card("Fraud Cases",        fmt_num(int(kpi["test_fraud_transactions"])),
                     "confirmed fraud in test split", RED),
            kpi_card("Review Queue",       fmt_num(int(kpi["review_count"])),
                     "flagged by model", AMBER, bg=AMBER_BG),
            kpi_card("Review Rate",        fmt_pct(kpi["review_rate_pct"]),
                     "% of transactions flagged", AMBER),
            kpi_card("Precision",          fmt_pct(kpi["precision_pct"]),
                     "% of reviewed that are fraud", GREEN),
            kpi_card("Recall",             fmt_pct(kpi["recall_pct"]),
                     "% of fraud cases caught", GREEN),
            kpi_card("Fraud Caught",       fmt_dollar(float(kpi["fraud_caught_amount"])),
                     "estimated fraud value caught*", GREEN, bg=GREEN_BG),
            kpi_card("Fraud Missed",       fmt_dollar(float(kpi["fraud_missed_amount"])),
                     "estimated exposure*", RED, bg=RED_BG),
            kpi_card("Net Savings Est.",   fmt_dollar(float(kpi["estimated_net_savings"])),
                     "simplified cost model*", BLUE_LT),
            kpi_card("Selected Threshold", str(kpi["operating_threshold"]),
                     "score cutoff for review flag", PURPLE),
        ],
        style={"display": "flex", "flexWrap": "wrap", "gap": "10px"},
    )
    note = html.P(
        "* Simplified cost assumptions: $5/review case, $1/FP friction. "
        "Synthetic PaySim dataset — not real financial figures.",
        style={"fontSize": "11px", "color": TEXT_MUT, "marginTop": "8px"},
    )
    ops_sec = section_card(
        dcc.Graph(figure=make_ops_chart(), config={"displayModeBar": False}),
        title="Operating Point Comparison",
    )
    cap_row = html.Div(
        [
            section_card(
                dcc.Graph(figure=make_capture_chart(), config={"displayModeBar": False}),
                title="Fraud Cases",
            ),
            section_card(
                dcc.Graph(figure=make_amount_chart(), config={"displayModeBar": False}),
                title="Fraud Value",
            ),
        ],
        style={"display": "flex", "gap": "20px"},
    )
    return html.Div([section_card(kpis, note, title="Executive KPIs"), ops_sec, cap_row])


def tab_threshold() -> html.Div:
    selector = html.Div(
        [
            html.Div("Select Threshold to Explore", style=LABEL_S),
            dcc.Dropdown(
                id="threshold-select",
                options=THRESH_OPTS,
                value=OPERATING_THRESHOLD,
                clearable=False,
                style=DD_S,
            ),
            html.P("Select any threshold to see how key operational metrics change.",
                   style={"fontSize": "11px", "color": TEXT_MUT, "marginTop": "6px"}),
        ],
        style={"maxWidth": "640px", "marginBottom": "20px"},
    )
    dyn_kpis = html.Div(
        [
            kpi_card("Review Rate",   "—", "threshold-dependent", AMBER, "dyn-review-rate"),
            kpi_card("Review Count",  "—", "transactions flagged", AMBER, "dyn-review-count"),
            kpi_card("Precision",     "—", "% reviewed = fraud",  GREEN, "dyn-precision"),
            kpi_card("Recall",        "—", "% fraud caught",      GREEN, "dyn-recall"),
            kpi_card("Fraud Caught",  "—", "amount",              GREEN, "dyn-fraud-caught"),
            kpi_card("Net Savings",   "—", "simplified model*",   BLUE_LT, "dyn-net-savings"),
        ],
        style={"display": "flex", "flexWrap": "wrap", "gap": "10px", "marginBottom": "20px"},
    )
    tradeoff = section_card(
        dcc.Graph(figure=make_ttc_chart(), config={"displayModeBar": False}),
        title="Threshold Tradeoff Curve",
    )
    return html.Div([
        section_card(selector, dyn_kpis, title="Interactive Threshold Explorer"),
        tradeoff,
    ])


def tab_review_queue() -> html.Div:
    queue_df_disp = queue_df.copy()
    queue_df_disp["status_label"] = queue_df_disp["review_status"].map({
        "reviewed_at_threshold_0_610":     "Reviewed",
        "not_reviewed_at_threshold_0_610": "Not Reviewed",
    }).fillna(queue_df_disp["review_status"])

    q_fig = go.Figure()
    q_fig.add_trace(go.Bar(
        x=queue_df_disp["status_label"], y=queue_df_disp["row_count"],
        name="Transactions",
        marker_color=[AMBER, BLUE_LT], opacity=0.85,
        text=[fmt_num(v) for v in queue_df_disp["row_count"]],
        textfont=dict(color=TEXT_PRI, size=12), textposition="auto",
        hovertemplate="<b>%{x}</b><br>Count: <b>%{y:,}</b><extra></extra>",
    ))
    _chart(q_fig, "Review Queue Volume at Threshold 0.610", 260)

    q_rate_fig = go.Figure(go.Bar(
        x=queue_df_disp["status_label"], y=queue_df_disp["fraud_rate_pct"],
        marker_color=[RED, GREEN], opacity=0.85,
        text=[f"{v:.2f}%" for v in queue_df_disp["fraud_rate_pct"]],
        textfont=dict(color=TEXT_PRI, size=12), textposition="auto",
        hovertemplate="<b>%{x}</b><br>Fraud Rate: <b>%{y:.2f}%</b><extra></extra>",
    ))
    _chart(q_rate_fig, "Fraud Rate: Queue vs Non-Queue", 260)

    rsd_sec = section_card(
        dcc.Graph(figure=make_rsd_chart(), config={"displayModeBar": False}),
        title="Risk Score Distribution",
    )
    queue_charts = section_card(
        html.Div(
            [
                html.Div(dcc.Graph(figure=q_fig, config={"displayModeBar": False}),
                         style={"flex": "1"}),
                html.Div(dcc.Graph(figure=q_rate_fig, config={"displayModeBar": False}),
                         style={"flex": "1"}),
            ],
            style={"display": "flex", "gap": "16px"},
        ),
        title="Review Queue Summary",
    )
    tbl_cols = ["status_label", "row_count", "fraud_count", "fraud_rate_pct",
                "avg_risk_score", "avg_amount", "fraud_amount"]
    queue_tbl = section_card(
        dash_table.DataTable(
            data=queue_df_disp[tbl_cols].to_dict("records"),
            columns=[
                {"name": "Status",         "id": "status_label"},
                {"name": "Transactions",   "id": "row_count",
                 "type": "numeric", "format": {"specifier": ","}},
                {"name": "Fraud Cases",    "id": "fraud_count", "type": "numeric"},
                {"name": "Fraud Rate %",   "id": "fraud_rate_pct",
                 "type": "numeric", "format": {"specifier": ".4f"}},
                {"name": "Avg Risk Score", "id": "avg_risk_score",
                 "type": "numeric", "format": {"specifier": ".4f"}},
                {"name": "Avg Amount ($)", "id": "avg_amount",
                 "type": "numeric", "format": {"specifier": ",.0f"}},
                {"name": "Fraud Amt ($)",  "id": "fraud_amount",
                 "type": "numeric", "format": {"specifier": ",.0f"}},
            ],
            **TABLE_S,
        ),
        title="Detailed Queue Metrics",
    )
    return html.Div([rsd_sec, queue_charts, queue_tbl])


def tab_risk_segments() -> html.Div:
    seg_fig = go.Figure()
    seg_fig.add_trace(go.Bar(
        x=seg_df["score_band"], y=seg_df["fraud_rate_pct"],
        name="Fraud Rate %", marker_color=RED_LT, opacity=0.82,
        hovertemplate="<b>%{x}</b><br>Fraud Rate: <b>%{y:.2f}%</b><extra></extra>",
    ))
    seg_fig.add_trace(go.Scatter(
        x=seg_df["score_band"], y=seg_df["avg_score"],
        name="Avg Risk Score", mode="lines+markers",
        line=dict(color=CYAN, width=2.5),
        marker=dict(size=7, color=CYAN, line=dict(color=CARD, width=1.5)),
        yaxis="y2",
        hovertemplate="<b>%{x}</b><br>Avg Score: <b>%{y:.3f}</b><extra></extra>",
    ))
    seg_fig.update_layout(
        yaxis=dict(
            title=dict(text="Fraud Rate (%)", font=dict(color=RED)),
            tickfont=dict(color=RED), gridcolor=BORDER,
        ),
        yaxis2=dict(
            title=dict(text="Avg Risk Score", font=dict(color=CYAN)),
            tickfont=dict(color=CYAN), overlaying="y", side="right",
            gridcolor="rgba(0,0,0,0)",
        ),
    )
    _chart(seg_fig, "Score Band Segments: Fraud Rate & Average Risk Score", 300)

    seg_sec = section_card(
        dcc.Graph(figure=seg_fig, config={"displayModeBar": False}),
        title="Score Band Segments",
    )
    txn_sec = section_card(
        dcc.Graph(figure=make_txn_chart(), config={"displayModeBar": False}),
        title="Transaction Type Risk Profile",
    )
    txn_tbl = section_card(
        dash_table.DataTable(
            data=txn_df[[
                "transaction_type", "transaction_count", "fraud_count",
                "fraud_rate_pct", "reviewed_count", "review_rate_pct",
                "reviewed_precision_pct", "fraud_caught_amount",
            ]].to_dict("records"),
            columns=[
                {"name": "Type",         "id": "transaction_type"},
                {"name": "Transactions", "id": "transaction_count",
                 "type": "numeric", "format": {"specifier": ","}},
                {"name": "Fraud",        "id": "fraud_count", "type": "numeric"},
                {"name": "Fraud Rate %", "id": "fraud_rate_pct",
                 "type": "numeric", "format": {"specifier": ".3f"}},
                {"name": "Reviewed",     "id": "reviewed_count",
                 "type": "numeric", "format": {"specifier": ","}},
                {"name": "Review %",     "id": "review_rate_pct",
                 "type": "numeric", "format": {"specifier": ".3f"}},
                {"name": "Precision %",  "id": "reviewed_precision_pct",
                 "type": "numeric", "format": {"specifier": ".3f"}},
                {"name": "Caught ($)",   "id": "fraud_caught_amount",
                 "type": "numeric", "format": {"specifier": ",.0f"}},
            ],
            **TABLE_S,
        ),
        title="Transaction Type Breakdown",
    )
    return html.Div([seg_sec, txn_sec, txn_tbl])


def tab_explainability() -> html.Div:
    note = html.Div(
        [
            html.P(
                "Coefficient chart shows direction and strength of model signal. "
                "Red bars indicate features that increase fraud risk; "
                "blue bars indicate features that decrease fraud risk.",
                style={"fontSize": "12px", "color": TEXT_SEC, "marginBottom": "4px"},
            ),
            html.P(
                "Permutation chart shows AP drop when a feature is shuffled — "
                "larger drops indicate more important features.",
                style={"fontSize": "12px", "color": TEXT_SEC},
            ),
        ],
        style={
            "backgroundColor": BLUE_BG,
            "border": f"1px solid {BLUE}22",
            "borderRadius": "8px",
            "padding": "12px 16px",
            "marginBottom": "20px",
        },
    )
    charts = html.Div(
        [
            html.Div(
                [html.Div("Coefficient Importance (Top 15)", style={**LABEL_S, "marginBottom": "10px"}),
                 dcc.Graph(figure=make_coef_chart(), config={"displayModeBar": False})],
                style={"flex": "1"},
            ),
            html.Div(
                [html.Div("Permutation Importance (Top 15)", style={**LABEL_S, "marginBottom": "10px"}),
                 dcc.Graph(figure=make_perm_chart(), config={"displayModeBar": False})],
                style={"flex": "1"},
            ),
        ],
        style={"display": "flex", "gap": "20px"},
    )
    return html.Div([section_card(note, charts, title="Feature Importance & Explainability")])


def tab_investigation() -> html.Div:
    avail_types = sorted(inv_df["type"].unique())
    avail_tiers = [t for t in ["Critical", "High", "Medium", "Watch", "Low"]
                   if t in inv_df["risk_tier"].unique()]

    type_opts = [{"label": "All Types", "value": "ALL"}] + [
        {"label": t, "value": t} for t in avail_types
    ]
    tier_opts = [{"label": "All Tiers", "value": "ALL"}] + [
        {"label": t, "value": t} for t in avail_tiers
    ]
    filters = html.Div(
        [
            html.Div(
                [
                    html.Div("Transaction Type", style=LABEL_S),
                    dcc.Dropdown(id="inv-type", options=type_opts, value="ALL",
                                 clearable=False, style=DD_S),
                ],
                style={"flex": "1"},
            ),
            html.Div(
                [
                    html.Div("Risk Tier", style=LABEL_S),
                    dcc.Dropdown(id="inv-tier", options=tier_opts, value="ALL",
                                 clearable=False, style=DD_S),
                ],
                style={"flex": "1"},
            ),
        ],
        style={"display": "flex", "gap": "16px", "marginBottom": "16px",
               "maxWidth": "620px"},
    )

    display_df = _fmt_inv_display(inv_df).head(200)
    tbl = dash_table.DataTable(
        id="inv-table",
        data=display_df.to_dict("records"),
        columns=[
            {"name": "Case ID",       "id": "case_id"},
            {"name": "Step",          "id": "step"},
            {"name": "Type",          "id": "type"},
            {"name": "Amount",        "id": "amount_display"},
            {"name": "Risk Score",    "id": "risk_score_display"},
            {"name": "Review Status", "id": "review_status"},
            {"name": "Outcome",       "id": "fraud_status"},
            {"name": "Risk Reason",   "id": "top_risk_reason"},
            {"name": "Tier",          "id": "risk_tier"},
        ],
        page_size=25,
        sort_action="native",
        style_data_conditional=[
            {"if": {"filter_query": '{risk_tier} = "Critical"'},
             "backgroundColor": "#FEF2F2", "color": RED, "fontWeight": "600"},
            {"if": {"filter_query": '{risk_tier} = "High"'},
             "backgroundColor": "#FFFBEB", "color": AMBER, "fontWeight": "600"},
            {"if": {"filter_query": '{risk_tier} = "Medium"'},
             "backgroundColor": "#EFF6FF"},
            {"if": {"filter_query": '{risk_tier} = "Watch"'},
             "backgroundColor": "#F0F9FF"},
            {"if": {"filter_query": '{fraud_status} = "Fraud"'},
             "fontWeight": "700"},
        ],
        **{k: v for k, v in TABLE_S.items() if k != "style_data_conditional"},
    )
    note = html.P(
        "Showing up to 200 rows. Use filters to narrow by transaction type or risk tier. "
        "Amount formatted as USD. Risk score shown to 4 decimal places. "
        "Synthetic PaySim dataset — no real account identifiers.",
        style={"fontSize": "11px", "color": TEXT_MUT, "marginTop": "8px"},
    )
    return html.Div([
        section_card(
            filters,
            tbl,
            note,
            title="Investigation Queue  (Diversified 500-row Sample)",
        )
    ])


def tab_caveats() -> html.Div:
    cat_colour = {
        "synthetic dataset":         CYAN,
        "risk score vs probability": AMBER,
        "cost simulation":           BLUE,
        "production validation":     RED,
        "conservative feature set":  PURPLE,
        "calibration":               GREEN,
    }
    caveat_items = []
    for _, row in cav_df.iterrows():
        colour = cat_colour.get(str(row["caveat_category"]).lower(), BLUE)
        caveat_items.append(html.Div(
            [
                html.Span(
                    str(row["caveat_category"]).upper(),
                    style={"color": colour, "fontWeight": "700", "fontSize": "11px",
                           "letterSpacing": "0.06em", "display": "block", "marginBottom": "4px"},
                ),
                html.Span(
                    str(row["caveat_text"]),
                    style={"color": TEXT_SEC, "fontSize": "12px", "lineHeight": "1.65"},
                ),
            ],
            style={
                "backgroundColor": CARD2,
                "border": f"1px solid {BORDER}",
                "borderLeft": f"3px solid {colour}",
                "borderRadius": "8px",
                "padding": "14px 18px",
                "marginBottom": "10px",
            },
        ))

    dd_tbl = dash_table.DataTable(
        data=dd_df.to_dict("records"),
        columns=[{"name": c.replace("_", " ").title(), "id": c} for c in dd_df.columns],
        page_size=12,
        style_table=TABLE_S["style_table"],
        style_header=TABLE_S["style_header"],
        style_cell={**TABLE_S["style_cell"], "maxWidth": "360px"},
        style_data_conditional=TABLE_S["style_data_conditional"],
    )
    return html.Div([
        section_card(*caveat_items, title="Model Caveats & Limitations"),
        section_card(dd_tbl, title="Dashboard Data Dictionary"),
    ])


# ── Header ─────────────────────────────────────────────────────────────────
header = html.Div(
    [
        html.Div(
            [
                html.H1(
                    "FinTech Fraud Risk Operations",
                    style={"fontSize": "22px", "fontWeight": "800", "color": TEXT_PRI,
                           "margin": "0 0 2px 0", "letterSpacing": "-0.02em", "fontFamily": FONT},
                ),
                html.H2(
                    "Intelligence Platform",
                    style={"fontSize": "15px", "fontWeight": "400", "color": TEXT_SEC,
                           "margin": "0 0 14px 0", "fontFamily": FONT},
                ),
                html.Div(
                    [
                        badge("SGD Logistic Conservative", BLUE),
                        badge("Threshold: 0.610",          AMBER),
                        badge("Fraud Risk Score",          GREEN),
                        badge("Synthetic PaySim",          PURPLE),
                        badge("≤5% Review Queue",         CYAN),
                    ],
                    style={"marginBottom": "14px", "lineHeight": "2.2"},
                ),
                html.P(
                    "Synthetic PaySim dataset  |  Conservative fraud risk scoring  |  "
                    "Analyst review prioritization",
                    style={"fontSize": "12px", "color": TEXT_SEC, "margin": "0"},
                ),
            ],
            style={"flex": "1"},
        ),
        html.Div(
            html.Div(
                "Risk scores support analyst review prioritization. "
                "They are not calibrated probability estimates. "
                "Synthetic PaySim dataset — not real bank data.",
                style={
                    "fontSize": "12px",
                    "color": AMBER,
                    "backgroundColor": AMBER_BG,
                    "border": f"1px solid {AMBER}55",
                    "borderLeft": f"4px solid {AMBER}",
                    "borderRadius": "8px",
                    "padding": "12px 16px",
                    "lineHeight": "1.6",
                    "maxWidth": "360px",
                },
            ),
        ),
    ],
    style={
        "display": "flex",
        "justifyContent": "space-between",
        "alignItems": "flex-start",
        "gap": "24px",
        "backgroundColor": CARD,
        "padding": "28px 32px 20px 32px",
        "borderBottom": f"1px solid {BORDER}",
        "boxShadow": "0 1px 3px rgba(15,23,42,0.05)",
    },
)

# ── Footer ─────────────────────────────────────────────────────────────────
footer = html.Footer(
    [
        html.Div(
            "© 2026 Prajwal Gorkhar Chandrashekar. "
            "Portfolio project using the synthetic PaySim dataset.",
            style={"color": TEXT_MUT, "fontSize": "12px", "marginBottom": "8px"},
        ),
        html.Div(
            [
                html.A(
                    "LinkedIn",
                    href="https://www.linkedin.com/in/prajwalshekar/",
                    target="_blank",
                    style={"color": BLUE, "textDecoration": "none",
                           "fontSize": "12px", "marginRight": "12px",
                           "fontWeight": "600"},
                ),
                html.Span("·", style={"color": TEXT_MUT, "marginRight": "12px", "fontSize": "12px"}),
                html.A(
                    "GitHub",
                    href="https://github.com/PrajwalShekar22",
                    target="_blank",
                    style={"color": TEXT_SEC, "textDecoration": "none",
                           "fontSize": "12px", "fontWeight": "500"},
                ),
            ],
        ),
    ],
    style={
        "backgroundColor": CARD,
        "borderTop": f"1px solid {BORDER}",
        "padding": "20px 32px",
        "textAlign": "center",
        "marginTop": "32px",
    },
)

# ── App layout ─────────────────────────────────────────────────────────────
app = Dash(
    __name__,
    title="Fraud Risk Ops  |  Intelligence Platform",
    suppress_callback_exceptions=True,
)

app.layout = html.Div(
    [
        header,
        html.Div(
            dcc.Tabs(
                id="main-tabs",
                value="tab-overview",
                children=[
                    dcc.Tab(label="Executive Overview",  value="tab-overview",
                            style=TAB_S, selected_style=TAB_SEL_S),
                    dcc.Tab(label="Threshold Explorer",  value="tab-threshold",
                            style=TAB_S, selected_style=TAB_SEL_S),
                    dcc.Tab(label="Review Queue",        value="tab-queue",
                            style=TAB_S, selected_style=TAB_SEL_S),
                    dcc.Tab(label="Risk Segments",       value="tab-segments",
                            style=TAB_S, selected_style=TAB_SEL_S),
                    dcc.Tab(label="Explainability",      value="tab-explain",
                            style=TAB_S, selected_style=TAB_SEL_S),
                    dcc.Tab(label="Investigation Queue", value="tab-inv",
                            style=TAB_S, selected_style=TAB_SEL_S),
                    dcc.Tab(label="Caveats & Docs",      value="tab-caveats",
                            style=TAB_S, selected_style=TAB_SEL_S),
                ],
                colors={"border": BORDER, "primary": BLUE, "background": BG},
            ),
            style={
                "backgroundColor": CARD,
                "borderBottom": f"1px solid {BORDER}",
                "paddingLeft": "16px",
                "boxShadow": "0 1px 2px rgba(15,23,42,0.04)",
            },
        ),
        html.Div(id="tab-content",
                 style={"maxWidth": "1440px", "margin": "0 auto",
                        "padding": "28px 28px 0 28px"}),
        footer,
    ],
    style={"backgroundColor": BG, "minHeight": "100vh",
           "fontFamily": FONT, "color": TEXT_PRI},
)

# ── Callbacks ──────────────────────────────────────────────────────────────

@app.callback(Output("tab-content", "children"), Input("main-tabs", "value"))
def render_tab(tab: str) -> html.Div:
    if tab == "tab-overview":  return tab_overview()
    if tab == "tab-threshold": return tab_threshold()
    if tab == "tab-queue":     return tab_review_queue()
    if tab == "tab-segments":  return tab_risk_segments()
    if tab == "tab-explain":   return tab_explainability()
    if tab == "tab-inv":       return tab_investigation()
    if tab == "tab-caveats":   return tab_caveats()
    return tab_overview()


@app.callback(
    Output("dyn-review-rate",  "children"),
    Output("dyn-review-count", "children"),
    Output("dyn-precision",    "children"),
    Output("dyn-recall",       "children"),
    Output("dyn-fraud-caught", "children"),
    Output("dyn-net-savings",  "children"),
    Input("threshold-select",  "value"),
)
def update_threshold_kpis(threshold):
    idx = (ttc_df["threshold"] - float(threshold)).abs().argsort().iloc[0]
    row = ttc_df.iloc[idx]
    return (
        fmt_pct(row["review_rate_pct"]),
        fmt_num(int(row["review_count"])),
        fmt_pct(row["precision_pct"]),
        fmt_pct(row["recall_pct"]),
        fmt_dollar(float(row["fraud_caught_amount"])),
        fmt_dollar(float(row["net_savings"])),
    )


@app.callback(
    Output("inv-table", "data"),
    Input("inv-type",   "value"),
    Input("inv-tier",   "value"),
)
def filter_inv_queue(txn_type, risk_tier):
    filtered = inv_df.copy()
    if txn_type and txn_type != "ALL":
        filtered = filtered[filtered["type"] == txn_type]
    if risk_tier and risk_tier != "ALL":
        filtered = filtered[filtered["risk_tier"] == risk_tier]
    return _fmt_inv_display(filtered).head(200).to_dict("records")


if __name__ == "__main__":
    app.run(debug=False, port=8050)

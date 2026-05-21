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

# ── Colour palette — dark navy professional ────────────────────────────────
BG       = "#0D1117"
CARD     = "#161B22"
CARD2    = "#1C2330"
BORDER   = "#30363D"
BLUE     = "#3B82F6"
BLUE_LT  = "#60A5FA"
GREEN    = "#10B981"
GREEN_LT = "#34D399"
RED      = "#F87171"
AMBER    = "#FBBF24"
CYAN     = "#22D3EE"
PURPLE   = "#A78BFA"
TEXT_PRI = "#E6EDF3"
TEXT_SEC = "#8B949E"
TEXT_MUT = "#484F58"
FONT = "'Segoe UI','Inter',-apple-system,BlinkMacSystemFont,sans-serif"

# ── Shared chart base layout ───────────────────────────────────────────────
def _chart(fig: go.Figure, title: str = "", height: int = 320) -> go.Figure:
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(color=TEXT_PRI, size=12, family=FONT),
                   x=0, xanchor="left", pad=dict(l=0)) if title else {},
        plot_bgcolor=CARD2,
        paper_bgcolor=CARD,
        font=dict(color=TEXT_SEC, size=11, family=FONT),
        margin=dict(l=12, r=12, t=44 if title else 16, b=16),
        height=height,
        legend=dict(orientation="h", y=1.15, font=dict(size=10, color=TEXT_SEC),
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#1F2937", font_color=TEXT_PRI, bordercolor=BORDER),
        xaxis=dict(gridcolor="#21262D", linecolor=BORDER, tickfont=dict(color=TEXT_SEC, size=10)),
        yaxis=dict(gridcolor="#21262D", linecolor=BORDER, tickfont=dict(color=TEXT_SEC, size=10)),
    )
    return fig

# ── Component styles ───────────────────────────────────────────────────────
CARD_S = {
    "backgroundColor": CARD,
    "borderRadius": "10px",
    "padding": "20px 24px",
    "border": f"1px solid {BORDER}",
    "boxShadow": "0 4px 20px rgba(0,0,0,0.35)",
    "marginBottom": "20px",
}
SECTION_H = {
    "fontSize": "11px",
    "fontWeight": "700",
    "color": TEXT_SEC,
    "letterSpacing": "0.08em",
    "textTransform": "uppercase",
    "borderLeft": f"3px solid {BLUE}",
    "paddingLeft": "10px",
    "marginBottom": "16px",
}
LABEL_S = {"fontSize": "11px", "color": TEXT_SEC, "fontWeight": "600",
           "textTransform": "uppercase", "letterSpacing": "0.05em", "marginBottom": "4px"}
VAL_S   = {"fontSize": "24px", "fontWeight": "800", "lineHeight": "1.1", "marginBottom": "2px"}
HINT_S  = {"fontSize": "10px", "color": TEXT_MUT}
DD_S    = {
    "backgroundColor": CARD2, "color": TEXT_PRI, "border": f"1px solid {BORDER}",
    "borderRadius": "6px", "fontSize": "12px",
}

TABLE_S = {
    "style_table": {"overflowX": "auto"},
    "style_header": {
        "backgroundColor": "#21262D", "color": TEXT_PRI,
        "fontWeight": "700", "fontSize": "11px", "padding": "10px 12px",
        "borderBottom": f"1px solid {BORDER}",
        "textTransform": "uppercase", "letterSpacing": "0.04em",
    },
    "style_cell": {
        "backgroundColor": CARD, "color": TEXT_SEC,
        "fontSize": "12px", "padding": "9px 12px",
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
    "padding": "13px 22px", "fontWeight": "500", "fontSize": "13px", "fontFamily": FONT,
}
TAB_SEL_S = {
    "backgroundColor": "transparent", "color": BLUE_LT,
    "borderTop": "none", "borderLeft": "none", "borderRight": "none",
    "borderBottom": f"2px solid {BLUE}",
    "padding": "13px 22px", "fontWeight": "700", "fontSize": "13px", "fontFamily": FONT,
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


# ── KPI card ───────────────────────────────────────────────────────────────
def kpi_card(label: str, value: str, hint: str = "", colour: str = BLUE,
             card_id: str = "") -> html.Div:
    val_div = (html.Div(value, id=card_id, style={**VAL_S, "color": colour})
               if card_id else html.Div(value, style={**VAL_S, "color": colour}))
    return html.Div(
        [
            html.Div(label, style=LABEL_S),
            val_div,
            html.Div(hint, style=HINT_S) if hint else html.Span(),
        ],
        style={
            "backgroundColor": CARD2,
            "borderRadius": "8px",
            "padding": "14px 16px",
            "borderTop": f"3px solid {colour}",
            "border": f"1px solid {BORDER}",
            "borderTopColor": colour,
            "flex": "1",
            "minWidth": "130px",
            "boxShadow": "0 2px 8px rgba(0,0,0,0.3)",
        },
    )


def badge(text: str, colour: str = BLUE) -> html.Span:
    return html.Span(
        text,
        style={
            "backgroundColor": f"{colour}22",
            "color": colour,
            "border": f"1px solid {colour}55",
            "borderRadius": "4px",
            "padding": "3px 10px",
            "fontSize": "11px",
            "fontWeight": "600",
            "marginRight": "8px",
            "display": "inline-block",
        },
    )


def section_card(*children, title: str = "") -> html.Div:
    inner = ([html.Div(title, style=SECTION_H)] if title else []) + list(children)
    return html.Div(inner, style=CARD_S)


# ── Threshold options ──────────────────────────────────────────────────────
THRESH_OPTS = [
    {"label": f"  {float(r['threshold']):.3f}  —  {float(r['review_rate_pct']):.1f}% review · {float(r['recall_pct']):.1f}% recall",
     "value": float(r["threshold"])}
    for _, r in ttc_df.sort_values("threshold").iterrows()
]

# ── Charts ─────────────────────────────────────────────────────────────────
def make_ops_chart() -> go.Figure:
    ops_label = {
        "recommended_constrained_threshold": "Recommended (≤5%)",
        "max_net_savings":                   "Max Net Savings",
        "max_f1":                            "Max F1",
        "default_threshold_0_50":            "Default 0.50",
        "existing_rule_baseline":            "Existing Rule",
        "sql_seed_rule_baseline":            "SQL Seed Rule",
    }
    df = ops_df.copy()
    df["label"] = df["operating_point"].map(ops_label).fillna(df["operating_point"])
    fig = go.Figure()
    for col, name, colour in [
        ("recall_pct",     "Recall %",      BLUE),
        ("precision_pct",  "Precision %",   GREEN),
        ("review_rate_pct","Review Rate %", AMBER),
    ]:
        fig.add_trace(go.Bar(
            name=name, x=df["label"], y=df[col],
            marker_color=colour, opacity=0.90,
            hovertemplate=f"<b>%{{x}}</b><br>{name}: %{{y:.2f}}%<extra></extra>",
        ))
    fig.update_layout(barmode="group", xaxis_tickangle=-20,
                      xaxis_title="", yaxis_title="(%)")
    return _chart(fig, "Operating Point Comparison: Model vs Rule Baselines", 340)


def make_rsd_chart() -> go.Figure:
    fig = go.Figure()
    colours = [GREEN if b >= OPERATING_THRESHOLD else BLUE
               for b in [float(x.split("_")[0]) for x in rsd_df["score_band"]]]
    fig.add_trace(go.Bar(
        x=rsd_df["score_band"], y=rsd_df["row_count"],
        name="Transactions", marker_color=colours, opacity=0.85,
        hovertemplate="<b>Band %{x}</b><br>Transactions: %{y:,}<extra></extra>",
        yaxis="y",
    ))
    fig.add_trace(go.Scatter(
        x=rsd_df["score_band"], y=rsd_df["fraud_rate_pct"],
        name="Fraud Rate %", mode="lines+markers",
        line=dict(color=RED, width=2.5), marker=dict(color=RED, size=7, symbol="circle"),
        hovertemplate="<b>Band %{x}</b><br>Fraud Rate: %{y:.2f}%<extra></extra>",
        yaxis="y2",
    ))
    fig.update_layout(
        xaxis_title="Fraud Risk Score Band",
        yaxis=dict(title=dict(text="Transaction Count", font=dict(color=BLUE_LT)),
                   tickfont=dict(color=BLUE_LT), gridcolor="#21262D"),
        yaxis2=dict(title=dict(text="Fraud Rate (%)", font=dict(color=RED)),
                    tickfont=dict(color=RED), overlaying="y", side="right",
                    gridcolor="rgba(0,0,0,0)"),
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
            hovertemplate=f"Threshold: %{{x:.3f}}<br>{name}: %{{y:.2f}}%<extra></extra>",
        ))
    fig.add_vline(x=OPERATING_THRESHOLD, line_color=AMBER, line_dash="dot",
                  line_width=1.5,
                  annotation_text="Selected 0.610",
                  annotation_font=dict(color=AMBER, size=10),
                  annotation_position="top right")
    fig.update_layout(xaxis_title="Threshold", yaxis_title="(%)",
                      xaxis=dict(range=[0, 1]))
    return _chart(fig, "Threshold Tradeoff — Recall · Precision · Review Rate", 340)


def make_capture_chart() -> go.Figure:
    fig = go.Figure(go.Bar(
        x=["Fraud Caught", "Fraud Missed"],
        y=[int(cap["fraud_caught_count"]), int(cap["fraud_missed_count"])],
        marker_color=[GREEN, RED],
        text=[fmt_num(int(cap["fraud_caught_count"])), fmt_num(int(cap["fraud_missed_count"]))],
        textfont=dict(color=TEXT_PRI, size=12),
        textposition="auto",
        hovertemplate="<b>%{x}</b><br>Count: %{y:,}<extra></extra>",
    ))
    fig.update_layout(showlegend=False, yaxis_title="Fraud Cases", xaxis_title="")
    return _chart(fig, "Fraud Cases: Caught vs Missed", 260)


def make_amount_chart() -> go.Figure:
    fig = go.Figure(go.Bar(
        x=["Fraud Caught Amount", "Fraud Missed Amount"],
        y=[float(cap["fraud_caught_amount"]), float(cap["fraud_missed_amount"])],
        marker_color=[GREEN, RED],
        text=[fmt_dollar(float(cap["fraud_caught_amount"])),
              fmt_dollar(float(cap["fraud_missed_amount"]))],
        textfont=dict(color=TEXT_PRI, size=12),
        textposition="auto",
        hovertemplate="<b>%{x}</b><br>Amount: $%{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(showlegend=False, yaxis_title="Amount ($)", xaxis_title="")
    return _chart(fig, "Fraud Amount: Caught vs Missed", 260)


def make_txn_chart() -> go.Figure:
    df = txn_df.sort_values("fraud_rate_pct", ascending=False)
    fig = go.Figure()
    for col, name, colour in [
        ("fraud_rate_pct",           "Fraud Rate %",     RED),
        ("review_rate_pct",          "Review Rate %",    AMBER),
        ("reviewed_precision_pct",   "Precision %",      GREEN),
    ]:
        fig.add_trace(go.Bar(
            name=name, x=df["transaction_type"], y=df[col],
            marker_color=colour, opacity=0.88,
            hovertemplate=f"<b>%{{x}}</b><br>{name}: %{{y:.2f}}%<extra></extra>",
        ))
    fig.update_layout(barmode="group", xaxis_title="", yaxis_title="(%)")
    return _chart(fig, "Transaction Type: Fraud Rate · Review Rate · Precision", 300)


def make_coef_chart() -> go.Figure:
    df = feat_df[feat_df["source"] == "coefficient_importance"].head(15)
    colours = [RED if "increases" in str(d) else BLUE_LT for d in df["direction"]]
    fig = go.Figure(go.Bar(
        x=df["importance_value"], y=df["feature_name"],
        orientation="h", marker_color=colours, opacity=0.90,
        text=df["importance_value"].round(1),
        textfont=dict(color=TEXT_PRI, size=10),
        textposition="auto",
        hovertemplate="<b>%{y}</b><br>|Coefficient|: %{x:.2f}<extra></extra>",
    ))
    fig.update_layout(
        xaxis_title="|Coefficient| (scaled)",
        yaxis=dict(autorange="reversed", tickfont=dict(color=TEXT_SEC, size=10)),
    )
    return _chart(fig, "Coefficient Importance  (Red = raises risk · Blue = lowers risk)", 380)


def make_perm_chart() -> go.Figure:
    df = feat_df[feat_df["source"] == "permutation_importance"].head(15)
    fig = go.Figure(go.Bar(
        x=df["importance_value"], y=df["feature_name"],
        orientation="h", marker_color=CYAN, opacity=0.88,
        text=df["importance_value"].round(3),
        textfont=dict(color=TEXT_PRI, size=10),
        textposition="auto",
        hovertemplate="<b>%{y}</b><br>Permutation AP drop: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        xaxis_title="AP Drop (permutation importance)",
        yaxis=dict(autorange="reversed", tickfont=dict(color=TEXT_SEC, size=10)),
    )
    return _chart(fig, "Permutation Importance  (AP drop when feature shuffled)", 380)


# ── Tab content builders ───────────────────────────────────────────────────

def tab_overview() -> html.Div:
    kpis = html.Div(
        [
            kpi_card("Test Transactions", fmt_num(int(kpi["test_transactions"])),
                     "total test-split transactions", BLUE),
            kpi_card("Fraud Transactions", fmt_num(int(kpi["test_fraud_transactions"])),
                     "confirmed fraud cases", RED),
            kpi_card("Review Queue", fmt_num(int(kpi["review_count"])),
                     f"flagged by model", AMBER),
            kpi_card("Review Rate", fmt_pct(kpi["review_rate_pct"]),
                     "% of transactions flagged", AMBER),
            kpi_card("Precision", fmt_pct(kpi["precision_pct"]),
                     "% of reviewed that are fraud", GREEN),
            kpi_card("Recall", fmt_pct(kpi["recall_pct"]),
                     "% of fraud cases caught", GREEN),
            kpi_card("Fraud Caught", fmt_dollar(float(kpi["fraud_caught_amount"])),
                     "estimated fraud value caught*", GREEN),
            kpi_card("Fraud Missed", fmt_dollar(float(kpi["fraud_missed_amount"])),
                     "estimated exposure*", RED),
            kpi_card("Net Savings Est.", fmt_dollar(float(kpi["estimated_net_savings"])),
                     "simplified model ($5/review)*", BLUE_LT),
            kpi_card("Operating Threshold", str(kpi["operating_threshold"]),
                     "score cutoff for review flag", CYAN),
        ],
        style={"display": "flex", "flexWrap": "wrap", "gap": "10px"},
    )
    note = html.P(
        "* Simplified cost model: $5/review case, $1/FP friction. "
        "Synthetic PaySim dataset only — not real financial figures.",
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
                title="Fraud Amount",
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
            html.P("⟵ Select any threshold to see how key metrics change.",
                   style={"fontSize": "11px", "color": TEXT_MUT, "marginTop": "6px"}),
        ],
        style={"maxWidth": "620px", "marginBottom": "20px"},
    )
    dyn_kpis = html.Div(
        [
            kpi_card("Review Rate",    "—", "threshold-dependent", AMBER, "dyn-review-rate"),
            kpi_card("Review Count",   "—", "transactions flagged", AMBER, "dyn-review-count"),
            kpi_card("Precision",      "—", "% reviewed = fraud", GREEN, "dyn-precision"),
            kpi_card("Recall",         "—", "% fraud caught",      GREEN, "dyn-recall"),
            kpi_card("Fraud Caught",   "—", "amount",              GREEN, "dyn-fraud-caught"),
            kpi_card("Net Savings",    "—", "simplified model*",   BLUE_LT, "dyn-net-savings"),
        ],
        style={"display": "flex", "flexWrap": "wrap", "gap": "10px", "marginBottom": "20px"},
    )
    tradeoff = section_card(
        dcc.Graph(figure=make_ttc_chart(), config={"displayModeBar": False}),
        title="Threshold Tradeoff Curve",
    )
    return html.Div([
        section_card(selector, dyn_kpis,
                     title="Interactive Threshold Explorer"),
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
        marker_color=[AMBER, TEXT_MUT], opacity=0.9,
        text=[fmt_num(v) for v in queue_df_disp["row_count"]],
        textfont=dict(color=TEXT_PRI, size=12), textposition="auto",
        hovertemplate="<b>%{x}</b><br>Count: %{y:,}<extra></extra>",
    ))
    _chart(q_fig, "Review Queue Volume at Threshold 0.610", 260)

    q_rate_fig = go.Figure(go.Bar(
        x=queue_df_disp["status_label"], y=queue_df_disp["fraud_rate_pct"],
        marker_color=[RED, GREEN_LT], opacity=0.9,
        text=[f"{v:.2f}%" for v in queue_df_disp["fraud_rate_pct"]],
        textfont=dict(color=TEXT_PRI, size=12), textposition="auto",
        hovertemplate="<b>%{x}</b><br>Fraud Rate: %{y:.2f}%<extra></extra>",
    ))
    _chart(q_rate_fig, "Fraud Rate in Queue vs Non-Queue", 260)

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
                {"name": "Status",          "id": "status_label"},
                {"name": "Transactions",    "id": "row_count",
                 "type": "numeric", "format": {"specifier": ","}},
                {"name": "Fraud Cases",     "id": "fraud_count", "type": "numeric"},
                {"name": "Fraud Rate %",    "id": "fraud_rate_pct",
                 "type": "numeric", "format": {"specifier": ".4f"}},
                {"name": "Avg Risk Score",  "id": "avg_risk_score",
                 "type": "numeric", "format": {"specifier": ".4f"}},
                {"name": "Avg Amount ($)",  "id": "avg_amount",
                 "type": "numeric", "format": {"specifier": ",.0f"}},
                {"name": "Fraud Amount ($)","id": "fraud_amount",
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
        name="Fraud Rate %", marker_color=RED, opacity=0.85,
        hovertemplate="<b>%{x}</b><br>Fraud Rate: %{y:.2f}%<extra></extra>",
    ))
    seg_fig.add_trace(go.Scatter(
        x=seg_df["score_band"], y=seg_df["avg_score"],
        name="Avg Risk Score", mode="lines+markers",
        line=dict(color=CYAN, width=2), marker=dict(size=7),
        yaxis="y2",
        hovertemplate="<b>%{x}</b><br>Avg Score: %{y:.3f}<extra></extra>",
    ))
    seg_fig.update_layout(
        yaxis=dict(title=dict(text="Fraud Rate (%)", font=dict(color=RED)),
                   tickfont=dict(color=RED), gridcolor="#21262D"),
        yaxis2=dict(title=dict(text="Avg Risk Score", font=dict(color=CYAN)),
                    tickfont=dict(color=CYAN), overlaying="y", side="right",
                    gridcolor="rgba(0,0,0,0)"),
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
                {"name": "Fraud",        "id": "fraud_count",         "type": "numeric"},
                {"name": "Fraud Rate %", "id": "fraud_rate_pct",
                 "type": "numeric", "format": {"specifier": ".3f"}},
                {"name": "Reviewed",     "id": "reviewed_count",
                 "type": "numeric", "format": {"specifier": ","}},
                {"name": "Review Rate %","id": "review_rate_pct",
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
            html.Span("🔵 Blue bars ",  style={"color": BLUE_LT,  "fontWeight": "700"}),
            html.Span("decrease fraud risk signal  ·  ",
                      style={"color": TEXT_SEC, "fontSize": "12px"}),
            html.Span("🔴 Red bars ",   style={"color": RED, "fontWeight": "700"}),
            html.Span("increase fraud risk signal  ·  ",
                      style={"color": TEXT_SEC, "fontSize": "12px"}),
            html.Span("🔵 Cyan ",       style={"color": CYAN, "fontWeight": "700"}),
            html.Span("= permutation AP drop when feature is shuffled",
                      style={"color": TEXT_SEC, "fontSize": "12px"}),
        ],
        style={"marginBottom": "16px"},
    )
    charts = html.Div(
        [
            html.Div(
                [html.Div("Coefficient Importance (Top 15)",
                          style={**LABEL_S, "marginBottom": "10px"}),
                 dcc.Graph(figure=make_coef_chart(), config={"displayModeBar": False})],
                style={"flex": "1"},
            ),
            html.Div(
                [html.Div("Permutation Importance (Top 15)",
                          style={**LABEL_S, "marginBottom": "10px"}),
                 dcc.Graph(figure=make_perm_chart(), config={"displayModeBar": False})],
                style={"flex": "1"},
            ),
        ],
        style={"display": "flex", "gap": "20px"},
    )
    return html.Div([section_card(note, charts, title="Feature Importance & Explainability")])


def tab_investigation() -> html.Div:
    inv_cols = [c for c in [
        "case_id", "step", "type", "amount", "risk_score",
        "review_flag", "fraud_label", "top_risk_reason", "risk_tier",
    ] if c in inv_df.columns]

    type_opts = [{"label": "All Types", "value": "ALL"}] + [
        {"label": t, "value": t} for t in sorted(inv_df["type"].unique())
    ]
    tier_opts = [{"label": "All Tiers", "value": "ALL"}] + [
        {"label": t, "value": t}
        for t in ["Critical", "High", "Medium", "Low"]
        if t in inv_df["risk_tier"].unique()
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
               "maxWidth": "600px"},
    )
    tbl = dash_table.DataTable(
        id="inv-table",
        data=inv_df[inv_cols].head(200).to_dict("records"),
        columns=[{"name": c.replace("_", " ").title(), "id": c} for c in inv_cols],
        page_size=25,
        sort_action="native",
        style_data_conditional=[
            {"if": {"filter_query": '{risk_tier} = "Critical"'},
             "backgroundColor": "#2D1B1B", "color": RED, "fontWeight": "700"},
            {"if": {"filter_query": '{risk_tier} = "High"'},
             "backgroundColor": "#2D2210", "color": AMBER},
            {"if": {"filter_query": '{fraud_label} = 1'},
             "fontWeight": "700"},
        ],
        **{k: v for k, v in TABLE_S.items() if k != "style_data_conditional"},
    )
    note = html.P(
        "Showing top 200 rows by fraud risk score. Use filters above to narrow by type or tier. "
        "Synthetic PaySim dataset — no real account identifiers.",
        style={"fontSize": "11px", "color": TEXT_MUT, "marginTop": "8px"},
    )
    return html.Div([
        section_card(
            filters,
            tbl,
            note,
            title="Investigation Queue  (Top 500 by Risk Score)",
        )
    ])


def tab_caveats() -> html.Div:
    caveat_items = []
    cat_colour = {
        "synthetic dataset":         CYAN,
        "risk score vs probability": AMBER,
        "cost simulation":           BLUE_LT,
        "production validation":     RED,
        "conservative feature set":  PURPLE,
        "calibration":               GREEN,
    }
    for _, row in cav_df.iterrows():
        colour = cat_colour.get(str(row["caveat_category"]).lower(), BLUE_LT)
        caveat_items.append(html.Div(
            [
                html.Span(str(row["caveat_category"]).upper(),
                          style={"color": colour, "fontWeight": "700",
                                 "fontSize": "11px", "letterSpacing": "0.06em",
                                 "display": "block", "marginBottom": "4px"}),
                html.Span(str(row["caveat_text"]),
                          style={"color": TEXT_SEC, "fontSize": "12px",
                                 "lineHeight": "1.6"}),
            ],
            style={
                "backgroundColor": CARD2,
                "border": f"1px solid {BORDER}",
                "borderLeft": f"3px solid {colour}",
                "borderRadius": "6px",
                "padding": "12px 16px",
                "marginBottom": "10px",
            },
        ))

    dd_tbl = dash_table.DataTable(
        data=dd_df.to_dict("records"),
        columns=[{"name": c.replace("_", " ").title(), "id": c} for c in dd_df.columns],
        page_size=12,
        style_table=TABLE_S["style_table"],
        style_header=TABLE_S["style_header"],
        style_cell={**TABLE_S["style_cell"], "maxWidth": "340px"},
        style_data_conditional=TABLE_S["style_data_conditional"],
    )
    return html.Div([
        section_card(*caveat_items, title="Model Caveats & Limitations"),
        section_card(dd_tbl, title="Dashboard Data Dictionary"),
    ])


# ── Header / hero ──────────────────────────────────────────────────────────
header = html.Div(
    [
        html.Div(
            [
                html.H1(
                    "FinTech Fraud Risk Operations",
                    style={"fontSize": "24px", "fontWeight": "800", "color": TEXT_PRI,
                           "margin": "0 0 2px 0", "letterSpacing": "-0.02em",
                           "fontFamily": FONT},
                ),
                html.H2(
                    "Intelligence Platform",
                    style={"fontSize": "16px", "fontWeight": "400", "color": BLUE_LT,
                           "margin": "0 0 12px 0", "fontFamily": FONT},
                ),
                html.Div(
                    [
                        badge("SGD Logistic Conservative",  BLUE),
                        badge("Threshold: 0.610",           CYAN),
                        badge("Fraud Risk Score",           GREEN),
                        badge("Synthetic PaySim",           AMBER),
                        badge("≤5% Review Queue",          PURPLE),
                    ],
                    style={"marginBottom": "14px"},
                ),
                html.Div(
                    "At the selected operating threshold the model flags a 4.92% analyst "
                    "review queue while capturing 87.25% of fraud cases (by count) and "
                    "98.81% of fraud value in the test split under simplified cost assumptions.",
                    style={
                        "fontSize": "12px", "color": TEXT_SEC,
                        "backgroundColor": CARD2,
                        "border": f"1px solid {BORDER}",
                        "borderRadius": "6px",
                        "padding": "10px 14px",
                        "maxWidth": "700px",
                        "lineHeight": "1.6",
                    },
                ),
            ],
            style={"flex": "1"},
        ),
        html.Div(
            html.Div(
                "Model scores are risk-ranking scores for analyst review "
                "prioritization, not calibrated probability estimates. "
                "Synthetic PaySim dataset — not real bank data.",
                style={
                    "fontSize": "11px",
                    "color": AMBER,
                    "backgroundColor": f"{AMBER}15",
                    "border": f"1px solid {AMBER}40",
                    "borderRadius": "6px",
                    "padding": "10px 14px",
                    "lineHeight": "1.6",
                    "maxWidth": "340px",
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
        "marginBottom": "0",
    },
)

# ── Footer ─────────────────────────────────────────────────────────────────
footer = html.Footer(
    [
        html.Div(
            "© 2026 Prajwal Gorkhar Chandrashekar  ·  "
            "Portfolio project using the synthetic PaySim dataset.",
            style={"color": TEXT_MUT, "fontSize": "12px", "marginBottom": "6px"},
        ),
        html.Div(
            [
                html.A(
                    "LinkedIn",
                    href="https://www.linkedin.com/in/prajwalshekar/",
                    target="_blank",
                    style={"color": BLUE_LT, "textDecoration": "none",
                           "fontSize": "12px", "marginRight": "16px",
                           "border": f"1px solid {BLUE_LT}55",
                           "padding": "3px 10px", "borderRadius": "4px"},
                ),
                html.A(
                    "GitHub",
                    href="https://github.com/PrajwalShekar22",
                    target="_blank",
                    style={"color": TEXT_SEC, "textDecoration": "none",
                           "fontSize": "12px",
                           "border": f"1px solid {BORDER}",
                           "padding": "3px 10px", "borderRadius": "4px"},
                ),
            ],
        ),
    ],
    style={
        "backgroundColor": CARD,
        "borderTop": f"1px solid {BORDER}",
        "padding": "18px 32px",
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
                    dcc.Tab(label="Executive Overview",     value="tab-overview",
                            style=TAB_S, selected_style=TAB_SEL_S),
                    dcc.Tab(label="Threshold Explorer",     value="tab-threshold",
                            style=TAB_S, selected_style=TAB_SEL_S),
                    dcc.Tab(label="Review Queue",           value="tab-queue",
                            style=TAB_S, selected_style=TAB_SEL_S),
                    dcc.Tab(label="Risk Segments",          value="tab-segments",
                            style=TAB_S, selected_style=TAB_SEL_S),
                    dcc.Tab(label="Explainability",         value="tab-explain",
                            style=TAB_S, selected_style=TAB_SEL_S),
                    dcc.Tab(label="Investigation Queue",    value="tab-inv",
                            style=TAB_S, selected_style=TAB_SEL_S),
                    dcc.Tab(label="Caveats & Docs",         value="tab-caveats",
                            style=TAB_S, selected_style=TAB_SEL_S),
                ],
                colors={"border": BORDER, "primary": BLUE, "background": CARD},
            ),
            style={
                "backgroundColor": CARD,
                "borderBottom": f"1px solid {BORDER}",
                "paddingLeft": "20px",
            },
        ),
        html.Div(id="tab-content",
                 style={"maxWidth": "1440px", "margin": "0 auto",
                        "padding": "28px 28px 0 28px"}),
        footer,
    ],
    style={"backgroundColor": BG, "minHeight": "100vh", "fontFamily": FONT,
           "color": TEXT_PRI},
)

# ── Callbacks ──────────────────────────────────────────────────────────────

@app.callback(Output("tab-content", "children"), Input("main-tabs", "value"))
def render_tab(tab: str) -> html.Div:
    if tab == "tab-overview":   return tab_overview()
    if tab == "tab-threshold":  return tab_threshold()
    if tab == "tab-queue":      return tab_review_queue()
    if tab == "tab-segments":   return tab_risk_segments()
    if tab == "tab-explain":    return tab_explainability()
    if tab == "tab-inv":        return tab_investigation()
    if tab == "tab-caveats":    return tab_caveats()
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
    inv_cols = [c for c in [
        "case_id", "step", "type", "amount", "risk_score",
        "review_flag", "fraud_label", "top_risk_reason", "risk_tier",
    ] if c in filtered.columns]
    return filtered[inv_cols].head(200).to_dict("records")


if __name__ == "__main__":
    app.run(debug=False, port=8050)

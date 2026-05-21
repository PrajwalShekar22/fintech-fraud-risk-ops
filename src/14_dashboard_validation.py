"""
Validation script for the Dash fraud operations dashboard (Steps 14 + 15).
Verifies app.py structure, dashboard assets, security constraints, and
Step 15 professional UI requirements.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_FILE     = PROJECT_ROOT / "app.py"
ASSETS_DIR   = PROJECT_ROOT / "reports" / "dashboard_assets"
REPORT_PATH  = PROJECT_ROOT / "reports" / "sql_outputs" / "dashboard_app_validation_report.txt"

REQUIRED_ASSETS = [
    "executive_kpis.csv",
    "model_operating_point.csv",
    "risk_score_distribution.csv",
    "threshold_tradeoff_curve.csv",
    "review_queue_summary.csv",
    "fraud_capture_summary.csv",
    "transaction_type_risk_summary.csv",
    "feature_importance_top.csv",
    "threshold_segment_summary.csv",
    "investigation_queue_sample.csv",
    "model_caveats.csv",
    "dashboard_data_dictionary.csv",
]

FORBIDDEN_IN_APP = [
    "data/raw",
    "data/interim",
    "data/processed",
    "models/",
    "mlruns",
    "mlartifacts",
    "BigQuery",
    "google.cloud",
]

results = []
lines   = []


def chk(label: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    results.append((status, label))
    lines.append(f"  {status}  {label}" + (f"  [{detail}]" if detail else ""))


def sep(title: str) -> None:
    lines.append(f"\n{'='*72}\n  {title}\n{'='*72}")


lines.append("DASHBOARD APP VALIDATION REPORT — Steps 14 + 15")
lines.append("=" * 80)
lines.append("Project  : FinTech Fraud Risk Operations Intelligence Platform")
lines.append("Step     : Local Dash Dashboard (app.py) — Professional UI Upgrade")
lines.append("Framework: Dash + Plotly")
lines.append(f"Asset directory: {ASSETS_DIR.relative_to(PROJECT_ROOT)}")
lines.append("")

# ── 1. app.py exists ───────────────────────────────────────────────────────
sep("1. FILE EXISTENCE")
chk("app.py exists", APP_FILE.exists())

if not APP_FILE.exists():
    lines.append("\nFATAL: app.py does not exist — cannot continue validation.")
    REPORT_PATH.write_text("\n".join(lines))
    print("\n".join(lines))
    sys.exit(1)

app_src = APP_FILE.read_text(encoding="utf-8")

# ── 2. Dash/Plotly imports ─────────────────────────────────────────────────
chk("app.py imports Dash",
    "from dash import" in app_src or "import dash" in app_src)
chk("app.py imports Plotly",
    "import plotly" in app_src or "from plotly" in app_src)

# ── 3. References dashboard_assets ────────────────────────────────────────
chk("app.py references reports/dashboard_assets",
    "reports/dashboard_assets" in app_src or "dashboard_assets" in app_src)

# ── 4. Forbidden references ────────────────────────────────────────────────
sep("2. FORBIDDEN REFERENCE CHECKS")
for forbidden in FORBIDDEN_IN_APP:
    in_src = forbidden.lower() in app_src.lower()
    chk(f"app.py does NOT reference: {forbidden}", not in_src,
        "found in source" if in_src else "")

# ── 5. Score wording ───────────────────────────────────────────────────────
sep("3. SCORE WORDING CHECKS")
chk("app.py contains 'fraud risk score'",
    "fraud risk score" in app_src.lower())
chk("app.py does NOT contain 'fraud probability'",
    "fraud probability" not in app_src.lower())

# ── 6. Dashboard asset files ───────────────────────────────────────────────
sep("4. DASHBOARD ASSET VALIDATION")
for fname in REQUIRED_ASSETS:
    path = ASSETS_DIR / fname
    exists = path.exists()
    chk(f"asset exists: {fname}", exists)
    if exists:
        df = pd.read_csv(path)
        chk(f"asset non-empty: {fname}", len(df) > 0, f"{len(df)} rows")

# ── 7. Investigation queue privacy ────────────────────────────────────────
sep("5. INVESTIGATION QUEUE PRIVACY")
inv_path = ASSETS_DIR / "investigation_queue_sample.csv"
if inv_path.exists():
    inv_df = pd.read_csv(inv_path)
    chk("investigation_queue: no nameOrig column",
        "nameOrig" not in inv_df.columns)
    chk("investigation_queue: no nameDest column",
        "nameDest" not in inv_df.columns)
    chk("investigation_queue: 500 rows",
        len(inv_df) == 500, f"got {len(inv_df)}")
    if "risk_score" in inv_df.columns:
        chk("investigation_queue: risk_score in [0,1]",
            inv_df["risk_score"].between(0, 1).all())

# ── 8. Syntax check ────────────────────────────────────────────────────────
sep("6. SYNTAX CHECK")
syntax_result = subprocess.run(
    [sys.executable, "-m", "py_compile", str(APP_FILE)],
    capture_output=True,
    text=True,
)
syntax_ok = syntax_result.returncode == 0
chk("app.py compiles without syntax errors", syntax_ok,
    syntax_result.stderr.strip() if not syntax_ok else "")
lines.append(f"  py_compile returncode: {syntax_result.returncode}")
if syntax_result.stderr:
    lines.append(f"  stderr: {syntax_result.stderr.strip()}")

# ── 9. executive_kpis score label ─────────────────────────────────────────
sep("7. EXECUTIVE KPI SCORE LABEL")
kpi_path = ASSETS_DIR / "executive_kpis.csv"
if kpi_path.exists():
    kpi_df = pd.read_csv(kpi_path)
    chk("executive_kpis.csv: 1 row", len(kpi_df) == 1, f"got {len(kpi_df)}")
    if len(kpi_df) == 1 and "score_label" in kpi_df.columns:
        chk("executive_kpis.csv: score_label = 'fraud risk score'",
            str(kpi_df["score_label"].iloc[0]).strip().lower() == "fraud risk score",
            kpi_df["score_label"].iloc[0])

# ── 10. Step 15 professional UI checks ────────────────────────────────────
sep("8. STEP 15 PROFESSIONAL UI CHECKS")

# Copyright and authorship
chk("app.py contains copyright: © 2026 Prajwal Gorkhar Chandrashekar",
    "© 2026 Prajwal Gorkhar Chandrashekar" in app_src)

# Profile links
chk("app.py contains LinkedIn profile link",
    "https://www.linkedin.com/in/prajwalshekar/" in app_src)
chk("app.py contains GitHub profile link",
    "https://github.com/PrajwalShekar22" in app_src)

# Synthetic dataset disclosure
chk("app.py contains synthetic PaySim disclosure",
    "synthetic paysis" in app_src.lower() or "synthetic paysim" in app_src.lower()
    or ("synthetic" in app_src.lower() and "paysim" in app_src.lower()))

# Navigation / tabs
chk("app.py uses dcc.Tabs for navigation",
    "dcc.Tabs" in app_src)
chk("app.py has 7 tabs (7 dcc.Tab entries)",
    app_src.count("dcc.Tab(") >= 7)

# Investigation queue filters
chk("app.py has inv-type filter dropdown",
    '"inv-type"' in app_src or "'inv-type'" in app_src)
chk("app.py has inv-tier filter dropdown",
    '"inv-tier"' in app_src or "'inv-tier'" in app_src)

# Threshold dropdown callback
chk("app.py has threshold-select dropdown",
    '"threshold-select"' in app_src or "'threshold-select'" in app_src)

# Dark theme colours
chk("app.py uses dark background colour (#0D1117)",
    "#0D1117" in app_src)
chk("app.py uses dark card colour (#161B22)",
    "#161B22" in app_src)

# Risk-ranking caveat banner
chk("app.py contains risk-ranking caveat wording",
    "risk-ranking" in app_src.lower() or "risk ranking" in app_src.lower())

# No attribution to external tools
sep("9. ATTRIBUTION / ASSISTANT CHECKS")
FORBIDDEN_ATTRIBUTION = [
    "claude code",
    "chatgpt",
    "ai assistant",
    "coding assistant",
    "anthropic",
]
# Scan only source files in src/ to avoid self-matching
import subprocess as _sp
for term in FORBIDDEN_ATTRIBUTION:
    result = _sp.run(
        ["grep", "-ri", term, str(PROJECT_ROOT / "src"), str(APP_FILE)],
        capture_output=True, text=True,
    )
    found_lines = [l for l in result.stdout.splitlines()
                   if "_verify_" not in l and "14_dashboard_validation" not in l]
    chk(f"No '{term}' attribution in source", len(found_lines) == 0,
        f"{len(found_lines)} match(es)" if found_lines else "")

# ── Summary ────────────────────────────────────────────────────────────────
sep("SUMMARY")
fails = [r for r in results if r[0] == "FAIL"]
for status, label in results:
    lines.append(f"  {status}  {label}")

all_passed = len(fails) == 0
lines.append("")
lines.append(f"  Total checks : {len(results)}")
lines.append(f"  Passed       : {len(results) - len(fails)}")
lines.append(f"  Failed       : {len(fails)}")
if fails:
    lines.append("  Failed checks:")
    for _, label in fails:
        lines.append(f"    - {label}")
lines.append("")
lines.append(f"Safe to proceed to Step 16: {'yes' if all_passed else 'no'}")
lines.append(f"OVERALL STATUS: {'PASS' if all_passed else 'FAIL'}")

REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

if not all_passed:
    sys.exit(1)

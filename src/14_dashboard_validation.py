"""
Validation script for the Dash fraud operations dashboard (Steps 14, 15, 15B, 15C).
Verifies app.py, dashboard assets, wording, queue diversity, security.
"""

import re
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
    "google.cloud",
    "bigquery",
]

results = []
lines   = []


def chk(label: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    results.append((status, label))
    lines.append(f"  {status}  {label}" + (f"  [{detail}]" if detail else ""))


def sep(title: str) -> None:
    lines.append(f"\n{'='*72}\n  {title}\n{'='*72}")


lines.append("DASHBOARD APP VALIDATION REPORT — Steps 14 + 15 + 15B + 15C")
lines.append("=" * 80)
lines.append("Project  : FinTech Fraud Risk Operations Intelligence Platform")
lines.append("Framework: Dash + Plotly")
lines.append(f"Asset directory: {ASSETS_DIR.relative_to(PROJECT_ROOT)}")
lines.append("")

# ── 1. app.py existence ────────────────────────────────────────────────────
sep("1. FILE EXISTENCE")
chk("app.py exists", APP_FILE.exists())

if not APP_FILE.exists():
    lines.append("\nFATAL: app.py does not exist — cannot continue validation.")
    REPORT_PATH.write_text("\n".join(lines))
    print("\n".join(lines))
    sys.exit(1)

app_src = APP_FILE.read_text(encoding="utf-8")

# ── 2. Framework imports ────────────────────────────────────────────────────
sep("2. FRAMEWORK IMPORTS")
chk("app.py imports Dash",
    "from dash import" in app_src or "import dash" in app_src)
chk("app.py imports Plotly",
    "import plotly" in app_src or "from plotly" in app_src)
chk("app.py references reports/dashboard_assets",
    "reports/dashboard_assets" in app_src or "dashboard_assets" in app_src)

# ── 3. Forbidden references ─────────────────────────────────────────────────
sep("3. FORBIDDEN REFERENCE CHECKS")
for forbidden in FORBIDDEN_IN_APP:
    in_src = forbidden.lower() in app_src.lower()
    chk(f"app.py does NOT reference: {forbidden}", not in_src,
        "found in source" if in_src else "")

# ── 4. Score wording (app.py) ───────────────────────────────────────────────
sep("4. SCORE WORDING — APP.PY")
chk("app.py contains 'fraud risk score'",
    "fraud risk score" in app_src.lower())
chk("app.py does NOT contain 'fraud probability'",
    "fraud probability" not in app_src.lower())
chk("app.py does NOT contain 'fraud probabilities'",
    "fraud probabilities" not in app_src.lower())

# ── 5. Score wording (dashboard asset CSVs) ────────────────────────────────
sep("5. SCORE WORDING — DASHBOARD ASSET CSVs")
for fname in REQUIRED_ASSETS:
    path = ASSETS_DIR / fname
    if path.exists():
        csv_text = path.read_text(encoding="utf-8").lower()
        chk(f"CSV clean — no 'fraud probability': {fname}",
            "fraud probability" not in csv_text,
            "found" if "fraud probability" in csv_text else "")
        chk(f"CSV clean — no 'fraud probabilities': {fname}",
            "fraud probabilities" not in csv_text,
            "found" if "fraud probabilities" in csv_text else "")

# ── 6. Dashboard asset files ────────────────────────────────────────────────
sep("6. DASHBOARD ASSET VALIDATION")
for fname in REQUIRED_ASSETS:
    path = ASSETS_DIR / fname
    exists = path.exists()
    chk(f"asset exists: {fname}", exists)
    if exists:
        df = pd.read_csv(path)
        chk(f"asset non-empty: {fname}", len(df) > 0, f"{len(df)} rows")

# ── 7. Investigation queue quality ──────────────────────────────────────────
sep("7. INVESTIGATION QUEUE QUALITY")
inv_path = ASSETS_DIR / "investigation_queue_sample.csv"
if inv_path.exists():
    inv_df = pd.read_csv(inv_path)
    chk("investigation_queue: exactly 500 rows",
        len(inv_df) == 500, f"got {len(inv_df)}")
    chk("investigation_queue: no nameOrig column",
        "nameOrig" not in inv_df.columns)
    chk("investigation_queue: no nameDest column",
        "nameDest" not in inv_df.columns)
    if "risk_score" in inv_df.columns:
        chk("investigation_queue: risk_score in [0,1]",
            inv_df["risk_score"].between(0, 1).all())
        chk("investigation_queue: more than 10 unique risk_score values",
            inv_df["risk_score"].nunique() > 10,
            f"got {inv_df['risk_score'].nunique()} unique values")
    if "risk_tier" in inv_df.columns:
        n_tiers = inv_df["risk_tier"].nunique()
        chk("investigation_queue: at least 3 distinct risk tiers",
            n_tiers >= 3, f"got {n_tiers} tiers")
    if "top_risk_reason" in inv_df.columns and "risk_tier" in inv_df.columns:
        low_rows = inv_df[inv_df["risk_tier"] == "Low"]
        bad_low = low_rows["top_risk_reason"].str.lower().eq("high-value transaction").sum()
        chk("investigation_queue: Low rows do not use bare 'High-value transaction'",
            bad_low == 0, f"{bad_low} bad rows" if bad_low > 0 else "")

# ── 8. Syntax check ─────────────────────────────────────────────────────────
sep("8. SYNTAX CHECK")
syntax_result = subprocess.run(
    [sys.executable, "-m", "py_compile", str(APP_FILE)],
    capture_output=True, text=True,
)
syntax_ok = syntax_result.returncode == 0
chk("app.py compiles without syntax errors", syntax_ok,
    syntax_result.stderr.strip() if not syntax_ok else "")
lines.append(f"  py_compile returncode: {syntax_result.returncode}")
if syntax_result.stderr:
    lines.append(f"  stderr: {syntax_result.stderr.strip()}")

# ── 9. Executive KPI score label ────────────────────────────────────────────
sep("9. EXECUTIVE KPI SCORE LABEL")
kpi_path = ASSETS_DIR / "executive_kpis.csv"
if kpi_path.exists():
    kpi_df = pd.read_csv(kpi_path)
    chk("executive_kpis.csv: 1 row", len(kpi_df) == 1, f"got {len(kpi_df)}")
    if len(kpi_df) == 1 and "score_label" in kpi_df.columns:
        chk("executive_kpis.csv: score_label = 'fraud risk score'",
            str(kpi_df["score_label"].iloc[0]).strip().lower() == "fraud risk score",
            kpi_df["score_label"].iloc[0])

# ── 10. Professional UI checks ──────────────────────────────────────────────
sep("10. PROFESSIONAL UI CHECKS (Steps 15 + 15B + 15C)")
chk("app.py contains copyright: © 2026 Prajwal Gorkhar Chandrashekar",
    "© 2026 Prajwal Gorkhar Chandrashekar" in app_src)
chk("app.py contains LinkedIn profile link",
    "https://www.linkedin.com/in/prajwalshekar/" in app_src)
chk("app.py contains GitHub profile link",
    "https://github.com/PrajwalShekar22" in app_src)
chk("app.py contains synthetic PaySim disclosure",
    "synthetic" in app_src.lower() and "paysim" in app_src.lower())
chk("app.py uses dcc.Tabs for navigation",
    "dcc.Tabs" in app_src)
chk("app.py has 7 tabs",
    app_src.count("dcc.Tab(") >= 7)
chk("app.py has inv-type filter dropdown",
    '"inv-type"' in app_src or "'inv-type'" in app_src)
chk("app.py has inv-tier filter dropdown",
    '"inv-tier"' in app_src or "'inv-tier'" in app_src)
chk("app.py has threshold-select dropdown",
    '"threshold-select"' in app_src or "'threshold-select'" in app_src)
chk("app.py uses professional light background (#F8FAFC)",
    "#F8FAFC" in app_src or "#F6F8FB" in app_src)
chk("app.py uses white card (#FFFFFF)",
    "#FFFFFF" in app_src)
chk("app.py contains risk-ranking / not calibrated caveat wording",
    "not calibrated" in app_src.lower() or "risk-ranking" in app_src.lower())

# ── 11. Attribution / token scans ───────────────────────────────────────────
sep("11. ATTRIBUTION AND TOKEN CHECKS")
FORBIDDEN_ATTRIBUTION = [
    "claude code", "chatgpt", "ai assistant",
    "coding assistant", "anthropic", "openai",
]
for term in FORBIDDEN_ATTRIBUTION:
    result = subprocess.run(
        ["grep", "-ri", term, str(PROJECT_ROOT / "src"), str(APP_FILE)],
        capture_output=True, text=True,
    )
    found_lines = [
        l for l in result.stdout.splitlines()
        if "_verify_" not in l and "14_dashboard_validation" not in l
    ]
    chk(f"No '{term}' attribution in source",
        len(found_lines) == 0,
        f"{len(found_lines)} match(es)" if found_lines else "")

_this_file = Path(__file__).name
TOKEN_PATTERNS = ["ya29", "KGAT_", "private_key", "client_secret"]
for tok in TOKEN_PATTERNS:
    result = subprocess.run(
        ["grep", "-r", tok, str(PROJECT_ROOT / "src"), str(APP_FILE)],
        capture_output=True, text=True,
    )
    found_lines = [
        l for l in result.stdout.splitlines()
        if _this_file not in l and "_verify_" not in l
    ]
    chk(f"No token pattern '{tok}' in source",
        len(found_lines) == 0,
        f"{len(found_lines)} match(es)" if found_lines else "")

# ── 12. Safe tracked files ──────────────────────────────────────────────────
sep("12. GIT SAFETY CHECK")
unsafe_patterns = [
    r"data/raw/.*\.csv", r"data/raw/.*\.zip",
    r"data/interim/.*\.parquet", r"data/processed/.*\.parquet",
    r"models/.*\.(joblib|pkl)", r"mlruns/", r"mlartifacts/",
    r"\.json$", r"\.key$", r"\.env$",
]
ls_result = subprocess.run(
    ["git", "ls-files"],
    capture_output=True, text=True,
    cwd=str(PROJECT_ROOT),
)
tracked = ls_result.stdout.splitlines()
for pattern in unsafe_patterns:
    matches = [f for f in tracked if re.search(pattern, f)]
    chk(f"No tracked unsafe files matching: {pattern}",
        len(matches) == 0,
        f"{len(matches)} found: {matches[:3]}" if matches else "")

# ── Summary ─────────────────────────────────────────────────────────────────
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
lines.append(f"Safe to proceed to screenshot QA: {'yes' if all_passed else 'no'}")
lines.append(f"OVERALL STATUS: {'PASS' if all_passed else 'FAIL'}")

REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

if not all_passed:
    sys.exit(1)

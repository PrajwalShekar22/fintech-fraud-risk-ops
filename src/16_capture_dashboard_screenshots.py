"""
Step 16 — Dashboard screenshot capture using Playwright headless Chromium.
Captures all required portfolio evidence screenshots.
"""

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE        = Path(__file__).resolve().parents[1]
SCREENSHOTS = BASE / "reports" / "screenshots"
SCREENSHOTS.mkdir(parents=True, exist_ok=True)

DASH_URL  = "http://127.0.0.1:8050"
VIEWPORT  = {"width": 1440, "height": 900}
TAB_WAIT  = 2000   # ms for Dash callbacks after tab click
DD_WAIT   = 1800   # ms after dropdown selection


def wait_for_server(max_wait: int = 30) -> None:
    deadline = time.time() + max_wait
    while time.time() < deadline:
        try:
            urllib.request.urlopen(DASH_URL, timeout=2)
            print(f"  Dashboard ready at {DASH_URL}")
            return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Dashboard did not start within {max_wait}s")


def click_tab(page, label: str) -> None:
    """Click a dcc.Tab by its visible text label."""
    page.locator(".tab span", has_text=label).first.click()
    page.wait_for_timeout(TAB_WAIT)
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(200)


def select_dropdown(page, dd_id: str, value: str) -> None:
    """Select a value in a Dash dcc.Dropdown (react-select)."""
    # Open the dropdown by clicking its control area
    ctrl = page.locator(f"#{dd_id} .Select-control, #{dd_id} .dropdown .Select-control")
    if ctrl.count() == 0:
        # Newer react-select uses different classes
        ctrl = page.locator(f"#{dd_id}")
    ctrl.first.click()
    page.wait_for_timeout(500)

    # Find and click the matching option
    option = page.locator(
        f".Select-menu-outer .Select-option, "
        f"[class*='option'], .VirtualizedSelectOption",
        has_text=value
    )
    if option.count() == 0:
        # Fallback: find text in the open menu
        option = page.get_by_role("option", name=value)
    if option.count() == 0:
        option = page.locator(f"text='{value}'").first
    option.first.click()
    page.wait_for_timeout(DD_WAIT)


def save(page, filename: str) -> Path:
    out = SCREENSHOTS / filename
    page.screenshot(path=str(out), full_page=True)
    size = out.stat().st_size
    print(f"  Saved: {filename}  ({size:,} bytes)")
    return out


def capture_all() -> list[str]:
    from playwright.sync_api import sync_playwright

    created = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        ctx = browser.new_context(viewport=VIEWPORT)
        page = ctx.new_page()

        print("  Loading dashboard...")
        page.goto(DASH_URL, wait_until="networkidle", timeout=30_000)
        page.wait_for_timeout(3000)

        # 00 — full-page (optional)
        out = save(page, "00_dashboard_full_page.png")
        created.append(out.name)

        # 01 — Executive Overview (already default tab)
        click_tab(page, "Executive Overview")
        out = save(page, "01_executive_overview.png")
        created.append(out.name)

        # 02 — Threshold Explorer
        click_tab(page, "Threshold Explorer")
        out = save(page, "02_threshold_explorer.png")
        created.append(out.name)

        # 03 — Review Queue
        click_tab(page, "Review Queue")
        out = save(page, "03_review_queue.png")
        created.append(out.name)

        # 04 — Risk Segments
        click_tab(page, "Risk Segments")
        out = save(page, "04_risk_segments.png")
        created.append(out.name)

        # 05 — Explainability
        click_tab(page, "Explainability")
        out = save(page, "05_explainability.png")
        created.append(out.name)

        # 06 — Investigation Queue (all rows, default filters)
        click_tab(page, "Investigation Queue")
        out = save(page, "06_investigation_queue_all.png")
        created.append(out.name)

        # 07 — Investigation Queue filtered (CASH_OUT + High tier)
        try:
            select_dropdown(page, "inv-type", "CASH_OUT")
            select_dropdown(page, "inv-tier", "High")
        except Exception as e:
            print(f"  Warning: dropdown interaction failed ({e}); saving current state")
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(300)
        out = save(page, "07_investigation_queue_filtered.png")
        created.append(out.name)

        # 08 — Caveats & Docs (scroll to footer)
        click_tab(page, "Caveats & Docs")
        # scroll to bottom to show footer
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        page.wait_for_timeout(500)
        out = save(page, "08_caveats_docs_footer.png")
        created.append(out.name)

        browser.close()

    return created


def main() -> None:
    app_py = BASE / "app.py"
    print("Starting Dash app...")
    proc = subprocess.Popen(
        [sys.executable, str(app_py)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_server()
        created = capture_all()
        print(f"\n  Total screenshots: {len(created)}")
        total = sum((SCREENSHOTS / n).stat().st_size for n in created)
        print(f"  Total size: {total/1024:.0f} KB")
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        print("  Dash app stopped.")


if __name__ == "__main__":
    main()

"""Launch the actual workbench in an isolated Edge instance, exercise controls, take screenshots."""

import socket
import sys
import threading
import time
from pathlib import Path

import uvicorn
from playwright.sync_api import expect, sync_playwright

from torchtcad.studio import create_app

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "validation/ui").resolve()
folder.mkdir(exist_ok=True, parents=True)
quick = "--quick" in sys.argv
data = folder / "runs"
sock = socket.socket()
sock.bind(("127.0.0.1", 0))
port = sock.getsockname()[1]
server = uvicorn.Server(
    uvicorn.Config(create_app(data), log_level="error", host="127.0.0.1", port=port)
)
runner = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
runner.start()
for _ in range(100):
    if server.started:
        break
    time.sleep(0.05)
errors = []


def verify(page):
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "console",
        lambda msg: print("console", msg.text[:180], flush=True) if msg.type == "error" else None,
    )
    page.on("response", lambda r: print("http", r.status, r.url[:135]) if r.status > 399 else None)
    page.set_default_timeout(17000)
    page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
    page.wait_for_timeout(500)

    def val(q):
        return page.locator(q).text_content()

    def snap(name):
        page.wait_for_timeout(250)
        page.screenshot(path=str(folder / (name + ".png")))
        print(name, val("#stateBadge"), val("#footText"), errors, flush=True)

    snap("Studio")
    page.locator("#field").select_option("phi_V")
    page.click("button[data-plane=xy]")
    page.click("#meshBtn")
    page.locator("#biasValue").fill("7")
    page.click("[data-table=ac]")
    snap("fields")
    page.click("[data-mode=design]")
    snap("optimization")
    if quick:
        page.click("[data-mode=device]")
        page.set_viewport_size({"width": 1250, "height": 760})
        page.click("#reset")
        snap("compact")
        page.set_viewport_size({"width": 412, "height": 890})
        snap("narrow")
        return
    page.click("[data-mode=device]")
    page.click("#reset")
    page.select_option("#backend", "cpu")
    page.select_option("[name=template]", "gaa3d")
    expect(page.locator("[name=body]")).to_have_value("bulk")
    page.select_option("[name=leakage]", "both")
    page.fill("[name=steps]", "2")
    page.locator("[name=steps]").press("Tab")
    page.fill("[name=drain]", "0.05")
    page.locator("[name=drain]").press("Tab")
    page.fill("[name=stop]", "0.05")
    page.locator("[name=stop]").press("Tab")
    expect(page.locator("#stateBadge")).to_have_text("Mesh ready", timeout=30000)
    snap("gaa3d-preview")
    page.click("#runBtn")
    expect(page.locator("#stateBadge")).to_have_text("Solved", timeout=240000)
    expect(page.locator("#metrics")).to_contain_text("Lateral substrate")
    page.locator("#field").select_option("phi_V")
    page.click("button[data-plane=xy]")
    snap("gaa3d-bulk")
    page.select_option("[name=body]", "isolated")
    page.select_option("[name=stackOperator]", "stackdg-anchored")
    expect(page.locator("#stateBadge")).to_have_text("Mesh ready", timeout=30000)
    page.click("#runBtn")
    expect(page.locator("#stateBadge")).to_have_text("Solved", timeout=300000)
    expect(page.locator("#dataTable tbody tr")).to_have_count(2)
    snap("stackdg")
    page.select_option("[name=template]", "pn")
    page.wait_for_function('document.getElementById("stateBadge").textContent.includes("Mesh")')
    page.fill("[name=steps]", "6")
    page.locator("[name=steps]").press("Tab")
    page.wait_for_timeout(250)
    page.click("#runBtn")
    expect(page.locator("#stateBadge")).to_have_text("Solved", timeout=90000)
    expect(page.locator("#dataTable tbody tr")).to_have_count(6)
    page.click("#scales [data-scale=log]")
    snap("diode")
    page.click("#exportBtn")
    with page.expect_download() as download:
        page.click("button[data-export=archive]")
    download.value.save_as(folder / "diode.zip")
    page.select_option("[name=template]", "gaa")
    page.locator("[name=learned]").check()
    page.wait_for_timeout(550)
    print("sM", val("#stateBadge"), val("#footText"), flush=True)
    page.click("#runBtn")
    expect(page.locator("#stateBadge")).to_have_text("Solved", timeout=90000)
    snap("learned")
    page.select_option("[name=closure]", "sweep")
    page.fill("[name=drain]", "0.35")
    page.locator("[name=drain]").press("Tab")
    page.wait_for_timeout(580)
    page.click("#runBtn")
    expect(page.locator("#stateBadge")).to_have_text("Solved", timeout=90000)
    page.click("[data-table=ac]")
    expect(page.locator("#dataTable tbody tr")).to_have_count(45)
    page.select_option("#field", "J_A_cm2")
    page.click("button[data-plane=xz]")
    snap("bias-AC")
    page.click("[data-mode=batch]")
    page.fill("[name=values]", "18,22")
    page.locator("[name=values]").press("Tab")
    page.click("#runBtn")
    expect(page.locator("#stateBadge")).to_have_text("Dataset ready", timeout=90000)
    snap("batch")
    page.locator('#batchView tr[data-i="1"]').click()
    expect(page.locator("#stateBadge")).to_have_text("Solved", timeout=90000)
    page.click("#editBtn")
    page.click("#deckApply")
    expect(page.locator("#stateBadge")).to_have_text("Mesh ready", timeout=45000)
    page.click("#runs")
    expect(page.locator("#modalBody [data-id]").first).to_be_visible()
    page.locator("#modalBody [data-id]").first.click()
    page.wait_for_timeout(320)
    page.click("[data-mode=design]")
    page.fill("[name=maxiter]", "8")
    page.locator("[name=maxiter]").press("Tab")
    page.fill("[name=fine]", "1.0")
    page.locator("[name=fine]").press("Tab")
    if not page.locator("#backend option[value=cuda]").is_disabled():
        page.select_option("#backend", "cuda")
    page.click("#runBtn")
    expect(page.locator("#stateBadge")).to_have_text("Design run", timeout=180000)
    snap("live-design")
    page.click("button[data-case=optimized]")
    expect(page.locator("#stateBadge")).to_have_text("Solved", timeout=60000)
    snap("optimized")
    page.select_option("[name=template]", "stack")
    page.wait_for_timeout(480)
    page.select_option("[name=resolution]", "0.5")
    page.fill("[name=steps]", "3")
    page.locator("[name=steps]").press("Tab")
    page.check("[name=quantum]")
    page.check("[name=fermi]")
    page.wait_for_timeout(500)
    snap("stack-geometry")
    page.click("#runBtn")
    expect(page.locator("#stateBadge")).to_have_text("Solved", timeout=240000)
    page.select_option("#field", "phi_V")
    page.click("button[data-plane=xy]")
    snap("stack-field")
    page.select_option("[name=template]", "wire")
    page.wait_for_timeout(700)
    page.fill("[name=steps]", "4")
    page.locator("[name=steps]").press("Tab")
    page.wait_for_timeout(600)
    snap("wire")
    page.click("#runBtn")
    expect(page.locator("#stateBadge")).to_have_text("Solved", timeout=90000)
    expect(page.locator("#viewStatus")).to_contain_text("radial")
    page.select_option("#field", "phi_V")
    snap("wire-field")
    page.click("[data-mode=validation]")
    page.select_option("[name=suite]", "bias")
    snap("validation")
    page.click("[data-mode=design]")
    page.click("[data-load-study=delay]")
    expect(page.locator("[name=objective]")).to_have_value("delay")
    snap("charge-design")
    page.click("[data-mode=device]")
    page.click("#reset")
    page.set_viewport_size({"width": 1190, "height": 736})
    snap("compact")
    page.set_viewport_size({"width": 412, "height": 890})
    snap("narrow")


try:
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="msedge",
            headless=True,
            args=["--disable-gpu", "--disable-background-networking", "--no-first-run"],
        )
        page = browser.new_page(
            viewport={"width": 1500, "height": 935}, device_scale_factor=1, accept_downloads=True
        )
        try:
            verify(page)
        except Exception:
            page.screenshot(path=str(folder / "error.png"))
            print("errors", errors, flush=True)
            raise
        finally:
            browser.close()
    if errors:
        raise AssertionError(errors)
finally:
    server.should_exit = True
    runner.join(timeout=8)
    print("UI check finished", flush=True)

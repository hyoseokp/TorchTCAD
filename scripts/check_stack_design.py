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
    page.click("[data-mode=design]")
    page.select_option("#backend", "cpu")
    page.select_option("[name=study]", "stackdg-anchored")
    expect(page.locator("#designView")).to_contain_text("StackDG corrects")
    expect(page.locator("[name=reference]")).to_have_value("intermediate")
    snap("learned-setup")
    page.select_option("[name=study]", "bulk")
    expect(page.locator("[name=screen]")).to_have_value("tiny")
    page.select_option("[name=screen]", "coarse")
    expect(page.locator("[name=reference]")).to_have_value("intermediate")
    page.select_option("[name=screen]", "tiny")
    page.select_option("[name=reference]", "coarse")
    expect(page.locator("#designView")).to_contain_text("Three-sheet")
    snap("bulk-setup")
    if quick:
        return
    page.click("#runBtn")
    page.wait_for_function(
        """() => document.getElementById('stateBadge').textContent==='Design run' ||
        document.getElementById('stateBadge').textContent==='Stopped'""",
        timeout=1200000,
    )
    snap("checked")
    expect(page.locator("#stateBadge")).to_have_text("Design run")
    expect(page.locator("#designView")).to_contain_text("8,759 nodes")
    expect(page.locator("#designView")).to_contain_text("Si section")
    for k in ("optimized", "initial"):
        page.click("[data-case=" + k + "]")
        expect(page.locator("#stateBadge")).to_have_text("Solved", timeout=45000)
        snap(k)
        page.click("[data-mode=design]")
    page.select_option("[name=study]", "single")
    expect(page.locator("[name=objective]")).to_have_value("drive")
    snap("legacy")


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

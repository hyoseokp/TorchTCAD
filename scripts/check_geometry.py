"""Exercise the geometry explorer on a desktop and on a narrow viewport."""

import csv
import json
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

file = Path(sys.argv[1]).resolve()
errors = []
with sync_playwright() as pw:
    b = pw.chromium.launch(
        channel="msedge", headless=True, args=["--disable-gpu", "--disable-background-networking"]
    )
    pg = b.new_page(viewport={"width": 1500, "height": 1020}, accept_downloads=True)
    pg.set_default_timeout(12000)
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("request", lambda r: errors.append(r.url) if r.url.startswith(("http", "https")) else None)
    pg.goto(file.as_uri())
    try:
        pg.wait_for_selector("#scatter g.dot")
        pg.screenshot(path=str(file.parent / "GAA_Explorer.png"))
        a = pg.locator("#scatter g.dot").count()
        assert a > 40
        pg.click("#pin")
        pg.click("#next")
        assert pg.locator("#plot .graph path[stroke-dasharray]").count() == 1
        pg.select_option("#split", "all")
        pg.select_option("#metric", "1")
        pg.select_option("#axis", "0")
        pg.select_option("#tone", "-1")
        pg.select_option("#vd", "0")
        pg.click("#spearman")
        pg.click('button[data-col="2"]')
        pg.locator("#scatter .dot").nth(9).click(force=True)
        pg.select_option("#curve", "3")
        assert pg.locator("#raw tbody tr").count() == 29
        n = pg.locator("#scatter g.dot").count()
        with tempfile.TemporaryDirectory() as temp:
            pg.fill("#budget", "0")
            assert pg.locator("#pick").is_disabled()
            pg.fill("#budget", "0.5")
            pg.select_option("#goal", "delay")
            chosen = pg.locator("#pickResult b").inner_text()
            pg.click("#pick")
            assert pg.locator("#device option:checked").inner_text() == chosen
            with pg.expect_download() as deck:
                pg.click("#deck")
            target = Path(temp) / "deck.json"
            deck.value.save_as(target)
            obj = json.loads(target.read_bytes())
            assert obj["template"] == "gaa" and obj["sweep"]["fixed"]["drain"] == 0.05
            assert len(obj["sweep"]["values"]) == 29
            for name, expected in [("allcsv", n * 58), ("single", 29)]:
                with pg.expect_download() as download:
                    pg.click("#" + name)
                dst = Path(temp) / (name + ".csv")
                download.value.save_as(dst)
                table = list(csv.DictReader(dst.open(encoding="utf8")))
                assert len(table) == expected, (name, n, len(table))
        for kind in range(8):
            pg.select_option("#metric", str(kind))
            assert pg.locator("#scatter svg").count() == 1
        for c in range(7):
            pg.select_option("#curve", str(c))
        pg.set_viewport_size({"width": 410, "height": 890})
        pg.wait_for_timeout(260)
        assert pg.locator("#scatter .dot").count() == n
        assert pg.locator("body").evaluate("(e)=>e.scrollWidth") <= 410
        assert not errors, errors
        print(
            "Passed DOM, geometry selection, all metrics, pinning, narrow layout, and both CSV downloads",
            n,
            a,
            flush=True,
        )
    except Exception:
        print("Browser errors", errors, flush=True)
        pg.screenshot(path=str(file.parent / "geometry_error.png"))
        raise
    finally:
        b.close()

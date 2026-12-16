"""Select a sampled geometry in the offline viewer and replay its exported deck."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from torchtcad import load
from torchtcad.results import metadata, verify


def test(file, out, backend, channel):
    errors = []
    with tempfile.TemporaryDirectory(prefix="candidate-") as tmp:
        folder = Path(tmp)
        with sync_playwright() as p:
            browser = p.chromium.launch(
                channel=channel,
                headless=True,
                args=["--disable-gpu", "--disable-background-networking"],
            )
            page = browser.new_page(viewport={"width": 1500, "height": 1000}, accept_downloads=True)
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.goto(file.resolve().as_uri())
            page.wait_for_selector("#scatter .dot")
            page.fill("#budget", "0.5")
            page.select_option("#goal", "drive")
            selected = page.locator("#pickResult b").inner_text()
            page.click("#pick")
            if page.locator("#device option:checked").inner_text() != selected:
                raise AssertionError("Selection differs from the best sampled candidate")
            for field, name in [("deck", "selected.json"), ("single", "curve.csv")]:
                with page.expect_download() as download:
                    page.click("#" + field)
                download.value.save_as(folder / name)
            browser.close()
        if errors:
            raise RuntimeError(errors)
        with (folder / "curve.csv").open(encoding="utf8") as f:
            reference = list(csv.DictReader(f))
        assert len(reference) == 29
        assert all(q["design_id"] == selected and q["split"] == "train" for q in reference)
        assert float(reference[0]["Id_A"]) <= 0.5e-12
        args = [
            sys.executable,
            "-m",
            "torchtcad",
            "run",
            str(folder / "selected.json"),
            "--frequencies",
            "1000000",
            "--backend",
            backend,
            "--strict",
            "-o",
            str(folder / "test"),
        ]
        call = subprocess.run(
            args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, text=True
        )
        if call.returncode:
            raise RuntimeError(call.stderr)
        assert json.loads(call.stdout)["ok"]
        current = load(folder / "test")
        assert current.ok and verify(folder / "test")["status"] == "accepted"
        t = current.device.terminals
        gate = t.index("gate")
        drain = t.index("drain")
        observed = dict(
            Vg_V=current.voltage(),
            Id_A=current.current(),
            Qg_C=current.charge(),
            Cgg_F=np.array([s["C_F"][gate][gate] for s in current.ac]),
            gm_S=np.array([s["G_S"][drain][gate] for s in current.ac]),
        )
        discrepancy = {}
        for field, data in observed.items():
            target = np.array([float(row[field]) for row in reference])
            rel = float(np.linalg.norm(data - target) / np.linalg.norm(target))
            discrepancy[field] = rel
            if rel > 1.0e-6 or not np.isfinite(data).all():
                raise ArithmeticError((field, rel))
        result = dict(
            backend=backend,
            selected=selected,
            limit_pA=0.5,
            criterion="highest drive in training split",
            points=29,
            frequency_Hz=1.0e6,
            deck=json.loads((folder / "selected.json").read_bytes()),
            discrepancies_rel_L2=discrepancy,
            provenance=metadata(),
            ok=True,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2)
        print("Verified saved device", selected, discrepancy)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--out", type=Path, default=Path("validation/replay_candidate.json"))
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--channel", default="msedge")
    args = p.parse_args()
    test(args.file, args.out, args.backend, args.channel)

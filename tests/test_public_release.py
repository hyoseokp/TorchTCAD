"""Validate the user-visible release and offline citations."""

import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import torchtcad

ROOT = Path(__file__).resolve().parents[1]


def test_packaged_citations():
    rec = torchtcad.citation()
    assert rec["version"] == metadata.version("torchtcad")
    assert rec["repository"] == "https://github.com/hyoseokp/TorchTCAD"
    assert rec["url"] == rec["repository"] + "/releases/tag/v" + rec["version"]
    assert rec["doi"] is None
    for fmt, suffix in [("cff", "cff"), ("bibtex", "bib")]:
        p = subprocess.run(
            [sys.executable, "-m", "torchtcad", "cite", "--format", fmt],
            stdout=subprocess.PIPE,
            check=True,
            text=True,
        )
        assert p.stdout.strip() == (ROOT / ("CITATION." + suffix)).read_text(encoding="utf8").strip()
    assert torchtcad.capabilities()["citation"] == rec


def test_cli_ownership_and_help():
    entries = metadata.distribution("torchtcad").entry_points
    assert {e.name for e in entries if e.group == "console_scripts"} == {"torchtcad"}
    result = subprocess.check_output([sys.executable, "-m", "torchtcad", "--version"], text=True)
    assert result.strip() == "TorchTCAD " + torchtcad.__version__
    cfg = json.loads((ROOT / "mcp.example.json").read_bytes())
    assert "torchtcad[mcp]==" + torchtcad.__version__ in cfg["mcpServers"]["torchtcad"]["args"]

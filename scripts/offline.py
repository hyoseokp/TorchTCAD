"""Build a self-contained read-only browser for the bundled numerical examples."""

import json
import sys
from pathlib import Path

base = Path(__file__).resolve().parents[1] / "src" / "torchtcad"
web = base / "web"
read = lambda name: (web / name).read_text(encoding="utf8")
embed = {
    code: json.loads((base / "data" / (code + ".json")).read_text(encoding="utf8"))
    for code in ["gaa", "design", "learned", "dimensions", "delay", "validation"]
}
embed["ihp_license"] = (base / "data" / "IHP-LICENSE.txt").read_text(encoding="utf8")
payload = json.dumps(embed, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
    "<", "\\u003c"
)
src = read("index.html")
src = src.replace(
    '<link rel="stylesheet" href="studio.css">', "<style>" + read("studio.css") + "</style>"
)
src = src.replace(
    '<script src="render.js"></script>',
    "<script>window.TC_DEMO=" + payload + ";</script>\n<script>" + read("render.js") + "</script>",
)
src = src.replace(
    '<script src="validation.js"></script>', "<script>" + read("validation.js") + "</script>"
)
src = src.replace('<script src="studio.js"></script>', "<script>" + read("studio.js") + "</script>")
src = src.replace(
    "<title>TorchTCAD · Device Studio</title>", "<title>TorchTCAD · GAA results archive</title>"
)
destination = Path(sys.argv[1] if len(sys.argv) > 1 else "TorchTCAD_Explorer.html")
destination.write_text(src, encoding="utf8")
print(destination.name, destination.stat().st_size)

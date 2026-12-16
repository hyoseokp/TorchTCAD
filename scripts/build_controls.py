"""Compact independent numerical controls without a DEVSIM runtime dependency."""

import json
from pathlib import Path

from torchtcad.device import canonical


def run(folder, target):
    diode = json.loads((folder / "devsim_diode.json").read_bytes())
    sheet = json.loads((folder / "design" / "devsim_reference_.68_fp64.json").read_bytes())
    if sheet["extended"] or not diode["extended"]:
        raise ValueError("Use FP64 GAA and extended diode references")
    controls = dict(
        reference="DEVSIM",
        version=sheet["solver"],
        pn=diode,
        gaa=dict(
            precision="fp64",
            device=sheet["config"],
            gate_V=[q["Vg"] for q in sheet["rows"]],
            drain_A=[q["Id_A"] for q in sheet["rows"]],
            potential_V=[q["phi"] for q in sheet["rows"]],
        ),
    )
    target.write_text(canonical(controls), encoding="utf8")


if __name__ == "__main__":
    run(Path("validation"), Path("src/torchtcad/data/controls.json"))

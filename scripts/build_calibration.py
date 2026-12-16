"""Write a tiny self-contained synthetic recovery example."""

import json
from pathlib import Path

from torchtcad import example, simulate
from torchtcad.device import bias_points, sweep


def build():
    controls = dict(
        parameters={
            "parameters.eot_nm": dict(min=0.8, initial=1.5, max=3.0),
            "parameters.workfunction_V": dict(min=-0.15, initial=0.0, max=0.15),
        },
        curves=[],
    )
    for j, doping in enumerate([-1.0e17, -5.0e16]):
        d = example("moscap", doping_cm3=doping, eot_nm=2.2, workfunction_V=-0.035, resolution=0.5)
        path = bias_points(d, sweep("gate", -0.6, 0.8, 8))
        q = simulate(d, path, strict=True).charge().tolist()
        controls["curves"].append(
            dict(
                name="synthetic" + str(j),
                kind="charge",
                terminal="gate",
                floor=1.0e-17,
                bias=path,
                split="fit" if j == 0 else "test",
                target=q,
                device=dict(template="moscap", parameters=dict(doping_cm3=doping, resolution=0.5)),
            )
        )
    Path("src/torchtcad/examples/calibration.json").write_text(
        json.dumps(controls, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    build()

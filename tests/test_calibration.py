"""Recovery of hidden parameters and holdout isolation."""

import json

import numpy as np
import pytest

from torchtcad import calibrate, example, simulate
from torchtcad.cli import main


def data():
    vg = np.linspace(-0.6, 0.8, 7)
    biases = [dict(gate=v) for v in vg]
    params = {
        "parameters.eot_nm": dict(min=0.9, initial=1.5, max=3.0),
        "parameters.workfunction_V": dict(min=-0.2, initial=0.0, max=0.2),
    }
    cases = []
    for j, dop in enumerate([-1.0e17, -5.0e16]):
        d = example("moscap", resolution=0.45, eot_nm=2.2, doping_cm3=dop, workfunction_V=-0.035)
        q = simulate(d, biases).charge()
        cases.append(
            dict(
                name="sample" + str(j),
                terminal="gate",
                kind="charge",
                floor=1.0e-17,
                split="test" if j else "fit",
                bias=biases,
                target=q.tolist(),
                device=dict(template="moscap", parameters=dict(resolution=0.45, doping_cm3=dop)),
            )
        )
    return dict(parameters=params, curves=cases)


def test_recover_effective_eot(tmp_path):
    inputs = data()
    report = calibrate(inputs, tmp_path / "out", loss="linear")
    assert report["ok"] and report["complete"] and report["jacobian_rank"] == 2
    assert report["parameters"]["parameters.eot_nm"] == pytest.approx(2.2, rel=1.0e-6)
    assert report["parameters"]["parameters.workfunction_V"] == pytest.approx(-0.035, abs=1.0e-6)
    assert report["curves"][1]["relative_L2"] < 1.0e-7
    assert not report["near_bounds"]
    assert len(json.loads((tmp_path / "out" / "history.json").read_text())) >= 2
    with pytest.raises(FileExistsError):
        calibrate(inputs, tmp_path / "out")


def test_holdout_does_not_affect_the_fit():
    inputs = data()
    hidden = inputs["curves"][1]
    hidden["target"] = [value * 2.0 for value in hidden["target"]]
    out = calibrate(inputs)
    assert out["curves"][1]["relative_L2"] == pytest.approx(0.5, abs=2.0e-6)
    assert out["curves"][0]["relative_L2"] < 1.0e-6


def test_measurement_errors():
    a = data()
    a["curves"][0]["target"].pop()
    with pytest.raises(ValueError, match="align"):
        calibrate(a)
    a = data()
    a["curves"][0]["floor"] = 0.0
    with pytest.raises(ValueError, match="floor"):
        calibrate(a)
    a = data()
    a["curves"][0]["split"] = "test"
    with pytest.raises(ValueError, match="empty"):
        calibrate(a)
    a = data()
    a["curves"][0]["device"]["model"] = dict(statistics="unspecified")
    with pytest.raises(ValueError, match="statistics"):
        calibrate(a)


def test_cli_current_fit(tmp_path, capsys):
    bias = [dict(drain=v) for v in (-0.1, 0.0, 0.1)]
    d = example("resistor", dim=1)
    d.model["mu_n_scale"] = 0.65
    y = simulate(d, bias).current()
    ref = dict(
        name="current",
        terminal="drain",
        kind="current",
        bias=bias,
        target=y.tolist(),
        floor=1.0e-14,
        device=dict(template="resistor", parameters=dict(dim=1)),
    )
    inputs = dict(parameters={"model.mu_n_scale": dict(min=0.1, initial=1.0, max=1.7)}, curves=[ref])
    path = tmp_path / "data.json"
    path.write_text(json.dumps(inputs))
    assert main(["calibrate", str(path), "--out", str(tmp_path / "cal")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["parameters"]["model.mu_n_scale"] == pytest.approx(0.65, rel=1.0e-6)

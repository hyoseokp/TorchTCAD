"""Acceptance controls and the numerical data shipped in the wheel."""

import json
from importlib.resources import files

import pytest

from torchtcad import Device
from torchtcad.commands import validate
from torchtcad.qualification import qualify
from torchtcad.splg import SWEEP_SHA256


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_independent_numerical_controls(backend):
    q = qualify(backend)
    assert q["ok"] and len(q["checks"]) == 13
    assert q["reference"] == "DEVSIM"


def test_packaged_device_examples():
    root = files("torchtcad")
    for name in ("diode", "gaa", "finfet", "moscap", "stack", "planar", "idvd", "custom", "wire"):
        raw = root.joinpath("examples").joinpath(name + ".json").read_text(encoding="utf8")
        assert validate(Device.from_dict(json.loads(raw)))["ok"]
    data = root.joinpath("data")
    validation = json.loads(data.joinpath("validation.json").read_bytes())
    assert len(validation["curves"]) == 64 and len(validation["balanced"]["curves"]) == 32
    assert validation["sweep"]["sha256"] == SWEEP_SHA256 and validation["sweep"]["complete"]
    assert len(validation["sweep"]["records"]) == 96
    assert "Apache License" in data.joinpath("IHP-LICENSE.txt").read_text(encoding="utf8")
    for key in ("design", "learned", "dimensions", "delay"):
        run = json.loads(data.joinpath(key + ".json").read_bytes())
        for end in ("initial", "optimized"):
            assert len(run[end]["points"]) == 29
            assert all(p["accepted"] for p in run[end]["points"])
            assert run[end]["nodes"] == 8235
        assert run["verified"]
    assert root.joinpath("web").joinpath("validation.js").is_file()

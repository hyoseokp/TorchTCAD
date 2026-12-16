"""Additional measured quantities and guards on the published operators."""

import hashlib
import json

import numpy as np
import pytest

from torchtcad import example, simulate
from torchtcad.inverse import INITIAL, NAMES, evaluate
from torchtcad.laws import Mobility
from torchtcad.results import hx, replay, verify
from torchtcad.splg import MODELS


@pytest.mark.parametrize("key", list(MODELS))
def test_models_have_the_declared_input_and_output_dimensions(key):
    from importlib import resources

    model, filename, expected = MODELS[key]
    path = resources.files("torchtcad").joinpath("weights").joinpath(filename)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    with np.load(path, allow_pickle=False) as src:
        assert str(src["model"]) == model
        assert src["U"].shape == (4, src["W"].shape[0]) and src["W"].shape[1] == 7
        assert np.all(np.isfinite(src["W"]))


def test_charge_gradient_for_delay_proxy():
    cfg = dict(learned=True, closure="balanced")
    a = evaluate(INITIAL, 0.68, gradient=True, charge_gradient=True, **cfg)
    h = 1.0e-4
    k = "height_nm"
    v = np.eye(4)[NAMES.index(k)]
    b, c = [evaluate(INITIAL + sign * h * v, 0.68, **cfg) for sign in (-1, 1)]
    dq = a["on_gate_gradient"][k] - a["off_gate_gradient"][k]
    assert dq == pytest.approx((c["swing_C"] - b["swing_C"]) / (2 * h), rel=3.0e-5, abs=1.0e-25)
    dlog = dq / a["swing_C"] - a["on_gradient"][k] / a["on_A"]
    assert dlog == pytest.approx(
        np.log(c["delay_proxy_s"] / b["delay_proxy_s"]) / (2 * h), rel=7.0e-5, abs=2e-7
    )


def test_replay_exact_explicit_path(tmp_path):
    device = example("resistor", dim=1)
    r = simulate(
        device,
        [dict(drain=0.0), dict(drain=0.09), dict(drain=0.06)],
        frequencies=[0.0, 1.0e6],
        strict=True,
    )
    r.save(tmp_path / "old")
    assert replay(tmp_path / "old", tmp_path / "copy")["ok"]
    assert verify(tmp_path / "copy")["ac_rows"] == 6
    r = simulate(device, [{}], models=[Mobility(lambda a, b: (1.0, 1.0))])
    r.save(tmp_path / "custom")
    with pytest.raises(ValueError, match="external"):
        replay(tmp_path / "custom", tmp_path / "custom2")


def test_semantic_verification_after_rehash(tmp_path):
    p = tmp_path / "verified"
    simulate(example("resistor", dim=1)).save(p)
    raw = json.loads((p / "result.json").read_text(encoding="utf8"))
    raw["points"][-1]["I_A"]["drain"] *= 2.0
    (p / "result.json").write_text(json.dumps(raw))
    manifest = json.loads((p / "manifest.json").read_text())
    manifest["sha256"]["result.json"] = hx(p / "result.json")
    (p / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="acceptance"):
        verify(p)

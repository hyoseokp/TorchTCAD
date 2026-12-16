"""Process checks and numerical use cases spanning multiple solver components."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from torchtcad import example, simulate
from torchtcad.cli import main
from torchtcad.convergence import compare, refinement, template_study
from torchtcad.device import KB, Q
from torchtcad.interfaces import surface_area
from torchtcad.laws import ContactFlux, Rate
from torchtcad.metrics import metrics
from torchtcad.results import load


def test_stack_normals_and_area():
    d = example("stack", sheets=3, resolution=0.5)
    m = d.mesh()
    for k, sz in zip(("x", "y", "z", "yz"), (0.0, 1680.0, 600.0, 2280.0)):
        a = surface_area(d, m, materials="SiO2", axes=k)
        assert a[m.s :].sum() == 0.0
        assert a.sum() == pytest.approx(sz)
    assert surface_area(d, m, materials="high_k").sum() == 0.0


@pytest.mark.parametrize("dg", [False, True])
def test_resolved_oxide_quantum_and_charge(dg):
    data = []
    for explicit in [False, True]:
        d = example("moscap", explicit=explicit)
        if dg:
            d.model["quantum"] = {"method": "dg", "penetration_nm": 0.45}
        if explicit:
            d.model["interface_charge_cm2"] = {"SiO2": 1.0e11}
        else:
            d.contacts[0]["fixed_charge_cm2"] = 1.0e11
        s = simulate(d, [dict(gate=v) for v in [0.0, 0.4, 0.7]], frequencies=[1e4], strict=True)
        data.append(s)
    a, b = data
    np.testing.assert_allclose(a.charge(), b.charge(), rtol=1.0e-7, atol=2e-24)
    np.testing.assert_allclose(
        [r["C_F"] for r in a.ac], [r["C_F"] for r in b.ac], rtol=1.0e-6, atol=1e-22
    )
    for x, y in zip(a.fields, b.fields):
        np.testing.assert_allclose(x["phi_V"], y["phi_V"][: b.mesh.s], rtol=2.0e-8, atol=5.0e-9)
    if dg:
        assert np.max(abs(b.fields[-1]["Qn_V"])) > 1.0e-4


def test_explicit_surface_recombination():
    d = example("moscap", explicit=True)
    r = simulate(d, [{"gate": 0.2}], models=[Rate(lambda s: 0.0, insulator="SiO2")])
    assert r.ok
    with pytest.raises(ValueError, match="insulator"):
        simulate(d, [{}], models=[Rate(lambda s: 0.0, insulator="other")])


def test_contact_flux_control_and_derivative():
    d = example("resistor", dim=1)
    surface = 0.18
    d.contacts[0].update(kind="schottky", surface_potential_V=surface, sn_cm_s=2.0e6, sp_cm_s=8.0e6)
    spec = [dict(drain=v) for v in (0.01, 0.04001, 0.03999, 0.04)]
    r = simulate(d, spec, frequencies=[0, 1e4])
    vt = KB * d.temperature_K / Q

    def law(s):
        return 2.0e6 * (s.n_cm3 - 1.0e10 * np.exp(s.voltage / vt)), 8.0e6 * (
            s.p_cm3 - 1.0e10 * np.exp(-s.voltage / vt)
        )

    d.contacts[0].update(sn_cm_s=1e7, sp_cm_s=1.0e7)
    model = ContactFlux("source", law)
    obs = simulate(d, spec, frequencies=[0, 1e4], models=[model], strict=True)
    np.testing.assert_allclose(r.current(), obs.current(), rtol=1e-7, atol=2e-19)
    assert obs.ac[-2]["G_S"][0][1] == pytest.approx(
        (obs.current("source")[1] - obs.current("source")[2]) / (2.0e-5), rel=2.0e-5
    )
    with pytest.raises(ValueError, match="Schottky"):
        simulate(d, [{}], models=[ContactFlux("drain", law)])


def test_refine_compare(tmp_path):
    d = {"template": "resistor", "parameters": {"dim": 1}}
    p = tmp_path / "study"
    r = template_study(d, [0.55, 1.0, 1.5], folder=p, frequencies=[1000.0], consecutive=2)
    assert r["ok"] and r["complete"]
    a, b = load(p / "level_00"), load(p / "level_02")
    assert compare(a, b)["passed"]
    b.points[1]["I_A"]["drain"] *= 1.2
    bad = compare(a, b)
    assert not bad["passed"] and bad["observables"]["drain_A"]["worst_index"] == [1]
    b.points[1]["V"]["drain"] += 0.01
    with pytest.raises(ValueError, match="bias"):
        compare(a, b)
    with pytest.raises(ValueError):
        template_study(d, [1.0, 1.0])
    with pytest.raises(ValueError):
        refinement(lambda x: example("resistor", dim=1), [0.5, 1.0])
    with pytest.raises(ValueError):
        template_study(example("pn").to_dict(), [0.5, 1.0])


def test_metric_repeated_gate_export(tmp_path):
    r = simulate(example("double_gate", resolution=0.45), [{"drain": 0.2, "gate": 0.25}] * 2)
    assert "Repeated" in metrics(r)["issues"][0]
    r.save(tmp_path / "repeat")
    assert load(tmp_path / "repeat").ok


def test_refine_cli(tmp_path, capsys):
    p = tmp_path / "study"
    desc = tmp_path / "example.json"
    desc.write_text(json.dumps(dict(template="resistor", parameters=dict(dim=1))))
    assert main(["refine", str(desc), "--out", str(p), "--resolutions", ".45", "1."]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert main(["compare", str(p / "level_00"), str(p / "level_01")]) == 0


def test_splg_checkpoint_release():
    from importlib import resources

    from torchtcad import capabilities
    from torchtcad.splg import SHA256

    payload = resources.files("torchtcad").joinpath("weights").joinpath("gaa_dd.npz").read_bytes()
    assert (
        hashlib.sha256(payload).hexdigest() == SHA256 == capabilities()["gaa_model"]["weights_sha256"]
    )
    assert (
        Path(__file__).resolve().parents[1] / "src/torchtcad/weights/gaa_dd.npz"
    ).read_bytes() == payload


@pytest.mark.cuda
def test_resolved_stack_CUDA():
    d = example("stack", sheets=1, resolution=0.38)
    d.model.update(
        quantum={"method": "dg", "penetration_nm": 0.45, "axes": "yz"},
        statistics="fermi",
        interface_charge_cm2={"SiO2": 3.0e10},
    )
    p = [dict(gate=0.12, drain=0.04)]
    a = simulate(d, p, frequencies=[1e4], linear="superlu", strict=True)
    b = simulate(d, p, frequencies=[1e4], backend="cuda", strict=True)
    np.testing.assert_allclose(a.current(), b.current(), atol=1.0e-18, rtol=2.0e-6)
    np.testing.assert_allclose(a.charge(), b.charge(), rtol=1.0e-7, atol=1.0e-24)

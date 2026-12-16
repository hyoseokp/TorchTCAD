from __future__ import annotations

import numpy as np
import pytest

from torchtcad import example, simulate
from torchtcad.device import EPS0, KB, Q
from torchtcad.laws import Mobility, Rate, Traps
from torchtcad.metrics import metrics, transfer_metrics
from torchtcad.unstructured import simplex_grid


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("simplex", [False, True])
def test_exact_bar(dim, simplex):
    axes = [np.linspace(0, 500, 10), np.linspace(0, 60, 4), np.linspace(0, 100, 6)][:dim]
    dev = simplex_grid(axes, width_nm=100, area_nm2=6000.0) if simplex else example("resistor", dim=dim)
    r = simulate(dev, [{}, dict(drain=0.1)], frequencies=[0.0, 1.0e6], linear="superlu")
    assert r.ok and np.isclose(r.mesh.volume.sum(), 500 * 60 * 100)
    dn = 1.0e23
    n = (dn + np.sqrt(dn * dn + 4.0e32)) / 2
    conductivity = Q * (0.135 * n + 0.048 * 1.0e32 / n)
    g = conductivity * 6.0e-15 / 5.0e-7
    assert abs(r.current()[0]) < 1e-20
    assert r.current()[1] == pytest.approx(0.1 * g, rel=2.0e-9)
    assert r.ac[-1]["G_S"][1][1] == pytest.approx(g, rel=2.0e-9)
    assert r.ac[-1]["C_F"][1][1] == pytest.approx(EPS0 * 11.7 * 6.0e-15 / 5.0e-7, rel=2.0e-7)
    assert r.points[1]["kcl_A"] < 1e-15


@pytest.mark.parametrize("explicit", [False, True])
def test_flat_band_moscap(explicit):
    d = example("moscap", explicit=explicit, eot_nm=1.0, resolution=1.25)
    vt = 300 * KB / Q
    bias = vt * np.arcsinh(-1e17 / (2 * 1.0e10))
    r = simulate(d, [{"gate": bias}], frequencies=[0.0, 0.1], linear="superlu")
    ld = np.sqrt(EPS0 * 11.7 * vt / (Q * np.hypot(1.0e23, 2.0e16)))
    expected = EPS0 * 1e-12 / (1e-9 / 3.9 + ld / 11.7)
    assert abs(r.charge()[0]) < 1e-22
    assert r.ac[0]["dQ_dV_F"][0][0] == pytest.approx(expected, rel=0.005)
    assert r.ac[1]["C_F"][0][0] == pytest.approx(expected, rel=0.005)


def test_oxide_equivalence():
    points = [{"gate": v} for v in (-0.5, 0, 0.4, 0.7)]
    a, b = (
        simulate(example("moscap", explicit=v), points, frequencies=[1000.0]) for v in (False, True)
    )
    np.testing.assert_allclose(a.charge(), b.charge(), rtol=2e-9, atol=1e-26)
    np.testing.assert_allclose(
        [p["C_F"][0][0] for p in a.ac], [p["C_F"][0][0] for p in b.ac], rtol=1e-6
    )


def test_diode_builtin_and_reversal():
    dev = example("pn", intervals=161)
    s = simulate(dev, [{}, dict(anode=0.3), dict(anode=-0.2), dict(anode=0.3)])
    assert s.fields[0]["phi_V"][-1] - s.fields[0]["phi_V"][0] == pytest.approx(
        2 * KB * 300 / Q * np.arcsinh(1.0e17 / (2.0e10)), rel=2.0e-8
    )
    ix = s.current("anode")
    assert ix[1] > 0 and ix[2] < 0 and ix[1] / abs(ix[2]) > 50
    assert ix[1] == pytest.approx(ix[3], rel=1e-6)


@pytest.mark.parametrize("polarity", ["n", "p"])
def test_gate_sweep_3d(polarity):
    sign = 1 if polarity == "n" else -1
    d = example("gaa", resolution=0.45, polarity=polarity)
    r = simulate(d, linear="superlu", strict=True)
    assert np.all(np.diff(sign * r.current()) > 0)
    m = metrics(r)
    assert m["on_off_ratio"] > 1e5
    assert 0.1 < m["Vth_V"] * sign < 0.6
    assert m["SS_mV_dec"] > 54.0


def test_sheets_independent():
    bias = [dict(drain=0.18, gate=0.35)]
    a, b = [simulate(example("gaa", sheets=s, resolution=0.5), bias, linear="superlu") for s in (1, 2)]
    assert b.mesh.diagnostics["charge transport_components"] == 2
    assert b.current()[0] == pytest.approx(a.current()[0] * 2, rel=1.0e-9)


@pytest.mark.parametrize("name", ["planar", "gaa", "finfet"])
def test_equilibrium_and_differential_port_current(name):
    dev = example(name, resolution=0.5)
    h = 2.0e-5
    spec = [{}, dict(gate=0.3, drain=0.2), dict(gate=0.3 + h, drain=0.2), dict(gate=0.3 - h, drain=0.2)]
    r = simulate(dev, spec, frequencies=[0, 1.0e6], linear="superlu")
    assert max(abs(x) for x in r.points[0]["I_A"].values()) < 1.0e-20
    g = np.array(r.ac[2]["G_S"])
    slope = (r.current()[2] - r.current()[3]) / (2 * h)
    t = dev.terminals
    assert g[t.index("drain"), t.index("gate")] == pytest.approx(slope, rel=8.0e-5)
    assert r.ac[3]["relative_kcl"] < 1.0e-7


def test_transconductance_and_metrics():
    x = np.arange(0, 0.61, 0.05)
    y = 1.0e-13 * 10 ** (x / 0.08)
    m = transfer_metrics(x, y, ss_window_A=[1e-12, 1e-9], threshold_A=1e-8)
    assert m["Vth_V"] == pytest.approx(0.4)
    assert m["SS_mV_dec"] == pytest.approx(80.0)
    with pytest.raises(ValueError):
        transfer_metrics([0, 0], [1, 2])


def test_schottky_and_contact_orientation():
    dev = example("resistor", dim=1)
    dev.contacts[0].update(kind="schottky", surface_potential_V=0.18)
    r = simulate(dev, [{}, dict(drain=0.05)], frequencies=[1.0e5])
    assert r.ok and r.current()[0] == pytest.approx(0, abs=1.0e-19)
    assert 0 < r.current()[1] < 1.0e-5


def test_local_physics_callbacks_and_an_extra_transport_variable():
    d = example("double_gate", resolution=0.4)
    p = [dict(gate=0.23, drain=0.1)]
    r = simulate(d, p)
    m = simulate(
        d, p, models=[Mobility(lambda a, b: (0.5, 0.5)), Rate(lambda state: np.zeros_like(state.n_cm3))]
    )
    assert m.current()[0] == pytest.approx(0.5 * r.current()[0], rel=0.001)
    t = simulate(d, p, extra_equation=Traps, frequencies=[1e6])
    assert t.ac[0]["relative_kcl"] < 1.0e-6
    assert np.min(t.fields[0]["trap_occupancy"]) >= -1.0e-8
    assert np.max(t.fields[0]["trap_occupancy"]) <= 1 + 1.0e-8


def test_interface_charge():
    d = example("moscap")
    density = 1e11
    Cox = EPS0 * 3.9 / (1.8e-9)
    a = simulate(d, [dict(gate=0.35)])
    d.contacts[0]["fixed_charge_cm2"] = density
    b = simulate(d, [dict(gate=0.35 - density * 1.0e4 * Q / Cox)])
    np.testing.assert_allclose(a.fields[0]["phi_V"], b.fields[0]["phi_V"], atol=2e-9)

from __future__ import annotations

import math

import numpy as np
import pytest

from torchtcad import Device, Simulation, axis, box, contact, example, load, simulate
from torchtcad.device import EPS0
from torchtcad.fields import cut_current
from torchtcad.interfaces import surface_area
from torchtcad.sensitivity import perturb, terminal_gradient


def bar(radius=3.0):
    d = example("resistor", dim=2, length_nm=50.0, height_nm=radius)
    d.coordinate_system = "axisymmetric"
    return d


def test_annular_weights_conserve_volume_and_current(tmp_path):
    d = bar()
    d.axes[1] = [0.0, 0.11, 0.68, 2.42, 3.0]
    m = d.mesh()
    area = math.pi * 9.0
    assert m.volume.sum() == pytest.approx(50.0 * area)
    assert all(p.area.sum() == pytest.approx(area) for p in m.patches)
    assert np.all(m.volume > 0)
    assert m.volume[m.index[0, 0]] == pytest.approx(math.pi * (0.11 / 2.0) ** 2 * d.axes[0][1] / 2.0)
    a = simulate(d, [{"drain": 0.1}], frequencies=[1.0e6], strict=True)
    ref = example("resistor", dim=1, length_nm=50.0)
    ref.area_nm2 = area
    b = simulate(ref, [{"drain": 0.1}], frequencies=[1.0e6], strict=True)
    np.testing.assert_allclose(a.current(), b.current(), rtol=2.0e-9)
    np.testing.assert_allclose(cut_current(a, 25.0)["total_A"], -b.current(), rtol=2.0e-9)
    np.testing.assert_allclose(a.ac[0]["G_S"], b.ac[0]["G_S"], rtol=1.0e-9)
    a.save(tmp_path / "roundtrip")
    r = load(tmp_path / "roundtrip")
    assert r.device.coordinate_system == "axisymmetric"
    np.testing.assert_array_equal(r.mesh.volume, m.volume)


def annular_cap(n):
    return Device(
        "Coaxial oxide",
        axes=[axis(0.0, (40.0, 4)), axis(3.0, (8.0, n))],
        regions=[box("insulator", "SiO2", None)],
        contacts=[contact("inner", "metal", "y-"), contact("outer", "metal", "y+")],
        coordinate_system="axisymmetric",
    )


def test_exact_cylindrical_capacitance_convergence():
    errors = []
    C = 2 * math.pi * EPS0 * 3.9 * 40.0e-9 / math.log(8.0 / 3.0)
    for n in [8, 16, 32, 64]:
        r = simulate(annular_cap(n), [{"inner": 0.2}], frequencies=[1.0e6], strict=True)
        q = r.charge("inner")[0]
        c = r.ac[0]["C_F"][0][0]
        assert c == pytest.approx(q / 0.2, rel=2e-8, abs=1.0e-27)
        errors.append(abs(c / C - 1.0))
    assert errors[-1] < 6.0e-5
    assert all(a / b > 3.8 for a, b in zip(errors, errors[1:]))


def test_axis_guards_and_cartesian_identity():
    d = bar()
    d.axes[1][0] = -0.5
    with pytest.raises(ValueError, match="nonnegative"):
        d.mesh()
    d = bar()
    d.contacts.append(contact("gate", "gate", "y-", eot_nm=1.0))
    with pytest.raises(ValueError, match="symmetry"):
        d.mesh()
    d = example("gaa")
    assert "coordinate_system" not in d.to_dict()
    d.coordinate_system = "axisymmetric"
    with pytest.raises(ValueError):
        d.mesh()
    d = bar()
    d.coordinate_system = "unphysical"
    with pytest.raises(ValueError):
        d.mesh()


def test_wire_surface_and_electrodes():
    d = example("wire", diameter_nm=6.0, length_nm=20.0, resolution=0.55)
    m = d.mesh()
    assert m.active_volume.sum() == pytest.approx(math.pi * 9 * 52)
    assert surface_area(d, m).sum() == pytest.approx(2 * math.pi * 3 * 52)
    assert surface_area(d, m, axes="x").sum() == 0.0
    assert surface_area(d, m, materials="spacer").sum() == pytest.approx(2 * math.pi * 3 * 8)
    assert surface_area(d, m, materials="SiO2").sum() == pytest.approx(2 * math.pi * 3 * (52 - 8))
    gate = sum(p.area.sum() for p in m.patches if p.name == "gate")
    assert gate == pytest.approx(2 * math.pi * (6.22 * 20 + 6.72**2 - 6.22**2))


def wire_case(diameter=6.0, gamma=0.6, penetration=0.65, offset=-0.23):
    d = example("wire", resolution=0.4, diameter_nm=diameter, workfunction_V=offset)
    d.model["quantum"] = dict(
        method="bqp", alpha_n=0.30, gamma_n=gamma, gamma_p=0.0, penetration_nm=penetration, axes="y"
    )
    return d


def test_bqp_statistical_implicit_adjoint():
    x = dict(diameter=6.0, gamma=0.6, penetration=0.65, offset=-0.23)
    eps = dict(diameter=1.0e-4, gamma=1.0e-5, penetration=1.0e-5, offset=2.0e-6)
    p = perturb(wire_case, x, eps)
    v = {"gate": 0.42, "drain": 0.35}
    with Simulation(wire_case(), linear="superlu") as solver:
        solver.solve_bias(v)
        i = terminal_gradient(solver, "drain", p)
        q = terminal_gradient(solver, "gate", p, "charge")
        assert i["system"] == q["system"] == "augmented"
    for key, h in eps.items():
        s = [simulate(wire_case(**{**x, key: x[key] + sign * h}), [v], strict=True) for sign in (-1, 1)]
        for name, a in [("current", i), ("charge", q)]:
            observed = [getattr(r, name)()[0] for r in s]
            estimate = (observed[1] - observed[0]) / (2 * h)
            assert a["gradient"][key] == pytest.approx(
                estimate, rel=4.0e-5, abs=1.0e-16 if name == "current" else 1.0e-26
            )


def test_equilibrium_band_adjoint():
    d = wire_case()
    point = dict(gate=0.35)
    with Simulation(d, linear="superlu") as solver:
        solver.solve_bias(point)
        probes = perturb(wire_case, dict(offset=-0.23), dict(offset=1.0e-5))
        got = terminal_gradient(solver, "gate", probes, "charge")["gradient"]["offset"]
    results = [
        simulate(wire_case(offset=-0.23 + sign * 1.0e-5), [point]).charge()[0] for sign in (-1, 1)
    ]
    assert got == pytest.approx((results[1] - results[0]) / 2.0e-5, rel=1.0e-5, abs=1.0e-26)


@pytest.mark.cuda
def test_axisymmetric_cuda_equivalence():
    d = wire_case()
    path = [dict(drain=0.025, gate=0.2), dict(drain=0.35, gate=0.48), dict(drain=0.7, gate=0.7)]
    a, b = [simulate(d, path, backend=k, frequencies=[1e6], strict=True) for k in ("cpu", "cuda")]
    np.testing.assert_allclose(a.current(), b.current(), rtol=2.0e-6, atol=1.0e-20)
    np.testing.assert_allclose(a.charge(), b.charge(), rtol=2.0e-7, atol=1.0e-24)
    np.testing.assert_allclose(
        [p["C_F"] for p in a.ac], [p["C_F"] for p in b.ac], rtol=2.0e-6, atol=1.0e-24
    )


def test_bqp_special_case_matches_density_gradient():
    d = example("wire", resolution=0.4)
    other = d.copy()
    other.model["quantum"].update(
        method="bqp", gamma_n=1.0 / 3.0, gamma_p=1.0 / 3.0, alpha_n=0.5, alpha_p=0.5
    )
    a, b = [
        simulate(source, [{"gate": 0.47, "drain": 0.2}], frequencies=[1.0e6], strict=True)
        for source in (d, other)
    ]
    np.testing.assert_allclose(a.current(), b.current(), rtol=1.0e-8, atol=1.0e-22)
    np.testing.assert_allclose(a.ac[0]["C_F"], b.ac[0]["C_F"], rtol=1.0e-8, atol=1.0e-24)
    other.model["quantum"]["alpha_n"] = 0.0
    with pytest.raises(ValueError):
        Simulation(other)


def test_first_order_equilibrium_fit():
    from torchtcad import calibrate

    spec = [dict(gate=v) for v in [0.1, 0.4, 0.6]]
    d = example("moscap", resolution=0.4, eot_nm=2.0)
    d.model.update(quantum={"method": "dg", "penetration_nm": 0.45}, statistics="fermi")
    target = simulate(d, spec, strict=True).charge()
    case = dict(
        name="equilibrium",
        terminal="gate",
        kind="charge",
        bias=spec,
        target=target.tolist(),
        floor=1.0e-17,
        device=dict(template="moscap", parameters=dict(resolution=0.4), model=d.model),
    )
    result = calibrate(
        dict(parameters={"parameters.eot_nm": dict(min=0.9, initial=1.6, max=3.0)}, curves=[case])
    )
    assert result["ok"] and result["parameters"]["parameters.eot_nm"] == pytest.approx(2.0, rel=2.0e-5)

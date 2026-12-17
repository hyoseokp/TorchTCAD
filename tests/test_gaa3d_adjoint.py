"""Regression and independent derivative checks for the native three-sheet solver."""

from dataclasses import replace

import numpy as np
import pytest
from torchtcad import GAA3D, Simulation
from torchtcad.cli import main
from torchtcad.gaa3d.adjoint import terminal_jacobian
from torchtcad.gaa3d.barrier_derivative import endpoints
from torchtcad.gaa3d.design import SHAPE, SHIFTS
from torchtcad.gaa3d.tunneling import area_sqrt
from torchtcad.gaa3d.voltage import VoltageColumn
from torchtcad.sensitivity import perturb, terminal_gradient


def test_turning_segment_partials():
    for a, b in [(1.0, 1.0), (-1.5, 1.1), (0.33, -0.31), (0.4, 2.5), (-1.0, -0.7)]:
        h = 1e-6
        fd = [
            (area_sqrt(a + h, b) - area_sqrt(a - h, b)) / (2 * h),
            (area_sqrt(a, b + h) - area_sqrt(a, b - h)) / (2 * h),
        ]
        np.testing.assert_allclose(endpoints(a, b), fd, atol=1e-9)
    assert np.isnan(endpoints(0.0, 0.0)).all()
    np.testing.assert_allclose(endpoints(1.0, 0.0), [1 / 3, 2 / 3])


def test_design_admission_and_cli(tmp_path, capsys):
    p = GAA3D()
    for key in ["grid", "body", "leakage", "barrier.nline", "hurkx.A", "not_a_length"]:
        with pytest.raises(ValueError):
            p.gradients(variables=(key,))
    with pytest.raises(ValueError, match="variable"):
        p.gradients(variables=["length_nm", "length_nm"])
    with pytest.raises(ValueError, match="positive"):
        p.inverse_design(maxiter=0)
    with pytest.raises(ValueError, match="outside"):
        replace(p, width_nm=18.0).inverse_design()
    with pytest.raises(ValueError, match="outside"):
        p.gradients(bounds={"width_nm": (12.5, 13.5)})
    with pytest.raises(ValueError, match="voltage"):
        GAA3D(body="isolated").gradients(variables=("body_shift_V",))
    path = tmp_path / "keep.json"
    path.write_text("keep", encoding="utf8")
    assert main(["stack-design", "--out", str(path)]) == 1
    assert path.read_text(encoding="utf8") == "keep"
    assert main(["stack-design", "--off-fraction", "1.1"]) == 1
    assert "off_fraction" in capsys.readouterr().err


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_implicit_shape_and_gate_response(backend):
    # Compare with independent nonlinear solves using a wider geometry step.
    p = GAA3D(leakage="both")
    names = ("height_nm", "gate_shift_V", "body_shift_V", "drain_shift_V", "source_shift_V")
    outputs = (
        ("current", "drain"),
        ("charge", "gate"),
        ("current", "gate"),
        ("current", "body"),
        ("current", "source"),
    )
    g, d = 0.23, 0.05
    r = p.gradients(g, d, backend=backend, variables=names, outputs=outputs)
    assert r["stats"]["adjoint_solves"] == 1 and r["stats"]["adjoint_rhs"] == len(outputs)
    q = r["points"][0]["sensitivities"]
    assert max(v["adjoint_residual"] for v in q) < 1e-7
    assert r["intervals"]["gate_shift_V"] is None

    def ys(row):
        return np.array([row["I_A" if k == "current" else "Q_C"][e] for k, e in outputs])

    h = 0.0005
    v = 2e-5
    ym, yp = [
        ys(replace(p, height_nm=p.height_nm + j * h).solve([g], d, backend=backend).points[0])
        for j in [-1, 1]
    ]
    actual = np.array([x["gradient"]["height_nm"] for x in q])
    np.testing.assert_allclose(actual, (yp - ym) / (2 * h), rtol=5e-5, atol=1e-25)
    with Simulation(p.device(), backend=backend, strict=True, keep_fields=False) as sim:
        path = sim.run([dict(gate=z, drain=d) for z in (g - v, g + v)])
        assert path.ok
        fd = (ys(path.points[1]) - ys(path.points[0])) / (2 * v)
        np.testing.assert_allclose(
            [x["gradient"]["gate_shift_V"] for x in q], fd, rtol=1e-4, atol=1e-24
        )
        probes = perturb(
            lambda **kw: replace(p, **kw).device(), {"height_nm": 5.0}, {"height_nm": 5e-5}
        )
        slope = terminal_gradient(sim, "gate", probes)
        assert slope["system"] == "gaa3d-dd-dg"
        with pytest.raises(ValueError, match="equations"):
            terminal_gradient(sim, "drain", {"bad": (p.device(), GAA3D().device(), 1.0)})
        with pytest.raises(ValueError, match="interval"):
            terminal_gradient(sim, "drain", {"bad": (p.device(), p.device(), 0.0)})
        assert sim.record()["accepted"]
    # A common voltage shift cannot change a terminal observable.
    jac = np.array([[v["gradient"][name] for name in SHIFTS] for v in q])
    assert np.max(abs(jac.sum(axis=1)) / np.max(abs(jac), axis=1)) < 2e-5
    assert np.max(abs(jac[[0, 2, 3, 4]].sum(axis=0))) < 1e-13


def test_field_pullback_and_pytorch():
    torch = pytest.importorskip("torch")
    from torchtcad.torch import GAA3DFieldLayer

    p = GAA3D(leakage="both")
    keys = (*SHAPE, "gate_shift_V", "body_shift_V")
    with pytest.raises(ValueError, match="active fields"):
        GAA3DFieldLayer(GAA3D(), fields=("gate_e_transfer_A",))
    layer = GAA3DFieldLayer(
        p,
        gate_V=[0.22],
        drain_V=0.05,
        variables=keys,
        fields=(
            "I_A",
            "Q_C",
            "phi_V",
            "n_cm3",
            "BTBT_recombination_A",
            "gate_e_transfer_A",
            "sheet_A",
            "points_nm",
            "Si_field_V_cm",
            "E_edge_V_m",
        ),
    )
    x = torch.tensor([12.0, 15.0, 5.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    with pytest.raises(TypeError, match="float64"):
        layer(x.float())
    direction = torch.tensor([0.5, 0.2, -0.1, 0.01, -0.02], dtype=x.dtype)

    def loss(z):
        a = layer(z)
        return (
            a["I_A"][0, 1].log()
            + a["Q_C"][0, 2] * 1e16
            + (a["phi_V"] * torch.sigmoid(a["points_nm"][:, :, 0] - 14)).mean()
            + torch.log1p(a["n_cm3"]).mean()
            + 0.02 * a["gate_e_transfer_A"].sum().abs().log()
            +
            # Local rates can switch sign under a finite check step.
            # The squared norm is smooth at every zero crossing.
            0.025 * a["BTBT_recombination_A"].square().sum().log()
            + 0.2 * a["sheet_A"][0, 1].log()
            + 1e-7 * a["Si_field_V_cm"].mean()
            + 1e-9 * a["E_edge_V_m"].mean()
        )

    loss(x).backward()
    h = 5e-4
    with torch.no_grad():
        fd = (loss(x + h * direction) - loss(x - h * direction)) / (2 * h)
    assert (x.grad @ direction).item() == pytest.approx(fd.item(), rel=2e-5, abs=2e-7)


@pytest.mark.cuda
def test_adjoint_design_leakage_cuda():
    p = GAA3D(grid="coarse", leakage="both")
    r = p.inverse_design(backend="cuda")
    assert r["success"] and r["feasible"]
    best = r["history"][r["selected"]]
    assert best["off_A"] <= r["off_limit_A"] * (1 + 1e-7)
    assert best["area_nm2"] <= 219.00001
    assert best["on_A"] > r["history"][0]["on_A"]
    assert best["stats"]["adjoint_solves"] == 2
    assert all(pt["accepted"] for entry in r["history"] for pt in entry["points"])


@pytest.mark.cuda
def test_leakage_constants_and_bias_columns_cuda():
    p = GAA3D(grid="coarse", leakage="both")
    probes = perturb(
        lambda **kw: replace(p, **kw).device(), {"length_nm": 12.0}, {"length_nm": 0.0002}
    )
    probes["gate_shift_V"] = VoltageColumn("gate")
    with Simulation(p.device(), backend="cuda", strict=True, keep_fields=False) as s:
        s.solve_bias(dict(gate=0.0, drain=0.7))
        q = terminal_jacobian(
            s, [("current", "drain"), ("current", "gate"), ("charge", "gate")], probes
        )
        assert q[0]["gradient"]["length_nm"] == pytest.approx(-7.14409337e-11, rel=3e-6, abs=1e-22)
        assert q[1]["gradient"]["length_nm"] == pytest.approx(-5.0510049e-15, rel=3e-6, abs=1e-24)
        assert q[2]["gradient"]["length_nm"] == pytest.approx(-3.1145276e-19, rel=3e-6, abs=1e-27)
    row = p.gradients([0.0], backend="cuda", variables=("barrier.hk_offset_eV", "hurkx.A"))
    slope = row["points"][0]["sensitivities"][0]["gradient"]
    assert slope["barrier.hk_offset_eV"] == pytest.approx(-6.28229e-13, rel=1e-5, abs=1e-24)
    assert slope["hurkx.A"] == pytest.approx(4.24882e-26, rel=1e-5, abs=1e-34)


@pytest.mark.cuda
def test_continue_across_shapes_and_verify_independently():
    from torchtcad.gaa3d import refine_design, verify_design

    # This intentionally starts on the diagnostic mesh. Its candidate is
    # only an initializer for the second, unmodified design problem.
    p = GAA3D(leakage="both")
    search = p.inverse_design(backend="cuda")
    assert search["success"] and search["warm_start"]
    assert search["history"][1]["stats"]["geometry_continuation"]
    with pytest.raises(ValueError, match="finer"):
        verify_design(search, grid="tiny", backend="cuda")
    polished = refine_design(search, grid="coarse", backend="cuda", off_fraction=0.745)
    assert polished["success"] and not polished["closure"]
    final = polished["history"][polished["selected"]]
    assert final["stats"]["geometry_continuation"]
    assert final["off_A"] < 0.75 * polished["history"][0]["off_A"]
    assert polished["optimality"]["stationarity_l2"] < 1e-5
    check = replace(p, grid="coarse", **final["geometry_nm"]).solve([0.0, 0.7], backend="cuda")
    np.testing.assert_allclose(check.current(), [final["off_A"], final["on_A"]], rtol=2e-7)


def test_reference_and_unknown_parameter_admission():
    from torchtcad.gaa3d import refine_design, verify_design
    from torchtcad.gaa3d.agent import search, slopes

    for method in (refine_design, verify_design):
        with pytest.raises(ValueError, match="successful"):
            method({"success": False})
    with pytest.raises(ValueError, match="coarse"):
        slopes(GAA3D(grid="full"), None, None, 0.7, "cpu", {})
    with pytest.raises(ValueError, match="iterations"):
        search(GAA3D(), 0.75, 0, "cpu", {})
    with pytest.raises(ValueError, match="analytic"):
        GAA3D().gradients(variables=["gate_shift_V"], steps={"gate_shift_V": 1e-5})


def test_zero_dose_and_directional_intervals():
    from torchtcad.gaa3d.design import problem, variables_for

    p = GAA3D(leakage="btbt", pts_cm3=0.0, channel_cm3=0.0)
    values, h = variables_for(p, ["pts_cm3", "channel_cm3", "body_shift_V"], None, False)
    _, _, probes, limits = problem(p, values, h, [{"gate": 0.0, "drain": 0.7}], False)
    for k in ("pts_cm3", "channel_cm3"):
        assert limits[k][0] == 0 and limits[k][1] > 0 and probes[k][2] > 0
    assert limits["body_shift_V"] is None
    with pytest.raises(InterruptedError):
        p.inverse_design(cancel=lambda: True)
    with pytest.raises(InterruptedError):
        p.gradients(cancel=lambda: True)


def test_workbench_three_sheet_job_admission(tmp_path):
    from torchtcad.gaa3d.studio import stack_job

    request = dict(
        family="gaa3d",
        variant="bulk",
        grid="tiny",
        reference_grid="coarse",
        length_nm=12,
        width_nm=15,
        height_nm=5,
        leakage_fraction=0.7,
        maxiter=5,
        backend="cpu",
    )
    for invalid in (
        dict(grid="full"),
        dict(variant="stackdg"),
        dict(variant="future"),
        dict(reference_grid="tiny"),
        dict(maxiter=False),
        dict(maxiter=201),
    ):
        with pytest.raises(ValueError):
            stack_job(tmp_path / "never", **{**request, **invalid})
    assert not (tmp_path / "never").exists()

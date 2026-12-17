"""Native GAA3D regressions. The reference points are numerical, not measured silicon."""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest
import torchtcad as tc
from torchtcad import GAA3D, Simulation
from torchtcad.cli import main
from torchtcad.gaa3d.export import cell_current, tetrahedra
from torchtcad.gaa3d.guidance import prolongator
from torchtcad.gaa3d.tunneling import area_sqrt, interface_rays
from torchtcad.results import audit_records, replay, verify


def test_whole_geometry_and_profile():
    d = tc.example("gaa3d", grid="coarse")
    assert d.terminals == ("source", "drain", "gate", "body")
    sides = GAA3D(grid="coarse", body="isolated").mesh()
    m = tc.Device.from_dict(d.to_dict()).mesh()
    assert m.n == 8759 and len(m.cells) == 43626
    assert m.diagnostics["charge transport_components"] == 1
    assert sides.diagnostics["charge transport_components"] == 2
    np.testing.assert_array_equal(m.points[m.cells], sides.points[sides.cells])
    assert np.all(
        np.linalg.det(m.points[tetrahedra(m)[:, 1:]] - m.points[tetrahedra(m)[:, 0, None]]) > 0.0
    )
    assert m.info()["unknowns_before_contacts"] == m.n + 4 * m.s
    zero = GAA3D(grid="coarse", pts_cm3=0).mesh()
    np.testing.assert_array_equal(zero.points, m.points)
    assert (zero.doping > m.doping).any()
    np.testing.assert_array_equal(zero.doping[m.points[:, 1] >= 0], m.doping[m.points[:, 1] >= 0])


def test_full_budget_and_guarded_deck():
    d = tc.example("gaa3d", grid="full")
    with pytest.raises(ValueError, match="456370"):
        d.mesh(max_nodes=100_000)
    d.temperature_K = 340.0
    with pytest.raises(ValueError, match="temperature"):
        d.mesh()
    for kw in (
        dict(grid="bad"),
        dict(body="invalid"),
        dict(pts_cm3=-1),
        dict(width_nm=True),
        dict(underlap_nm=9),
        dict(body="isolated", leakage="both"),
        dict(length_nm=np.nan),
        dict(hurkx=dict(gamma=-1)),
        dict(barrier=dict(order=500)),
    ):
        with pytest.raises(ValueError):
            GAA3D(**kw)
    with pytest.raises(ValueError, match="DC only"):
        tc.simulate(tc.example("gaa3d"), frequencies=[1.0e6])
    with pytest.raises(ValueError, match="isolated"):
        GAA3D(grid="coarse").solve(learned=True, closure="stackdg")
    with pytest.raises(ValueError):
        GAA3D(body="isolated").solve(learned=True, closure="stackdg")
    with pytest.raises(ValueError):
        tc.simulate(tc.example("gaa"), learned=True, closure="stackdg")
    with pytest.raises(ValueError):
        tc.example("gaa3d", body="isolated", pts_cm3=6e18)


def test_affine_interpolation_and_body_separation():
    for p in (
        GAA3D(grid="coarse", body="isolated"),
        GAA3D(grid="coarse", body="isolated", length_nm=11.425, height_nm=5.21, width_nm=15.98),
    ):
        coarse = p.mesh()
        fine = replace(p, grid="intermediate").mesh()
        P, miss = prolongator(fine, coarse, True, p)
        assert not miss and np.min(P.data) >= 0.0
        np.testing.assert_allclose(
            P @ coarse.points[: coarse.s], fine.points[: fine.s], atol=2e-13, rtol=0.0
        )
        np.testing.assert_allclose(
            P @ (coarse.points[: coarse.s, 1] < 0).astype(float),
            fine.points[: fine.s, 1] < 0,
            atol=1e-12,
            rtol=0.0,
        )


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_native_dc_and_gate_reactions(tmp_path, backend):
    p = GAA3D()
    with Simulation(
        p.device(), linear="cudss" if backend == "cuda" else "superlu", backend=backend
    ) as solver:
        r = solver.run([dict(drain=0.05, gate=0.0)])
    assert r.ok and r.current()[0] == pytest.approx(3.35697722609e-11, rel=1e-6, abs=1e-21)
    assert r.stats["gaa3d"]["degrees_of_freedom"] == 8616
    assert r.current("gate")[0] == 0.0
    with Simulation(replace(p, leakage="both").device(), backend=backend, strict=True) as s:
        s.solve_bias(dict(gate=0.0, drain=0.0))
        eq = s.record()
        assert eq["accepted"] and max(abs(v) for v in eq["I_A"].values()) < 1e-20
        assert eq["pair_gen_A"] < 1e-21 and s.stats["silicon_missing_axis"] == 0
        q = s.run([dict(gate=0.0, drain=0.05)])
        assert s.stats["rays"] == 432
    rr = replace(p, leakage="both").solve([0.0], 0.05, backend=backend, seed=r)
    for key in q.device.terminals:
        np.testing.assert_allclose(q.current(key), rr.current(key), rtol=1e-7, atol=1e-24)
    z = q.points[0]
    assert q.ok and z["pair_gen_A"] > 0.0 and z["I_A"]["gate"] < 0.0
    assert abs(z["body_cut_A"]) > 0.0
    assert abs(z["body_cut_A"]) != abs(z["I_A"]["body"])
    np.testing.assert_allclose(z["cut_to_drain_A"], q.current()[0], rtol=1e-8, atol=1e-23)
    np.testing.assert_allclose(
        q.fields[0]["gate_e_transfer_A"].sum(), z["I_A"]["gate"], atol=1e-28, rtol=1e-10
    )
    np.testing.assert_allclose(
        np.maximum(-q.fields[0]["BTBT_recombination_A"], 0.0).sum(), z["pair_gen_A"], rtol=1e-10
    )
    root = q.save(tmp_path / "dc")
    assert verify(root)["status"] == "accepted"
    assert (root / "paths.csv").is_file()
    if backend == "cpu":
        report = q.export_html(tmp_path / "device.html", point=None)
        markup = report.read_text(encoding="utf8")
        assert "Current paths" in markup and "__DATA_JSON__" not in markup
        assert "<script src=" not in markup
        with pytest.raises(FileExistsError):
            q.export_html(report)
    np.testing.assert_array_equal(tc.load(root).current(), q.current())
    with (root / "paths.csv").open(encoding="utf8") as f:
        assert float(next(csv.DictReader(f))["drain_A"]) == q.current()[0]
    archive = json.loads((root / "result.json").read_bytes())
    archive["points"][0]["sheet_A"][0] += 1e-7
    with pytest.raises(ValueError, match="current path"):
        audit_records(archive, q.device)
    # Exact integral of the reconstructed Jx at x=18 spans all sheets and substrate.
    m = q.mesh
    cells = m.points[m.cells]
    on = (cells[:, :, 0].min(1) < 18.0) & (cells[:, :, 0].max(1) >= 18.0)
    volume = abs(np.linalg.det(cells[on, 1:] - cells[on, 0, None])) / 6.0
    area = volume / np.ptp(cells[on, :, 0], axis=1)
    value = -1.0e-14 * area @ cell_current(m, q.fields[0])[on, 0]
    np.testing.assert_allclose(value, sum(z["sheet_A"]) + z["body_cut_A"], rtol=1e-10, atol=1.0e-24)
    if backend == "cpu":
        assert replay(root, tmp_path / "again")["ok"]


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (0.0, 0.0, 0.0),
        (4.0, 4.0, 2.0),
        (4.0, 0.0, 4.0 / 3.0),
        (4.0, -4.0, 2.0 / 3.0),
        (-2.0, -1.0, 0.0),
    ],
)
def test_wkb_segment(a, b, expected):
    assert area_sqrt(a, b) == pytest.approx(expected)


def test_tunnel_areas_and_cli(capsys):
    p = GAA3D()
    m = p.mesh()
    ids, v, area, l1, l2 = interface_rays(m, p)
    assert len(ids) == 432 and np.min(l2 - l1) >= 0.0
    assert area.sum() == pytest.approx(1607.6467529817255)
    assert main(["example", "gaa3d", "--parameters", '{"leakage":"both"}']) == 0
    raw = json.loads(capsys.readouterr().out)
    assert raw["graph"]["parameters"]["leakage"] == "both"
    assert main(["validate", "gaa3d"]) == 0
    assert json.loads(capsys.readouterr().out)["free_dofs"] == 8616
    assert main(["gaa3d", "--body", "isolated", "--leakage", "gate"]) == 1
    assert "connected" in capsys.readouterr().err


def test_device_roundtrip_and_vtu(tmp_path):
    meshio = pytest.importorskip("meshio")
    from torchtcad.results import export_vtu

    d = tc.Device.from_dict(
        {"template": "gaa3d", "parameters": {"body": "isolated", "gate_V": [0.0], "drain_V": 0.05}}
    )
    r = tc.simulate(d)
    assert r.ok and r.points[0]["max_handle_flux_residual_A"] < 1e-25
    f = tmp_path / "case.vtu"
    export_vtu(r, f)
    v = meshio.read(f)
    assert len(v.cells[0].data) == 18909
    assert v.cell_data["J_cell_A_cm2"][0].shape == (18909, 3)
    assert set(v.point_data["contact_id"].ravel()) == {-1, 0, 1, 2, 3}


@pytest.mark.cuda
def test_learned_cuda_round_trip(tmp_path):
    p = GAA3D(body="isolated", grid="coarse")
    r = p.solve([0.0, 0.7, 1.5], 0.7, backend="cuda", learned=True, closure="stackdg-anchored")
    np.testing.assert_allclose(
        r.current(), [3.31507725475e-11, 0.00053490365131, 0.0065150061], rtol=1.0e-6, atol=1.0e-21
    )
    assert replay(r.save(tmp_path / "learned"), tmp_path / "copy")["ok"]

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit

from torchtcad import Device, Simulation, example, simulate
from torchtcad.dataset import batch, combine
from torchtcad.device import EPS0, axis, box, contact
from torchtcad.distributed import Subdomain
from torchtcad.laws import Traps
from torchtcad.results import export_hdf5, export_vtu, load, save, verify
from torchtcad.small_signal import admittance
from torchtcad.statistics import excess, log_fd
from torchtcad.unstructured import from_gmsh


@pytest.mark.parametrize(
    "name", ["pn", "planar", "double_gate", "finfet", "gaa", "stack", "resistor", "moscap"]
)
def test_primitive_regions_and_identity(tmp_path, name):
    d = example(name, resolution=0.5)
    d.save(tmp_path / "case.json")
    obj = Device.load(tmp_path / "case.json")
    assert obj.id == d.id
    a = d.mesh()
    b = obj.mesh()
    assert (a.volume > 0).all() and np.min(a.transport) >= 0 and a.n == b.n
    assert np.allclose(a.edges, b.edges)
    if name == "gaa":
        assert a.volume.sum() == pytest.approx(3600.0)
        assert sum(p.area.sum() for p in a.patches if p.kind == "gate") == pytest.approx(840.0)
    if name == "stack":
        assert a.s < a.n and a.diagnostics["charge transport_components"] == 1


def test_distinct_materials_and_dielectric_only():
    d = Device(
        "Series dielectric",
        [axis(0, (1, 3), (3, 7))],
        [box("oxide", "SiO2", None), box("barrier", "high", [[1, 3]])],
        [contact("top", "metal", "x-"), contact("bottom", "metal", "x+")],
        materials={"high": dict(kind="dielectric", eps=8.0)},
    )
    r = simulate(d, [{"top": 0.2}], frequencies=[1e6])
    expected = EPS0 * 1.0e-12 / (1.0e-9 / 3.9 + 2e-9 / 8.0)
    assert r.ac[0]["C_F"][0][0] == pytest.approx(expected, rel=1e-10)
    assert r.points[0]["Q_C"]["top"] == pytest.approx(0.2 * expected, rel=1.0e-10)
    assert r.ok


def test_manual_gmsh(tmp_path):
    meshio = pytest.importorskip("meshio")
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
        ]
    )
    edges = np.array([[0, 3], [2, 5]])
    tri = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]])
    x = [np.array([5, 6], np.int32), np.ones(4, np.int32)]
    sm = meshio.Mesh(
        pts,
        [("line", edges), ("triangle", tri)],
        cell_data={"gmsh:physical": x, "gmsh:geometrical": x},
        field_data={"Si": np.array([1, 2]), "Left": np.array([5, 1]), "Right": np.array([6, 1])},
    )
    path = tmp_path / "bar.msh"
    meshio.write(path, sm, file_format="gmsh22", binary=False)
    d = from_gmsh(
        path,
        {"Si": dict(material="Si", doping_cm3=1e17)},
        {"Left": dict(kind="ohmic"), "Right": dict(kind="ohmic")},
    )
    r = simulate(d, [{"Right": 0.01}])
    assert r.ok and r.mesh.n == 6 and r.current("Right")[0] > 0


def test_validation_errors():
    with pytest.raises(ValueError):
        example("gaa", sheets=2, pitch_nm=3)
    d = example("gaa")
    d.contacts.append(contact("duplicate", "ohmic", "x+"))
    with pytest.raises(ValueError, match="share"):
        d.mesh()
    d = example("pn")
    d.contacts = []
    with pytest.raises(ValueError):
        d.mesh()
    with pytest.raises(ValueError):
        simulate(example("pn"), [{"random": 2.0}])
    with pytest.raises(ValueError):
        simulate(example("pn"), max_nodes=50)
    with pytest.raises(ValueError):
        simulate(example("pn"), linear="cudss", backend="cpu")
    d = example("pn")
    d.model["not_a_real_law"] = True
    with pytest.raises(ValueError):
        Simulation(d)


@pytest.mark.parametrize("mode", ["classical", "quantum", "fermi", "both", "traps"])
def test_implicit_operator_tangent(mode):
    d = example("double_gate", resolution=0.45)
    if mode in ("quantum", "both"):
        d.model["quantum"] = dict(method="dg", penetration_nm=0.4)
    if mode in ("fermi", "both"):
        d.model["statistics"] = "fermi"
    with Simulation(d, extra_equation=Traps if mode == "traps" else None, linear="superlu") as s:
        z = s.solve_bias({"gate": 0.33, "drain": 0.08}).copy()
        t = s.op

        def value(st):
            s._evaluate(st)
            v = t.R.ravel().copy()
            J = t.matrix()
            if s.additional:
                a, J, _ = s.additional.matrices(st, J)
                v = np.r_[v, a]
            return v, J

        q, J = value(z)
        free = s.additional.indices(t) if s.additional else t.free
        v = np.zeros(J.shape[0])
        v[free] = np.random.default_rng(73).normal(size=len(free))
        h = 2.0e-6
        arr = []
        for sign in [-1, 1]:
            st = z.copy()
            st.x += h * sign * v[: z.x.size].reshape(z.x.shape)
            if st.extra is not None:
                st.extra += sign * h * v[z.x.size :]
            arr.append(value(st)[0])
        num = (arr[1] - arr[0]) / (2 * h)
        analytical = J @ v
        for g in (
            t.free[t.free % 3 == 0],
            t.free[t.free % 3 == 1],
            t.free[t.free % 3 == 2],
            free[len(t.free) :],
        ):
            if len(g):
                assert (
                    np.linalg.norm(num[g] - analytical[g])
                    < 2.0e-7 * np.linalg.norm(analytical[g]) + 1.0e-13
                )
        value(z)
        ac = admittance(s, [0, 1e6])
        assert ac[1]["relative_kcl"] < 1.0e-5
        assert ac[1]["backward_error"] < 1.0e-8


def test_fermi_table():
    for a in (-24.03, -5.442, 0.0, 0.152, 10.2, 39.47):
        ref = quad(lambda z: 4.0 / np.sqrt(np.pi) * z * z * expit(a - z * z), 0.0, 14.0, epsabs=1e-24)[
            0
        ]
        assert np.exp(log_fd(a)) == pytest.approx(ref, rel=2.0e-8, abs=1.0e-19)
        assert log_fd(a) + excess(log_fd(a))[0] == pytest.approx(a, abs=2.0e-10)


def test_run_export_roundtrip(tmp_path):
    d = example("resistor", dim=2)
    p = tmp_path / "res"
    r = simulate(d, frequencies=[1.0e4])
    save(r, p)
    assert verify(p)["status"] == "accepted"
    s = load(p)
    np.testing.assert_array_equal(r.current(), s.current())
    with pytest.raises(FileExistsError):
        save(r, p)
    (p / "dc.csv").write_text("tamper")
    with pytest.raises(ValueError, match="Integrity"):
        verify(p)


def test_io_formats(tmp_path):
    io = pytest.importorskip("meshio")
    h5 = pytest.importorskip("h5py")
    r = simulate(example("gaa", resolution=0.4), [{"gate": 0.1, "drain": 0.2}])
    export_hdf5(r, tmp_path / "results.h5")
    export_vtu(r, tmp_path / "results.vtu")
    m = io.read(tmp_path / "results.vtu")
    np.testing.assert_allclose(m.point_data["n_cm3"], r.fields[0]["n_cm3"])
    with h5.File(tmp_path / "results.h5") as g:
        np.testing.assert_array_equal(g["arrays/phi_V"][0], r.fields[0]["phi_V"])


def test_shard_resume_and_reject(tmp_path):
    d = dict(
        template="resistor", parameters=dict(dim=1), grid=dict(length_nm=[250.0, 500.0, 750.0, 250.0])
    )
    a = batch(d, tmp_path / "batch", shards=2, shard=0)
    assert a["accepted"] == 2 and a["duplicate_inputs"] == 1
    with pytest.raises(ValueError):
        combine(tmp_path / "batch", tmp_path / "t.csv")
    b = batch(d, tmp_path / "batch", shards=2, shard=1)
    assert b["accepted"] == 1
    c = batch(d, tmp_path / "batch")
    assert c["accepted"] == c["cache_hits"] == 3
    assert combine(tmp_path / "batch", tmp_path / "t.csv")["exported_rows"] == 15
    d["parameters"]["dim"] = 2
    with pytest.raises(ValueError):
        batch(d, tmp_path / "batch")


def test_partition():
    d = example("resistor", dim=2)
    r = simulate(d, ranks=[Subdomain(), Subdomain()])
    expected = simulate(d)
    np.testing.assert_allclose(r.current(), expected.current(), atol=1.0e-16, rtol=1.0e-8)


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["pn", "resistor", "gaa", "finfet", "planar", "stack"])
def test_cuda_3d(name):
    d = example(name, resolution=0.45)
    path = (
        [{"anode": 0.3}]
        if name == "pn"
        else [{"drain": 0.1}]
        if name == "resistor"
        else [{"gate": 0.34, "drain": 0.26}]
    )
    a = simulate(d, path, frequencies=[1.0e4], linear="superlu")
    b = simulate(d, path, frequencies=[1.0e4], backend="cuda")
    assert a.ok and b.ok
    np.testing.assert_allclose(a.fields[-1]["phi_V"], b.fields[-1]["phi_V"], rtol=1e-8, atol=1.0e-9)
    np.testing.assert_allclose(a.ac[0]["G_S"], b.ac[0]["G_S"], rtol=1.0e-5, atol=1.0e-13)
    for key in d.terminals:
        np.testing.assert_allclose(a.current(key), b.current(key), rtol=1e-6, atol=1.0e-16)

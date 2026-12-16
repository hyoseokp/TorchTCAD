"""Independent DEVSIM assembly of the specific one-sheet Si GAA family.

An orthosimplex tetrahedral subdivision of a tensor-product grid, cm units.
The silicon/oxide/metal stack is reduced to an EOT Robin charge on boundary
control volumes. The reference uses its own density variables, SG currents,
mesh geometry and symbolic derivatives. Only the 1D coordinate vectors and
scalar parameters are shared. No TorchTCAD solution is used to initialize it.
"""

import json
import sys
import time
from itertools import permutations, product
from pathlib import Path

import devsim as ds
import numpy as np
from devsim.python_packages import simple_physics as phys
from devsim.python_packages.model_create import (
    CreateEdgeModel,
    CreateEdgeModelDerivatives,
    CreateNodeModel,
    CreateNodeModelDerivative,
    CreateSolution,
)
from scipy.special import erfc

device = "stack"
region = "silicon"
R = dict(device=device, region=region)


def make_mesh(axes):
    x, y, z = axes
    points = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1).reshape(-1, 3)
    n = tuple(map(len, axes))
    xyz = points * 1e-7
    elements = []
    for idx in product(*(range(k - 1) for k in n)):
        for order in permutations(range(3)):
            origin = np.array(idx)
            corners = [np.ravel_multi_index(origin, n)]
            for k in order:
                origin[k] += 1
                corners.append(np.ravel_multi_index(origin, n))
            if np.linalg.det(xyz[corners[1:]] - xyz[corners[0]]) < 0:
                corners[0], corners[1] = corners[1], corners[0]
            elements.extend([3, 0] + list(map(int, corners)))
    for p, i in [(1, 0), (2, n[0] - 1)]:
        for j, k in product(range(n[1] - 1), range(n[2] - 1)):
            a, b, c, d = (
                int(np.ravel_multi_index(q, n))
                for q in [(i, j, k), (i, j + 1, k), (i, j, k + 1), (i, j + 1, k + 1)]
            )
            elements.extend([2, p, a, b, d, 2, p, a, c, d])
    ds.create_gmsh_mesh(
        mesh="gm",
        coordinates=xyz.ravel().tolist(),
        physical_names=[region, "source", "drain"],
        elements=elements,
    )
    ds.add_gmsh_region(mesh="gm", gmsh_name=region, region=region, material="Si")
    for name in ["source", "drain"]:
        ds.add_gmsh_contact(mesh="gm", gmsh_name=name, region=region, name=name, material="metal")
    ds.finalize_mesh(mesh="gm")
    ds.create_device(device=device, mesh="gm")
    return points


def put(name, a):
    ds.node_solution(**R, name=name)
    ds.set_node_values(**R, name=name, values=np.asarray(a).tolist())


def node(name):
    return np.asarray(ds.get_node_model_values(**R, name=name))


def gate_param(axes, coords, lo, hi, eot):
    weights = []
    for j, u in enumerate(axes):
        v = coords[:, j]
        idx = np.searchsorted(u, v - 1.0e-7)
        mid = np.r_[u[0], 0.5 * (u[:-1] + u[1:]), u[-1]]
        if j == 0:
            mid = np.clip(mid, lo, hi)
        weights.append(np.diff(mid)[idx])
    x, y, z = coords.T
    hy = ((abs(y) < 1e-7) | (abs(y - axes[1][-1]) < 1e-7)).astype(float)
    hz = ((abs(z) < 1e-7) | (abs(z - axes[2][-1]) < 1e-7)).astype(float)
    area = weights[0] * (hy * weights[2] + hz * weights[1]) * 1.0e-14
    return (3.9 * phys.eps_0 / (eot * 1e-7)) * area / node("NodeVolume")


def applygate(model_name, expression, *variables):
    form = "(" + expression + ") + coxv*(Potential-gate_V+wf)"
    CreateNodeModel(device, region, model_name, form)
    for key in variables:
        CreateNodeModelDerivative(device, region, model_name, form, key)


def solve_dc(initial=False):
    kw = dict(
        type="dc",
        absolute_error=1e-8 if initial else 1e6,
        relative_error=1.0e-10,
        maximum_iterations=55,
        info=True,
    )
    report = ds.solve(**kw)
    if not report["converged"]:
        raise RuntimeError("DEVSIM did not converge")
    return len(report["iterations"])


def run(config):
    axes = [np.array(x) for x in config["axes"]]
    md = config["metadata"]
    prm = md["parameters"]
    g0 = md["channel_start_nm"]
    g1 = md["channel_end_nm"]
    ul = prm["underlap_nm"]
    extended = "--fp64" not in sys.argv
    if extended:
        for key in ("extended_model", "extended_equation", "extended_solver"):
            ds.set_parameter(name=key, value=True)
    ds.set_parameter(name="signed_element_edge_couple", value=True)
    phys.eps_0 = 8.8541878128e-14
    phys.q = 1.602176634e-19
    phys.k = 1.380649e-23
    phys.eps_si = 11.7
    nominal = make_mesh(axes)
    phys.SetSiliconParameters(device, region, 300.0)
    xyz = np.column_stack([node(k) for k in "xyz"]) * 1.0e7
    if abs(nominal - xyz).max() > 1e-7:
        raise RuntimeError("node ordering differs")
    xd = xyz[:, 0]
    dop = -1e16 + 0.5 * (1e19 + 1e16) * (erfc((xd - g0 + ul) / 1.5) + erfc((g1 + ul - xd) / 1.5))
    put("NetDoping", dop)
    put("coxv", gate_param(axes, xyz, g0, g1, 1.0))
    for key, v in [("taun", 1.0e-6), ("taup", 1.0e-6), ("wf", prm["workfunction_V"]), ("gate_V", 0.0)]:
        ds.set_parameter(**R, name=key, value=v)
    CreateSolution(device, region, "Potential")
    phys.CreateSiliconPotentialOnly(device, region)
    applygate("PotentialIntrinsicCharge", "-ElectronCharge * IntrinsicCharge", "Potential")
    for name in ["source", "drain"]:
        ds.set_parameter(device=device, name=phys.GetContactBiasName(name), value=0.0)
        phys.CreateSiliconPotentialOnlyContact(device, region, name)
    solve_dc(True)
    for key in ["Electrons", "Holes"]:
        CreateSolution(device, region, key)
        ds.set_node_values(**R, name=key, init_from="Intrinsic" + key)
    for name, high, floor, ref, exponent, vs in [
        ("un", 1350.0, 52.2, 9.68e16, 0.68, 1.07e7),
        ("up", 480.0, 44.9, 2.23e17, 0.70, 8.37e6),
    ]:
        put(name, floor + (high - floor) / (1.0 + (abs(dop) / ref) ** exponent))
        ds.edge_from_node_model(**R, node_model=name)
        expr = "(2*" + name + "@n0*" + name + "@n1/(" + name + "@n0+" + name + "@n1))"
        CreateEdgeModel(device, region, name + "low", expr)
        expr = name + "low/(1+(" + name + "low*ElectricField/" + str(vs) + ")^2)^0.5"
        CreateEdgeModel(device, region, name + "high", expr)
        CreateEdgeModelDerivatives(device, region, name + "high", expr, "Potential")
    phys.CreateSiliconDriftDiffusion(device, region, "unhigh", "uphigh")
    applygate(
        "PotentialNodeCharge",
        "-ElectronCharge*kahan3(Holes,-Electrons,NetDoping)",
        "Potential",
        "Electrons",
        "Holes",
    )
    for name in ["source", "drain"]:
        phys.CreateSiliconDriftDiffusionAtContact(device, region, name)

    def current(name):
        return sum(
            ds.get_contact_current(device=device, contact=name, equation=eq)
            for eq in (phys.ece_name, phys.hce_name)
        )

    print(
        "geometry",
        len(xd),
        node("NodeVolume").sum() * 1.0e21,
        node("NodeVolume").min() * 1.0e21,
        flush=True,
    )
    rows = []
    steps = 0
    t = time.perf_counter()
    steps += solve_dc()
    for v in np.linspace(0.025, 0.7, 28):
        ds.set_parameter(device=device, name=phys.GetContactBiasName("drain"), value=float(v))
        steps += solve_dc()
    for j, g in enumerate(np.linspace(0.0, 0.7, 29)):
        ds.set_parameter(**R, name="gate_V", value=float(g))
        steps += solve_dc()
        rec = dict(
            Vg=g,
            Id_A=current("drain"),
            Is_A=current("source"),
            phi=node("Potential").tolist(),
            n=node("Electrons").tolist(),
            p=node("Holes").tolist(),
        )
        rows.append(rec)
        print("point", g, rec["Id_A"], rec["Is_A"], flush=True)
    return dict(
        solver=ds.get_parameter(name="info")["version"],
        rows=rows,
        extended=extended,
        cpu_wall_s=time.perf_counter() - t,
        newton=steps,
        geometry_nm3=float(node("NodeVolume").sum() * 1.0e21),
        config=config,
    )


if __name__ == "__main__":
    from torchtcad.inverse import INITIAL, NAMES, structure

    folder = Path("validation/design")
    opt = json.loads((folder / "optimization.json").read_text())
    key = sys.argv[1]
    x = INITIAL if key == "reference" else opt["chosen"]["design"]
    d = structure(float(sys.argv[2]), **dict(zip(NAMES, x)))
    cfg = d.to_dict()
    result = run(cfg)
    suffix = "_fp64" if "--fp64" in sys.argv else ""
    dest = folder / f"devsim_{key}_{sys.argv[2]}{suffix}.json"
    dest.write_text(json.dumps(result))

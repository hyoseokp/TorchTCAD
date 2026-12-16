"""Independent small reference for the proposed data schema. DEVSIM 2.13.0 CPU.
Usage: python -X utf8 devsim_diode.py 501 pn_501.json [--extended]
Informed by devsim/devsim examples/diode/ssac_diode.py and diode_common.py.
The 1D domain uses cm units. Current and capacitance are per 1 cm^2.
"""

import json
import math
import os
import sys

os.environ.update(MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
from pathlib import Path

import devsim as d
from devsim.python_packages import simple_physics as phys
from devsim.python_packages.model_create import CreateNodeModel, CreateSolution

D, R = "ref", "bulk"


def build(n):
    d.create_1d_mesh(mesh="line")
    for name, x in [("a", 0.0), ("k", 2e-4)]:
        d.add_1d_mesh_line(mesh="line", pos=x, ps=2e-4 / n, tag=name)
        d.add_1d_contact(mesh="line", name=name, tag=name, material="metal")
    d.add_1d_region(mesh="line", region=R, material="Si", tag1="a", tag2="k")
    d.finalize_mesh(mesh="line")
    d.create_device(mesh="line", device=D)
    phys.eps_0 = 8.8541878128e-14
    phys.q = 1.602176634e-19
    phys.k = 1.380649e-23
    phys.SetSiliconParameters(D, R, 300.0)
    CreateNodeModel(D, R, "NetDoping", "1e17*(2/(1+exp(-(x-1e-4)/1e-6))-1)")
    d.set_parameter(device=D, name=phys.GetContactBiasName("k"), value=0.0)
    d.circuit_element(
        name="V1", n1=phys.GetContactBiasName("a"), n2=0, value=0.0, acreal=1.0, acimag=0.0
    )
    CreateSolution(D, R, "Potential")
    phys.CreateSiliconPotentialOnly(D, R)
    for name in ("a", "k"):
        phys.CreateSiliconPotentialOnlyContact(D, R, name, is_circuit=(name == "a"))
    d.solve(type="dc", absolute_error=1e-8, relative_error=1e-10, maximum_iterations=60)
    for v in ("Electrons", "Holes"):
        CreateSolution(D, R, v)
        d.set_node_values(device=D, region=R, name=v, init_from="Intrinsic" + v)
    phys.CreateSiliconDriftDiffusion(D, R)
    for name in ("a", "k"):
        phys.CreateSiliconDriftDiffusionAtContact(D, R, name, is_circuit=(name == "a"))


def current(contact):
    return sum(
        d.get_contact_current(device=D, contact=contact, equation=eq)
        for eq in (phys.ece_name, phys.hce_name)
    )


def point(mv):
    v = mv * 0.001
    d.circuit_alter(name="V1", value=v)
    info = d.solve(
        type="dc", absolute_error=1e6, relative_error=1e-10, maximum_iterations=60, info=True
    )
    if not info["converged"]:
        raise RuntimeError("DC failed at " + str(v))
    j1, j2 = current("a"), current("k")
    values = []
    for freq in (1e3, 1e6):
        d.solve(type="ac", frequency=freq)
        yr, yi = [
            -d.get_circuit_node_value(node="V1.I", solution="ssac_" + comp) for comp in ("real", "imag")
        ]
        values.append(dict(f_Hz=freq, G_S_cm2=yr, B_S_cm2=yi, C_F_cm2=yi / (2 * math.pi * freq)))
    return dict(
        V=v,
        J_a_A_cm2=j1,
        J_k_A_cm2=j2,
        imbalance_A_cm2=abs(j1 + j2),
        iterations=len(info["iterations"]),
        ac=values,
    )


if __name__ == "__main__":
    n = int(sys.argv[1])
    if n < 10:
        raise ValueError("Choose at least 10 cells")
    extended = "--extended" in sys.argv
    if extended:
        for setting in ("extended_solver", "extended_model", "extended_equation"):
            d.set_parameter(name=setting, value=True)
    build(n)
    # Reverse conditioning followed by one increasing DC sweep.
    for v in range(0, -300, -50):
        point(v)
    rows = [point(mv) for mv in range(-300, 551, 50)]
    params = {
        name: d.get_parameter(device=D, region=R, name=name)
        for name in (
            "Permittivity",
            "ElectronCharge",
            "n_i",
            "T",
            "V_t",
            "mu_n",
            "mu_p",
            "taun",
            "taup",
        )
    }
    record = dict(
        version=d.get_parameter(name="info")["version"],
        nodes=len(d.get_node_model_values(device=D, region=R, name="x")),
        model="Si 1D, simple_physics, Ohmic, ideal source at a, k grounded",
        extended=extended,
        params=params,
        n_cells=n,
        rows=rows,
    )
    Path(sys.argv[2]).write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print("nodes", record["nodes"], "max imbalance", max(row["imbalance_A_cm2"] for row in rows))
    print(rows[-1])

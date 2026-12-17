"""Conservative GAA path diagnostics and orthoscheme field export."""

import csv

import numpy as np

from .device import CLOSURES, LEVELS, configuration
from .operators import MODELS, check_point, validate_family

COLUMNS = (
    "body_cut_A",
    "body_n_A",
    "body_p_A",
    "net_body_right_A",
    "body_left_A",
    "gate_right_A",
    "gate_left_A",
    "gate_bottom_A",
    "gate_sheets_A",
    "pair_gen_A",
    "pair_loss_A",
    "pair_gen_lower_A",
    "pair_gen_upper_A",
    "cut_to_drain_A",
    "cut_error_A",
    "cut_left_error_A",
)


def write_paths(result, path):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "index",
                "Vg_V",
                "Vd_V",
                "source_A",
                "drain_A",
                "gate_A",
                "body_A",
                "lower_sheet_A",
                "middle_sheet_A",
                "upper_sheet_A",
                *COLUMNS,
                "kcl_A",
                "gauss_C",
                "accepted",
            ]
        )
        for index, row in enumerate(result.points):
            w.writerow(
                [
                    index,
                    row["V"]["gate"],
                    row["V"]["drain"],
                    *[row["I_A"][k] for k in ("source", "drain", "gate", "body")],
                    *row["sheet_A"],
                    *[row[k] for k in COLUMNS],
                    row["kcl_A"],
                    row["gauss_C"],
                    row["accepted"],
                ]
            )


def audit(device, raw, opts):
    p = configuration(device)
    extra = raw["stats"]["gaa3d"]
    if (p.body, p.grid, p.leakage) != (extra["body"], extra["grid"], extra["leakage"]) or raw["ac"]:
        raise ValueError("GAA3D deck and transport record disagree")
    if opts.learned:
        validate_family(p)
        if (
            opts.closure not in CLOSURES
            or raw["stats"].get("weights_sha256") != MODELS[opts.closure][1]
        ):
            raise ValueError("Unknown or changed StackDG weights")
        if opts.stack_guidance == "none" and p.grid != "coarse":
            raise ValueError("Invalid learned grid")
    if opts.stack_guidance != "none" and (p.connected or LEVELS.index(p.grid) < 2):
        raise ValueError("Incompatible GAA3D guidance")
    for rec in raw["points"]:
        if opts.learned:
            check_point(rec["V"])
        if not rec["accepted"]:
            continue
        i = rec["I_A"]
        sheet = rec["sheet_A"]
        if len(sheet) != 3 or not np.isfinite([*sheet, *[rec[k] for k in COLUMNS]]).all():
            raise ValueError("Nonfinite or incomplete GAA3D currents")
        tol = opts.current_atol_A + opts.current_rtol * sum(abs(v) for v in i.values())
        d = sum(sheet) + rec["body_cut_A"] - rec["net_body_right_A"] - rec["gate_right_A"]
        mismatch = [
            i["drain"] - d,
            d - rec["cut_to_drain_A"],
            rec["cut_error_A"],
            rec["cut_left_error_A"],
            rec["body_cut_A"] - rec["body_n_A"] - rec["body_p_A"],
            i["body"] - rec["body_left_A"] - rec["net_body_right_A"],
            i["gate"] - rec["gate_right_A"] - rec["gate_left_A"],
            i["gate"] - rec["gate_bottom_A"] - rec["gate_sheets_A"],
            rec["pair_gen_A"] - rec["pair_gen_lower_A"] - rec["pair_gen_upper_A"],
        ]
        if max(abs(v) for v in mismatch) > tol or rec["residual"] > opts.rtol:
            raise ValueError("GAA3D current path or residual check failed")
        if (p.leakage not in ("gate", "both") and i["gate"] != 0.0) or (
            p.leakage not in ("btbt", "both")
            and (rec["pair_gen_A"] != 0.0 or rec["pair_loss_A"] != 0.0)
        ):
            raise ValueError("Unrequested transfer mechanism")


def cell_current(mesh, state):
    """Signed conventional flux divided by each orthoscheme leg's dual area.

    Integrating the x component through x=E+L/2 with normal -x recovers
    sheet_A and body_cut_A. Boundary reactions are accounted for separately.
    """
    valid = mesh.transport > 0
    edges = mesh.edges[valid]
    delta = mesh.points[edges[:, 1]] - mesh.points[edges[:, 0]]
    axis = np.argmax(abs(delta), axis=1)
    leg = delta[np.arange(len(edges)), axis]
    flux = (
        (state["electron_A"][valid] + state["hole_A"][valid])
        * 1.0e14
        / (leg * mesh.transport[valid])
    )
    key = edges[:, 0].astype(np.int64) * mesh.s + edges[:, 1]
    order = np.argsort(key)
    keys = key[order]
    sem = mesh.region < 3
    c = mesh.cells[sem]
    xyz = np.full((len(c), 3), np.nan)
    rows = np.arange(len(c))
    for a, b in zip(c.T[:-1], c.T[1:]):
        info = np.minimum(a, b).astype(np.int64) * mesh.s + np.maximum(a, b)
        indices = order[np.searchsorted(keys, info)]
        if not np.array_equal(key[indices], info):
            raise ValueError("Invalid conducting leg")
        xyz[rows, axis[indices]] = flux[indices]
    if not np.isfinite(xyz).all():
        raise ArithmeticError("Missing cell flux")
    result = np.zeros((len(mesh.cells), 3))
    result[sem] = xyz
    return result


def tetrahedra(mesh):
    """Give VTK positively oriented cells without reordering the solver's signed legs."""
    cells = mesh.cells.copy()
    for start in range(0, len(cells), 100000):
        c = cells[start : start + 100000]
        det = np.linalg.det(mesh.points[c[:, 1:]] - mesh.points[c[:, 0, None]])
        neg = det < 0
        c[neg, :2] = c[neg, 1::-1]
    return cells


def electrodes(m):
    ids = np.full(m.n, -1, dtype=np.int8)
    for i, patch in enumerate(m.patches):
        ids[patch.nodes] = i
    return ids

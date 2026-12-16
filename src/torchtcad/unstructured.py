"""Simplex finite volumes with lumped positive control volumes.

The edge transmissibilities are the negatives of the linear finite-element
off-diagonal stiffness terms. Only meshes with nonnegative assembled
transmissibilities are accepted for the two-point transport operator.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import factorial
from pathlib import Path

import numpy as np

from .device import Device, finite
from .mesh import _surface, assemble


def _connectivity(indices, n, width):
    raw = np.asarray(indices)
    if raw.ndim != 2 or raw.shape[1] != width or not len(raw):
        raise ValueError(f"Expected (N,{width}) connectivity")
    if raw.dtype.kind not in "iu" or np.min(raw) < 0 or np.max(raw) >= n:
        raise ValueError("Invalid vertex index")
    a = np.asarray(raw, dtype=np.int64)
    ordered = np.sort(a, axis=1)
    if np.any(np.diff(ordered, axis=1) == 0):
        raise ValueError("Repeated vertex in element")
    if len(np.unique(ordered, axis=0)) != len(a):
        raise ValueError("Duplicate simplex or facet")
    return a


def triangulated(dev, props, limit):
    graph = dev.graph
    x = np.asarray(graph["points_nm"], float)
    if x.ndim != 2 or x.shape[1] not in (1, 2, 3) or len(x) > limit or not np.isfinite(x).all():
        raise ValueError("Expected finite mesh coordinates in nm")
    n, d = x.shape
    if len(np.unique(x, axis=0)) != n:
        raise ValueError("Merge coincident mesh vertices before simulation")
    cells = _connectivity(graph["cells"], n, d + 1)
    if len(np.unique(cells)) != n:
        raise ValueError("Orphan vertices must be removed")
    categories = [r["name"] for r in dev.regions]
    rid = np.array([categories.index(name) for name in graph["regions"]], int)
    if len(rid) != len(cells):
        raise ValueError("One region per simplex is required")
    B = x[cells[:, 1:]] - x[cells[:, 0, None]]
    jac = np.abs(np.linalg.det(B))
    if np.any(jac <= 0) or np.max(np.linalg.cond(B)) > 1e8:
        raise ValueError("Degenerate or ill-conditioned simplex")
    inv = np.linalg.inv(B)
    grad = np.concatenate([-inv.sum(axis=2, keepdims=True), inv], axis=2)
    mult = finite([1.0, dev.area_nm2, dev.width_nm, 1.0][d], "extrusion", True)
    vol = mult * jac / factorial(d)
    K = -np.einsum("eki,ekj->eij", grad, grad) * vol[:, None, None]
    i, j = np.array(list(combinations(range(d + 1), 2))).T
    g = K[:, i, j]
    g[abs(g) < 1.0e-13 * np.abs(g).max(axis=1, keepdims=True)] = 0.0
    ed = np.stack([cells[:, i], cells[:, j]], axis=2)
    faces = Counter(tuple(sorted(face)) for cell in cells for face in combinations(cell, d))
    if max(faces.values()) > 2:
        raise ValueError("Non-manifold simplex mesh")
    patches = []
    seen = set()
    for item in dev.contacts:
        verts = _connectivity(item["facets"], n, d)
        for f in verts:
            face = tuple(sorted(f))
            if faces.get(face) != 1:
                raise ValueError("A contact facet must lie on the domain exterior")
            if face in seen:
                raise ValueError("Overlapping boundary facets")
            seen.add(face)
        if d == 1:
            area = np.ones(len(verts))
        elif d == 2:
            area = np.linalg.norm(x[verts[:, 0]] - x[verts[:, 1]], axis=1)
        else:
            b = x[verts[:, 1:]] - x[verts[:, 0, None]]
            area = np.linalg.norm(np.cross(b[:, 0], b[:, 1]), axis=1) * 0.5
        patches.append(_surface(item["name"], item["kind"], verts, area * mult, item, n))
    m = assemble(dev, props, x, cells, rid, vol, ed, g, patches, [])
    m.diagnostics.update(
        scheme="lumped P1 simplex dual", max_jacobian_condition=float(np.linalg.cond(B).max())
    )
    return m


def from_gmsh(path, regions, contacts, *, length_unit_nm=1.0, **kwargs):
    """Import first-order meshes with named physical groups, using meshio.

    regions = {"domain": {"material":"Si", "doping_cm3":1e17}}
    contacts = {"S": {"name":"source","kind":"ohmic"}, ...}
    """
    import meshio

    src = meshio.read(path)
    scale = finite(length_unit_nm, "Gmsh coordinate scale", True)
    definitions = [dict(v, name=k) for k, v in regions.items()]
    d = max((int(v[1]) for v in src.field_data.values()), default=0)
    if d not in (1, 2, 3):
        raise ValueError("Gmsh physical groups required")
    cells = []
    names = []
    boundaries = []
    kinds = ["vertex", "line", "triangle", "tetra"]
    for dim, group in [(d, regions), (d - 1, contacts)]:
        k = kinds[dim]
        indices = src.get_cells_type(k)
        tags = src.get_cell_data("gmsh:physical", k)
        if dim == d:
            used = np.zeros(len(tags), bool)
        for label, values in group.items():
            if label not in src.field_data or int(src.field_data[label][1]) != dim:
                raise ValueError(f"Unknown physical group {label}")
            sel = tags == src.field_data[label][0]
            if not np.any(sel):
                raise ValueError("Empty physical group " + label)
            if dim == d:
                used |= sel
                cells.extend(indices[sel].tolist())
                names.extend([label] * int(sel.sum()))
            else:
                boundaries.append({"name": label, **values, "facets": indices[sel].tolist()})
        if dim == d and not used.all():
            raise ValueError("Missing region mapping")
    points = np.asarray(src.points)
    if points.shape[1] > d and np.max(np.ptp(points[:, d:], axis=0), initial=0) > 1.0e-12:
        raise ValueError("For a 2D mesh use the xy plane")
    graph = dict(points_nm=(points[:, :d] * scale).tolist(), cells=cells, regions=names)
    return Device(Path(path).stem, [], definitions, boundaries, graph=graph, **kwargs)


def simplex_grid(axes, material="Si", doping_cm3=1e17, width_nm=100.0, area_nm2=1e6):
    """Independent linear-triangle or tetrahedral resistor example for reduction tests."""
    import itertools

    x = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(axes))
    d = len(axes)
    shape = tuple(map(len, axes))
    cells = []
    for base in itertools.product(*[range(n - 1) for n in shape]):
        for p in itertools.permutations(range(d)):
            vertices = [np.ravel_multi_index(base, shape)]
            curr = np.array(base, int)
            for axis in p:
                curr[axis] += 1
                vertices.append(np.ravel_multi_index(curr, shape))
            cells.append(list(map(int, vertices)))
    faces = Counter(tuple(sorted(f)) for c in cells for f in combinations(c, d))
    contacts = [
        dict(
            name=label,
            kind="ohmic",
            facets=[list(f) for f, n in faces.items() if n == 1 and all(x[i, 0] == v for i in f)],
        )
        for label, v in [("source", axes[0][0]), ("drain", axes[0][-1])]
    ]
    return Device(
        "Simplex resistor",
        [],
        [dict(name="bulk", material=material, doping_cm3=doping_cm3)],
        contacts,
        graph=dict(points_nm=x.tolist(), cells=cells, regions=["bulk"] * len(cells)),
        width_nm=width_nm,
        area_nm2=area_nm2,
        model=dict(mobility="constant", srh=True),
        sweep=dict(terminal="drain", values=[0, 0.05, 0.1]),
    )

"""Integrate semiconductor-insulator surfaces on orthogonal cells and simplexes."""

from __future__ import annotations

from itertools import combinations, product

import numpy as np


def _faces(cells, d):
    if cells.shape[1] == d + 1:
        return np.array(list(combinations(range(d + 1), d)))
    corners = np.array(list(product((0, 1), repeat=d)))
    if len(corners) != cells.shape[1]:
        raise ValueError("Unsupported element")
    return np.array([np.flatnonzero(corners[:, k] == v) for k in range(d) for v in range(2)])


def dielectric_facets(device, mesh):
    """Return vertices and dielectric names for each shared facet.

    Only faces shared by exactly one semiconductor cell and one dielectric cell
    contribute. There is no additional charge on an exterior without cells.
    """
    mats = device.resolve_materials()
    names = np.array([r["material"] for r in device.regions])
    is_semi = np.array([name != "void" and mats[name]["kind"] == "semiconductor" for name in names])
    patterns = _faces(mesh.cells, mesh.dim)
    if not is_semi[mesh.region].any() or is_semi[mesh.region].all():
        return np.empty((0, patterns.shape[1]), dtype=int), np.empty(0, dtype=str)
    mixed = (mesh.active_volume > 0) & (mesh.volume > mesh.active_volume)
    candidate = np.sum(mixed[mesh.cells], axis=1) >= patterns.shape[1]
    cells = mesh.cells[candidate]
    regions = mesh.region[candidate]
    a = cells[:, patterns].reshape(-1, patterns.shape[1])
    r = np.repeat(regions, len(patterns))
    sel = mixed[a].all(axis=1)
    a = a[sel]
    r = r[sel]
    if not len(a):
        return a, names[r]
    key = np.sort(a, axis=1)
    order = np.lexsort(key.T)
    matches = (key[order[1:]] == key[order[:-1]]).all(axis=1)
    if (matches[:-1] & matches[1:]).any():
        raise ValueError("Non-manifold material interface")
    i, j = order[:-1][matches], order[1:][matches]
    cross = is_semi[r[i]] != is_semi[r[j]]
    dielectric_side = np.where(is_semi[r[i]], j, i)[cross]
    return a[dielectric_side], names[r[dielectric_side]]


def surface_area(device, mesh, *, materials=None, axes=None, include_gates=False):
    """Lumped area in nm². Optional normal projection for anisotropic DG."""
    d = mesh.dim
    axes = "xyz"[:d] if axes is None else axes
    if not isinstance(axes, str) or not axes or set(axes) - set("xyz"[:d]):
        raise ValueError("Select a nonempty subset of device axes")
    weights = np.array([k in axes for k in "xyz"[:d]], float)
    nodes, ins = dielectric_facets(device, mesh)
    if isinstance(materials, str):
        materials = [materials]
    if materials is not None:
        nodes = nodes[np.isin(ins, materials)]
    area = np.zeros(mesh.n)
    if len(nodes):
        xyz = mesh.points[nodes]
        if d == 1:
            normal = np.full((len(nodes), 1), device.area_nm2)
        elif d == 2:
            tangent = xyz[:, 1] - xyz[:, 0]
            normal = np.column_stack([tangent[:, 1], -tangent[:, 0]]) * device.width_nm
        else:
            normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
            if nodes.shape[1] == 3:
                normal *= 0.5
        a = (normal**2 @ weights) / np.linalg.norm(normal, axis=1)
        if device.coordinate_system == "axisymmetric":
            from .mesh import annular_face_weights

            lump = annular_face_weights(xyz) * weights[np.argmax(np.abs(normal), axis=1), None]
            area += np.bincount(nodes.ravel(), lump.ravel(), minlength=mesh.n)
        else:
            area += np.bincount(
                nodes.ravel(), np.repeat(a / nodes.shape[1], nodes.shape[1]), minlength=mesh.n
            )
    if include_gates:
        for patch in mesh.patches:
            if patch.kind != "gate":
                continue
            direction = patch.settings.get("face", "")[:1]
            if direction and direction not in axes:
                continue
            if not direction and len(set(axes)) < d:
                raise ValueError("Specify all axes for a simplex gate with no normal label")
            area[patch.nodes] += patch.area
    return area

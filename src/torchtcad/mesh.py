"""Vertex-centred finite volumes. Length, surface, volume: nm, nm², nm³."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .device import Device, finite


@dataclass
class Patch:
    name: str
    kind: str
    nodes: np.ndarray
    area: np.ndarray
    settings: dict


@dataclass
class Mesh:
    dim: int
    points: np.ndarray
    volume: np.ndarray
    active_volume: np.ndarray
    doping: np.ndarray
    mat: np.ndarray
    edges: np.ndarray
    dielectric: np.ndarray
    transport: np.ndarray
    patches: list
    cells: np.ndarray
    region: np.ndarray
    axes: list
    materials: list
    region_names: list
    index: np.ndarray | None = None
    diagnostics: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.points)

    @property
    def s(self):
        return int((self.active_volume > 0).sum())

    @property
    def nedges(self):
        return len(self.edges)

    @property
    def length(self):
        return np.linalg.norm(self.points[self.edges[:, 0]] - self.points[self.edges[:, 1]], axis=1)

    def info(self):
        return dict(
            dimension=self.dim,
            nodes=self.n,
            semiconductor_nodes=self.s,
            edges=self.nedges,
            cells=len(self.cells),
            unknowns_before_contacts=self.n
            + self.diagnostics.get("carrier_dofs_per_vertex", 2) * self.s,
            volume_nm3=float(self.volume.sum()),
            semiconductor_volume_nm3=float(self.active_volume.sum()),
            min_step_nm=float(self.length.min()),
            max_step_nm=float(self.length.max()),
            bounds_nm=[self.points.min(0).tolist(), self.points.max(0).tolist()],
            surfaces=[
                dict(name=p.name, kind=p.kind, nodes=len(p.nodes), area_nm2=float(p.area.sum()))
                for p in self.patches
            ],
            diagnostics=self.diagnostics,
        )


def _window(x, bounds):
    if bounds is None:
        return np.ones(len(x), bool)
    if len(bounds) != x.shape[1]:
        raise ValueError("Specify one interval per axis, use null for the full axis")
    sel = np.ones(len(x), bool)
    for j, p in enumerate(bounds):
        if p is not None:
            if len(p) != 2 or float(p[0]) > float(p[1]):
                raise ValueError("Invalid interval")
            sel &= (x[:, j] >= float(p[0]) - 1.0e-8) & (x[:, j] <= float(p[1]) + 1.0e-8)
    return sel


def annular_face_weights(xyz):
    """Surface area assigned to the two nodes of a meridional line in the x-r plane."""
    r = xyz[:, :, 1]
    mid = r.mean(axis=1)
    if np.any(r < 0):
        raise ValueError("Negative radius")
    dx = np.abs(xyz[:, 1, 0] - xyz[:, 0, 0])
    dr = np.abs(r[:, 1] - r[:, 0])
    if np.any((dx > 0) & (dr > 0)):
        raise ValueError("Use orthogonal faces in the axial-radial mesh")
    # Disk-normal faces are split into exact annuli. Lateral faces are split into half cylinders.
    return np.where(
        (dr > 0)[:, None], np.pi * np.abs(r**2 - mid[:, None] ** 2), np.pi * r * dx[:, None]
    )


def _surface(name, kind, vtx, area, settings, n):
    if not len(vtx):
        raise ValueError(f"No mesh facets selected for contact {name}")
    weights = area.ravel() if area.ndim == 2 else np.repeat(area / vtx.shape[1], vtx.shape[1])
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Electrode must have positive area. The axis is a symmetry boundary.")
    areas = np.bincount(vtx.ravel(), weights, minlength=n)
    mask = np.flatnonzero(areas > 0)
    return Patch(str(name), kind, mask, areas[mask], settings)


def _axis(values):
    if isinstance(values, dict):
        lo, hi = map(float, values["range"])
        step = finite(values["step"], "step", True)
        m = int(np.ceil((hi - lo) / step))
        if not 1 <= m <= 1000000:
            raise ValueError("Invalid axis length")
        return np.linspace(lo, hi, m + 1)
    return np.asarray(values, dtype=float)


def _cartesian(dev, props, limit):
    dim = len(dev.axes)
    if dim not in (1, 2, 3):
        raise ValueError("Device needs one, two or three axes")
    if not dev.regions:
        raise ValueError("At least one region is required")
    ax = [_axis(a) for a in dev.axes]
    for d, values in enumerate(ax):
        if (
            values.ndim != 1
            or len(values) < 2
            or not np.isfinite(values).all()
            or np.any(np.diff(values) < 1.0e-7)
        ):
            raise ValueError("Axes must be finite and strictly increasing (nm)")
        # Snap material interfaces and electrode edges into the mesh, including interior cuts.
        cuts = []
        for entry in dev.regions + dev.contacts:
            bounds = entry.get("bounds", entry.get("window"))
            if bounds is not None:
                if len(bounds) != dim:
                    raise ValueError("Bounds dimension mismatch")
                if bounds[d] is not None:
                    cuts.extend(bounds[d])
            if entry.get("face", "")[:1] == "xyz"[d] and "at_nm" in entry:
                cuts.append(entry["at_nm"])
        if cuts:
            vals = np.array(cuts, float)
            if (
                not np.isfinite(vals).all()
                or np.min(vals) < values[0] - 1e-7
                or np.max(vals) > values[-1] + 1e-7
            ):
                raise ValueError("Region/contact outside mesh bounds")
            vals = np.sort(np.r_[values, vals])
            ax[d] = vals[np.r_[True, np.diff(vals) > 1.0e-7]]
    shape = tuple(map(len, ax))
    if math.prod(shape) > limit:
        raise ValueError(
            f"Mesh envelope {math.prod(shape)} nodes exceeds the configured limit {limit}"
        )
    points = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, dim)
    sh = np.array(shape) - 1
    cc = np.indices(sh).reshape(dim, -1).T
    lo = np.column_stack([v[cc[:, i]] for i, v in enumerate(ax)])
    delta = np.column_stack([np.diff(v)[cc[:, i]] for i, v in enumerate(ax)])
    centres = lo + 0.5 * delta
    rid = np.full(len(cc), -1, dtype=int)
    for j, region in enumerate(dev.regions):
        sel = _window(centres, region.get("bounds"))
        if not np.any(sel):
            raise ValueError(f"Empty region {region.get('name', j)}")
        rid[sel] = j if region.get("material") != "void" else -1
    if not np.any(rid >= 0):
        raise ValueError("No active mesh cells")
    cells_idx = np.full(len(cc), -1, int)
    keep = rid >= 0
    cells_idx[keep] = np.arange(keep.sum())
    cc, centres, delta, rid = cc[keep], centres[keep], delta[keep], rid[keep]
    offsets = np.array(list(itertools.product([0, 1], repeat=dim)))
    corners = np.stack([np.ravel_multi_index((cc + o).T, shape) for o in offsets], 1)
    used, index = np.unique(corners, return_inverse=True)
    vertex = corners = index.reshape(corners.shape)
    lut = np.full(len(points), -1, int)
    lut[used] = np.arange(len(used))
    points = points[used]
    mult = [1.0, dev.area_nm2, dev.width_nm, 1.0][dim]
    volume = delta.prod(axis=1) * finite(mult, "cross-section", True)
    revolved = dev.coordinate_system == "axisymmetric"
    fractions = None
    if revolved:
        # Vertices are ordered (x-,r-),(x-,r+),(x+,r-),(x+,r+).
        axial = annular_face_weights(points[vertex[:, :2]])
        volume = axial.sum(1) * delta[:, 0]
        fractions = np.tile(0.5 * axial / axial.sum(1, keepdims=True), (1, 2))
    patches = []
    for item in dev.contacts:
        name, kind = item["name"], item["kind"]
        face = item.get("face", "")
        if len(face) != 2 or face[0] not in "xyz"[:dim] or face[1] not in "+-":
            raise ValueError(f"{name}: face must be an oriented axis, for example x-")
        d = "xyz".index(face[0])
        step = 1 if face[1] == "+" else -1
        other = cc.copy()
        other[:, d] += step
        inbounds = (other[:, d] >= 0) & (other[:, d] < sh[d])
        mask = ~inbounds
        mask[inbounds] = cells_idx[np.ravel_multi_index(other[inbounds].T, sh)] < 0
        if "region" in item:
            mask &= np.array([r["name"] == item["region"] for r in dev.regions])[rid]
        center = centres.copy()
        center[:, d] += step * 0.5 * delta[:, d]
        if "at_nm" in item:
            mask &= np.abs(center[:, d] - item["at_nm"]) < 1e-7
        mask &= _window(center, item.get("window"))
        ids = vertex[mask][:, offsets[:, d] == int(step == 1)]
        facet = annular_face_weights(points[ids]) if revolved else volume[mask] / delta[mask, d]
        patches.append(_surface(name, kind, ids, facet, item, len(points)))
    eidx = []
    geom = []
    for d in range(dim):
        low = np.flatnonzero(offsets[:, d] == 0)
        high = np.flatnonzero(offsets[:, d] == 1)
        eidx.append(np.stack([vertex[:, low], vertex[:, high]], 2))
        if revolved and d == 0:
            geom.append(axial / delta[:, 0, None])
        else:
            # For radial edges this is pi*r_mid*dx/dr per endpoint.
            geom.append(
                np.broadcast_to(
                    (volume / (len(low) * delta[:, d] ** 2))[:, None], (len(vertex), len(low))
                )
            )
    return assemble(
        dev,
        props,
        points,
        vertex,
        rid,
        volume,
        np.concatenate(eidx, 1),
        np.concatenate(geom, 1),
        patches,
        ax,
        lut.reshape(shape),
        fractions=fractions,
    )


def assemble(dev, props, points, cells, rid, vol, eidx, g, patches, ax, index=None, fractions=None):
    dim = points.shape[1]
    n = len(points)
    names = list(props)
    keys = [r.get("name") for r in dev.regions]
    if len(set(keys)) != len(keys) or any(not k for k in keys):
        raise ValueError("Region names must be nonempty and unique")
    im = np.array(
        [names.index(r["material"]) if r["material"] != "void" else -1 for r in dev.regions]
    )[rid]
    if (im < 0).any():
        raise ValueError("Void cannot be a mesh cell")
    semi = np.array([v["kind"] == "semiconductor" for v in props.values()])[im]
    eps = np.array([v["eps"] for v in props.values()])[im]

    def scatter(v):
        if fractions is not None:
            return np.bincount(cells.ravel(), (v[:, None] * fractions).ravel(), minlength=n)
        return np.bincount(
            cells.ravel(), np.repeat(v / cells.shape[1], cells.shape[1]), minlength=n
        )

    volume = scatter(vol)
    sv = scatter(vol * semi)
    dope = scatter(
        np.array([r.get("doping_cm3", 0.0) for r in dev.regions])[rid] * vol * semi
    ) / np.where(sv > 0, sv, 1.0)
    imat = np.zeros(n, dtype=np.int32)
    dominant = np.zeros(n)
    for j in np.unique(im):
        part = scatter(vol * (im == j))
        active = (part > dominant) & ((sv == 0) | (props[names[j]]["kind"] == "semiconductor"))
        imat[active] = j
        dominant[active] = part[active]
    for profile in dev.doping:
        sel = _window(points, profile.get("bounds")) & (sv > 0)
        if "region" in profile:
            sel &= scatter(vol * (rid == keys.index(profile["region"]))) > 0
        val = profile.get("value_cm3", 0.0)
        kind = profile.get("type", "constant")
        if kind == "gaussian":
            centre = np.asarray(profile["center_nm"], float)
            radius = np.asarray(profile["sigma_nm"], float)
            if np.any(radius <= 0):
                raise ValueError("sigma_nm must be positive")
            val = val * np.exp(-0.5 * np.sum(((points - centre) / radius) ** 2, axis=1))
        elif kind in ("erfc", "tanh"):
            from scipy.special import erfc

            d = "xyz".index(profile["axis"])
            t = (points[:, d] - profile["center_nm"]) / finite(
                profile["width_nm"], "width_nm", True
            )
            if profile.get("direction", 1) < 0:
                t = -t
            val = val * 0.5 * (erfc(-t) if kind == "erfc" else 1 + np.tanh(t))
        elif kind == "values":
            val = np.asarray(profile["values_cm3"], float)
        elif kind != "constant":
            raise ValueError("Unknown doping type " + kind)
        if "depth_nm" in profile:
            from scipy.special import erfc

            dist = np.abs(points[:, "xyz".index(profile["depth_axis"])] - profile["surface_nm"])
            depth = finite(profile["depth_nm"], "depth_nm", True)
            val = val * 0.5 * erfc((dist - depth) / (0.2 * depth))
        if profile.get("combine", "add") == "replace":
            dope[sel] = 0.0
        elif profile.get("combine", "add") != "add":
            raise ValueError("Invalid doping combination")
        dope[sel] += np.broadcast_to(val, (n,))[sel]
    if not np.isfinite(dope).all():
        raise ValueError("Invalid doping")
    order = np.argsort(-(sv > 0).astype(np.int8), kind="stable")
    inv = np.empty_like(order)
    inv[order] = np.arange(n)
    ei = np.sort(inv[eidx].reshape(-1, 2), axis=1)
    code = ei[:, 0] * np.int64(n) + ei[:, 1]
    uniq, ix = np.unique(code, return_inverse=True)
    epsg = np.bincount(ix, (g * eps[:, None]).ravel())
    tg = np.bincount(ix, (g * semi[:, None]).ravel())
    edges = np.stack([uniq // n, uniq % n], axis=1)
    for p in patches:
        p.nodes = inv[p.nodes]
    if index is not None:
        index = np.where(index >= 0, inv[index], -1)
    mesh = Mesh(
        dim,
        points[order],
        volume[order],
        sv[order],
        dope[order],
        imat[order],
        edges,
        epsg,
        tg,
        patches,
        inv[cells],
        rid,
        ax,
        [dict(name=k, **props[k]) for k in names],
        keys,
        index,
    )
    if abs(mesh.volume.sum() - vol.sum()) > 1e-10 * vol.sum():
        raise ArithmeticError("Incorrect mesh volume")
    _audit(mesh)
    mesh.diagnostics.update(
        min_control_volume_nm3=float(mesh.volume.min()),
        active_fraction=float(mesh.active_volume.sum() / mesh.volume.sum()),
        material_interface_nodes="volume-weighted doping, dominant Si material",
    )
    return mesh


def _audit(m):
    if m.n == 0 or np.any(m.volume <= 0) or np.any(m.length <= 0):
        raise ValueError("Invalid finite volume geometry")
    if (m.dielectric < -1e-10).any() or (m.transport < -1e-10).any():
        raise ValueError("Nonmonotone dual grid. Remesh with nonnegative couplings.")
    if not m.patches:
        raise ValueError("Need contacts")
    groups = {}
    pins = np.full(m.n, -1, int)
    gates = np.zeros(m.n, bool)
    for p in m.patches:
        if p.kind not in ("ohmic", "metal", "gate", "schottky"):
            raise ValueError(f"Unsupported contact {p.kind}")
        import re

        if (
            not isinstance(p.name, str)
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,47}", p.name)
            or not len(p.nodes)
        ):
            raise ValueError(
                "Contact needs an ASCII name starting with a letter and at least one mesh node"
            )
        if p.name in groups and groups[p.name] != p.kind:
            raise ValueError("Conflicting contact types")
        groups[p.name] = p.kind
        if p.kind in ("ohmic", "metal", "schottky"):
            ti = list(groups).index(p.name)
            if np.any((pins[p.nodes] >= 0) & (pins[p.nodes] != ti)):
                raise ValueError("Different electrodes share mesh nodes")
            pins[p.nodes] = ti
            if p.kind != "metal" and max(p.nodes) >= m.s:
                raise ValueError(f"{p.name} requires semiconductor nodes")
            if p.kind == "metal" and min(p.nodes) < m.s:
                raise ValueError("A metal gate needs a resolved dielectric. Use gate for EOT.")
        if p.kind == "gate":
            finite(p.settings["eot_nm"], "EOT", True)
            gates[p.nodes] = True
    if np.any(gates & (pins >= 0)):
        raise ValueError("Gate and pinned contact overlap")
    for count, coupling, kind in [
        (m.s, m.transport, "charge transport"),
        (m.n, m.dielectric, "electrostatics"),
    ]:
        if not count:
            continue
        a, b = m.edges[coupling > 0].T
        nc, labels = connected_components(
            coo_matrix((np.ones(len(a)), (a, b)), shape=(count, count)), directed=False
        )
        bound = pins[:count] >= 0
        if kind == "electrostatics":
            bound = bound | gates
        if len(np.unique(labels[bound])) != nc:
            raise ValueError(f"An isolated {kind} component has no boundary condition.")
        m.diagnostics[kind + "_components"] = int(nc)


def build(device, max_nodes=2_000_000):
    dev = Device.from_dict(device) if isinstance(device, dict) else device
    if isinstance(dev.graph, dict) and "generator" in dev.graph:
        from .gaa3d.device import is_stack

        if is_stack(dev):
            from .gaa3d.geometry import mesh

            return mesh(dev, max_nodes)
    props = dev.resolve_materials()
    if dev.coordinate_system not in ("cartesian", "axisymmetric"):
        raise ValueError("Unknown coordinate system")
    if dev.coordinate_system == "axisymmetric":
        if dev.graph is not None or len(dev.axes) != 2 or _axis(dev.axes[1])[0] < 0:
            raise ValueError(
                "Axisymmetric devices require an orthogonal axial x and nonnegative radial y"
            )
        result = _cartesian(dev, props, max_nodes)
        result.diagnostics.update(
            coordinate_system="axisymmetric",
            axial_coordinate="x",
            radial_coordinate="y",
            angle_rad=2.0 * np.pi,
        )
        return result
    if dev.graph is None:
        return _cartesian(dev, props, max_nodes)
    from .unstructured import triangulated

    return triangulated(dev, props, max_nodes)

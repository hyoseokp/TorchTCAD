"""Self-contained 3D surface and longitudinal sections of stored GAA3D biases.

The WebGL panel uses true material boundary triangles. Section samples
use the parent P1 element for voltage and log density, and the constant
element vector for current. Quantization affects display only.
"""

import base64
import gzip
import json
from importlib.resources import files
from pathlib import Path

import numpy as np

from ..device import dumpable
from .device import configuration
from .export import cell_current
from .geometry import _directions
from .tunneling import skin


def lut(colors):
    stops = np.array([list(bytes.fromhex(k[1:])) for k in colors])
    x = np.linspace(0.0, 1.0, len(colors))
    return (
        np.rint(np.stack([np.interp(np.linspace(0.0, 1.0, 256), x, s) for s in stops.T], axis=1))
        .astype(int)
        .tolist()
    )


def blob(data):
    return base64.b64encode(gzip.compress(data, 6, mtime=0)).decode("ascii")


def sx(x):
    return np.sign(x) * np.log10(1 + abs(x) / 1.0e13)


def exterior(m):
    raw = []
    info = []
    indices = []
    for k in (0, 1, 2, 3, 4, 5, 6):
        f = skin(m["cells"][m["reg"] == k])
        parts = [(k, f)]
        if k == 1:
            lower = m["pts"][f, 0].mean(1) < 0.5 * m["pts"][:, 0].max()
            parts = [(1, f[lower]), (7, f[~lower])]
        for code, tri in parts:
            seen, u = np.unique(tri.ravel(), return_inverse=True)
            pts = np.column_stack((m["pts"][seen], sx(m["doping"][seen]))).astype("<f4")
            raw.extend((pts.tobytes(), u.astype("<u4").tobytes()))
            info.append(dict(k=code, n=len(pts), t=len(tri)))
            indices.append(seen)
    return blob(b"".join(raw)), info, np.concatenate(indices)


def quant(a):
    vals = np.isfinite(a)
    if not np.any(vals):
        raise ValueError("Empty channel")
    v = a[vals]
    lo = float(v.min())
    hi = float(v.max())
    if hi == lo:
        hi = lo + 1
    d = np.zeros(a.shape, dtype="<u2")
    d[vals] = (1.0 + np.rint(((v - lo) / (hi - lo)) * 65534.0)).clip(1, 65535).astype(np.uint16)
    return d.tobytes(), [lo, hi]


class Section:
    def __init__(self, mesh, p):
        nodes = mesh.points
        axes = mesh.axes
        raw = mesh.cells
        z = 0.5 * axes[2][-1]
        self.z = z
        # Bound the raster allocation separately from the solver grid.
        extent_x = axes[0][-1]
        low, high = axes[1][0], axes[1][-1]
        factor = min(10.0, 1200.0 / max(extent_x, high - low))
        nx = max(90, round(factor * extent_x))
        ny = max(150, round(factor * (high - low)))
        x = (np.arange(nx) + 0.5) * extent_x / nx
        y = high - (np.arange(ny) + 0.5) * (high - low) / ny
        self.axis = (x, y)
        self.size = ny, nx
        xyz = np.column_stack(
            (np.tile(x, len(y)), np.repeat(y, len(x)), np.full(len(x) * len(y), z))
        )
        # Build the same key as the generator. Most cells are never sampled.
        zlo = np.searchsorted(axes[2], z, side="right") - 1
        lo = axes[2][zlo]
        hi = axes[2][zlo + 1]
        zc = nodes[raw[:, 0], 2]
        active = np.flatnonzero(zc == (hi if _directions(0.0, 0.5 * (lo + hi), p)[1] else lo))
        # A plane exactly on a vertical-leg orientation change can select
        # cells on both sides. Keep the unique interval with this min z.
        active = active[nodes[raw[active], 2].min(1) == lo]
        cells = raw[active]
        points = nodes[cells]
        minp = points.min(1)
        ix = np.searchsorted(axes[0], minp[:, 0])
        J = np.searchsorted(axes[1], minp[:, 1])
        perm = np.argmax(abs(np.diff(points, axis=1)), axis=2)
        table = np.full((len(axes[0]) - 1, len(axes[1]) - 1, 3, 3), -1, np.int32)
        table[ix, J, perm[:, 0], perm[:, 1]] = active
        if np.count_nonzero(table >= 0) != len(active):
            raise ValueError("Overlapping tetrahedra")
        base = []
        dx = []
        for v, ax in zip(xyz.T, axes):
            a = np.searchsorted(ax, v, side="right").clip(1, len(ax) - 1) - 1
            base.append(a)
            dx.append((v - ax[a]) / (ax[a + 1] - ax[a]))
        by = 0.5 * (axes[1][base[1]] + axes[1][base[1] + 1])
        bz = 0.5 * (lo + hi)
        negy, negz = _directions(by, bz, p)
        dx[1] = np.where(negy, 1.0 - dx[1], dx[1])
        if negz:
            dx[2] = 1.0 - dx[2]
        delta = np.column_stack(dx)
        order = np.argsort(-delta, axis=1)
        sort = np.take_along_axis(delta, order, axis=1)
        self.cell = table[base[0], base[1], order[:, 0], order[:, 1]]
        self.good = self.cell >= 0
        hit = self.good
        self.v = raw[self.cell.clip(0)]
        self.weight = np.column_stack((np.ones(len(sort)), sort)) - np.column_stack(
            (sort, np.zeros(len(sort)))
        )
        model = sum(nodes[self.v[:, i]] * self.weight[:, i, None] for i in range(4))
        err = np.max(abs((model - xyz)[hit]))
        if err > 1.0e-9:
            raise ArithmeticError("Section geometry mismatch")
        if np.min(self.weight[hit]) < -1.0e-12:
            raise ArithmeticError("Invalid barycentric weight")
        self.region = np.where(hit, mesh.region[self.cell], -1)
        self.si = hit & (self.region < 3)
        self.xyz = xyz
        self.err = float(err)

        self.doping = mesh.doping

    def p1(self, vals):
        return np.einsum("ij,ij->i", vals[self.v], self.weight)

    def sample(self, pd, jxyz):
        cur = jxyz[self.cell]
        fields = {}
        fields["potential"] = np.where(self.good, self.p1(pd["phi_V"]), np.nan)
        for label, what in [("electrons", "n_cm3"), ("holes", "p_cm3")]:
            a = pd[what]
            if np.min(a[self.v[self.si]]) <= 0:
                raise ArithmeticError("Non-positive Si density")
            fields[label] = np.where(self.si, self.p1(np.log10(np.maximum(a, 1.0e-300))), np.nan)
        J = np.linalg.norm(cur, axis=1)
        fields["current"] = np.where(self.si, np.log10(np.maximum(J, 1.0e-35)), np.nan)
        fields["quantum"] = np.where(self.si, self.p1(pd["Qn_V"]), np.nan)
        fields["doping"] = np.where(self.si, self.p1(self.doping), np.nan)
        return {k: y.reshape(self.size) for k, y in fields.items()}


def packet(result, point):
    p = configuration(result.device)
    if not result.fields or not result.ok:
        raise ValueError("GAA3D HTML export requires an accepted run with fields")
    mesh = result.mesh
    a = Section(mesh, p)
    mask = blob((a.region + 1).astype(np.uint8).tobytes())
    skinpack, skins, b = exterior(
        dict(pts=mesh.points, cells=mesh.cells, reg=mesh.region, doping=mesh.doping)
    )
    palettes = dict(
        seq=lut(
            ["#17244c", "#2d4f92", "#187f9d", "#31b5a6", "#b6de8f", "#ffdf6c", "#f48c50", "#ad2f30"]
        ),
        div=lut(["#234583", "#2e89b0", "#8cd1d9", "#f1f1dc", "#ffd18c", "#df723e", "#9f282d"]),
        plasma=lut(["#142247", "#33358d", "#794494", "#ae4470", "#e67041", "#f6ba48", "#fffac7"]),
    )
    names = [
        ["potential", "Potential", "V", -0.7, 1.55, "seq"],
        ["electrons", "Electrons", "cm⁻³", 5, 21, "seq"],
        ["holes", "Holes", "cm⁻³", 5, 20, "seq"],
        ["current", "Current density", "A/cm²", -12, 10, "plasma"],
        ["quantum", "Electron DG", "V", -0.30, 0.30, "div"],
        ["doping", "Net doping", "cm⁻³", -7.35, 7.35, "div"],
    ]

    ny, nx = a.size

    def make_frame(index):
        d = result.fields[index]
        r = result.points[index]
        j = cell_current(mesh, d)
        x = a.sample(d, j)
        stack = []
        limits = []
        for key, *_ in names:
            data = x[key] if key != "doping" else sx(x[key])
            by, limit = quant(data)
            stack.append(by)
            limits.append(limit)
        arrows = []
        flow = j[a.cell, :2]
        mag = np.where(a.si, np.linalg.norm(flow, axis=1), 0.0)
        low = mag.max() * 1.0e-5
        step = max(6, round(ny / 35))
        for iy in range(step // 2, ny, step):
            for ix in range(step // 2, nx, step):
                k = iy * nx + ix
                if mag[k] > low:
                    arrows.append([ix, iy, round(float(np.arctan2(-flow[k, 1], flow[k, 0])), 5)])
        coords = [d["phi_V"][b]] + [
            np.log10(np.maximum(d[key][b], 1.0e-100)) for key in ("n_cm3", "p_cm3")
        ]
        coords.append(sx(mesh.doping[b]))
        for val, f in zip(coords, (0, 1, 2, 5)):
            lo, hi = names[f][3:5]
            stack.append(
                np.rint(((val - lo) / (hi - lo)).clip(0.0, 1.0) * 65535).astype("<u2").tobytes()
            )
        frame = dict(
            Vg=r["V"]["gate"], stats=r, binary=blob(b"".join(stack)), limits=limits, arrows=arrows
        )
        return frame

    label = p.body + " · " + p.grid
    opt = result.options
    trigger = "direct DG"
    if opt.learned:
        trigger = opt.closure
    if opt.stack_guidance != "none":
        trigger += " + " + opt.stack_guidance + " guidance"
    note = trigger + " · tunneling " + p.leakage
    if p.connected:
        note += " · PTS " + format(p.pts_cm3, ".3g") + " cm⁻³"
    indices = range(len(result.points)) if point is None else [point]
    case = dict(label=label, frames=[make_frame(i) for i in indices])
    return dict(
        data=[case],
        mask=mask,
        skins=skins,
        mesh=skinpack,
        colors=palettes,
        n=nx,
        h=ny,
        note=note,
        fields=names,
        meshID=mesh.diagnostics["mesh_sha256"],
        nodes=mesh.n,
        cells=len(mesh.cells),
        X=mesh.axes[0][-1],
        Y=mesh.axes[1][-1],
        Z=mesh.axes[2][-1],
        bottom=mesh.axes[1][0],
        L=p.length_nm,
        W=p.width_nm,
        H=p.height_nm,
        backend=opt.backend,
    )


def export_html(result, path, point=-1):
    """Write a portable HTML report. Set point=None to include all saved biases."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    raw = packet(result, point)
    source = files("torchtcad").joinpath("web", "gaa3d.html").read_text(encoding="utf8")
    # The run may include untrusted free-form text. Never put it into HTML markup.
    payload = json.dumps(
        raw, allow_nan=False, default=dumpable, ensure_ascii=True, separators=(",", ":")
    ).replace("<", r"\u003c")
    with path.open("x", encoding="utf8", newline="\n") as f:
        f.write(source.replace("__DATA_JSON__", payload))
    return path

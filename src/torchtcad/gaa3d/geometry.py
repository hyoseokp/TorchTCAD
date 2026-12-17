"""Conforming P1 tetrahedra on a chamfered GAA stack.

Three signed Cartesian legs of each orthoscheme give the gradient.
The other three pairs have exactly zero stiffness. Conductor slots
are removed and replaced with gate Dirichlet surfaces.
"""

from hashlib import sha256
from itertools import permutations

import numpy as np
from scipy.special import erfc

from ..device import axis
from ..mesh import Mesh, Patch, _audit
from .device import configuration

TARGET = 2592483
# elements along source block, inner spacer, gate, high-k in y, IL in y, Si in y,
# outer high-k in z, IL in z, Si in z, gap, body, BOX, chamfer
LEVELS = {
    "tiny": (1, 2, 5, 1, 1, 3, 2, 1, 5, 1, 3, 1, 1),
    "coarse": (2, 3, 8, 1, 1, 4, 2, 1, 7, 1, 5, 1, 1),
    "intermediate": (2, 4, 12, 2, 1, 6, 2, 1, 9, 1, 6, 2, 1),
    "control": (3, 5, 16, 2, 1, 8, 2, 1, 13, 2, 8, 2, 2),
    "fine": (3, 6, 22, 3, 2, 10, 3, 1, 15, 2, 11, 3, 2),
    "refined": (4, 8, 28, 4, 2, 12, 3, 2, 19, 2, 15, 4, 3),
    "dense": (5, 10, 38, 5, 2, 14, 4, 2, 23, 3, 21, 5, 3),
    "full": (5, 12, 51, 6, 2, 16, 4, 2, 25, 3, 33, 6, 4),
}


def _axes(p, k):
    nb, ns, nc, hy, iy, sy, hz, iz, sz, gap, sub, bo, corner = (
        LEVELS[k] if isinstance(k, str) else k
    )
    E, S, L = p.extension_nm, p.spacer_nm, p.length_nm
    K = p.highk_nm
    D = K + p.il_nm
    W, H, P = p.width_nm, p.height_nm, p.pitch_nm
    A = H + 2 * D
    B = W + 2 * D
    b = p.bevel_nm
    if K <= 1 or min(P - A, E - S, H - 2 * b, W - 2 * b) <= 0:
        raise ValueError("geometry bounds")
    X = axis(
        0,
        (E - S, nb, 0.5),
        (E, ns, 0.45),
        (E + L, nc),
        (E + L + S, ns, 1 / 0.45),
        (2 * E + L, nb, 2.0),
    )

    def sheet(a, v, n):
        return axis(
            a + K,
            (a + D, iy),
            (a + D + b, corner),
            (a + D + v - b, n - 2 * corner),
            (a + D + v, corner),
            (a + D + v + p.il_nm, iy),
            (a + v + 2 * D, hy),
        )

    Y = axis(
        -p.substrate_nm - p.box_nm,
        (-p.substrate_nm - p.box_nm + 1, 1),
        (-p.box_nm, sub - 1, 0.18),
        (0.0, bo),
    )
    for i in range(3):
        a = P * i
        if i:
            Y += axis(Y[-1], (a, gap))[1:]
        Y += axis(a, (a + K, hy, 0.55))[1:]
        Y += sheet(a, H, sy)[1:]
    Z = axis(
        0,
        (1.0, 1),
        (K, hz - 1),
        (D, iz),
        (D + b, corner),
        (D + W - b, sz - 2 * corner),
        (D + W, corner),
        (D + W + p.il_nm, iz),
        (B - 1, hz - 1),
        (B, 1),
    )
    return np.array(X), np.array(Y), np.array(Z)


def _mask(pts, p):
    x, y, z = pts.T
    E, S, L = p.extension_nm, p.spacer_nm, p.length_nm
    D = p.highk_nm + p.il_nm
    B = p.width_nm + 2 * D
    A = p.height_nm + 2 * D
    a = np.floor(np.maximum(y, 0) / p.pitch_nm)
    yy = y - a * p.pitch_nm
    h = np.minimum(yy, A - yy)
    w = np.minimum(z, B - z)
    under = y < 0
    wing = (x < E - S) | (x > E + L + S)
    gate = (x > E) & (x < E + L)
    active = (w >= D) & (h >= D) & ((w + h) >= 2 * D + p.bevel_nm - 1e-8)
    rid = np.full(len(x), 5, np.int8)  # insulating sidewall SiN
    rid[gate] = 4
    rid[gate & (w >= p.highk_nm) & (h >= p.highk_nm)] = 3
    rid[gate & (yy > A)] = -1  # spacing between the metal-clamped gate faces
    rid[active] = 0
    rid[wing] = 1
    rid[under] = 6
    rid[y < -p.box_nm] = 2
    if p.connected:
        # Open the bottom oxide under the raised junctions, retaining a
        # dielectric only under the inner spacers and gate. Same vertices.
        rid[wing & under & (y >= -p.box_nm)] = 1
    # 45 degree, 1 nm bevel on one outer edge of the buried substrate.
    rid[(y + p.substrate_nm + p.box_nm + z) < 1.0 - 1e-8] = -1
    return rid


def _directions(y, z, p):
    """Use a stable tie-break at symmetry planes for shape derivatives."""
    half_y = p.height_nm * 0.5 + p.il_nm + p.highk_nm
    half_z = p.width_nm * 0.5 + p.il_nm + p.highk_nm
    return (np.mod(y, p.pitch_nm) > half_y + 1.0e-10) & (y >= 0), z < half_z - 1.0e-10


def _build(p, X, Y, Z):
    nx, ny, nz = [len(q) for q in (X, Y, Z)]
    x, y, z = np.meshgrid(X, Y, Z, indexing="ij")
    points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    ix, J, K = np.indices((nx - 1, ny - 1, nz - 1), dtype=np.int32).reshape(3, -1)
    # Orient each interval consistently, including all four facet cuts of the sheet.
    yc = 0.5 * (Y[J] + Y[J + 1])
    zc = 0.5 * (Z[K] + Z[K + 1])
    flipy, flipz = _directions(yc, zc, p)
    base = (ix * ny + J + flipy) * nz + K + flipz
    delta = [
        ny * nz,
        np.where(flipy, -nz, nz).astype(np.int32),
        np.where(flipz, -1, 1).astype(np.int32),
    ]
    steps = np.stack([np.diff(X)[ix], np.diff(Y)[J], np.diff(Z)[K]])
    vols = steps.prod(0) / 6
    cells = []
    regions = []
    volumes = []
    n = len(points)
    nodal = np.zeros(n)
    sv = np.zeros(n)
    eu = np.zeros((3, n))
    tr = np.zeros_like(eu)
    eps = np.array([11.7, 11.7, 11.7, 3.9, p.eps_highk, 7.5, 3.9])
    for sigma in permutations(range(3)):
        a = base
        b = a + delta[sigma[0]]
        c = b + delta[sigma[1]]
        d = c + delta[sigma[2]]
        el = np.column_stack((a, b, c, d))
        r = _mask(0.25 * (points[a] + points[b] + points[c] + points[d]), p)
        keep = r >= 0
        el = el[keep]
        r = r[keep]
        volume = vols[keep]
        vs = volume * (r < 3)
        cells.append(el)
        regions.append(r)
        volumes.append(volume)
        for q in el.T:
            nodal += np.bincount(q, volume / 4, minlength=n)
            sv += np.bincount(q, vs / 4, minlength=n)
        for t, dim in enumerate(sigma):
            low = np.minimum(el[:, t], el[:, t + 1])
            h2 = steps[dim, keep] ** 2
            eu[dim] += np.bincount(low, volume * eps[r] / h2, minlength=n)
            tr[dim] += np.bincount(low, vs / h2, minlength=n)
    sem = sv > 0
    order = np.r_[np.flatnonzero(sem), np.flatnonzero((~sem) & (nodal > 0))]
    inv = np.full(n, -1, dtype=np.int32)
    inv[order] = np.arange(len(order), dtype=np.int32)
    dim, a = np.nonzero(eu > 0)
    b = a + np.array([ny * nz, nz, 1])[dim]
    edges = np.sort(np.stack([inv[a], inv[b]], axis=1), axis=1)
    return (
        points[order],
        nodal[order],
        sv[order],
        edges,
        eu[dim, a],
        tr[dim, a],
        inv[np.concatenate(cells)],
        np.concatenate(regions),
        inv.reshape(nx, ny, nz),
        float(sum(v.sum() for v in volumes)),
    )


def topo_hash(*args):
    h = sha256()
    for q in args:
        h.update(np.ascontiguousarray(q).view(np.uint8))
    return h.hexdigest()


def mesh(dev, max_nodes):
    p = configuration(dev)
    level = p.grid
    X, Y, Z = _axes(p, level)
    # Remove the chamfered edge and the interior of two gate slots. Bound
    # allocation before constructing the topology or initializing CUDA.
    nx, ny, nz = len(X), len(Y), len(Z)
    expected = nx * ny * nz - nx - 2 * (LEVELS[level][2] - 1) * (LEVELS[level][9] - 1) * nz
    if max_nodes < expected:
        raise ValueError(f"GAA3D expects {expected} nodes, above max_nodes={max_nodes}")
    points, vol, sv, edges, dielectric, transport, tet, rid, index, tot = _build(p, X, Y, Z)
    x, y, z = points.T
    d = p.highk_nm + p.il_nm
    A = p.height_nm + 2 * d
    B = p.width_nm + 2 * d
    E = p.extension_nm
    L = p.length_nm
    T = 2 * E + L
    S = p.spacer_nm
    height = 2 * p.pitch_nm + A

    def eq(a, b):
        return np.isclose(a, b, rtol=0, atol=1.0e-8)

    silicon = sv > 0
    gate = (x >= E - 1.0e-8) & (x <= E + L + 1.0e-8)
    in_bands = np.zeros(len(x), bool)
    shell = np.zeros_like(in_bands)
    for j in range(3):
        lo = j * p.pitch_nm
        in_bands |= (y >= lo - 1.0e-8) & (y <= lo + A + 1.0e-8)
        shell |= eq(y, lo) | eq(y, lo + A)
    gate &= in_bands & (shell | eq(z, 0.0) | eq(z, B))
    flags = [
        eq(x, 0) & (y >= 0) & silicon,
        eq(x, T) & (y >= 0) & silicon,
        gate,
        eq(y, Y[0]) & silicon,
    ]
    contacts = dev.contacts
    if np.any(gate & silicon):
        raise ValueError("contact overlap")
    areas = [height * B, height * B, 6 * (A + B) * L, T * (B - 1)]
    # All electrodes are Dirichlet. Terminal charge/current are the full reaction
    # sums. Patch areas serve diagnostics only, never the current calculation.
    patches = [
        Patch(
            c["name"],
            c["kind"],
            np.flatnonzero(inside),
            np.full(inside.sum(), area / inside.sum()),
            c,
        )
        for c, inside, area in zip(contacts, flags, areas)
    ]
    names = [r["name"] for r in dev.regions]
    kinds = [r["material"] for r in dev.regions]
    materials = dev.resolve_materials()
    mats = [dict(name=name, **obj) for name, obj in materials.items()]
    # Vertex material parameters are accessed only on semiconductor vertices.
    mat = np.zeros(len(x), int)
    for i, k in enumerate(kinds):
        mat[tet[rid == i].ravel()] = list(materials).index(k)
    mat[silicon] = list(materials).index("Si")
    dist = np.minimum(x - E, E + L - x)
    dope = -p.channel_cm3 + (p.sd_cm3 + p.channel_cm3) * 0.5 * erfc(
        (dist + p.underlap_nm) / p.junction_nm
    )
    bottom = Y[0]
    dope[y < 0] = -p.bulk_cm3 - (p.base_cm3 - p.bulk_cm3) * np.exp(-(y[y < 0] - bottom) / 3.0)
    if p.connected:
        depth = -y
        # Extra acceptors near the surface are separate from the back contact.
        pts = 0.5 * p.pts_cm3 * erfc((depth - p.pts_depth_nm) / p.pts_sigma_nm)
        lateral = np.maximum(np.minimum(x - (E - S), E + L + S - x), 0.0)
        donor = 0.5 * p.sd_cm3 * erfc((depth - p.sde_depth_nm) / p.sde_sigma_nm)
        donor *= np.exp(-((lateral / p.sde_sigma_nm) ** 2))
        dope[y < 0] += (donor - pts)[y < 0]
    dope[~silicon] = 0.0
    if len(points) != expected:
        raise ArithmeticError("GAA3D vertex count changed")
    m = Mesh(
        3,
        points,
        vol,
        sv,
        dope,
        mat,
        edges,
        dielectric,
        transport,
        patches,
        tet,
        rid,
        [X, Y, Z],
        mats,
        names,
        index,
    )
    _audit(m)
    calc = T * B * (p.substrate_nm + p.box_nm + height) - 2 * (p.pitch_nm - A) * L * B - 0.5 * T
    if not np.isclose(calc, tot, rtol=1.0e-12) or not np.isclose(vol.sum(), tot, rtol=1.0e-12):
        raise ArithmeticError((calc, tot))
    if level == "full" and len(tet) != TARGET:
        raise ArithmeticError("Full mesh element count changed")
    m.diagnostics.update(
        tetrahedra=len(tet),
        axes=[len(q) - 1 for q in [X, Y, Z]],
        volume_nm3=tot,
        active_nm3=sv.sum(),
        region_tetra=np.bincount(rid).tolist(),
        mesh_sha256=topo_hash(points, tet, rid),
        peak_valence=int(np.bincount(edges.ravel()).max()),
        nodes=len(points),
        semiconductor_nodes=m.s,
        scheme="P1 orthoscheme, lumped mass, signed axis steps; zero diagonals removed",
        edges=len(edges),
    )
    m.diagnostics.update(
        operator_sha256=topo_hash(edges, dielectric, transport, sv, dope),
        grid=p.grid,
        actual_regions=names,
        carrier_dofs_per_vertex=4,
    )
    if m.diagnostics["charge transport_components"] != (1 if p.connected else 2):
        raise ValueError("GAA3D silicon connectivity mismatch")
    return m

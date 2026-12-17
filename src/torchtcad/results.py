"""Atomic, portable results with versioned input, integrity checks and explicit units."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import tempfile
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from .api import citation
from .device import Device, canonical, dumpable
from .metrics import metrics
from .solver import Options, Result
from .gaa3d.device import is_stack

SCHEMA = "torchtcad.run/1"


@lru_cache(maxsize=1)
def core_hash():
    root = Path(__file__).resolve().parent
    obj = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        obj.update(
            path.relative_to(root).as_posix().encode()
            + b"\0"
            + path.read_bytes().replace(b"\r\n", b"\n")
        )
    return obj.hexdigest()


def hx(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def metadata():
    deps = {}
    for lib in ["numpy", "scipy", "numba", "pypardiso", "nvidia-cudss-cu12", "meshio"]:
        try:
            deps[lib] = version(lib)
        except PackageNotFoundError:
            pass
    ref = citation()
    ref.update(
        scope="Device research solver",
        note="Report this build, input, actual model and mesh, code and weight digests. No DOI assigned.",
    )
    return dict(
        source_sha256=core_hash(),
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(),
        os=platform.system(),
        libraries=deps,
        citation=ref,
    )


def _write(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=dumpable, allow_nan=False) + "\n",
        encoding="utf8",
    )


def _arrays(r):
    m = r.mesh
    a = dict(
        coordinates_nm=m.points,
        cells=m.cells,
        cell_region=m.region,
        edges=m.edges,
        doping_cm3=m.doping,
        control_volume_nm3=m.volume,
        active_volume_nm3=m.active_volume,
        material_index=m.mat,
        dielectric_weight_nm=m.dielectric,
        transport_weight_nm=m.transport,
    )
    for j, patch in enumerate(m.patches):
        a[f"patch_{j}_nodes"] = patch.nodes
        a[f"patch_{j}_area_nm2"] = patch.area
    if r.fields:
        if len(r.fields) != len(r.points):
            raise ValueError("Expected one field per bias")
        for name in r.fields[0]:
            a[name] = np.stack([s[name] for s in r.fields])
    return a


def _savecsv(r, root):
    keys = ("V", "I_A", "Q_C")
    columns = ["index"] + [name + "_" + k for k in keys for name in r.device.terminals]
    rest = ["accepted", "kcl_A", "kcl_relative", "gauss_C", "iterations", "residual"]
    with (root / "dc.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns + rest)
        for index, point in enumerate(r.points):
            w.writerow(
                [index]
                + [point[k][t] for k in keys for t in r.device.terminals]
                + [point[k] for k in rest]
            )
    if r.ac:
        with (root / "ac.csv").open("w", encoding="utf8", newline="") as f:
            w = csv.writer(f)
            keys = ("G_S", "B_S", "C_F", "dQ_dV_F", "dQ_dV_imag_F")
            w.writerow(["index", "frequency_Hz", "observed", "driven", *keys, "kcl_S", "gauge_S"])
            for p in r.ac:
                for j, obs in enumerate(p["terminals"]):
                    for k, exc in enumerate(p["terminals"]):
                        w.writerow(
                            [
                                p["point"],
                                p["frequency_Hz"],
                                obs,
                                exc,
                                *[p[key][j][k] if p[key] is not None else "" for key in keys],
                                p["kcl_S"],
                                p["gauge_S"],
                            ]
                        )


def save(r, folder):
    """Write an immutable run directory. Fail before replacing an existing run."""
    folder = Path(folder).absolute()
    if folder.exists():
        raise FileExistsError("Choose a new result directory: " + str(folder))
    folder.parent.mkdir(exist_ok=True, parents=True)
    if not r.points:
        raise ValueError("No DC results to export")
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".tc-") as tmp:
        root = Path(tmp) / "run"
        root.mkdir()
        r.device.save(root / "device.json")
        _write(
            root / "result.json",
            dict(
                schema=SCHEMA,
                **r.summary(),
                metrics=metrics(r),
                options=vars(r.options),
                field_names=list(r.fields[0]) if r.fields else [],
                conventions=dict(
                    current="positive into device",
                    voltage="V",
                    field="edge orientation first node to second node",
                    ac="exp(+j omega t), rows observed and columns driven",
                ),
            ),
        )
        _write(root / "newton.json", r.steps)
        _savecsv(r, root)
        if is_stack(r.device):
            from .gaa3d.export import write_paths

            write_paths(r, root / "paths.csv")
        np.savez_compressed(root / "fields.npz", **_arrays(r))
        manifest = dict(
            schema=SCHEMA,
            status="accepted" if r.ok else "quarantined",
            points=len(r.points),
            ac_rows=len(r.ac),
            device_id=r.device.id,
            **metadata(),
            sha256={f.name: hx(f) for f in sorted(root.iterdir())},
        )
        _write(root / "manifest.json", manifest)
        if folder.exists():
            raise FileExistsError(str(folder))
        os.rename(root, folder)
    return folder


def audit_records(raw, device):
    """Check the semantics of an archived solve in addition to its hashes."""
    opts = Options(**raw["options"])
    if is_stack(device):
        from .gaa3d.export import audit

        audit(device, raw, opts)
    points = raw["points"]
    if not points or not isinstance(points, list):
        raise ValueError("Missing DC sweep")
    t = set(device.terminals)
    for rec in points:
        for kind in ("V", "I_A", "Q_C"):
            if set(rec[kind]) != t or not np.isfinite(list(rec[kind].values())).all():
                raise ValueError("Invalid terminal data")
        if type(rec["accepted"]) != bool:
            raise ValueError("Expected explicit acceptance")
        if rec["accepted"]:
            I = np.asarray(list(rec["I_A"].values()))
            amp = np.sum(abs(I))
            total = sum(abs(v) for v in rec["Q_C"].values())
            if (
                not np.isfinite([rec["residual"], rec["gauss_C"], rec["kcl_A"]]).all()
                or max(rec["kcl_A"], abs(np.sum(I))) > opts.current_atol_A + opts.current_rtol * amp
                or abs(rec["gauss_C"]) > opts.charge_atol_C + opts.charge_rtol * total
                or rec.get("issues")
            ):
                raise ValueError("Recorded DC acceptance conflicts with the port data")
    for ac in raw["ac"]:
        if (
            not 0 <= ac["point"] < len(points)
            or tuple(ac["terminals"]) != device.terminals
            or not 0 <= ac["frequency_Hz"] < np.inf
        ):
            raise ValueError("Unmatched AC result")
        if points[ac["point"]]["accepted"]:
            if not ac.get("accepted", True):
                raise ValueError("AC row conflicts with DC acceptance")
            G = np.asarray(ac["G_S"])
            B = np.asarray(ac["B_S"])
            if G.shape != (len(t), len(t)) or B.shape != G.shape:
                raise ValueError("Invalid admittance shape")
            Y = G + 1j * B
            if not np.isfinite(Y).all():
                raise ValueError("Nonfinite admittance")
            if (
                max(abs(Y.sum(axis=0)).max(), abs(Y.sum(axis=1)).max())
                > opts.ac_atol_S + opts.ac_rtol * abs(Y).max()
            ):
                raise ValueError("AC column or row sum exceeds acceptance")
    if raw["ok"] != all(p["accepted"] for p in points):
        raise ValueError("Recorded acceptance conflicts with sweep")


def replay(folder, output, backend=None, *, rtol=1.0e-6):
    """Re-solve the recorded bias path, including all original AC excitations.

    Replaying an older source is an explicit numerical comparison. External
    callbacks cannot be recovered from JSON and must be supplied in Python.
    """
    from .convergence import compare
    from .solver import simulate

    if Path(output).exists():
        raise FileExistsError(output)
    old = load(folder)
    if not old.ok:
        raise ValueError("Use a fresh run for a quarantined dataset")
    if old.stats.get("requires_external_model"):
        raise ValueError("Recreate the external Python laws explicitly")
    opts = vars(old.options).copy()
    if backend is not None:
        opts.update(backend=backend, linear="auto")
    if opts["linear"] == "schur":
        opts.update(linear="auto")
    if opts["learned"] and not is_stack(old.device):
        from .splg import MODELS

        if old.stats.get("closure", {}).get("weights_sha256") != MODELS[opts["closure"]][2]:
            raise ValueError("Replaying a learned model requires the original operator weights")
    biases = [p["V"] for p in old.points]
    freqs = [[] for _ in biases]
    for ac in old.ac:
        freqs[ac["point"]].append(ac["frequency_Hz"])
    if any(f != freqs[0] for f in freqs):
        raise ValueError("Use Python to replay segmented AC measurements")
    old_manifest = verify(folder)
    current = simulate(old.device, biases, frequencies=freqs[0] or None, **opts)
    current.stats.update(
        replay_origin=dict(
            manifest_sha256=hx(Path(folder) / "manifest.json"),
            source_sha256=old_manifest["source_sha256"],
            device_id=old.device.id,
            backend=old.stats["backend"],
        )
    )
    save(current, output)
    report = (
        compare(current, old, rtol=rtol, current_atol_A=1.0e-18, charge_atol_C=1.0e-23)
        if current.ok
        else dict(passed=False)
    )
    return dict(
        ok=report["passed"],
        agreement=report,
        source_unchanged=old_manifest["source_sha256"] == core_hash(),
        path=str(output),
        backend=current.stats["backend"],
    )


def verify(folder):
    folder = Path(folder)
    doc = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    if doc.get("schema") != SCHEMA:
        raise ValueError("Unsupported result schema")
    required = {"result.json", "device.json", "newton.json", "fields.npz", "dc.csv"}
    if not required <= doc["sha256"].keys():
        raise ValueError("Incomplete manifest")
    for key, sha in doc["sha256"].items():
        if key not in required | {"ac.csv", "paths.csv"} or hx(folder / key) != sha:
            raise ValueError("Integrity error: " + key)
    d = Device.load(folder / "device.json")
    r = json.loads((folder / "result.json").read_text(encoding="utf8"))
    if r.get("schema") != SCHEMA or d.id != doc["device_id"] or d.id != r["device_sha256"]:
        raise ValueError("Device mismatch")
    if is_stack(d) != ("paths.csv" in doc["sha256"]):
        raise ValueError("GAA3D current path table missing or unexpected")
    if bool(r["ac"]) != ("ac.csv" in doc["sha256"]):
        raise ValueError("AC file does not match result")
    if (
        not r["points"]
        or doc["status"] not in ("accepted", "quarantined")
        or r["ok"] != (doc["status"] == "accepted")
    ):
        raise ValueError("Invalid result status")
    audit_records(r, d)
    if doc.get("points", len(r["points"])) != len(r["points"]) or doc.get(
        "ac_rows", len(r["ac"])
    ) != len(r["ac"]):
        raise ValueError("Recorded point count differs from manifest")
    return doc


def load(folder):
    folder = Path(folder)
    verify(folder)
    d = Device.load(folder / "device.json")
    m = d.mesh()
    raw = json.loads((folder / "result.json").read_text(encoding="utf8"))
    records = json.loads((folder / "newton.json").read_text(encoding="utf8"))
    fields = []
    with np.load(folder / "fields.npz", allow_pickle=False) as z:
        if not np.array_equal(m.edges, z["edges"]) or not np.array_equal(
            m.points, z["coordinates_nm"]
        ):
            raise ValueError("Mesh differs from stored geometry")
        if raw["field_names"]:
            f = {k: z[k] for k in raw["field_names"]}
            fields = [{k: v[i] for k, v in f.items()} for i in range(len(raw["points"]))]
    return Result(
        d,
        m,
        Options(**raw["options"]),
        points=raw["points"],
        fields=fields,
        steps=records,
        ac=raw["ac"],
        stats=raw["stats"],
    )


def export_vtu(r, path, point=-1):
    """Export SI electrostatic/transport data and nm coordinates for ParaView."""
    import meshio

    m = r.mesh
    pts = np.pad(m.points, ((0, 0), (0, 3 - m.dim)))
    if m.dim == 1:
        label, order = "line", [0, 1]
    elif m.dim == 2:
        label, order = ("triangle", [0, 1, 2]) if m.cells.shape[1] == 3 else ("quad", [0, 2, 3, 1])
    else:
        label, order = (
            ("tetra", [0, 1, 2, 3])
            if m.cells.shape[1] == 4
            else ("hexahedron", [0, 4, 6, 2, 1, 5, 7, 3])
        )
    pd = {"doping_cm3": m.doping, "active_volume_nm3": m.active_volume, "material_id": m.mat}
    if r.fields:
        pd.update(
            {
                k: v
                for k, v in r.fields[point].items()
                if not k.startswith(("electron_A", "hole_A", "E_edge_")) and len(v) == m.n
            }
        )
    if r.fields:
        from .fields import vectors

        for name, vec in vectors(m, r.fields[point]).items():
            pd[name] = np.pad(vec, ((0, 0), (0, 3 - m.dim)))
    cd = {"region_id": [m.region]}
    cells = m.cells[:, order]
    if is_stack(r.device):
        from .gaa3d.export import tetrahedra, cell_current, electrodes

        cells = tetrahedra(m)
        pd["contact_id"] = electrodes(m)
        if r.fields:
            cd["J_cell_A_cm2"] = [cell_current(m, r.fields[point])]
    meshio.write_points_cells(str(path), pts, [(label, cells)], point_data=pd, cell_data=cd)


def export_hdf5(r, path):
    import h5py

    with h5py.File(path, "x") as h:
        h.attrs["schema"] = SCHEMA
        h.attrs["source_sha256"] = core_hash()
        for k, v in [
            ("device", r.device.to_dict()),
            ("summary", r.summary()),
            ("options", vars(r.options)),
            ("steps", r.steps),
            ("metrics", metrics(r)),
        ]:
            h.create_dataset(k, data=canonical(v), dtype=h5py.string_dtype())
        g = h.create_group("arrays")
        for k, v in _arrays(r).items():
            g.create_dataset(k, data=v, compression="gzip", shuffle=True)

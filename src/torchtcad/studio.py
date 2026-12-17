"""Local workbench. Loopback API, one active solve, immutable run directory per job."""

from __future__ import annotations

import json
import math
import re
import threading
import time
import uuid
import webbrowser
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from . import __version__
from .commands import design_job, load_deck
from .dataset import atomic
from .device import Device, bias_points, canonical
from .gaa3d.device import is_stack
from .results import load, metrics, save, verify
from .solver import Simulation

HERE = Path(__file__).resolve().parent
STATIC = HERE / "web"
NODE_LIMIT = 120000
FIELD_LIMIT = 1800000


def _limit(v, lo, hi, key):
    if not math.isfinite(float(v)) or not lo <= v <= hi:
        raise ValueError(f"{key} must be between {lo} and {hi}")
    return v


def _convert(v):
    return json.loads(canonical(v))


def prepare(req):
    if not isinstance(req, dict) or not isinstance(req.get("device"), dict):
        raise ValueError("Expected a JSON device")
    raw = req["device"]
    if len(canonical(raw)) > 8_000_000:
        raise ValueError("Large mesh. Use the CLI.")
    if "template" in raw:
        p = raw.get("parameters", {})
        for key in ("intervals", "steps", "channel_intervals"):
            if p.get(key) is not None:
                _limit(p[key], 1, 5000, key)
        if "length_nm" in p:
            _limit(p["length_nm"], 0.001, 100000.0, "length_nm")
        if "resolution" in p:
            _limit(p["resolution"], 0.1, 4.0, "resolution")
        if "dim" in p:
            _limit(p["dim"], 1, 3, "dim")
    d = Device.from_dict(raw)
    if len(d.contacts) > 64 or len(d.regions) > 300:
        raise ValueError("Use the CLI for complex decks")
    if (
        d.graph
        and not is_stack(d)
        and (len(d.graph["cells"]) > 150000 or len(d.graph["points_nm"]) > NODE_LIMIT)
    ):
        raise ValueError("Use the CLI for large tetrahedral meshes")
    if is_stack(d) and req.get("frequencies_Hz") is not None:
        raise ValueError("GAA3D supports DC only")
    pts = bias_points(d)
    if len(pts) > 401 or any(abs(v) > 5 for p in pts for v in p.values()):
        raise ValueError("Studio limits: 401 points and 5 V")
    mesh = d.mesh(max_nodes=NODE_LIMIT)
    if len(pts) * mesh.n > FIELD_LIMIT:
        raise ValueError("Use fewer output points or the CLI with --no-fields")
    if mesh.n > 40000 and d.model.get("quantum") not in (None, False, "off", "classical"):
        raise ValueError("Use CLI for large coupled quantum systems")
    opts = req.get("options", {})
    if not set(opts) <= {
        "backend",
        "linear",
        "learned",
        "closure",
        "stack_guidance",
        "predictor",
        "strict",
        "start_step_V",
        "max_step_V",
    }:
        raise ValueError("Unknown Studio option")
    f = req.get("frequencies_Hz")
    if f is not None and (
        not isinstance(f, list) or not f or len(f) > 16 or not all(0 <= v <= 1e15 for v in f)
    ):
        raise ValueError("Use 1 to 16 frequencies in Hz")
    if f and len(d.terminals) > 12:
        raise ValueError("AC is limited to 12 terminals in Studio")
    return d, mesh


def visual(d, m):
    """Graph geometry for the viewport. Large structured arrays are drawn by visible slices."""
    cells = None
    cell_regions = None
    if m.index is not None and (m.dim == 2 or np.prod(np.array(m.index.shape) - 1) != len(m.cells)):
        idx0 = np.empty(m.n, int)
        mask = m.index.ravel() >= 0
        idx0[m.index.ravel()[mask]] = np.flatnonzero(mask)
        cs = tuple(k - 1 for k in m.index.shape)
        occupancy = np.zeros(cs, dtype=np.int8)
        if is_stack(d):
            # A signed orthoscheme need not start at the minimum corner.
            corner = tuple(x.min(axis=1) for x in np.unravel_index(idx0[m.cells], m.index.shape))
            occupancy[corner] = 1
        else:
            occupancy[np.unravel_index(idx0[m.cells[:, 0]], m.index.shape)] = 1
        cells = occupancy.ravel().tolist()
        if m.dim == 2:
            regions = np.full(cs, -1, int)
            regions[np.unravel_index(idx0[m.cells[:, 0]], m.index.shape)] = m.region
            cell_regions = regions.ravel().tolist()
    surfaces = None
    if is_stack(d):
        from .gaa3d.tunneling import skin

        surfaces = [skin(m.cells[m.region == code]).tolist() for code in range(7)]
    return dict(
        stack_surfaces=surfaces,
        cell_regions=cell_regions,
        occupancy=cells,
        materials=[v["name"] for v in m.materials],
        material_ids=m.mat.tolist(),
        mesh=m.info(),
        axes=[a.round(9).tolist() for a in m.axes],
        shape=list(m.index.shape) if m.index is not None else None,
        index=m.index.ravel().tolist() if m.index is not None else [],
        doping=m.doping.tolist(),
        xyz_nm=m.points.round(8).tolist(),
        contact_nodes=[p.nodes.tolist() for p in m.patches],
        terminals=list(d.terminals),
        name=d.name,
        metadata=d.metadata,
        region_dict=d.regions,
        regions=m.region.tolist() if not m.axes else None,
        cells=m.cells.tolist() if not m.axes else None,
        contacts=d.contacts,
        temperature_K=d.temperature_K,
    )


def fields(state):
    return {
        k: np.asarray(v).tolist()
        for k, v in state.items()
        if k
        in (
            "phi_V",
            "Fn_V",
            "Fp_V",
            "n_cm3",
            "p_cm3",
            "Qn_V",
            "Qp_V",
            "band_correction_n_V",
            "band_correction_p_V",
            "BTBT_recombination_A",
            "gate_e_transfer_A",
            "Si_field_V_cm",
            "trap_occupancy",
        )
    }


def display(r, config):
    x = visual(r.device, r.mesh)
    key = len(r.points) - 1
    s = fields(r.fields[key]) if r.fields else {}
    if r.fields:
        from .fields import magnitudes, vectors

        s.update({k: v.tolist() for k, v in magnitudes(vectors(r.mesh, r.fields[key])).items()})
    return dict(
        view=x,
        device=r.device.to_dict(),
        request=config,
        summary=r.summary(),
        metrics=metrics(r),
        steps=r.steps[-400:],
        initial_field=s,
        initial_index=key,
        has_fields=bool(r.fields),
    )


def create_app(directory):
    from contextlib import asynccontextmanager

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles

    # Resolve Request for FastAPI under postponed annotations.
    globals()["Request"] = Request
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    jobs = {}
    lock = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tc-studio")

    @asynccontextmanager
    async def lifespan(app):
        yield
        for task in jobs.values():
            task["cancel"].set()
        pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(
        title="TorchTCAD", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None
    )

    @app.middleware("http")
    async def gate(request: Request, call_next):
        host = request.headers.get("host", "").lower()
        if not re.fullmatch(r"(localhost|127\.0\.0\.1|testserver)(:\d+)?", host):
            return JSONResponse({"detail": "Loopback host required"}, status_code=403)
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc.lower() != host:
            return JSONResponse({"detail": "Same-origin access only"}, status_code=403)
        if request.method == "POST":
            if "application/json" not in request.headers.get("content-type", ""):
                return JSONResponse({"detail": "Expected JSON"}, status_code=415)
            if int(request.headers.get("content-length", "0")) > 10_000_000:
                return JSONResponse({"detail": "Use the CLI for files over 10 MB"}, status_code=413)
        resp = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Frame-Options"] = "DENY"
        return resp

    def find(key):
        if not re.fullmatch("[0-9a-f]{32}", key):
            raise HTTPException(404, "Unknown job")
        path = root / key
        if path.is_symlink() or not path.is_dir():
            raise HTTPException(404, "Unknown job")
        return path

    def clean(task):
        return {k: v for k, v in task.items() if k not in ("cancel", "request")}

    def state(key, **kwargs):
        with lock:
            task = jobs[key]
            task.update(kwargs)
            atomic(root / key / "status.json", clean(task))

    def run_single(key, req, folder):
        dev, mesh = prepare(req)
        total = len(bias_points(dev))
        progress = 0

        def update(x):
            nonlocal progress
            if x.get("kind") == "point":
                progress += 1
                state(key, completed=progress, total=total, last=x)

        with Simulation(dev, mesh=None if is_stack(dev) else mesh, **req.get("options", {})) as sim:
            result = sim.run(
                frequencies=req.get("frequencies_Hz"),
                progress=update,
                cancel=jobs[key]["cancel"].is_set,
            )
            path = save(result, folder / "run")
            verify(path)
            return dict(
                accepted=result.ok, metrics=metrics(result), elapsed_s=result.stats["elapsed_s"]
            )

    def run_batch(key, req, folder):
        import copy

        par = req["variable"]
        values = req["values"]
        if (
            not re.fullmatch("[a-zA-Z_0-9]+", par)
            or not isinstance(values, list)
            or not 1 <= len(values) <= 32
        ):
            raise ValueError("Invalid batch definition")
        if not req.get("device", {}).get("template"):
            raise ValueError("Batch needs a parametric device")
        summary = []
        for j, value in enumerate(values):
            if jobs[key]["cancel"].is_set():
                raise InterruptedError()
            child = copy.deepcopy(req)
            child["device"].setdefault("parameters", {})[par] = float(value)
            try:
                d, m = prepare(child)
                with Simulation(
                    d, mesh=None if is_stack(d) else m, **child.get("options", {})
                ) as sim:
                    r = sim.run(
                        frequencies=child.get("frequencies_Hz"), cancel=jobs[key]["cancel"].is_set
                    )
                path = save(r, folder / f"case-{j}")
                verify(path)
                result = dict(
                    value=value,
                    status="accepted" if r.ok else "quarantined",
                    metrics=metrics(r),
                    nodes=m.n,
                    last=r.points[-1]["I_A"],
                    seconds=r.stats["elapsed_s"],
                    id=d.id,
                )
            except InterruptedError:
                raise
            except Exception as exc:
                result = dict(value=value, status="failed", message=str(exc))
            summary.append(result)
            atomic(folder / "batch.json", dict(variable=par, records=summary))
            state(key, completed=j + 1, total=len(values), last=result)
        return dict(accepted=all(q["status"] == "accepted" for q in summary))

    def execute(key):
        task = jobs[key]
        req = task["request"]
        folder = find(key)
        try:
            if task["cancel"].is_set():
                raise InterruptedError()
            state(key, status="running")
            if task["kind"] == "design":
                opts = req["inverse"]
                from .gaa3d.studio import stack_job

                stack = opts.get("family") == "gaa3d"
                if stack:
                    allowed = {
                        "family",
                        "variant",
                        "backend",
                        "grid",
                        "reference_grid",
                        "maxiter",
                        "length_nm",
                        "width_nm",
                        "height_nm",
                        "leakage_fraction",
                    }
                    if set(opts) != allowed:
                        raise ValueError("Invalid three-sheet design options")
                else:
                    if set(opts) - {
                        "backend",
                        "resolution",
                        "verify_resolution",
                        "leakage_fraction",
                        "maxiter",
                        "learned",
                        "closure",
                        "geometry_only",
                        "objective",
                        "minimum_drive",
                    }:
                        raise ValueError("Unknown design option")
                    _limit(opts["maxiter"], 1, 35, "iterations")
                    _limit(opts["resolution"], 0.4, 1.5, "coarse resolution")
                    _limit(
                        opts["verify_resolution"],
                        opts["resolution"],
                        2.5,
                        "verification resolution",
                    )

                def progress(x):
                    state(
                        key,
                        completed=x.get("number", opts["maxiter"]),
                        total=opts["maxiter"],
                        last=x,
                    )

                launch = stack_job if stack else design_job
                report = launch(
                    folder / "design", **opts, callback=progress, cancel=task["cancel"].is_set
                )
                data = dict(accepted=report["verified"])
            elif task["kind"] == "batch":
                data = run_batch(key, req, folder)
            else:
                data = run_single(key, req, folder)
            state(key, status="complete", **data)
        except InterruptedError:
            state(key, status="cancelled")
        except Exception as exc:
            try:
                state(key, status="failed", message=str(exc)[:1000], error=type(exc).__name__)
            except OSError:
                pass

    @app.get("/api/info")
    def info():
        return {
            "version": __version__ if __version__ != "0+source" else "dev",
            "native_cuda": True,
            "max_nodes": NODE_LIMIT,
            "name": "TorchTCAD",
            "root": root.name,
        }

    @app.get("/api/doctor")
    def doctor():
        from .commands import doctor

        return doctor()

    @app.get("/api/example/{name}")
    def lookup(name: str):
        from .commands import TEMPLATES

        if name not in TEMPLATES:
            raise HTTPException(404, "Unknown preset")
        return load_deck(name).to_dict()

    @app.post("/api/preview")
    def preview(req: dict):
        try:
            d, m = prepare(req)
            with Simulation(
                d,
                mesh=None if is_stack(d) else m,
                linear="superlu",
                stack_guidance=req.get("options", {}).get("stack_guidance", "none"),
                learned=bool(req.get("options", {}).get("learned")),
                closure=req.get("options", {}).get("closure", "current"),
            ) as sim:
                size = len(sim.op.free) + (sim.additional.nvar if sim.additional else 0)
            return _convert(dict(device=d.to_dict(), view=visual(d, m), dofs=size))
        except Exception as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/jobs")
    def submit(req: dict):
        kind = req.get("kind", "sweep")
        if kind not in ("sweep", "batch", "design"):
            raise HTTPException(422, "Unknown experiment type")
        if len(canonical(req)) > 8_000_000:
            raise HTTPException(413, "Request too large")
        key = uuid.uuid4().hex
        with lock:
            if sum(v["status"] in ("running", "queued") for v in jobs.values()) >= 8:
                raise HTTPException(429, "Queue full")
            jobs[key] = dict(
                id=key,
                kind=kind,
                label=str(req.get("label", kind))[:80],
                status="queued",
                completed=0,
                total=1,
                started=time.time(),
                request=req,
                cancel=threading.Event(),
            )
        (root / key).mkdir()
        atomic(root / key / "request.json", req)
        state(key)
        pool.submit(execute, key)
        return dict(id=key)

    @app.get("/api/jobs")
    def history():
        items = []
        for path in root.iterdir():
            if (
                not re.fullmatch("[0-9a-f]{32}", path.name)
                or not path.is_dir()
                or path.is_symlink()
            ):
                continue
            try:
                with lock:
                    obj = (
                        clean(jobs[path.name])
                        if path.name in jobs
                        else json.loads((path / "status.json").read_text(encoding="utf8"))
                    )
                if path.name not in jobs and obj["status"] in ("running", "queued"):
                    obj["status"] = "interrupted"
                items.append(obj)
            except (OSError, KeyError, ValueError):
                continue
        return sorted(items, key=lambda x: x.get("started", 0.0), reverse=True)[:200]

    @app.get("/api/jobs/{key}")
    def status(key: str):
        with lock:
            if key in jobs:
                return clean(jobs[key])
        folder = find(key)
        return json.loads((folder / "status.json").read_text(encoding="utf8"))

    @app.post("/api/jobs/{key}/cancel")
    def stop(key: str):
        if key not in jobs:
            raise HTTPException(404, "Unknown active job")
        jobs[key]["cancel"].set()
        return {"ok": True}

    def result_path(key, variant):
        folder = find(key)
        if variant == "run":
            return folder / "run"
        if variant in ("initial", "optimized"):
            return folder / "design" / variant
        if re.fullmatch(r"case-\d{1,2}", variant):
            return folder / variant
        raise HTTPException(400, "Invalid result selector")

    @app.get("/api/jobs/{key}/result")
    def result(key: str, variant: str = "run"):
        folder = find(key)
        request = json.loads((folder / "request.json").read_text(encoding="utf8"))
        if variant == "batch":
            return dict(
                request=request, **json.loads((folder / "batch.json").read_text(encoding="utf8"))
            )
        if variant == "design":
            path = folder / "design"
            data = json.loads((path / "design.json").read_text(encoding="utf8"))
            for label in ("initial", "optimized"):
                data[label]["points"] = load(path / label).points
            return dict(request=request, **data)
        r = load(result_path(key, variant))
        if variant != "run":
            request = dict(device=r.device.to_dict(), options=dict(backend=r.options.backend))
        return _convert(display(r, request))

    @app.get("/api/jobs/{key}/field")
    def field(key: str, index: int, variant: str = "run"):
        path = result_path(key, variant)
        if not 0 <= index < 401:
            raise HTTPException(422, "Invalid bias index")
        with np.load(path / "fields.npz", allow_pickle=False) as z:
            if "phi_V" not in z or index >= z["phi_V"].shape[0]:
                raise HTTPException(422, "Field index outside saved range")
            from .fields import magnitudes, reconstruct

            scalar = fields(
                {
                    k: z[k][index]
                    for k in (
                        "n_cm3",
                        "p_cm3",
                        "phi_V",
                        "Fn_V",
                        "Fp_V",
                        "BTBT_recombination_A",
                        "gate_e_transfer_A",
                        "Si_field_V_cm",
                        "Qn_V",
                        "Qp_V",
                        "band_correction_n_V",
                        "band_correction_p_V",
                        "trap_occupancy",
                    )
                    if k in z
                }
            )
            edge = {k: z[k][index] for k in ("electron_A", "hole_A", "E_edge_V_m")}
            values = reconstruct(
                z["coordinates_nm"],
                z["edges"],
                z["transport_weight_nm"],
                z["dielectric_weight_nm"],
                edge,
            )
            scalar.update({k: v.tolist() for k, v in magnitudes(values).items()})
            return scalar

    @app.get("/api/jobs/{key}/download")
    def download(key: str):
        folder = find(key)
        if status(key)["status"] != "complete":
            raise HTTPException(422, "Run is incomplete")
        import tempfile

        from starlette.background import BackgroundTask

        with tempfile.NamedTemporaryFile(dir=root, suffix=".zip", delete=False) as temp:
            target = Path(temp.name)
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
            for p in folder.rglob("*"):
                if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(folder):
                    z.write(p, p.relative_to(folder).as_posix())
        return FileResponse(
            target,
            filename="TorchTCAD-" + key[:8] + ".zip",
            background=BackgroundTask(target.unlink),
        )

    @app.get("/api/demo/{name}")
    def demo(name: str):
        if name not in ("gaa", "design", "learned", "dimensions", "delay", "validation"):
            raise HTTPException(404, "No demo")
        return FileResponse(HERE / "data" / (name + ".json"), media_type="application/json")

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="studio")
    return app


def serve(directory, port=8767, launch=False):
    import socket

    import uvicorn

    if not 0 <= port <= 65535:
        raise ValueError("Invalid port")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as endpoint:
        endpoint.bind(("127.0.0.1", port))
        port = endpoint.getsockname()[1]
        url = f"http://127.0.0.1:{port}/"
        server = uvicorn.Server(
            uvicorn.Config(create_app(directory), host="127.0.0.1", port=port, log_level="warning")
        )

        def announce():
            while not server.started:
                if server.should_exit:
                    return
                time.sleep(0.05)
            print("TorchTCAD Studio  " + url, flush=True)
            if launch:
                webbrowser.open(url)

        threading.Thread(target=announce, daemon=True).start()
        server.run(sockets=[endpoint])

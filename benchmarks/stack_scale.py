"""Scaling of an explicit shared-source/drain three-sheet device.

DC curves and an endpoint AC linearization. Runtime samples do not include
the AC solve. GPU memory numbers are samples at converged states and may
include allocations by other applications.
"""

import argparse
import ctypes as C
from pathlib import Path
from time import perf_counter

from torchtcad import Simulation, example
from torchtcad import cuda_driver as drv
from torchtcad.dataset import atomic
from torchtcad.metrics import metrics
from torchtcad.results import metadata
from torchtcad.small_signal import admittance


def mem():
    drv.init()
    free = C.c_size_t()
    total = C.c_size_t()
    drv.check(drv.cu.cuMemGetInfo_v2(C.byref(free), C.byref(total)))
    return dict(free_MB=free.value / 1.0e6, total_MB=total.value / 1.0e6)


def measure(res, device="stack", ac=True, quantum=False, fermi=False):
    d = example(device, resolution=res, steps=15)
    if quantum:
        d.model["quantum"] = dict(method="dg", axes="yz", penetration_nm=0.45)
    if fermi:
        d.model["statistics"] = "fermi"
    m0 = mem()
    probe = []

    def cb(r):
        if r["kind"] == "point":
            probe.append(mem()["free_MB"])
            print("bias", res, round(r["V"]["gate"], 4), r["I_A"]["drain"], len(probe), flush=True)

    start = perf_counter()
    with Simulation(d, backend="cuda", predictor="extrapolate", keep_fields=False, strict=True) as s:
        print("mesh", res, s.mesh.n, len(s.op.free), flush=True)
        r = s.run(progress=cb)
        wall = perf_counter() - start
        record = dict(
            config=d.to_dict(),
            mesh=s.mesh.info(),
            free_dofs=len(s.op.free) + (s.additional.nvar if s.additional else 0),
            points=r.points,
            stats=r.stats,
            metrics=metrics(r),
            gpu_memory_start=m0,
            max_sampled_MBytes=m0["free_MB"] - min(probe),
            seconds=wall,
            ok=r.ok,
        )
        if ac:
            start = perf_counter()
            response = admittance(s, [1.0e6], index=len(r.points) - 1)[0]
            record.update(ac=response, ac_seconds=perf_counter() - start)
            if response["relative_kcl"] > 1.0e-5 or response["backward_error"] > 1.0e-7:
                raise ArithmeticError("AC check failed")
    return record


def run(path, levels, dc_only=False):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    archive = dict(metadata=metadata(), driver=drv.info(), cases=[], memory=mem())
    # The same warmup is performed on every machine.
    measure(0.4, "gaa")
    for target in levels:
        if target >= 2.8 and mem()["free_MB"] < 33000:
            raise RuntimeError("Use a smaller mesh on a GPU with limited free memory")
        rec = measure(target, ac=(not dc_only and target <= 2.0))
        print(
            "summary", target, rec["mesh"]["nodes"], rec["metrics"]["Ion_A"], rec["seconds"], flush=True
        )
        archive["cases"].append(rec)
        atomic(path, archive)
    for level in () if dc_only else (0.5, 1.0):
        try:
            rec = measure(level, quantum=True, fermi=True)
            archive["cases"].append(rec)
            print("coupled", level, rec["metrics"]["Ion_A"], rec["seconds"], flush=True)
        except Exception as exc:
            archive.setdefault("failed_coupled", []).append(dict(level=level, error=str(exc)))
        atomic(path, archive)
    return archive


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--levels", nargs="+", type=float, default=[0.5, 1.0, 1.6, 2.0, 2.8])
    p.add_argument("--dc-only", action="store_true")
    p.add_argument("--output", type=Path, default=Path("validation/stack_scale.json"))
    args = p.parse_args()
    run(args.output, args.levels, args.dc_only)

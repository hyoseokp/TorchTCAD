"""TorchTCAD research preview. SI units except where the parameter names state otherwise."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torchtcad")
except PackageNotFoundError:
    __version__ = "0+source"

from .api import capabilities, citation, solve_moscap


# Solver modules are loaded lazily, including in per-rank CLI processes.
def __getattr__(name):
    if name in ("Simulation", "Result", "Options", "NotConverged", "simulate"):
        from . import solver

        return getattr(solver, name)
    if name in ("Device", "axis", "box", "contact", "sweep"):
        from . import device

        return getattr(device, name)
    if name in ("GAA3D","GateBarrier","Hurkx"):
        from . import gaa3d
        return getattr(gaa3d,name)
    if name == "example":
        from .templates import example

        return example
    if name == "load":
        from .results import load

        return load
    if name == "calibrate":
        from .calibration import calibrate

        return calibrate
    if name == "batch":
        from .dataset import batch

        return batch
    raise AttributeError(name)


__all__ = [
    "__version__",
    "capabilities",
    "citation",
    "solve_moscap",
    "Simulation",
    "Result",
    "Options",
    "NotConverged",
    "simulate",
    "GAA3D",
    "GateBarrier",
    "Hurkx",
    "Device",
    "axis",
    "box",
    "contact",
    "sweep",
    "example",
    "load",
    "batch",
    "calibrate",
]

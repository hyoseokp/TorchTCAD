"""Device TCAD tools over a private stdio session. JSON-only problems."""

from __future__ import annotations

from typing import Literal

from .api import capabilities, citation, solve_moscap
from .cli import validate_example
from .commands import load_deck, validate
from .device import Device, bias_points


def moscap(
    p0_cm3: float = 1.0e17,
    eot_nm: float = 1.8,
    enrichment: float = 1.0,
    decay_debye: float = 1.2,
    model: Literal["base128", "learned32", "learned24"] = "learned32",
    backend: Literal["cpu", "cuda"] = "cpu",
) -> dict:
    """Run the legacy 1D capacitor numerical reference."""
    return solve_moscap(
        p0_cm3=p0_cm3,
        eot_nm=eot_nm,
        enrichment=enrichment,
        decay_debye=decay_debye,
        model=model,
        backend=backend,
    )


def check(backend: Literal["cpu", "cuda"] = "cpu") -> dict:
    """Check the small capacitor against a refined numerical reference."""
    return validate_example(backend)


def qualify(backend: Literal["cpu", "cuda"] = "cpu") -> dict:
    """Run the packaged independent diode DC/AC and 3D GAA acceptance controls."""
    from .qualification import qualify as run

    return run(backend)


def example_device(
    name: Literal[
        "pn",
        "resistor",
        "moscap",
        "planar",
        "double_gate",
        "finfet",
        "gaa",
        "stack",
        "gaa3d",
        "wire",
        "splg-gaa",
    ] = "gaa",
) -> dict:
    """Return an editable JSON device including electrode definitions and default sweep."""
    return load_deck(name).to_dict()


def validate_device(device: dict) -> dict:
    """Build and check finite volumes, electrode topology, mesh size and unknown counts."""
    return validate(Device.from_dict(device), max_nodes=150000)


def solve_device(
    device: dict,
    backend: Literal["cpu", "cuda"] = "cpu",
    frequencies_Hz: list[float] | None = None,
    learned: bool = False,
    closure: Literal["current", "balanced", "sweep", "stackdg", "stackdg-anchored"] = "current",
    stack_guidance: Literal["none", "sweep", "ramp"] = "none",
) -> dict:
    """Solve a JSON device. Include up to four small-signal frequencies per DC point.
    GAA3D is DC only. Use an isolated coarse body for StackDG, a connected
    body for leakage. Currents are positive into the device. A case with
    ok=false is unqualified.
    """
    from .results import metadata, metrics
    from .solver import simulate

    d = Device.from_dict(device)
    if len(bias_points(d)) > 101 or len(frequencies_Hz or []) > 4 or len(d.contacts) > 32:
        raise ValueError("Use CLI for larger jobs")
    data = simulate(
        d,
        backend=backend,
        learned=learned,
        closure=closure,
        stack_guidance=stack_guidance,
        frequencies=frequencies_Hz,
        keep_fields=False,
        max_nodes=150000,
    )
    return dict(**data.summary(), metrics=metrics(data), provenance=metadata())


def gaa_design(
    leakage_fraction: float = 0.75,
    backend: Literal["cpu", "cuda"] = "cpu",
    max_iterations: int = 12,
    learned: bool = False,
    closure: Literal["current", "balanced", "sweep"] = "current",
    geometry_only: bool = False,
) -> dict:
    """Search one constrained GAA design family. Verify both endpoints on a refined grid."""
    from .inverse import INITIAL, evaluate, optimize

    if not 1 <= max_iterations <= 25:
        raise ValueError("Set max_iterations from 1 to 25")
    opt = optimize(
        0.68,
        backend,
        leakage_fraction,
        max_iterations,
        learned=learned,
        closure=closure,
        geometry_only=geometry_only,
    )
    if not opt["chosen"]:
        return dict(ok=False, optimizer=opt)
    initial = evaluate(INITIAL, 1.4, backend)
    candidate = evaluate(opt["chosen"]["design"], 1.4, backend)
    return dict(
        ok=bool(
            candidate["on_A"] > initial["on_A"]
            and candidate["off_A"] <= leakage_fraction * initial["off_A"]
        ),
        initial=initial,
        candidate=candidate,
        optimizer=opt,
        citation=citation(),
    )


def stack_gradients(
    parameters: dict | None = None,
    variables: list[str] | None = None,
    gate_V: list[float] | None = None,
    drain_V: float = 0.7,
    backend: Literal["cpu", "cuda"] = "cpu",
) -> dict:
    """Differentiate three-sheet DC currents and gate charge. Set leakage=both for bulk tunneling."""
    from .gaa3d import GAA3D
    from .gaa3d.agent import slopes

    return slopes(GAA3D(**(parameters or {})), variables, gate_V, drain_V, backend, citation())


def stack_inverse_design(
    parameters: dict | None = None,
    off_fraction: float = 0.70,
    max_iterations: int = 20,
    backend: Literal["cpu", "cuda"] = "cpu",
) -> dict:
    """Optimize length, width and height under OFF and cross-section constraints at 0.7 V."""
    from .gaa3d import GAA3D
    from .gaa3d.agent import search

    return search(GAA3D(**(parameters or {})), off_fraction, max_iterations, backend, citation())


def build():
    try:
        from mcp.server.mcpserver import MCPServer as Server
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as Server
        except ImportError as exc:
            raise ImportError("Install the optional mcp extra.") from exc
    srv = Server(
        "torchtcad",
        instructions=(
            "Inspect capabilities and example_device first. Use validate_device before solve_device. "
            "Lengths in nm, volume doping in cm^-3, bias in V and currents in A. "
            "Check mesh and current balance. Distinguish 270-node single-sheet operators from "
            "isolated coarse StackDG. Use direct bulk gaa3d for leakage. No foundry calibration is implied."
        ),
    )
    for func in (
        capabilities,
        check,
        qualify,
        moscap,
        citation,
        example_device,
        validate_device,
        solve_device,
        gaa_design,
        stack_gradients,
        stack_inverse_design,
    ):
        srv.tool()(func)
    return srv

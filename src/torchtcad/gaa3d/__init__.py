"""Four-terminal three-sheet silicon GAA devices and DC leakage models."""

from .device import GAA3D, GateBarrier, Hurkx

__all__ = ["GAA3D", "GateBarrier", "Hurkx"]


def verify_design(report, *, grid="control", backend="cpu", linear="auto", off_fraction=None):
    """Re-solve both endpoints on the same finer, uncorrected DC mesh family."""
    from .design import verify_design as verify

    return verify(report, grid=grid, backend=backend, linear=linear, off_fraction=off_fraction)


def refine_design(report, **options):
    """Initialize and optimize on a finer grid using direct DD and DG adjoints."""
    from .refinement import refine_design as refine

    return refine(report, **options)


__all__.extend(["verify_design", "refine_design"])


def details():
    """Machine-readable envelope for full devices and learned operators."""
    from .device import LEAKAGE, LEVELS
    from .operators import MODELS, NAMES

    return dict(
        schema="torchtcad.gaa3d/1",
        template="gaa3d",
        device="three-sheet Si nFET",
        analysis="DC only",
        temperature_K=300,
        contacts=["source", "drain", "gate", "body"],
        grid_nodes=dict(zip(LEVELS, (4020, 8759, 18775, 36987, 76687, 150967, 285231, 456370))),
        full_tetrahedra=2592483,
        coarse_tetrahedra=43626,
        body=["bulk", "isolated"],
        leakage=list(LEAKAGE),
        leakage_scope="Connected body only. Local Hurkx BTBT and electron Tsu-Esaki gate current with WKB transmission.",
        operators={k: dict(weights_sha256=h) for k, (_, h) in MODELS.items()},
        operator_domain=dict(
            body="isolated",
            leakage="off",
            grid="coarse",
            source_V=0,
            body_V=0,
            length_nm=[10.75, 13.25],
            width_nm=[13.25, 16.75],
            height_nm=[4.5, 5.5],
            fixed="All other GAA3D defaults for body=isolated",
            gate_V=[0.0, 1.5],
            drain_V=[0.05, 0.7],
            coefficients=list(NAMES),
            guidance=["none", "sweep", "ramp"],
        ),
        adjoint=dict(
            order=1,
            variables=["length_nm", "width_nm", "height_nm"],
            direct_controls="Active continuous inputs including dotted Hurkx and barrier parameters",
            voltage_shifts_V=["gate_shift_V", "drain_shift_V", "source_shift_V", "body_shift_V"],
            learned_controls="Three dimensions and gate_shift_V in the admitted bias window",
            assumptions="Fixed topology, DC, converged state. Geometry and material residual partials use finite differences.",
            terminals="GAA3D.gradients or torchtcad.torch.GAA3DLayer",
            fields="torchtcad.torch.GAA3DFieldLayer",
            inverse="GAA3D.inverse_design or stack-design",
            verification="torchtcad.gaa3d.verify_design",
            refinement="torchtcad.gaa3d.refine_design",
        ),
        observations="sheet_A (bottom to top), body_cut_A (lateral), terminal body current (back contact), gate exchange, generation and reaction diagnostics",
        scope="Numerical reconstruction. No foundry calibration, AC, nonlocal BTBT, gate hole or trap-assisted tunneling.",
    )


__all__.append("details")

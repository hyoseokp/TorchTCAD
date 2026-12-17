"""Test a nonlinear PyTorch loss on terminal quantities and internal DC fields."""

import argparse
import json
from time import perf_counter

import torch
from torchtcad import GAA3D
from torchtcad.torch import GAA3DFieldLayer


def objective(data, z):
    off, on = data["I_A"][:, 1]
    dq = data["Q_C"][1, 2] - data["Q_C"][0, 2]
    # Smooth weights around the gated section. Coordinate and control-volume
    # derivatives contribute along with the density derivatives.
    xyz = data["points_nm"][1]
    inside = torch.sigmoid((xyz[:, 0] - 12.0) / 0.4) * torch.sigmoid(
        (12.0 + z[0] - xyz[:, 0]) / 0.4
    )
    weight = inside * torch.sigmoid(xyz[:, 1] / 0.4) * data["active_volume_nm3"][1]
    count = (data["n_cm3"][1] * weight).sum() * 1.0e-21
    extra = 0.0
    if "gate_e_transfer_A" in data:
        extra = (
            extra + 0.01 * (torch.linalg.vector_norm(data["gate_e_transfer_A"][0]) / 1.0e-14).log()
        )
    if "BTBT_recombination_A" in data:
        extra = (
            extra
            + 0.01 * (torch.linalg.vector_norm(data["BTBT_recombination_A"][0]) / 1.0e-12).log()
        )
    # Illustrative dimensionless weights for a derivative test.
    return (
        -(on / 5e-4).log()
        + 0.1 * (off / 1e-10).log()
        + 0.05 * (dq / 3.0e-17).log()
        + 0.03 * count.log()
        + extra
        - 0.02 * (data["sheet_A"][1, 1] / 1.0e-4).log()
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument(
        "--grid", choices=("tiny", "coarse", "intermediate", "control"), default="tiny"
    )
    a = cli.parse_args()
    layer = GAA3DFieldLayer(
        GAA3D(grid=a.grid, leakage="both"),
        backend=a.backend,
        fields=(
            "I_A",
            "Q_C",
            "sheet_A",
            "points_nm",
            "active_volume_nm3",
            "n_cm3",
            "gate_e_transfer_A",
            "BTBT_recombination_A",
        ),
    )
    x = torch.tensor([12.0, 15.0, 5.0], device=a.backend, dtype=torch.float64, requires_grad=True)
    direction = x.new_tensor([0.82, -0.5, 0.28])

    def score(z):
        return objective(layer(z), z)

    tic = perf_counter()
    loss = score(x)
    loss.backward()
    tangent = (x.grad @ direction).item()
    h = 0.0004
    with torch.no_grad():
        check = ((score(x + h * direction) - score(x - h * direction)) / (2 * h)).item()
    ok = abs(check - tangent) <= 1.0e-7 + 2.0e-5 * abs(check)
    print(
        json.dumps(
            dict(
                ok=ok,
                loss=loss.item(),
                gradient_per_nm=x.grad.tolist(),
                adjoint=tangent,
                central=check,
                step_nm=h,
                wall_s=perf_counter() - tic,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

"""First-order PyTorch bindings to the steady-state terminal adjoint.

All physics calculations use the same FP64 simulator. Geometry setup is
host-side. Samples run sequentially, and only terminal values and the
small parameter Jacobian are copied to the input tensor's device.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.autograd.function import once_differentiable

from .device import bias_points, finite
from .inverse import BOUNDS, EPS, NAMES, structure
from .sensitivity import terminal_gradient
from .solver import NotConverged, Simulation


class _Response(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, layer, need_jac):
        if not x.numel() or x.ndim < 1 or x.shape[-1] != len(layer.variables):
            raise ValueError("Use a nonempty tensor with final dimension equal to the parameter count")
        if x.dtype != torch.float64:
            raise TypeError("Set input dtype=torch.float64")
        if x.device.type not in ("cpu", "cuda"):
            raise ValueError("Use a CPU or CUDA tensor")
        if x.is_cuda and x.device.index != 0 and layer.backend != "cpu":
            raise ValueError(
                "Choose the CUDA device with CUDA_VISIBLE_DEVICES before starting the process"
            )
        backend = x.device.type if layer.backend == "auto" else layer.backend
        samples = x.detach().cpu().contiguous().numpy().reshape(-1, x.shape[-1])
        if not np.isfinite(samples).all():
            raise ValueError("Nonfinite design variable")
        values = []
        jac = []
        for row in samples:
            f, j = layer._solve(row, backend, need_jac)
            values.append(f)
            if need_jac:
                jac.append(j)
        shape = tuple(x.shape[:-1]) + values[0].shape
        if need_jac:
            grad = torch.as_tensor(np.stack(jac), device=x.device, dtype=x.dtype)
            ctx.save_for_backward(grad.reshape(*shape, x.shape[-1]))
        return torch.as_tensor(np.stack(values), device=x.device, dtype=x.dtype).reshape(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (jac,) = ctx.saved_tensors
        return (grad_output.unsqueeze(-1) * jac).sum(dim=(-3, -2)), None, None


class DeviceLayer(nn.Module):
    """A differentiable mapping from geometry/model variables to fixed-bias data.

    builder(**parameters) returns a Device. steps is an ordered map of variable
    names to finite steps for partial derivatives of the assembled residual.
    The adjoint accounts for the implicit state response. Inputs have shape
    (..., variables), outputs (..., bias points, terminal observables).
    """

    def __init__(
        self,
        builder,
        steps,
        biases,
        *,
        outputs=(("current", "drain"),),
        bounds=None,
        backend="auto",
        learned=False,
        closure="current",
        linear="auto",
    ):
        super().__init__()
        if not callable(builder) or not steps or not outputs:
            raise ValueError("Supply builder, steps and outputs")
        self.builder = builder
        self.variables = tuple(steps)
        self.steps = {k: finite(v, k, True) for k, v in steps.items()}
        self.bounds = dict(bounds or {})
        self.biases = [dict(v) for v in biases]
        if not self.biases:
            raise ValueError("Specify one or more fixed bias points")
        self.outputs = tuple((kind, name) for kind, name in outputs)
        if any(k not in ("current", "charge") for k, n in self.outputs):
            raise ValueError("Use current or charge outputs")
        if backend not in ("auto", "cpu", "cuda"):
            raise ValueError("Use auto, cpu or cuda")
        self.backend = backend
        self.learned = learned
        self.closure = closure
        self.linear = linear

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            raise TypeError("Provide a PyTorch tensor")
        return _Response.apply(x, self, torch.is_grad_enabled() and x.requires_grad)

    def _solve(self, x, backend, need_jac):
        p = dict(zip(self.variables, map(float, x)))
        probes = {}
        for name, value in p.items():
            lo, hi = self.bounds.get(name, (-np.inf, np.inf))
            if not lo <= value <= hi:
                raise ValueError(f"{name} is outside the admitted bounds")
            if not need_jac:
                continue
            a = max(value - self.steps[name], lo)
            b = min(value + self.steps[name], hi)
            if not b > a:
                raise ValueError("Derivative interval is empty")
            pair = []
            for z in (a, b):
                d = self.builder(**{**p, name: z})
                with Simulation(d, linear="superlu", learned=self.learned, closure=self.closure) as tmp:
                    pair.append(tmp.op)
            probes[name] = (*pair, b - a)
        d = self.builder(**p)
        with Simulation(
            d,
            backend=backend,
            linear=self.linear,
            strict=True,
            keep_fields=False,
            learned=self.learned,
            closure=self.closure,
            atol=2.0e-10,
            rtol=1.0e-10,
        ) as sim:
            if need_jac and sim.op.sch:
                raise ValueError("Use ideal contacts for this adjoint")
            data = np.empty((len(self.biases), len(self.outputs)))
            deriv = np.empty((*data.shape, len(p))) if need_jac else None
            for index, bias in enumerate(bias_points(d, self.biases)):
                sim.solve_bias(bias)
                point = sim.record()
                if not point["accepted"]:
                    raise NotConverged("Conservation checks failed")
                for k, (kind, terminal) in enumerate(self.outputs):
                    data[index, k] = point["I_A" if kind == "current" else "Q_C"][terminal]
                    if need_jac:
                        slope = terminal_gradient(sim, terminal, probes, kind)["gradient"]
                        deriv[index, k] = [slope[name] for name in self.variables]
            return data, deriv


class NanosheetLayer(DeviceLayer):
    """Four inputs in order: gate length, height, underlap (nm), gate offset (V).

    Returns Id in A and Qg in C at each gate bias. Silicon cross-section is
    90 nm² and total length 40 nm. Use the classical or a learned operator.
    """

    def __init__(
        self,
        gate_V=(0.0, 0.7),
        drain_V=0.7,
        *,
        backend="auto",
        resolution=0.68,
        learned=False,
        closure="current",
        linear="auto",
    ):
        from functools import partial

        from .splg import RANGES

        path = [dict(gate=float(v), drain=float(drain_V)) for v in gate_V]
        super().__init__(
            partial(structure, resolution=resolution),
            EPS,
            path,
            outputs=(("current", "drain"), ("charge", "gate")),
            bounds=dict(zip(NAMES, RANGES if learned else BOUNDS)),
            backend=backend,
            learned=learned,
            closure=closure,
            linear=linear,
        )

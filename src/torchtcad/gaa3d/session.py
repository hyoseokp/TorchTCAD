"""Native DC stack session with conservative cut and contact current diagnostics."""

from __future__ import annotations

import numpy as np

from ..device import Device, bias_points
from ..solver import Options
from .compact import DGSession
from .device import CLOSURES, LEVELS, configuration
from .guidance import Guidance
from .leakage import LeakageTerms
from .operators import attach, check_point, validate_family


class StackSimulation(Guidance, LeakageTerms, DGSession):
    """Extend the standard Result/Simulation lifecycle without replacing the deck."""

    _is_gaa3d = True
    _internal = False

    def __init__(
        self, device, options=None, *, mesh=None, models=(), extra_equation=None, ranks=(), **kwargs
    ):
        if mesh is not None or models or extra_equation is not None or ranks:
            raise ValueError("GAA3D uses its generated mesh, DC laws and one solver backend")
        dev = device.copy() if isinstance(device, Device) else Device.from_dict(device)
        p = self.config = configuration(dev)
        if isinstance(options, Options):
            if kwargs:
                raise TypeError("Supply Options or keyword settings")
            opt = options
        else:
            opt = Options(**{"predictor": "extrapolate", **(options or {}), **kwargs})
        if opt.learned and opt.closure not in CLOSURES:
            raise ValueError(
                "Select closure='stackdg' or 'stackdg-anchored' for this isolated GAA3D family"
            )
        if opt.learned:
            validate_family(p)
        if opt.stack_guidance != "none":
            if p.connected or LEVELS.index(p.grid) <= 1 or opt.predictor != "extrapolate":
                raise ValueError(
                    "Use a finer isolated GAA3D device and predictor='extrapolate' for two-grid guidance"
                )
        elif opt.learned and p.grid != "coarse":
            raise ValueError(
                "StackDG updates only the coarse grid. Use stack_guidance on a finer mesh"
            )
        self.bulk_lock = not p.connected
        self.reuse = p.grid in ("fine", "refined", "dense", "full")
        if p.leakage != "off":
            self.restart = 46
        super().__init__(dev, options=opt)
        try:
            self.stats["gaa3d"] = dict(
                grid=p.grid,
                body=p.body,
                leakage=p.leakage,
                degrees_of_freedom=len(self.op.free) + self.additional.nvar,
                operator_sha256=self.mesh.diagnostics["operator_sha256"],
                convention="Terminals positive into the device; section positive drain to source",
            )
            self.configure_current(
                p,
                p.barrier if p.leakage in ("both", "gate") else None,
                p.hurkx if p.leakage in ("both", "btbt") else None,
            )
            self._cut = self._cut_indices()
            self._lower_right = (self.op.pin[:, 1] == self.op.terminals.index("body")) & (
                self.mesh.points[:, 0] >= p.extension_nm + 0.5 * p.length_nm - 1e-10
            )
            if opt.stack_guidance != "none":
                self.initialize_guide()
            elif opt.learned:
                attach(self)
        except Exception:
            self.close()
            raise

    def _cut_indices(self):
        m = self.mesh
        p = self.config
        x, y, _ = m.points.T
        mid = p.extension_nm + 0.50 * p.length_nm
        i, j = m.edges.T
        left = x < mid - 1e-10
        edge = np.flatnonzero((left[i] != left[j]) & (m.transport > 0))
        i, j = i[edge], j[edge]
        if not np.all(abs(y[i] - y[j]) < 1.0e-10):
            raise ArithmeticError("Invalid cut orientation")
        bands = np.floor(y[i] / p.pitch_nm).astype(int)
        if set(bands[bands >= 0]) != {0, 1, 2}:
            raise ArithmeticError("Unexpected channel cut")
        return edge, np.sign(x[j] - x[i]), bands

    def _check(self, point):
        if not self.config.connected and abs(point.get("body", 0.0)) > 0:
            raise ValueError("The isolated handle is grounded")
        if self.options.learned and not self._internal:
            check_point(point)

    def run(self, spec=None, frequencies=None, progress=None, cancel=None):
        if frequencies is not None:
            raise ValueError("GAA3D currently supports DC only")
        points = bias_points(self.device, spec)
        for p in points:
            self._check(p)
        return super().run(points, progress=progress, cancel=cancel)

    def solve_bias(self, point):
        self._check(point)
        return super().solve_bias(point)

    def start_from(self, result, point=0):
        """Use a matched, field-bearing direct result to initialize coupled leakage."""
        from .restart import start_from

        start_from(self, result, point)
        return self

    def fields(self):
        values = super().fields()
        t = self.op
        if self.pairs is not None:
            for key, data in [
                ("Si_field_V_cm", self.field),
                ("BTBT_recombination_A", self.rates * t.i0),
            ]:
                values[key] = np.pad(data, (0, t.m.n - t.m.s))
        if self.wkb is not None:
            values["gate_e_transfer_A"] = np.bincount(
                self.wkb.ids, self.current_charge[:, 0] * t.i0, minlength=t.m.n
            )
        return values

    def record(self):
        r = super().record()
        edge, sign, bands = self._cut
        s = self.op
        jn = s.i0 * sign * s.F[edge, 1]
        jp = -s.i0 * sign * s.F[edge, 2]
        total = jn + jp
        sheet = [float(total[bands == k].sum()) for k in (0, 1, 2)]
        substrate = float(total[bands < 0].sum())
        side = self._lower_right
        rb = float((s.R[side, 2] - s.R[side, 1]).sum() * s.i0)
        currents = r["I_A"]
        r.update(self.extra_currents())
        # The mid-channel cut counts a through path, whereas the right
        # subdomain also exchanges current with body and metal contacts.
        model = sum(sheet) + substrate
        rg = r["gate_right_A"]
        err = abs(model - (currents["drain"] + rb + rg))
        err2 = abs(model + currents["source"] + currents["body"] - rb + currents["gate"] - rg)
        r.update(
            sheet_A=sheet,
            body_cut_A=substrate,
            body_n_A=float(jn[bands < 0].sum()),
            body_p_A=float(jp[bands < 0].sum()),
            net_body_right_A=rb,
            body_left_A=currents["body"] - rb,
            cut_error_A=err,
            cut_left_error_A=err2,
            cut_to_drain_A=model - rb - rg,
        )
        tol = self.options.current_atol_A + self.options.current_rtol * sum(
            abs(x) for x in currents.values()
        )
        if not np.isfinite([err, err2, substrate, *sheet]).all() or max(err, err2) > tol:
            r["issues"].append("Current across the channel disagrees with terminal reactions")
        if self.bulk_lock:
            idx = self.bulk_nodes
            r["max_handle_flux_residual_A"] = float(np.max(abs(s.R[idx, 1:])) * s.i0)
            if r["max_handle_flux_residual_A"] > self.options.current_atol_A:
                r["issues"].append("Isolated handle residual")
        r["accepted"] = not r["issues"]
        return r

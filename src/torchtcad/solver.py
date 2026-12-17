"""Steady-state Newton continuation and terminal data extraction."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from time import perf_counter

import numpy as np
import scipy.sparse.linalg as sla

from .device import NREF, Device, H, bias_points
from .transport import Transport


class NotConverged(RuntimeError):
    """Raised when a requested state cannot meet both stopping rules."""


@dataclass
class Options:
    backend: str = "cpu"
    linear: str = "auto"
    atol: float = 1.0e-9
    rtol: float = 2.0e-10
    max_iterations: int = 40
    min_step_V: float = 2.0e-5
    start_step_V: float = 0.09
    max_step_V: float = 0.16
    max_update: float = 3.5
    predictor: str = "tangent"
    line_search: bool = True
    resident: bool = True
    learned: bool = False
    closure: str = "current"
    split_axis: int = 0
    interface_mb: float = 512.0
    current_atol_A: float = 1.0e-18
    current_rtol: float = 1.0e-6
    charge_atol_C: float = 1.0e-22
    charge_rtol: float = 1.0e-6
    ac_atol_S: float = 1.0e-13
    ac_rtol: float = 1.0e-5
    max_substeps: int = 4096
    keep_fields: bool = True
    strict: bool = False
    refine_balance: bool = True
    max_nodes: int = 2_000_000
    stack_guidance: str = "none"

    def __post_init__(self):
        if self.backend not in ("cpu", "cuda"):
            raise ValueError("Expected backend cpu or cuda")
        if self.linear not in ("auto", "superlu", "pardiso", "gmres", "cudss", "schur"):
            raise ValueError("Unknown linear solver")
        if self.linear == "cudss" and self.backend != "cuda":
            raise ValueError("cuDSS requires backend=cuda")
        for field_name in ("max_substeps", "max_nodes", "max_iterations"):
            if type(getattr(self, field_name)) != int:
                raise ValueError(f"{field_name} must be an integer")
        for field_name in (
            "resident",
            "learned",
            "strict",
            "keep_fields",
            "line_search",
            "refine_balance",
        ):
            if type(getattr(self, field_name)) != bool:
                raise ValueError(f"{field_name} must be a boolean")
        if self.stack_guidance not in ("none", "sweep", "ramp"):
            raise ValueError("Expected stack_guidance none, sweep or ramp")
        if self.closure not in ("current", "balanced", "sweep", "stackdg", "stackdg-anchored") or (
            self.closure != "current" and not self.learned
        ):
            raise ValueError("Use learned=True with a supported GAA closure")
        if self.predictor not in ("tangent", "secant", "extrapolate", "none"):
            raise ValueError("Unknown predictor")
        if type(self.split_axis) != int or not 0 <= self.split_axis <= 2:
            raise ValueError("Invalid split axis")
        for k, v in asdict(self).items():
            if k == "split_axis":
                continue
            if type(v) in (int, float) and (not np.isfinite(v) or v <= 0):
                raise ValueError(f"{k} must be finite and positive")
        if self.min_step_V > self.max_step_V:
            raise ValueError("Invalid voltage step bounds")


@dataclass
class State:
    x: np.ndarray
    lo: np.ndarray
    bias: np.ndarray
    extra: np.ndarray | None = None

    def copy(self):
        return State(
            self.x.copy(),
            self.lo.copy(),
            self.bias.copy(),
            None if self.extra is None else self.extra.copy(),
        )


@dataclass
class Result:
    device: Device
    mesh: object
    options: Options
    points: list = field(default_factory=list)
    fields: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    ac: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def ok(self):
        return bool(self.points) and all(r["accepted"] for r in self.points)

    def array(self, key, terminal):
        return np.array([p[key][terminal] for p in self.points])

    def current(self, name="drain"):
        return self.array("I_A", name)

    def voltage(self, name="gate"):
        return self.array("V", name)

    def charge(self, name="gate"):
        return self.array("Q_C", name)

    def save(self, folder):
        from .results import save

        return save(self, folder)

    def export_html(self, path, point=-1):
        """Export one GAA3D state, or all states with point=None, to an offline 3D viewer."""
        from .gaa3d.snapshot import export_html

        return export_html(self, path, point)

    def summary(self):
        return dict(
            device=self.device.name,
            device_sha256=self.device.id,
            mesh=self.mesh.info(),
            ok=self.ok,
            points=self.points,
            ac=self.ac,
            stats=self.stats,
        )


def _add(x, l, delta):
    # Error-free summation keeps the deferred part of a log activity update,
    # even when the local voltage drop is below one ulp of the absolute bias.
    y = delta + l
    new = x + y
    b = new - x
    l[:] = (x - (new - b)) + (y - b)
    x[:] = new


def _row_scale(matrix):
    # Scale every equation independently, including off-state minority-current rows.
    peak = np.maximum.reduceat(np.abs(matrix.data), matrix.indptr[:-1])
    if not np.isfinite(peak).all() or peak.min() <= 0:
        raise NotConverged("Zero or nonfinite equation row")
    return 1.0 / peak


class Simulation:
    def __new__(cls, device, *args, **kwargs):
        if cls is Simulation:
            from .gaa3d.device import is_stack

            if is_stack(device):
                from .gaa3d.session import StackSimulation

                return object.__new__(StackSimulation)
        return object.__new__(cls)

    def __init__(
        self, device, options=None, *, mesh=None, models=(), extra_equation=None, ranks=(), **kwargs
    ):
        self.device = device.copy() if isinstance(device, Device) else Device.from_dict(device)
        self.options = (
            options if isinstance(options, Options) else Options(**{**(options or {}), **kwargs})
        )
        if isinstance(options, Options) and kwargs:
            raise TypeError("Supply Options or keyword settings")
        if not getattr(self, "_is_gaa3d", False) and (
            self.options.stack_guidance != "none" or self.options.closure.startswith("stackdg")
        ):
            raise ValueError("StackDG and stack_guidance require the gaa3d template")
        t = perf_counter()
        self.mesh = mesh if mesh is not None else self.device.mesh(max_nodes=self.options.max_nodes)
        self.op = Transport(self.device, self.mesh)
        self.op.hooks = list(models)
        self.additional = None
        if self.device.model.get("statistics", "boltzmann") not in ("boltzmann", "fermi"):
            raise ValueError("Use boltzmann or fermi carrier statistics")
        if self.device.model.get("statistics") == "fermi" or self.device.model.get(
            "quantum"
        ) not in (
            None,
            False,
            "off",
            "classical",
        ):
            from .quantum import DensityGradient

            self.additional = DensityGradient(self.op)
        if extra_equation:
            if self.additional:
                raise ValueError("Select one extension at a time")
            self.additional = extra_equation(self.op)
        self.frequencies = []
        self.state = None
        self.history = []
        self._previous = []
        self.callback = None
        self.cancel = None
        self.stats = dict(
            backend=self.options.backend,
            mesh_setup_s=perf_counter() - t,
            assembly_s=0.0,
            linear_s=0.0,
            linear_solves=0,
            evaluations=0,
            rejected_steps=0,
            internal_steps=0,
        )
        self._pardiso = None
        self._cuda = None
        self.linear = self.options.linear
        if self.linear == "auto":
            if self.options.backend == "cpu":
                self.linear = "superlu"
                if self.mesh.dim >= 3 and self.mesh.n >= 900:
                    try:
                        import pypardiso  # noqa: F401 (test that the runtime can load)

                        self.linear = "pardiso"
                    except (ImportError, OSError):
                        pass
            else:
                self.linear = "cudss"
        self._schur = None
        if ranks:
            if self.additional or self.options.linear not in ("auto", "schur"):
                raise ValueError("Use auto/schur with classical DD for domain splitting")
            from .distributed import Schur

            self.linear = "schur"
            self._schur = Schur(self.op, ranks, self.options.split_axis, self.options.interface_mb)
            self.stats["domain"] = self._schur.report
        elif self.linear == "schur":
            raise ValueError("Schur needs worker ranks")
        self.stats["linear_solver"] = self.linear
        self.stats["coupling"] = "fully implicit" if self.additional else "drift-diffusion"
        if self.additional or self.op.hooks:
            self.stats["custom_laws"] = [type(obj).__qualname__ for obj in self.op.hooks]
            if self.additional:
                self.stats["additional_equation"] = type(self.additional).__qualname__
            self.stats["assembly_note"] = "Extension terms assembled on the host"
            self.stats["requires_external_model"] = bool(self.op.hooks or extra_equation)
        if self.options.backend == "cuda":
            from .accelerator import CudaTransport

            self._cuda = CudaTransport(self.op, self.linear)
            self.op.cuda = self._cuda
            self.stats.update(self._cuda.info)
        self.result = Result(
            self.device, self.mesh, self.options, stats=self.stats, steps=self.history
        )
        if self.options.learned and not getattr(self, "_is_gaa3d", False):
            from .splg import attach

            try:
                attach(self)
            except Exception:
                self.close()
                raise

    def close(self):
        if self._schur is not None:
            self._schur.close()
            self._schur = None
        if self._cuda is not None:
            self._cuda.close()
            self._cuda = None
            self.op.cuda = None
        if self._pardiso is not None:
            self._pardiso.free_memory(everything=True)
            self._pardiso = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _evaluate(self, z):
        t = perf_counter()
        if self.additional and z.extra is not None:
            self.additional.prepare(z)
        r = self.op.evaluate(z.x, z.lo)
        self.stats["assembly_s"] += perf_counter() - t
        self.stats["evaluations"] += 1
        return r

    def _linear(self, a, b, poisson=False):
        t = perf_counter()
        if self.linear == "schur":
            v = self._schur.solve(a, b, poisson)
        elif self.linear == "cudss":
            v = self._cuda.linear(a, b, poisson)
        elif self.linear == "pardiso":
            if self._pardiso is None:
                from pypardiso import PyPardisoSolver

                self._pardiso = PyPardisoSolver()
            v = self._pardiso.solve(a, b)
        elif self.linear == "gmres":
            ilu = sla.spilu(a.tocsc(), drop_tol=1.0e-4, fill_factor=12)
            M = sla.LinearOperator(a.shape, ilu.solve)
            v, exitcode = sla.gmres(a, b, M=M, rtol=1.0e-11, atol=1.0e-18, restart=60, maxiter=20)
            if exitcode:
                raise NotConverged("GMRES failed to reach tolerance")
        else:
            v = sla.spsolve(a, b, permc_spec="COLAMD")
        self.stats["linear_s"] += perf_counter() - t
        self.stats["linear_solves"] += 1
        if not np.isfinite(v).all():
            raise NotConverged("Nonfinite Newton direction")
        return v

    def _predict(self, z, last):
        t = self.op
        step = (z.bias - last.bias) / t.vt
        if not len(t.free):
            return
        t.set_bias(last.bias)
        # Differentiate the equilibrium at the previous point, including every contact.
        self._evaluate(last)
        J = t.matrix()
        bc = np.zeros_like(last.x)
        for j, sign in enumerate([1.0, -1.0, 1.0]):
            idx = t.pin[:, j] >= 0
            bc[idx, j] = sign * step[t.pin[idx, j]]
        b = -(J @ bc.ravel()).reshape(bc.shape)
        for k, ids, cap, offset in t.gate:
            b[ids, 0] += cap * step[k]
        A = t.reduced() if not t.hooks else J[t.free, :][:, t.free]
        scale = _row_scale(A)
        A.data *= np.repeat(scale, np.diff(A.indptr))
        y = self._linear(A, b.ravel()[t.free] * scale)
        bc.ravel()[t.free] = np.clip(
            y, -max(4.0, np.max(abs(step)) * 1.2), max(4.0, np.max(abs(step)) * 1.2)
        )
        _add(z.x, z.lo, bc)

    def _extrapolate(self, z, last):
        """Advance along a straight bias segment by nonuniform divided differences.

        An electrode change, reversal, large extrapolation or failed attempt uses
        a fresh tangent. No trial state is added to the extrapolation history.
        """
        if not self._previous:
            return False
        old = self._previous[-1]
        delta = z.bias - last.bias
        vec = last.bias - old.bias
        h = np.max(abs(vec))
        s = np.max(abs(delta))
        if h <= 1.0e-12 or not 0.2 <= s / h <= 1.8 or np.max(abs(vec * (s / h) - delta)) > 1.0e-11:
            return False
        older = None
        if len(self._previous) > 1:
            v = old.bias - self._previous[-2].bias
            g = np.max(abs(v))
            if g > 1.0e-12 and 0.3 <= h / g <= 3.0 and np.max(abs(v * (h / g) - vec)) <= 1.0e-11:
                older = self._previous[-2]

        def predict(attr):
            slope = (getattr(last, attr) - getattr(old, attr)) / h
            change = s * slope
            if older is not None:
                before = (getattr(old, attr) - getattr(older, attr)) / g
                change += s * (s + h) / (h + g) * (slope - before)
            return change

        _add(z.x, z.lo, np.clip(predict("x"), -4.0, 4.0))
        if z.extra is not None:
            z.extra += np.clip(predict("extra"), -2.0, 2.0)
        key = "quadratic_predictors" if older is not None else "secant_predictors"
        self.stats[key] = self.stats.get(key, 0) + 1
        return True

    def _newton(self, z, poisson=False):
        t = self.op
        opt = self.options
        if self.additional and not poisson:
            from .quantum import extended_newton

            return extended_newton(self, z)
        t.set_bias(z.bias)
        t.enforce(z.x, z.lo)
        free = t.poisson * 3 if poisson else t.free
        if not len(free):
            self._evaluate(z)
            return dict(iterations=0, residual=0.0, update=0.0)
        if self.linear == "cudss" and not poisson and opt.resident and not t.hooks:
            from .accelerator import ResidentNewton

            if not hasattr(self, "_resident"):
                self._resident = ResidentNewton(self._cuda, t, opt.max_update)
            tick = perf_counter()
            try:
                return self._resident.calculate(self, z)
            finally:
                self.stats["device_newton_s"] = (
                    self.stats.get("device_newton_s", 0.0) + perf_counter() - tick
                )
        for it in range(opt.max_iterations):
            if self.cancel and self.cancel():
                raise InterruptedError("Job cancelled")
            r = self._evaluate(z).ravel()[free]
            jac = t.matrix()[free, :][:, free] if poisson or t.hooks else t.reduced()
            scale = _row_scale(jac)
            jac.data *= np.repeat(scale, np.diff(jac.indptr))
            r *= scale
            residual = float(np.max(np.abs(r)))
            if not np.isfinite(residual):
                raise NotConverged("Nonfinite nonlinear residual")
            dz = self._linear(jac, -r, poisson)
            update = float(np.max(np.abs(dz)))
            if update < opt.atol and residual < opt.rtol:
                return dict(iterations=it + 1, residual=residual, update=update)
            if update > opt.max_update:
                # Component-wise clipping is essential near highly depleted cells.
                dz = np.clip(dz, -opt.max_update, opt.max_update)
            delta = np.zeros_like(z.x)
            delta.ravel()[free] = dz
            if not poisson and opt.line_search and update > 0.1:
                best = None
                best_merit = float("inf")
                for factor in (1.0, 0.5, 0.25, 0.125, 0.0625):
                    trial = z.copy()
                    _add(trial.x, trial.lo, delta * factor)
                    score = float(np.max(np.abs(self._evaluate(trial).ravel()[free] * scale)))
                    if score < best_merit:
                        best = trial
                        best_merit = score
                    if score <= residual * (1.0 - 0.05 * factor):
                        break
                if best is None or (best_merit >= residual * 1.1 and it > 0):
                    raise NotConverged(
                        f"No descent from residual {residual:.3g}, step {update:.3g}"
                    )
                z.x[:] = best.x
                z.lo[:] = best.lo
            else:
                _add(z.x, z.lo, delta)
            if np.max(np.abs(z.x)) > 300:
                raise NotConverged("Log activity outside stable numerical range")
        raise NotConverged(
            f"Newton stalled after {opt.max_iterations} iterations (scaled residual {residual:.3g}, update {update:.3g})"
        )

    def _log(self, z, kind, start, stats=None, error=None):
        item = dict(
            kind=kind,
            voltage=z.bias.tolist(),
            time_s=perf_counter() - start,
            converged=error is None,
        )
        if stats:
            item.update(stats)
        if error:
            item["message"] = str(error)
        self.history.append(item)
        if self.callback:
            self.callback(dict(item))
        return item

    def equilibrium(self):
        self._previous.clear()
        z = State(self.op.ref.copy(), np.zeros_like(self.op.ref), np.zeros(len(self.op.terminals)))
        start = perf_counter()
        info = self._newton(z, True)
        self._log(z, "equilibrium", start, info)
        if self.additional:
            self.stats["coupled_model"] = type(self.additional).__name__
            for weight in (0.2, 0.5, 1.0) if hasattr(self.additional, "factor") else (1.0,):
                if hasattr(self.additional, "factor"):
                    self.additional.factor = weight
                start = perf_counter()
                info = self._newton(z, False)
                self._log(z, "coupled-equilibrium", start, info)
        elif self.op.hooks or np.any(self.op.P[:, 9]):
            start = perf_counter()
            info = self._newton(z, False)
            self._log(z, "zero-bias", start, info)
        self.state = z
        return z

    def solve_bias(self, point):
        """Move from the last accepted state. Failed ramp attempts never replace it."""
        if self.state is None:
            self.equilibrium()
        if self.stats.get("closure", {}).get("model"):
            from .splg import window

            window(self.options.closure, point)
        opt = self.options
        t = self.op
        goal = np.array([float(point.get(k, 0.0)) for k in t.terminals])
        if set(point) - set(t.terminals) or not np.isfinite(goal).all():
            raise ValueError("Unknown or invalid bias")
        if np.max(np.abs(goal)) / t.vt > 245:
            raise ValueError("Bias outside log-activity range")
        span = np.max(np.abs(goal - self.state.bias))
        if span == 0:
            self.op.set_bias(goal)
            self._evaluate(self.state)
            self._refine_balance()
            return self.state
        inc = min(span, opt.start_step_V, opt.max_step_V)
        prior = None
        attempts = 0
        while True:
            attempts += 1
            if attempts > opt.max_substeps:
                raise NotConverged("Bias continuation limit reached")
            last = self.state
            remaining = np.max(np.abs(goal - last.bias))
            if remaining < 1.0e-13:
                break
            z = last.copy()
            z.bias = (
                goal.copy()
                if remaining <= inc * (1 + 1.0e-10)
                else last.bias + (inc / remaining) * (goal - last.bias)
            )
            extrapolated = opt.predictor == "extrapolate" and self._extrapolate(z, last)
            if extrapolated:
                pass
            elif self.additional and prior is not None and opt.predictor != "none":
                dist = np.max(np.abs(last.bias - prior.bias))
                factor = np.max(np.abs(z.bias - last.bias)) / max(dist, 1.0e-14)
                _add(z.x, z.lo, np.clip((last.x - prior.x) * factor, -3.0, 3.0))
                z.extra += np.clip((last.extra - prior.extra) * factor, -2.0, 2.0)
            elif opt.predictor in ("tangent", "extrapolate") and not self.additional:
                self._predict(z, last)
            elif prior is not None and opt.predictor == "secant":
                dist = np.max(np.abs(last.bias - prior.bias))
                if dist > 1.0e-12:
                    delta = (last.x - prior.x) * (np.max(np.abs(z.bias - last.bias)) / dist)
                    _add(z.x, z.lo, np.clip(delta, -4.0, 4.0))
            start = perf_counter()
            try:
                info = self._newton(z, False)
            except (NotConverged, FloatingPointError) as err:
                self._log(z, "ramp", start, error=err)
                self.stats["rejected_steps"] += 1
                t.set_bias(last.bias)
                self._evaluate(last)
                if extrapolated:
                    self._previous.clear()
                    prior = None
                    continue
                inc = min(inc, remaining) * 0.5
                prior = None
                if inc < opt.min_step_V:
                    raise NotConverged(
                        f"Cannot reach {point}. Last converged {last.bias.tolist()}. {err}"
                    ) from err
                continue
            self._log(z, "bias" if np.array_equal(z.bias, goal) else "ramp", start, info)
            self.stats["internal_steps"] += 1
            prior = last
            if opt.predictor == "extrapolate":
                self._previous = (self._previous + [last.copy()])[-2:]
            self.state = z
            inc = max(
                opt.min_step_V,
                min(
                    opt.max_step_V,
                    inc
                    * (
                        1.7
                        if info["iterations"] <= 8
                        else 1.15
                        if info["iterations"] <= 15
                        else 0.65
                    ),
                ),
            )
        self._refine_balance()
        return self.state

    def _refine_balance(self):
        # An update that is small on the scale of the state can still be
        # large compared with a subthreshold terminal flux. Never loosen a
        # port tolerance or modify the measured currents to manufacture KCL.
        saved = self.options
        if not saved.refine_balance:
            return
        report = self.record()
        if report["accepted"] and (report["kcl_relative"] <= 1.0e-8 or report["kcl_A"] <= 1.0e-24):
            return
        trial = self.state.copy()
        self.options = replace(
            saved,
            atol=min(saved.atol, 1.0e-13),
            rtol=min(saved.rtol, 1.0e-13),
            max_iterations=min(8, saved.max_iterations),
        )
        self.stats["balance_retries"] = self.stats.get("balance_retries", 0) + 1
        start = perf_counter()
        try:
            try:
                info = self._newton(trial)
            except (NotConverged, FloatingPointError) as err:
                self.op.set_bias(self.state.bias)
                self._evaluate(self.state)
                self._log(trial, "balance-retry", start, error=err)
                return
            self.state = trial
            self._log(
                trial,
                "balance-retry",
                start,
                dict(**info, initial_kcl_A=report["kcl_A"], initial_gauss_C=report["gauss_C"]),
            )
        finally:
            self.options = saved

    def fields(self):
        z = self.state
        t = self.op
        return dict(
            **(self.additional.output(z) if self.additional else {}),
            phi_V=z.x[:, 0] * t.vt,
            Fn_V=-z.x[:, 1] * t.vt,
            Fp_V=z.x[:, 2] * t.vt,
            n_cm3=t.np[:, 0] * NREF * 1e-6,
            p_cm3=t.np[:, 1] * NREF * 1e-6,
            electron_A=-t.F[:, 1] * t.i0,
            hole_A=t.F[:, 2] * t.i0,
            E_edge_V_m=(z.x[t.ed[:, 0], 0] - z.x[t.ed[:, 1], 0]) * t.vt / (t.m.length * H),
        )

    def record(self):
        z = self.state
        t = self.op
        I, Qc = t.terminal(z.x)
        balance = float(abs(I.sum()))
        free = t.pin[:, 0] == -1
        qimbalance = float(
            abs(
                (t.P[:, 0] * (t.np[:, 0] - t.np[:, 1] - t.P[:, 1]) - t.fixed_charge).sum() * t.q0
                - Qc.sum()
            )
        )
        errI = balance / (float(np.abs(I).sum()) + 1.0e-300)
        accepted = bool(
            balance
            <= self.options.current_atol_A + self.options.current_rtol * float(np.abs(I).sum())
        )
        issues = []
        if not accepted:
            issues.append("DC terminal current imbalance")
        if qimbalance > self.options.charge_atol_C + self.options.charge_rtol * float(
            np.abs(Qc).sum()
        ):
            issues.append("Global Gauss law imbalance")
        if not np.isfinite(I).all() or not np.isfinite(Qc).all():
            raise NotConverged("Nonfinite terminal value")
        if not np.isfinite(t.np).all() or np.any(t.np[: t.m.s] <= 0):
            issues.append("Nonpositive semiconductor density")
        accepted = not issues

        def mapping(v):
            return {k: float(v[i]) for i, k in enumerate(t.terminals)}

        return dict(
            V=mapping(z.bias),
            I_A=mapping(I),
            Q_C=mapping(Qc),
            accepted=accepted,
            issues=issues,
            kcl_A=balance,
            kcl_relative=errI,
            gauss_C=qimbalance,
            local_gauss_C=float(np.max(np.abs(t.R[free, 0]), initial=0.0) * t.q0),
            iterations=self.history[-1].get("iterations", 0),
            residual=self.history[-1].get("residual", 0.0),
        )

    def run(self, spec=None, frequencies=None, progress=None, cancel=None):
        self.callback = progress
        self.cancel = cancel
        points = bias_points(self.device, spec)
        if self.stats.get("closure", {}).get("model"):
            from .splg import window

            for point in points:
                window(self.options.closure, point, frequencies)
        t0 = perf_counter()
        for point in points:
            self.solve_bias(point)
            rec = self.record()
            if self.options.strict and not rec["accepted"]:
                raise NotConverged(f"Quality checks at {point}: {rec['issues']}")
            self.result.points.append(rec)
            if self.options.keep_fields:
                self.result.fields.append(self.fields())
            if frequencies is not None:
                from .small_signal import admittance

                records = admittance(self, frequencies, len(self.result.points) - 1)
                for row in records:
                    mag = np.hypot(row["G_S"], row["B_S"]).max()
                    allowed = self.options.ac_atol_S + self.options.ac_rtol * mag
                    row["accepted"] = bool(
                        max(row["kcl_S"], row["gauge_S"]) <= allowed
                        and row["backward_error"] <= 1.0e-7
                    )
                    if not row["accepted"]:
                        rec["accepted"] = False
                        rec["issues"].append(
                            f"AC balance or linear residual at {row['frequency_Hz']} Hz"
                        )
                        if self.options.strict:
                            raise NotConverged(str(rec["issues"]))
                self.result.ac.extend(records)
            if self.callback:
                self.callback(dict(kind="point", index=len(self.result.points) - 1, **rec))
        self.stats["elapsed_s"] = self.stats.get("elapsed_s", 0.0) + perf_counter() - t0
        return self.result


def simulate(device, spec=None, *, frequencies=None, progress=None, cancel=None, **options):
    with Simulation(device, **options) as solver:
        return solver.run(spec, frequencies, progress, cancel)

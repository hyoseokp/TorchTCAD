"""Directional tests on the actual coupled stack. No fit labels are used."""

import math

import numpy as np
from scipy.constants import elementary_charge as q
from scipy.constants import hbar, m_e
from scipy.integrate import quad
from torchtcad import GAA3D, Simulation
from torchtcad.gaa3d.compact import Compact
from torchtcad.gaa3d.tunneling import area_sqrt, integrate, quadrature
from torchtcad.solver import State


def _ray_test():
    rng = np.random.default_rng(519701)
    errors = []
    for a, b in rng.uniform(-1.0, 3.0, (80, 2)):

        def fun(u):
            return math.sqrt(max(0.0, a + (b - a) * u))

        points = [a / (a - b)] if a * b < 0 else []
        value = quad(fun, 0, 1, points=points, epsabs=1.0e-11, epsrel=1.0e-11)[0]
        errors.append(abs(value - area_sqrt(a, b)))
    assert max(errors) < 1.0e-10
    eta = -0.75
    gap = -1.0
    vt = 0.025852

    def array(z):
        return np.array([float(z)])

    e, w = quadrature(28)
    c1 = 2.0e-9 * math.sqrt(2 * m_e * 0.4 * q) / hbar * 0.5
    c2 = 2.0e-9 * math.sqrt(2 * m_e * 0.2 * q) / hbar * 2.5

    def surf(eta, gap):
        return integrate(
            np.zeros((1, 3)),
            array(0),
            array(0),
            array(eta),
            array(gap),
            array(1),
            array(c1),
            array(c2),
            3.1,
            1.1,
            e,
            w,
            vt,
        )[0]

    check = surf(eta, gap)[0]

    def transmission(x):
        return np.exp(-c1 * math.sqrt(max(3.1 - x, 0)) - c2 * math.sqrt(max(1.1 - x, 0)))

    value = quad(
        lambda x: (
            transmission(x) * (np.logaddexp(0, eta - x / vt) - np.logaddexp(0, eta + gap - x / vt))
        ),
        0,
        3.2,
        epsabs=1.0e-35,
        epsrel=3.0e-11,
        points=[0.15, 0.5, 1.1, 3.1],
    )[0]
    assert abs(check / value - 1) < 1.0e-8
    assert surf(eta, 0.0)[0] == 0 and abs(check / surf(eta + gap, -gap)[0] + 1) < 1.0e-12
    return dict(
        segment_max_error=max(errors),
        constant_stack_relative=abs(check / value - 1),
        zero_supply=True,
        reciprocal=True,
    )


def test_field_gradients_and_detailed_balance():
    report = dict(wkb=_ray_test())
    p = GAA3D(leakage="both")
    d = p.device()
    rng = np.random.default_rng(681226)
    with Simulation(d, backend="cpu", linear="superlu", keep_fields=False, strict=True) as s:
        t = s.op
        m = s.mesh
        z = State(t.ref.copy(), np.zeros_like(t.ref), np.zeros(len(t.terminals)))
        z.bias[t.terminals.index("drain")] = 0.40
        z.bias[t.terminals.index("gate")] = 0.14
        t.set_bias(z.bias)
        t.enforce(z.x, z.lo)
        s.additional.factor = 1.0
        s.additional.prepare(z)
        plan = Compact(s)
        z.extra[:] = rng.uniform(-0.4, 0.4, len(z.extra))
        # Exercise both the field and local occupation derivatives.
        z.x[s.additional.free, :] += rng.uniform(-7.0, 7.0, (len(s.additional.free), 3))
        s._evaluate(z)
        A, r = plan.assemble(s, z)
        v = rng.normal(size=len(r))
        plan.val.fill(0.0)
        gate = s.wkb
        s.wkb = None
        s.add_local_derivatives(plan, z)
        ids = s.additional.free
        target = plan.start[ids] + 1
        direct = (A @ v)[target] / plan.scale[target]

        def rate(step):
            a = z.copy()
            plan.add(s, a, v * step)
            s._evaluate(a)
            return s.rates[ids].copy()

        step = 1.0e-5
        diff = (rate(step) - rate(-step)) / (2 * step)
        e = float(np.linalg.norm(diff - direct) / np.linalg.norm(diff))
        report.update(btbt_jvp_relative=e)
        assert np.isfinite(e) and e < 1.0e-6
        s.wkb = gate
        s._evaluate(z)
        j0 = s.current_charge.copy()
        g = gate.ids
        init = s.rates.copy()
        z1 = z.copy()
        z1.bias += 0.1403
        z1.x += np.array([1.0, -1.0, 1.0]) * 0.1403 / t.vt
        t.set_bias(z1.bias)
        s._evaluate(z1)

        def err(a, b):
            return float(np.linalg.norm(a - b) / np.linalg.norm(b))

        report["gate_common_mode"] = err(s.current_charge[:, 0], j0[:, 0])
        report["btbt_common_mode"] = err(s.rates, init)
        assert max(report["gate_common_mode"], report["btbt_common_mode"]) < 1.0e-12
        t.set_bias(z.bias)

        def supply(h):
            a = z.copy()
            a.x[:, 1] += h
            s._evaluate(a)
            return s.current_charge[:, 0].copy()

        dd = (supply(1.0e-5) - supply(-1.0e-5)) / (2e-5)
        report["gate_emitter_derivative"] = err(dd, j0[:, 1])
        assert report["gate_emitter_derivative"] < 1e-6
        s._evaluate(z)
        report["missing_gradient_axis"] = s.stats["silicon_missing_axis"]
        # A linear potential must yield the correct vector at the surface
        # and on interior Si nodes. Unit axes are volts per centimetre.
        vec = rng.normal(size=3)
        z.x[:, 0] = m.points @ vec / (1e7 * t.vt)
        s._evaluate(z)
        report["gradient_affine_rel"] = float(np.max(abs(s.field / np.linalg.norm(vec) - 1.0)))
        assert report["gradient_affine_rel"] < 1e-10
        report["rays"] = len(g)
        report["area_nm2"] = gate.area.sum()
    assert report["missing_gradient_axis"] == 0

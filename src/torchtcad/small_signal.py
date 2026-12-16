"""Multi-terminal small-signal analysis with an exp(+j omega t) phasor."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def drive(t):
    count = len(t.bias)
    bc = np.zeros((t.m.n, 3, count))
    for j, sign in enumerate([1.0, -1.0, 1.0]):
        ids = np.flatnonzero(t.pin[:, j] >= 0)
        bc[ids, j, t.pin[ids, j]] = sign / t.vt
    inj = np.zeros_like(bc)
    for k, ids, cap, off in t.gate:
        inj[ids, 0, k] += cap / t.vt
    return bc.reshape(-1, count), inj.reshape(-1, count)


def storage(t):
    a = 3 * np.arange(t.m.s)
    v = t.P[: t.m.s, 0]
    n, p = t.np[: t.m.s].T * v * t.t0
    shape = (3 * t.m.n, 3 * t.m.n)
    return coo_matrix(
        (
            np.concatenate((n, n, -p, p)),
            (np.concatenate((a + 1, a + 1, a + 2, a + 2)), np.concatenate((a, a + 1, a, a + 2))),
        ),
        shape=shape,
    ).tocsr()


def _action(t, U, omega, extra=None):
    """Cancellation-resistant Jacobian action for iterative refinement and ports."""
    count = U.shape[1]
    X = U.reshape(-1, 3, count)
    u, a, b = X.transpose(1, 0, 2)
    vol, dop, un0, up0, tn, tp, augn, augp, rad, gen, srh, k, c, kn, kp, nc, pc = t.P.T
    n, p = t.np.T
    wn, wp = (np.zeros_like(u), np.zeros_like(u)) if extra is None else extra
    dn = n[:, None] * (u + a + wn)
    dp = p[:, None] * (b - u + wp)
    hi = np.exp(0.5 * (un0 + up0))
    inv = srh / (tp * (n + hi) + tn * (p + hi))
    ex = n * p - hi * hi
    dR = (
        (n * p * (inv + augn * n + augp * p + rad))[:, None] * (a + b)
        + (ex * (augn - tp * inv**2))[:, None] * dn
        + (ex * (augp - tn * inv**2))[:, None] * dp
    )
    dR += (ex * (inv + augn * n + augp * p + rad - 0.5 * hi * (tp + tn) * inv**2))[:, None] * (wn + wp)
    r = np.zeros_like(X)
    r[:, 0] = vol[:, None] * (dn - dp) + k[:, None] * u
    r[:, 1] = vol[:, None] * dR + kn[:, None] * dn
    r[:, 2] = vol[:, None] * dR + kp[:, None] * dp
    if omega:
        r[:, 1] += 1j * omega * t.t0 * vol[:, None] * dn
        r[:, 2] += 1j * omega * t.t0 * vol[:, None] * dp
    i, j = t.ed.T
    diff = u[j] - u[i]
    edge = np.empty((len(i), 3, count), dtype=X.dtype)
    edge[:, 0] = -t.E[:, 0, None] * diff
    for q, v, sg, w in [(1, a, 1.0, wn), (2, b, -1.0, wp)]:
        # J_u,i+J_u,j = sign*F. The two log activity partials sum to F.
        dd = t.blocks[t.off[:, 0], q]
        edge[:, q] = (
            dd[:, 0, None] * (diff + sg * (w[j] - w[i]))
            + dd[:, q, None] * (v[j] - v[i])
            + t.F[:, q, None] * (sg * u[i] + v[i] + w[i])
        )
    np.add.at(r, i, edge)
    np.add.at(r, j, -edge)
    return r.reshape(-1, count)


def admittance(sim, frequencies, index=0, fields=False):
    """Return uncorrected terminal derivatives and their charge-balance checks."""
    t = sim.op
    if sim.state is None:
        raise ValueError("Solve the DC point before linearisation")
    if sim.stats.get("closure", {}).get("model"):
        from .splg import window

        window(sim.options.closure, dict(zip(t.terminals, sim.state.bias)), frequencies)
    t.set_bias(sim.state.bias)
    sim._evaluate(sim.state)
    free = t.free
    count = len(t.bias)
    bc, inj = drive(t)
    J = t.matrix()
    mass = storage(t)
    aux = sim.additional
    if aux:
        import scipy.sparse as sp

        _, J, extra_mass = aux.matrices(sim.state, J, storage=True)
        mass = sp.bmat(
            [
                [mass, extra_mass],
                [
                    None,
                    aux.dynamic_mass()
                    if hasattr(aux, "dynamic_mass")
                    else sp.csr_matrix((aux.nvar, aux.nvar)),
                ],
            ],
            format="csr",
        )
        zero = np.zeros((aux.nvar, count))
        bc = np.vstack([bc, zero])
        inj = np.vstack([inj, zero])
        free = aux.indices(t)
    from .quantum import DensityGradient

    def action(U, omega):
        if not aux:
            return _action(t, U, omega)
        end = t.m.n * 3
        quantum = np.zeros((2, t.m.n, count), dtype=U.dtype)
        quantum[:, aux.free] = U[end:].reshape(2, aux.size, count)
        return np.vstack([_action(t, U[:end], omega, quantum), J[end:] @ U])

    exact = not t.hooks and (not aux or isinstance(aux, DensityGradient))
    freqs = np.atleast_1d(np.asarray(frequencies, float))
    if freqs.ndim != 1 or not len(freqs) or not np.isfinite(freqs).all() or np.any(freqs < 0):
        raise ValueError("Frequencies must be a list of nonnegative numbers in Hz")
    result = []
    for f in freqs:
        omega = 2 * np.pi * f
        H = J + 1j * omega * mass if f > 0 else J
        rhs = (inj - H @ bc)[free]
        A = H[free, :][:, free].tocsr()
        u = bc.astype(H.dtype)
        backward_error = 0.0
        if len(free):
            scale = 1.0 / np.maximum.reduceat(abs(A.data), A.indptr[:-1])
            A.data *= np.repeat(scale, np.diff(A.indptr))
            B = rhs * scale[:, None]
            if sim.linear == "cudss":
                A.sum_duplicates()
                A.sort_indices()
                factors = sim._cuda.factor("ac", A, count)
                X = factors.solve(A, B)
                refine = factors.backsolve
            else:
                factors = splu(A.tocsc())
                X = factors.solve(B)
                refine = factors.solve
            if exact:
                for _ in range(2):
                    u[free] = X
                    err = (inj - action(u, omega))[free] * scale[:, None]
                    X += refine(err)
            backward_error = float(np.max(abs(A @ X - B)) / (np.max(abs(B)) + np.max(abs(X)) + 1e-300))
            u[free] = X
        # Packed in physical units per volt at each driven terminal.
        end = 3 * t.m.n
        lin = ((action(u, 0) if exact else J @ u) - inj)[:end].reshape(-1, 3, count)
        dx = u[:end].reshape(-1, 3, count)
        dQ = np.zeros((count, count), dtype=H.dtype)
        dI = np.zeros_like(dQ)
        for k, ids, cap, vref in t.gate:
            dQ[k, k] += cap.sum() / t.vt
            dQ[k] -= cap @ dx[ids, 0]
        for k in range(count):
            fixed = t.pin[:, 0] == k
            bc_ohm = t.pin[:, 1] == k
            dQ[k] += lin[fixed, 0].sum(0)
            dI[k] += (lin[bc_ohm, 2] - lin[bc_ohm, 1]).sum(0)
            sch = fixed & ~bc_ohm
            if sch.any():
                dI[k] += (t.P[sch, 13] * t.np[sch, 0]) @ (dx[sch, 0] + dx[sch, 1])
                dI[k] -= (t.P[sch, 14] * t.np[sch, 1]) @ (-dx[sch, 0] + dx[sch, 2])
        for term, (ids, _, jac) in t.exchange.items():
            dI[term] += np.einsum("ij,ijk->k", jac, dx[ids])
        dQ *= t.q0
        dI *= t.i0
        # At a driven ohmic contact the two large quasi-Fermi coefficients
        # nearly cancel. Recover the diagonal using common-mode invariance:
        # drive all other electrodes by -1 V with the observed contact grounded.
        # Never enforce column KCL; retain the independently computed raw result.
        direct = dI + 1j * omega * dQ
        ix = np.diag_indices(count)
        dI[ix] = 0.0
        dI[ix] = -dI.sum(axis=1)
        y = dI + 1j * omega * dQ
        if not np.isfinite(y).all():
            raise ArithmeticError("Nonfinite AC solution")
        den = max(float(abs(y).max()), 1e-30)
        row = dict(
            point=index,
            frequency_Hz=float(f),
            terminals=list(t.terminals),
            G_S=y.real.tolist(),
            B_S=y.imag.tolist(),
            C_F=(y.imag / omega).tolist() if omega else None,
            dQ_dV_F=dQ.real.tolist(),
            dQ_dV_imag_F=dQ.imag.tolist(),
            kcl_S=float(abs(y.sum(0)).max()),
            gauge_S=float(abs(y.sum(1)).max()),
            backward_error=backward_error,
            relative_kcl=float(abs(y.sum(0)).max() / den),
            relative_gauge=float(abs(y.sum(1)).max() / den),
            backend="cuda-cudss" if sim.linear == "cudss" else "cpu-superlu",
            phasor="exp(+j omega t)",
            direct_kcl_S=float(abs(direct.sum(0)).max()),
            direct_gauge_S=float(abs(direct.sum(1)).max()),
            direct_G_S=direct.real.tolist(),
            conductive_diagonal="grounded output via common-mode invariance",
        )
        if fields:
            row["state_response"] = dx
        result.append(row)
    return result

"""Schur decomposition of a coupled Newton system, locally or over trusted stdio.

The coordinator assembles the global CSR system and solves the separator.
Workers only receive numerical submatrices, never executable models. Individual
rank factors stay resident until back substitution. No listening port is opened.
"""

from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

PROTOCOL = "tt-schur/1"


def send(stream, cmd, payload):
    description = []
    items = []
    for key, x in payload.items():
        array = np.ascontiguousarray(x)
        if array.dtype not in (np.float64, np.int32, np.complex128, np.uint8):
            raise ValueError("Unsupported wire dtype")
        description.append((key, array.dtype.str, array.shape))
        items.append(array)
    header = json.dumps([PROTOCOL, cmd, description]).encode("utf8")
    stream.write(struct.pack("!I", len(header)) + header)
    for x in items:
        if x.size:
            stream.write(x.tobytes())
    stream.flush()
    return len(header) + 4 + sum(a.nbytes for a in items)


def exact(stream, length):
    buf = bytearray()
    while len(buf) < length:
        part = stream.read(length - len(buf))
        if not part:
            raise EOFError("Schur worker stream closed")
        buf += part
    return bytes(buf)


def recv(stream, limit=2**31):
    size = struct.unpack("!I", exact(stream, 4))[0]
    if not 1 <= size <= 65536:
        raise ValueError("Bad worker header")
    sig, cmd, spec = json.loads(exact(stream, size))
    if sig != PROTOCOL:
        raise ValueError("Incompatible worker protocol")
    data = {}
    total = size + 4
    for name, dtype, shape in spec:
        if (
            dtype not in ("<i4", "<f8", "<c16", "|u1")
            or not 1 <= len(shape) <= 2
            or any(type(i) != int or i < 0 for i in shape)
        ):
            raise ValueError("Bad array specification")
        import math

        length = math.prod(shape) * np.dtype(dtype).itemsize
        total += length
        if total > limit:
            raise ValueError("Worker message exceeds configured limit")
        data[name] = np.frombuffer(exact(stream, length), dtype).reshape(shape).copy()
    return cmd, data, total


def _csr(d, prefix, a):
    a = a.tocsr()
    a.sum_duplicates()
    a.sort_indices()
    d.update(
        {
            prefix + "p": a.indptr.astype(np.int32),
            prefix + "i": a.indices.astype(np.int32),
            prefix + "v": a.data,
            prefix + "s": np.asarray(a.shape, np.int32),
        }
    )


def _unpack(d, p):
    a = sp.csr_matrix((d[p + "v"], d[p + "i"], d[p + "p"]), shape=tuple(d[p + "s"]))
    a.check_format(full_check=True)
    return a


class Subdomain:
    def __init__(self, backend="cpu", block=32):
        if backend not in ("cpu", "cuda"):
            raise ValueError("Rank backend must be cpu or cuda")
        self.backend = backend
        self.block = int(block)
        if not 1 <= self.block <= 256:
            raise ValueError("Bad block size")
        self.active = None
        from .results import core_hash

        self.meta = dict(backend=backend, protocol=PROTOCOL, source_sha256=core_hash())
        if backend == "cuda":
            from .cuda_driver import info
            from .sparse_gpu import library

            self.meta.update(info(), cudss=library().version)

    def factor(self, m):
        a = _unpack(m, "a")
        self.c = _unpack(m, "c")
        self.b = m["b"]
        e = _unpack(m, "e")
        n = a.shape[0]
        nb = self.c.shape[1]
        if a.shape != (n, n) or self.b.shape[0] != n or self.c.shape[0] != n or e.shape != (nb, n):
            raise ValueError("Bad Schur block sizes")
        if nb * nb * a.dtype.itemsize > 512 * 1024**2:
            raise MemoryError("Interface exceeds 512 MiB budget")
        k = min(self.block, max(nb + 1, 1))
        if self.backend == "cuda":
            from .sparse_gpu import Direct

            if self.active is not None and not self.active.matches(a, k):
                self.active.close()
                self.active = None
            if self.active is None:
                self.active = Direct(a, k)
            self.pad = np.zeros((n, k), dtype=a.dtype)
            init = True

            def solve(b):
                nonlocal init
                self.pad[:, : b.shape[1]] = b
                x = self.active.solve(a, self.pad) if init else self.active.backsolve(self.pad)
                init = False
                return x[:, : b.shape[1]]

            self.solve = solve
        else:
            self.active = sla.splu(a.tocsc())
            self.solve = self.active.solve
        # Limit the dense workspace to a block of interface columns.
        source = self.b.reshape(-1, 1)
        U = np.empty((nb, nb + 1), dtype=a.dtype)
        for j in range(0, nb + 1, k):
            end = min(j + k, nb + 1)
            if j == 0:
                rhs = np.column_stack([source, self.c[:, : end - 1].toarray()])
            else:
                rhs = self.c[:, j - 1 : end - 1].toarray()
            U[:, j:end] = e @ self.solve(rhs)
        return dict(reduced=U)

    def back(self, m):
        rhs = self.b - self.c @ m["interface"]
        return dict(x=self.solve(rhs.reshape(-1, 1)).reshape(-1))

    def request(self, cmd, inputs):
        if cmd == "sweep":
            from .farm import solve_payload

            return solve_payload(self.backend, inputs)
        if cmd == "factor":
            return self.factor(inputs)
        if cmd == "back":
            return self.back(inputs)
        raise ValueError("Unknown numerical command")

    def close(self):
        if self.active is not None and self.backend == "cuda":
            self.active.close()
        self.active = None
        self.solve = None


def worker(backend="cpu", block=32):
    """Trusted stdio only. Use SSH or the local worker launcher."""
    w = Subdomain(backend, block)
    try:
        send(sys.stdout.buffer, json.dumps(w.meta), {})
        while True:
            try:
                cmd, values, _ = recv(sys.stdin.buffer)
            except EOFError:
                break
            if cmd == "quit":
                break
            try:
                send(sys.stdout.buffer, "ok", w.request(cmd, values))
            except Exception as error:
                send(sys.stdout.buffer, type(error).__name__ + ": " + str(error)[:500], {})
    finally:
        w.close()


class StreamRank:
    """Adapter for a caller-owned, authenticated binary connection."""

    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer
        desc, _, size = recv(reader)
        self.meta = json.loads(desc)
        self.sent = 0
        self.received = size

    def request(self, cmd, arrays):
        self.sent += send(self.writer, cmd, arrays)
        msg, out, size = recv(self.reader)
        self.received += size
        if msg != "ok":
            raise RuntimeError("Numerical worker: " + msg)
        return out

    def close(self):
        try:
            send(self.writer, "quit", {})
        except (EOFError, BrokenPipeError, OSError):
            pass
        self.writer.close()


class ChildRank(StreamRank):
    def __init__(self, value):
        match = re.fullmatch(
            r"(?:(?P<host>[A-Za-z0-9][A-Za-z0-9_-]*)/)?(?P<backend>cpu|cuda)(?::(?P<index>[0-9]+))?",
            value,
        )
        if not match:
            raise ValueError("Use cpu, cuda:0 or SSH-alias/cuda:0")
        cmd = ["--backend", match["backend"]]
        if match["index"]:
            cmd += ["--device", match["index"]]
        if match["host"]:
            args = [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                match["host"],
                "torchtcad",
                "rank",
                *cmd,
            ]
        else:
            args = [sys.executable, "-m", "torchtcad", "rank", *cmd]
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            super().__init__(self.proc.stdout, self.proc.stdin)
        except Exception:
            self.proc.terminate()
            self.proc.wait()
            raise

    def close(self):
        try:
            super().close()
        finally:
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait()
            self.proc.stdout.close()


def split(A, coords, count, axis):
    levels = np.unique(coords[:, axis])
    if len(levels) < 2 * count - 1:
        raise ValueError("Not enough planes on partition axis")
    cuts = levels[np.array([len(levels) * k // count for k in range(1, count)])]
    owner = np.searchsorted(cuts, coords[:, axis], side="right")
    rows = np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
    cols = A.indices
    cross = owner[rows] != owner[cols]
    s = np.unique(np.where(owner[rows[cross]] < owner[cols[cross]], rows[cross], cols[cross]))
    owner[s] = -1
    groups = [np.flatnonzero(owner == k) for k in range(count)]
    if any(not len(g) for g in groups):
        raise ValueError("Empty partition. Change split axis or number of ranks")
    return s, groups


class Schur:
    def __init__(self, t, ranks, axis=0, budget_mb=512):
        self.t = t
        self.axis = int(axis)
        if not 0 <= self.axis < t.m.dim:
            raise ValueError("Invalid partition axis")
        if len(ranks) < 2:
            raise ValueError("Need two or more ranks")
        self.ranks = []
        self.pool = ThreadPoolExecutor(max_workers=len(ranks))
        self.budget = budget_mb * 2**20
        try:
            for r in ranks:
                self.ranks.append(ChildRank(r) if isinstance(r, str) else r)
        except Exception:
            self.close()
            raise
        self.report = dict(
            ranks=[w.meta for w in self.ranks],
            axis=self.axis,
            max_boundary=0,
            max_interior=0,
            solves=0,
            max_backward_error=0.0,
            interface_s=0.0,
            seconds=0.0,
        )

    def solve(self, A, b, poisson=False):
        start = perf_counter()
        idx = self.t.poisson if poisson else self.t.free // 3
        if A.shape[0] != len(idx):
            raise ValueError("Schur path covers classical DD and Poisson systems")
        s, sets = split(A, self.t.m.points[idx], len(self.ranks), self.axis)
        if (len(s) ** 2) * A.dtype.itemsize > self.budget:
            raise MemoryError("Interface matrix exceeds configured budget")
        S = A[s, :][:, s].toarray()
        rhs = b[s].copy()
        jobs = []
        for rank, g in zip(self.ranks, sets):
            C = A[g, :][:, s]
            E = A[s, :][:, g]
            active = np.union1d(C.indices, E.tocsc().indices)
            d = dict(b=b[g])
            _csr(d, "a", A[g, :][:, g])
            _csr(d, "c", C[:, active])
            _csr(d, "e", E[active, :])
            jobs.append((active, self.pool.submit(rank.request, "factor", d)))
        for active, fn in jobs:
            red = fn.result()["reduced"]
            S[np.ix_(active, active)] -= red[:, 1:]
            rhs[active] -= red[:, 0]
        x = np.empty_like(b)
        tick = perf_counter()
        x[s] = np.linalg.solve(S, rhs) if len(s) else rhs
        self.report["interface_s"] += perf_counter() - tick
        jobs = [
            self.pool.submit(rank.request, "back", dict(interface=x[s[active]]))
            for rank, (active, _) in zip(self.ranks, jobs)
        ]
        for fn, g in zip(jobs, sets):
            x[g] = fn.result()["x"]
        error = float(np.max(abs(A @ x - b)) / (np.max(abs(A) @ abs(x) + abs(b)) + 1.0e-300))
        if not np.isfinite(error) or error > 1.0e-7:
            raise ArithmeticError(f"Schur linear residual {error:.2e}")
        r = self.report
        r.update(
            solves=r["solves"] + 1,
            max_boundary=max(len(s), r["max_boundary"]),
            max_interior=max(max(map(len, sets)), r["max_interior"]),
            max_backward_error=max(error, r["max_backward_error"]),
            bytes_sent=sum(getattr(c, "sent", 0) for c in self.ranks),
            bytes_received=sum(getattr(c, "received", 0) for c in self.ranks),
            seconds=r["seconds"] + perf_counter() - start,
        )
        return x

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        for r in self.ranks:
            r.close()

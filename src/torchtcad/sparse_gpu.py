"""Direct cuDSS sparse linear solves. CUDA 12 and cuDSS 0.7 runtime ABI."""

from __future__ import annotations

import ctypes as C
import functools
import os
import sys
from pathlib import Path

import numpy as np

from . import cuda_driver as drv

P = C.c_void_p
I = C.c_int
L = C.c_int64
Z = C.c_size_t


def ok(code):
    if code:
        why = {
            1: "not initialized",
            2: "allocation failed",
            3: "invalid value",
            4: "not supported",
            5: "execution failed",
            6: "internal error",
        }
        raise RuntimeError(
            f"cuDSS {why.get(code, code)}. Check GPU memory, driver, and supported cuDSS ABI."
        )


@functools.lru_cache(None)
def library():
    drv.init()
    win = os.name == "nt"
    dirs = [
        Path(p) / "nvidia" / part / ("bin" if win else "lib")
        for p in sys.path
        if p
        for part in ("cu12", "cudss", "cublas", "cuda_runtime", "cusparse", "nvjitlink")
    ]
    if os.getenv("CUDA_PATH"):
        dirs.append(Path(os.environ["CUDA_PATH"]) / "bin")
    dso = C.WinDLL if win else C.CDLL
    if win:
        handles = [os.add_dll_directory(str(x.resolve())) for x in dirs if x.is_dir()]
        pattern = "cudss64_0.dll"
    else:
        handles = []
        pattern = "libcudss.so.0"
        for name in ("libcublasLt.so.12", "libcublas.so.12", "libcudart.so.12"):
            for d in dirs:
                if (d / name).is_file():
                    handles.append(C.CDLL(str(d / name), mode=C.RTLD_GLOBAL))
                    break
    target = os.environ.get("CUDSS_LIBRARY") or next(
        (str(d / pattern) for d in dirs if (d / pattern).is_file()), pattern
    )
    try:
        lib = dso(target)
    except OSError as e:
        raise RuntimeError("cuDSS unavailable. Install the cuda12 extra, or use CPU. " + str(e)) from e
    lib._loaders = handles
    signature = {
        "cudssGetProperty": [I, P],
        "cudssCreate": [P],
        "cudssConfigCreate": [P],
        "cudssDataCreate": [P, P],
        "cudssMatrixCreateCsr": [P, L, L, L, P, P, P, P, I, I, I, I, I],
        "cudssMatrixCreateDn": [P, L, L, L, P, I, I],
        "cudssExecute": [P, I, P, P, P, P, P],
        "cudssDataGet": [P, P, I, P, Z, P],
        "cudssMatrixDestroy": [P],
        "cudssDataDestroy": [P, P],
        "cudssConfigDestroy": [P],
        "cudssDestroy": [P],
    }
    for name, args in signature.items():
        fun = getattr(lib, name)
        fun.argtypes = args
        fun.restype = I
    ver = []
    for i in range(3):
        v = I()
        ok(lib.cudssGetProperty(i, C.byref(v)))
        ver.append(v.value)
    if ver[:2] != [0, 7]:
        raise RuntimeError(f"cuDSS {ver} detected. This adapter requires 0.7.x.")
    lib.version = ".".join(map(str, ver))
    return lib


class Buffer:
    def __init__(self, x, upload=True):
        drv.init()
        if not x.flags.c_contiguous:
            raise ValueError("CUDA requires contiguous arrays")
        self.addr = P()
        self.size = x.nbytes
        drv.check(drv.cu.cuMemAlloc_v2(C.byref(self.addr), Z(max(8, x.nbytes))))
        if upload:
            self.upload(x)

    def validate(self, x):
        if x.nbytes != self.size or not x.flags.c_contiguous:
            raise ValueError("Device array layout mismatch")

    def upload(self, x):
        self.validate(x)
        if self.size:
            drv.check(drv.cu.cuMemcpyHtoD_v2(self.addr, P(x.ctypes.data), Z(self.size)))

    def read(self, x):
        self.validate(x)
        if self.size:
            drv.check(drv.cu.cuMemcpyDtoH_v2(P(x.ctypes.data), self.addr, Z(self.size)))

    def close(self):
        if self.addr:
            drv.check(drv.cu.cuMemFree_v2(self.addr))
            self.addr = P()


class Direct:
    """An analysis, sparse matrix and numeric workspace retained across Newton steps."""

    def __init__(self, A, nrhs=1):
        self.lib = lib = library()
        self.handles = [P() for _ in range(6)]
        self.handle, self.config, self.data, self.A, self.X, self.B = self.handles
        self.memory = []
        self.analysed = False
        self.count = 0
        self.n = A.shape[0]
        self.nrhs = nrhs
        self.dtype = np.dtype(np.complex128 if np.iscomplexobj(A.data) else np.float64)
        self.vt = 5 if self.dtype.kind == "c" else 1
        self.ptr = np.ascontiguousarray(A.indptr, np.int32)
        self.idx = np.ascontiguousarray(A.indices, np.int32)
        if not A.has_sorted_indices or not A.has_canonical_format:
            raise ValueError("Need canonical CSR")
        self.x = np.empty((nrhs, self.n), dtype=self.dtype)
        try:
            ok(lib.cudssCreate(C.byref(self.handle)))
            ok(lib.cudssConfigCreate(C.byref(self.config)))
            ok(lib.cudssDataCreate(self.handle, C.byref(self.data)))
            for obj, copy in [
                (self.ptr, True),
                (self.idx, True),
                (A.data, False),
                (self.x, False),
                (self.x, False),
            ]:
                self.memory.append(Buffer(obj, copy))
            row, col, self.values, self.solution, self.rhs = self.memory
            n = self.n
            ok(
                lib.cudssMatrixCreateCsr(
                    C.byref(self.A),
                    n,
                    n,
                    A.nnz,
                    row.addr,
                    None,
                    col.addr,
                    self.values.addr,
                    10,
                    self.vt,
                    0,
                    0,
                    0,
                )
            )
            for handle, obj in [(self.X, self.solution), (self.B, self.rhs)]:
                ok(lib.cudssMatrixCreateDn(C.byref(handle), n, nrhs, n, obj.addr, self.vt, 0))
        except Exception:
            self.close()
            raise

    def phase(self, phase):
        ok(self.lib.cudssExecute(self.handle, phase, self.config, self.data, self.A, self.X, self.B))

    def execute(self):
        if not self.analysed:
            self.phase(3)
            self.analysed = True
        self.phase(4)
        self.phase(1008)
        self.count += 1

    def matches(self, A, nrhs=1):
        return (
            self.nrhs == nrhs
            and np.array_equal(A.indptr, self.ptr)
            and np.array_equal(A.indices, self.idx)
            and A.data.dtype == self.dtype
        )

    def solve(self, A, b):
        self.values.upload(np.ascontiguousarray(A.data, dtype=self.dtype))
        self.rhs.upload(np.ascontiguousarray(b.T, dtype=self.dtype))
        self.execute()
        self.solution.read(self.x)
        self.validate()
        return self.x.reshape(-1).copy() if b.ndim == 1 else self.x.T.copy()

    def backsolve(self, b):
        if not self.analysed:
            raise RuntimeError("No factorization")
        self.rhs.upload(np.ascontiguousarray(b.T, dtype=self.dtype))
        self.phase(1008)
        self.solution.read(self.x)
        self.validate()
        return self.x.reshape(-1).copy() if b.ndim == 1 else self.x.T.copy()

    def validate(self):
        v = I()
        written = Z()
        ok(self.lib.cudssDataGet(self.handle, self.data, 0, C.byref(v), C.sizeof(v), C.byref(written)))
        if v.value:
            raise ArithmeticError(f"cuDSS factorization info {v.value}")

    def close(self):
        lib = self.lib
        for m in (self.X, self.B, self.A):
            if m:
                lib.cudssMatrixDestroy(m)
                m.value = None
        if self.data:
            lib.cudssDataDestroy(self.handle, self.data)
            self.data.value = None
        if self.config:
            lib.cudssConfigDestroy(self.config)
            self.config.value = None
        if self.handle:
            lib.cudssDestroy(self.handle)
            self.handle.value = None
        for b in self.memory:
            b.close()
        self.memory = []

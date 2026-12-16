"""Use the NVIDIA driver API and NVRTC, independent of CuPy and PyTorch.
A single context is created per process. Optional NVRTC_LIBRARY points to an NVRTC DLL / so.
"""

import ctypes as C
import functools
import os
import pathlib as pl
import sys

import numpy as np

P = C.c_void_p
I = C.c_int
Z = C.c_size_t


def init():
    global cu, nv, _ctx
    if "_ctx" in globals():
        check(cu.cuCtxSetCurrent(_ctx))
        return
    windows = os.name == "nt"
    cu = C.WinDLL("nvcuda.dll") if windows else C.CDLL("libcuda.so.1")
    paths = []
    if os.getenv("NVRTC_LIBRARY"):
        paths += [pl.Path(os.environ["NVRTC_LIBRARY"])]
    if windows:
        cuda_env = os.getenv("CUDA_PATH", "")
        for d in (
            [pl.Path(k) / "nvidia" / "cuda_nvrtc" / "bin" for k in sys.path if k]
            + ([pl.Path(cuda_env) / "bin", pl.Path(cuda_env) / "bin" / "x64"] if cuda_env else [])
            + [pl.Path(k) / "torch" / "lib" for k in sys.path]
            + [pl.Path(k) / "nvidia" / "cuda_nvrtc" / "bin" for k in sys.path]
        ):
            paths.extend(v for v in d.glob("nvrtc64_*.dll") if ".alt." not in str(v))
        paths.extend(
            pl.Path(os.getenv("ProgramFiles", "C:/Program Files")).glob(
                "NVIDIA GPU Computing Toolkit/CUDA/v*/bin/nvrtc64_*.dll"
            )
        )
        if not paths:
            raise RuntimeError("NVRTC_LIBRARY is required")
        so = paths[0].resolve()
        for bt in so.parent.glob("nvrtc-builtins64_*.dll"):
            C.WinDLL(str(bt))
        nv = C.WinDLL(str(so))
    else:
        for k in sys.path:
            if k:
                paths.extend((pl.Path(k) / "nvidia" / "cuda_nvrtc" / "lib").glob("libnvrtc.so*"))
        nv = C.CDLL(str(paths[0]) if paths else "libnvrtc.so")
    check(cu.cuInit(0))
    ctx = P()
    check(cu.cuDevicePrimaryCtxRetain(C.byref(ctx), 0))
    check(cu.cuCtxSetCurrent(ctx))
    _ctx = ctx


def check(rc):
    if rc:
        err = C.c_char_p()
        cu.cuGetErrorString(rc, C.byref(err))
        raise RuntimeError((rc, err.value))


def info():
    init()
    name = C.create_string_buffer(256)
    check(cu.cuDeviceGetName(name, 256, 0))
    a, b = I(), I()
    nv.nvrtcVersion(C.byref(a), C.byref(b))
    major, minor = I(), I()
    check(cu.cuDeviceGetAttribute(C.byref(major), 75, 0))
    check(cu.cuDeviceGetAttribute(C.byref(minor), 76, 0))
    return dict(gpu=name.value.decode(), arch=10 * major.value + minor.value, nvrtc=[a.value, b.value])


@functools.lru_cache(None)
def kernel(code):
    init()
    prog = P()
    if nv.nvrtcCreateProgram(C.byref(prog), code.encode(), b"mos.cu", 0, None, None):
        raise RuntimeError("nvrtcCreateProgram")
    details = info()
    arch = min(details["arch"], 86 if details["nvrtc"][0] == 11 and details["nvrtc"][1] < 8 else 120)
    args = (C.c_char_p * 2)(b"--std=c++14", ("--gpu-architecture=compute_" + str(arch)).encode())
    ret = nv.nvrtcCompileProgram(prog, len(args), args)
    if ret:
        size = Z()
        nv.nvrtcGetProgramLogSize(prog, C.byref(size))
        buf = C.create_string_buffer(size.value)
        nv.nvrtcGetProgramLog(prog, buf)
        raise RuntimeError(buf.value.decode("utf-8", "replace"))
    size = Z()
    if nv.nvrtcGetPTXSize(prog, C.byref(size)):
        raise RuntimeError("PTX size")
    ptx = C.create_string_buffer(size.value)
    if nv.nvrtcGetPTX(prog, ptx):
        raise RuntimeError("PTX")
    nv.nvrtcDestroyProgram(C.byref(prog))
    mod, fun = P(), P()
    check(cu.cuModuleLoadData(C.byref(mod), ptx))
    check(cu.cuModuleGetFunction(C.byref(fun), mod, b"solve"))
    regs = I()
    check(cu.cuFuncGetAttribute(C.byref(regs), 4, fun))
    return fun, regs.value


def sync():
    check(cu.cuCtxSynchronize())


class Run:
    """Allocate once. Timed calls can include all inputs and the complete result transfer."""

    def __init__(self, code, blocks, threads, arrays):
        self.fun, self.registers = kernel(code)
        self.blocks = blocks
        self.threads = threads
        self.host = arrays
        self.device = []
        for v in arrays:
            assert v.dtype == np.float64 and v.flags.c_contiguous
            ptr = P()
            check(cu.cuMemAlloc_v2(C.byref(ptr), Z(max(8, v.nbytes))))
            self.device.append(ptr)
        self.args = (P * len(arrays))(*[C.addressof(x) for x in self.device])

    def upload(self):
        for v, ptr in zip(self.host[:-1], self.device):
            if v.nbytes:
                check(cu.cuMemcpyHtoD_v2(ptr, P(v.ctypes.data), Z(v.nbytes)))

    def launch(self):
        check(
            cu.cuLaunchKernel(self.fun, self.blocks, 1, 1, self.threads, 1, 1, 0, None, self.args, None)
        )

    def read(self):
        v = self.host[-1]
        check(cu.cuMemcpyDtoH_v2(P(v.ctypes.data), self.device[-1], Z(v.nbytes)))
        return v

    def __call__(self):
        self.upload()
        self.launch()
        return self.read()

    def close(self):
        for ptr in self.device:
            check(cu.cuMemFree_v2(ptr))
        self.device = []

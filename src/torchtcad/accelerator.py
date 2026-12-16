"""CUDA finite volumes. One edge flux, opposite divergence signs, analytic Jacobian."""

from __future__ import annotations

import ctypes as C

import numpy as np

from . import cuda_driver as drv
from .sparse_gpu import Buffer, Direct, I, P, library

EDGE = r"""
__device__ __forceinline__ void shape(double x, double &B,double &z){
 if(fabs(x)<.003){
  double t=x*x;
  B=1.+.5*x+t*(1./12.-t/720.+t*t/30240.);
  z=.5-x*(1./12.-t/720.+t*t/30240.);return;
 }
 if(x>0){double e=exp(-x);B=x/(1.-e);z=1./x-e/(1.-e);}
 else{double e=exp(x);B=-x*e/(1.-e);z=1./x+1./(1.-e);}
}
extern "C" __global__ void solve(int m, const double* x,const double* lo,const double* P,const double* E,
 const int* ends,const int* offsets,double* J,double* flux){
 const int e=blockIdx.x*blockDim.x+threadIdx.x;
 if(e>=m)return;
 int i=ends[2*e],j=ends[2*e+1];
 double *oi=J+9*offsets[2*e], *oj=J+9*offsets[2*e+1];
 #pragma unroll
 for(int l=0;l<9;l++){oi[l]=oj[l]=0.;}
 double k=E[e*5];
 flux[3*e]=k*((x[3*i]-x[3*j])+(lo[3*i]-lo[3*j]));
 oi[0]=oj[0]=-k;
 #pragma unroll
 for(int q=1;q<=2;q++){
    double pref=E[5*e+q];
    if(pref==0.){flux[3*e+q]=0.; continue;}
    double sat=E[5*e+q+2], sign=q==1?1.:-1.;
    double ui=sign*x[3*i]+P[17*i+q+1], uj=sign*x[3*j]+P[17*j+q+1];
    double ai=x[3*i+q],aj=x[3*j+q];
    double d=(ai-aj)+(lo[3*i+q]-lo[3*j+q]);
    double B,z;shape(uj-ui,B,z);
    double force=sat<0?ui-uj:d;
    double arg=sat*force;
    double den=1.+arg*arg;
    double base=pref/sqrt(den);
    double f,g,h;
    if(d>=0.){g=base*exp(ui+ai)*B; h=g*exp(-d); f=-g*expm1(-d);}
    else{h=base*exp(ui+aj)*B; g=h*exp(d); f=h*expm1(d);}
    double slope=-f*sat*arg/den;
    double field=sat<0?slope:0.,activity=sat<0?0.:slope;
    flux[3*e+q]=f;
    oi[3*q]=sign*(f*z-field);
    oj[3*q]=-sign*(f*(1.-z)+field);
    oi[4*q]=-h-activity;
    oj[4*q]=-g-activity;
 }
}
"""

NODE = r"""
extern "C" __global__ void solve(int n,const double* x,const double* lo,const double* P,
 const int *ptr,const int *diag,const int *rev,const int *signed_edge,
 double *J,const double* flux,double* R,double* state){
 const int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 double u=x[i*3],a=x[i*3+1],b=x[i*3+2];
 const double* par=P+17*i;
 double v=par[0];
 double ne=v>0?exp((u+par[2])+a):0.;
 double ph=v>0?exp((-u+par[3])+b):0.;
 state[2*i]=ne;state[2*i+1]=ph;
 double r0=v*(ne-ph-par[1])+par[11]*u-par[12];
 double r1=0.,r2=0.;
 double s[9];
 #pragma unroll
 for(int j=0;j<9;j++)s[j]=0.;
 s[0]=v*(ne+ph)+par[11];s[1]=v*ne;s[2]=-v*ph;
 if(v>0.){
    double ni=exp(.5*(par[2]+par[3]));
    double F=ni*ni*expm1((a+b)+(lo[3*i+1]+lo[3*i+2]));
    double inv=par[10]/(par[5]*(ne+ni)+par[4]*(ph+ni));
    double f=inv+par[6]*ne+par[7]*ph+par[8];
    double r=(F*f-par[9])*v;
    double dn=v*(ne*ph*f+F*ne*(par[6]-par[5]*inv*inv));
    double dp=v*(ne*ph*f+F*ph*(par[7]-par[4]*inv*inv));
    r1=r+par[13]*(ne-par[15]);
    r2=r+par[14]*(ph-par[16]);
    s[3]=dn-dp+par[13]*ne;
    s[4]=dn+par[13]*ne;
    s[5]=dp;
    s[6]=dn-dp-par[14]*ph;
    s[7]=dn;
    s[8]=dp+par[14]*ph;
 }
 int di=diag[i];
 for(int k=ptr[i];k<ptr[i+1];k++){
    if(k==di)continue;
    int tag=signed_edge[k],e=abs(tag)-1;
    double dir=tag>0?1.:-1.;
    r0+=dir*flux[e*3];r1+=dir*flux[e*3+1];r2+=dir*flux[e*3+2];
    int other=9*rev[k];
    #pragma unroll
    for(int j=0;j<9;j++)s[j]-=J[other+j];
 }
 R[3*i]=r0;R[3*i+1]=r1;R[3*i+2]=r2;
 #pragma unroll
 for(int j=0;j<9;j++)J[9*di+j]=s[j];
}
"""


class Kernel:
    def __init__(self, code, n, *args):
        self.func, self.regs = drv.kernel(code)
        self.args = [I(n)] + [v.addr if isinstance(v, Buffer) else v for v in args]
        self.ptrs = (P * len(self.args))(*[C.addressof(x) for x in self.args])
        self.blocks = (n + 127) // 128

    def __call__(self):
        if self.blocks:
            drv.check(
                drv.cu.cuLaunchKernel(self.func, self.blocks, 1, 1, 128, 1, 1, 0, None, self.ptrs, None)
            )


class CudaTransport:
    def __init__(self, t, mode):
        self.info = drv.info()
        self.buffers = []
        self.solvers = {}
        if mode == "cudss":
            self.info["cudss"] = library().version
        self.info["assembly"] = "cuda-fp64"
        self.x = self.buffer(t.R, False)
        self.lo = self.buffer(t.R, False)
        self.P = self.buffer(t.P)
        self.E = self.buffer(t.E)
        self.jac = self.buffer(t.blocks, False)
        self.F = self.buffer(t.F, False)
        self.res = self.buffer(t.R, False)
        self.np = self.buffer(t.np, False)
        rev = np.zeros_like(t.col)
        rev[t.off[:, 0]] = t.off[:, 1]
        rev[t.off[:, 1]] = t.off[:, 0]
        tag = np.zeros_like(rev)
        tag[t.off[:, 0]] = np.arange(1, t.m.nedges + 1)
        tag[t.off[:, 1]] = -np.arange(1, t.m.nedges + 1)
        self.edge = Kernel(
            EDGE,
            t.m.nedges,
            self.x,
            self.lo,
            self.P,
            self.E,
            self.buffer(t.ed),
            self.buffer(t.off),
            self.jac,
            self.F,
        )
        self.node = Kernel(
            NODE,
            t.m.n,
            self.x,
            self.lo,
            self.P,
            self.buffer(t.ptr),
            self.buffer(t.diag),
            self.buffer(rev),
            self.buffer(tag),
            self.jac,
            self.F,
            self.res,
            self.np,
        )
        self.info["mesh_buffer_bytes"] = sum(b.size for b in self.buffers)

    def buffer(self, x, upload=True):
        b = Buffer(np.ascontiguousarray(x), upload)
        self.buffers.append(b)
        return b

    def load(self, t, x, lo):
        self.x.upload(x)
        self.lo.upload(lo)
        self.P.upload(t.P)
        self.E.upload(t.E)

    def export(self, t):
        self.res.read(t.R)
        self.jac.read(t.blocks)
        self.F.read(t.F)
        self.np.read(t.np)

    def evaluate(self, t, x, lo):
        self.load(t, x, lo)
        self.edge()
        self.node()
        self.export(t)

    def factor(self, key, A, nrhs):
        if key in self.solvers and not self.solvers[key].matches(A, nrhs):
            self.solvers.pop(key).close()
        if key not in self.solvers:
            self.solvers[key] = Direct(A, nrhs)
        return self.solvers[key]

    def linear(self, A, b, poisson=False):
        if A.dtype not in (np.float64, np.complex128):
            raise ValueError("cuDSS data type")
        if not A.has_canonical_format:
            A.sum_duplicates()
            A.sort_indices()
        tag = "poisson" if poisson else "dd" if b.ndim == 1 else "ac"
        solver = self.factor(tag, A, 1 if b.ndim == 1 else b.shape[1])
        return solver.solve(A, b)

    def close(self):
        drv.init()
        for v in self.solvers.values():
            v.close()
        self.solvers.clear()
        for b in self.buffers:
            b.close()
        self.buffers.clear()


REDUCE = r"""
__device__ __forceinline__ void putmax(double x, double *out){
    if(!isfinite(x))x=1.e300;
    for(int off=16;off;off>>=1)x=fmax(x,__shfl_down_sync(0xffffffffu,x,off));
    if((threadIdx.x&31)==0)atomicMax((unsigned long long*)out,(unsigned long long)__double_as_longlong(x));
}
"""
GATHER = (
    REDUCE
    + r"""
extern "C" __global__ void solve(int n,const int* freeid,const int* ptr,const int* map,
 const double* jac,const double* residual, double* a,double* b, double* scale, double* metric){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    double r=0.;
    if(i<n){
        double large=0.;
        int start=ptr[i],end=ptr[i+1];
        for(int j=start;j<end;j++)large=fmax(large,fabs(jac[map[j]]));
        double s=1./large;
        for(int j=start;j<end;j++)a[j]=jac[map[j]]*s;
        scale[i]=s;
        b[i]=r=-residual[freeid[i]]*s;
    }
    putmax(fabs(r),metric);
}
"""
)
UPDATE = (
    REDUCE
    + r"""
extern "C" __global__ void solve(int n, const int* freeid, double* x, double* lo,
 const double* step, double* metric, double clamp, double factor){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    double val=0.;
    if(i<n){
        int j=freeid[i]; val=step[i];
        double q=__dadd_rn(lo[j],factor*fmin(fmax(val,-clamp),clamp));
        double t=__dadd_rn(x[j],q);
        double delta=__dsub_rn(t,x[j]);
        lo[j]=__dadd_rn(__dsub_rn(x[j],__dsub_rn(t,delta)),__dsub_rn(q,delta));
        x[j]=t;
    }
    putmax(fabs(val),metric+1);
}
"""
)
MERIT = (
    REDUCE
    + r"""
extern "C" __global__ void solve(int n,const int* freeid,const double* R,const double* scale,double* metric){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    putmax(i<n?fabs(R[freeid[i]]*scale[i]):0.,metric+2);
}
"""
)


class ResidentNewton:
    """Run all coupled DD iterations on the device. Export fields on acceptance only."""

    def __init__(self, gpu, t, limit):
        self.g = gpu
        self.n = len(t.free)
        self.ds = gpu.factor("dd", t.reduced(), 1)
        buf = gpu.buffer
        self.metrics = np.zeros(3, dtype=float)
        self.dev = buf(self.metrics)
        self.ids = buf(t.free.astype(np.int32))
        self.scale = buf(np.empty(len(t.free)), False)
        self.factor = C.c_double(1.0)
        self.gather = Kernel(
            GATHER,
            self.n,
            self.ids,
            buf(t.Jptr),
            buf(t.Jpos),
            gpu.jac,
            gpu.res,
            self.ds.values,
            self.ds.rhs,
            self.scale,
            self.dev,
        )
        self.update = Kernel(
            UPDATE,
            self.n,
            self.ids,
            gpu.x,
            gpu.lo,
            self.ds.solution,
            self.dev,
            C.c_double(limit),
            self.factor,
        )
        self.score = Kernel(MERIT, self.n, self.ids, gpu.res, self.scale, self.dev)

    def calculate(self, sim, z):

        from .solver import NotConverged

        opt = sim.options
        t = sim.op
        g = self.g
        g.load(t, z.x, z.lo)
        sim.stats["resident_newton"] = True
        pending = False
        for it in range(opt.max_iterations):
            if sim.cancel and sim.cancel():
                raise InterruptedError("Job cancelled")
            self.metrics.fill(0.0)
            self.dev.upload(self.metrics)
            if not pending:
                g.edge()
                g.node()
                sim.stats["evaluations"] += 1
            self.gather()
            self.ds.execute()
            self.factor.value = 1.0
            self.update()
            self.dev.read(self.metrics)
            sim.stats["linear_solves"] += 1
            sim.stats["device_iterations"] = sim.stats.get("device_iterations", 0) + 1
            res, change = map(float, self.metrics[:2])
            if not res < 1.0e250 or not change < 1.0e250:
                raise NotConverged("Invalid device Newton direction")
            if change < opt.atol and res < opt.rtol:
                # Undo this last update so state and exported Jacobian refer to the same iterate.
                self.factor.value = -1.0
                self.update()
                g.x.read(z.x)
                g.lo.read(z.lo)
                self.ds.validate()
                g.export(t)
                if not np.isfinite(z.x).all() or np.max(abs(z.x)) > 300:
                    raise NotConverged("Invalid log activity")
                return dict(iterations=it + 1, residual=res, update=change)
            pending = False
            if opt.line_search and change > 0.1:
                best_step = 1.0
                current = 1.0
                best = float("inf")
                for step in (1.0, 0.5, 0.25, 0.125, 0.0625):
                    self.metrics[2] = 0.0
                    self.dev.upload(self.metrics)
                    if step != current:
                        self.factor.value = step - current
                        self.update()
                        current = step
                    g.edge()
                    g.node()
                    sim.stats["evaluations"] += 1
                    self.score()
                    self.dev.read(self.metrics)
                    score = float(self.metrics[2])
                    if score < best:
                        best = score
                        best_step = step
                    if score <= res * (1.0 - 0.05 * step):
                        break
                if best >= res * 1.1 and it > 0:
                    raise NotConverged("Device line search failed")
                if current != best_step:
                    self.factor.value = best_step - current
                    self.update()
                else:
                    pending = True
        raise NotConverged(f"Device Newton stalled after {opt.max_iterations} iterations")

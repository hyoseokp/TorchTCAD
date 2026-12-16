"""CUDA kernels. Compile-time specialization by layer count and grid.
Serial-per-device batched Thomas vs warp PCR with local static condensation.
A, T, G, X are materials, mesh, gate voltages and device descriptors.
"""

import numpy as np

from . import cuda_driver as drv
from .model import GATES, MAXITER, TOL, VT, grid, materials


def setup(a, n, alpha, weights=None, method="warp", threads=128, gates=GATES, source=None, width=None):
    b = len(a)
    lanes = width or (16 if n <= 16 else 32)
    assert lanes in (1, 2, 4, 8, 16, 32)
    if weights is not None and method == "serial":
        raise ValueError("Use register or warp path for NN")
    assert threads % 32 == 0 and b % (threads // lanes) == 0
    params = materials(a)
    mesh = grid(n, alpha)
    out = np.empty((b, len(gates), 3))
    dual = weights is not None and weights["c"].size == n * 2
    if dual:
        assert n in (24, 32) and lanes in (4, 8, 16, 32)
    if weights is None:
        pack = np.empty(0)
    else:
        pack = np.concatenate(
            [np.r_[weights["U"], weights["b"][None, :]].ravel(), weights["W"].ravel(), weights["c"]]
        )
    head = f"""
#define N {n}
#define K {(n + lanes - 1) // lanes}
#define WIDTH {lanes}
#define NS {len(gates)}
#define VT {VT:.18g}
#define MAXITER {MAXITER}
#define TOL {TOL:.18g}
#define LEARN {int(weights is not None)}
#define DUAL {int(dual)}
#define SERIAL {int(method == "serial")}
#define BATCH {b}
"""
    if source is None:
        source = SOURCE
    blocks = (b + threads - 1) // threads if method == "serial" else (b * lanes) // threads
    return drv.Run(head + source, blocks, threads, [params, mesh, gates, a, pack, out])


SOURCE = r"""
#define UP(t,k) __shfl_up_sync(0xffffffffu,t,k,WIDTH)
#define DOWN(t,k) __shfl_down_sync(0xffffffffu,t,k,WIDTH)
extern "C" __global__ void solve(
 const double* __restrict__ A, const double* __restrict__ T,
 const double* __restrict__ G, const double* __restrict__ X,
 const double* __restrict__ W, double* __restrict__ O) {
 const int id=blockIdx.x*blockDim.x+threadIdx.x;
#if SERIAL
 const int b=id;
 if (b>=BATCH) return;
#else
 const int b=id/WIDTH;
 const int lane=threadIdx.x%WIDTH;
#endif
 const double beta=A[b*4], r=A[b*4+1], amp=A[b*4+2], lam=A[b*4+3];
#if SERIAL
 double u[N+1], p[N+1],v[N+1],charge[N];
 #pragma unroll 1
 for(int j=0;j<N;j++){u[j]=0.;charge[j]=amp*exp(-T[j]/lam);}
 u[N]=p[N]=v[N]=0.;
 for(int s=0;s<NS;s++){
    double vg=G[s]/VT;
    int steps=-1;
    #pragma unroll 1
    for(int it=0;it<MAXITER;it++){
        #pragma unroll 1
        for(int j=N-1;j>=0;j--){
            double kl=j?T[2*N+j-1]:beta;
            double ul=j?u[j-1]:vg;
            double kr=T[2*N+j], z=u[j], ez=exp(z), h=1./ez, el=r*ez;
            double w=T[N+j];
            double rhs=kl*(ul-z)+kr*(u[j+1]-z)-w*((1.-h)+(el-r)+charge[j]);
            double inv=1./(kl+kr*(1.-p[j+1])+w*(el+h));
            p[j]=kl*inv;
            v[j]=(rhs+kr*v[j+1])*inv;
        }
        double du=0.,err=0.;
        #pragma unroll 1
        for(int j=0;j<N;j++){
            du=v[j]+p[j]*du;
            err=fmax(err,fabs(du));
            u[j]+=fmin(fmax(du,-3.),3.);
        }
        if(err<TOL){steps=it+1;break;}
    }
    int o=(b*NS+s)*3;
    O[o]=G[s]-VT*u[0];O[o+1]=1.-p[0];O[o+2]=steps;
 }
#else
 // Each device occupies WIDTH lanes. Adjacent groups share a termination vote.
 // Inactive warps are avoided by construction.
 double u[K],kr[K],kl[K],mass[K],rho[K];
 #if LEARN
 double sh[K];
 double hidden[(12+WIDTH-1)/WIDTH];
 #pragma unroll
 for(int g=0;g<(12+WIDTH-1)/WIDTH;g++){
    int unit=min(11,g*WIDTH+lane);
    double z=W[48+unit];
    #pragma unroll
    for(int j=0;j<4;j++)z+=X[b*4+j]*W[j*12+unit];
    hidden[g]=tanh(z);
 }
 #endif
 #pragma unroll
 for(int j=0;j<K;j++){
    int m=lane*K+j;
    int i=min(m,N-1);
    u[j]=0.;
    double coeff=T[2*N+i];
    #if LEARN
    #if DUAL
    double h=W[60+24*N+i],y=W[60+25*N+i];
    #pragma unroll
    for(int k=0;k<12;k++){
        double z=__shfl_sync(0xffffffffu,hidden[k/WIDTH],k%WIDTH,WIDTH);
        h+=z*W[60+k*2*N+i];
        y+=z*W[60+k*2*N+N+i];
    }
    sh[j]=m<N?.22*tanh(y)/T[2*N+i]:0.;
    #else
    double h=W[60+12*N+i];
    #pragma unroll
    for(int k=0;k<12;k++)
        h+=__shfl_sync(0xffffffffu,hidden[k/WIDTH],k%WIDTH,WIDTH)*W[60+k*N+i];
    #endif
    coeff*=exp(.22*tanh(h));
    #endif
    kr[j]=(m<N)?coeff:0.;
    mass[j]=m<N?T[N+i]:0.;
    rho[j]=amp*exp(-T[i]/lam);
 }
 #if DUAL
 double prevShift=UP(sh[K-1],1);
 #pragma unroll
 for(int j=0;j<K;j++){
    if(lane*K+j<N)mass[j]+=sh[j]-(j?sh[j-1]:(lane?prevShift:0.));
 }
 #endif
 double prevK=UP(kr[K-1],1);
 kl[0]=lane==0?beta:prevK;
 #pragma unroll
 for(int j=1;j<K;j++)kl[j]=kr[j-1];
 for(int s=0;s<NS;s++){
    const double vg=G[s]/VT;
    int steps=-1;
    double response=0.;
    #pragma unroll 1
    for(int it=0;it<MAXITER;it++){
        double up=UP(u[K-1],1),down=DOWN(u[0],1);
        double l[K],t[K],d[K];
        // Reverse elimination within each lane. Each unknown now depends
        // on its immediate predecessor and the first unknown of the next lane.
        #pragma unroll
        for(int j=K-1;j>=0;j--){
            const int i=lane*K+j;
            double z=u[j],ez=exp(z),hole=1./ez,el=r*ez;
            double ul=j?u[j-1]:(lane?up:vg);
            double ur=(j<K-1)?u[j+1]:(lane==WIDTH-1?0.:down);
            double rhs=kl[j]*(ul-z)+kr[j]*(ur-z)-mass[j]*((1.-hole)+(el-r)+rho[j]);
            double back=j<K-1?l[j+1]:0.;
            double diag=kl[j]+kr[j]*(1.-back)+mass[j]*(el+hole);
            double inv=1./(i<N?diag:1.);
            l[j]=(i<N && i>0)?kl[j]*inv:0.;
            t[j]=(i<N-1)?kr[j]*inv*(j<K-1?t[j+1]:1.):0.;
            d[j]=i<N?(rhs+kr[j]*(j<K-1?d[j+1]:0.))*inv:0.;
            if(j==0)response=beta*inv;
        }
        double al=l[0],ar=t[0],f=d[0];
        #if K>1
        double aa=1.,cc=0.,dd=0.;
        #pragma unroll
        for(int j=1;j<K;j++){aa=l[j]*aa;cc=l[j]*cc+t[j];dd=l[j]*dd+d[j];}
        double prev_a=UP(aa,1),prev_c=UP(cc,1),prev_d=UP(dd,1);
        double diag_inv=1./(1.-al*prev_c);
        f=(f+al*prev_d)*diag_inv;ar*=diag_inv;al*=prev_a*diag_inv;
        #endif
        // Parallel cyclic reduction of the remaining tridiagonal system.
        #pragma unroll
        for(int q=1;q<WIDTH;q*=2){
            double al_l=UP(al,q),ar_l=UP(ar,q),f_l=UP(f,q);
            double al_r=DOWN(al,q),ar_r=DOWN(ar,q),f_r=DOWN(f,q);
            double inv=1./(1.-al*ar_l-ar*al_r);
            f=(f+al*f_l+ar*f_r)*inv;
            al*=al_l*inv; ar*=ar_r*inv;
            response*=inv; // only lane 0 is used for d u_surface / d v_gate
        }
        double fn=DOWN(f,1);
        if(lane==WIDTH-1)fn=0.;
        double du=f;
        bool done=true;
        #pragma unroll
        for(int j=0;j<K;j++){
            if(j>0)du=d[j]+l[j]*du+t[j]*fn;
            done=done&&(fabs(du)<TOL);
            u[j]+=fmin(fmax(du,-3.),3.);
        }
        if(__all_sync(0xffffffffu,done)){steps=it+1;break;}
    }
    if(lane==0){
        int o=(b*NS+s)*3;
        O[o]=G[s]-VT*u[0];O[o+1]=1.-response;O[o+2]=steps;
    }
 }
#endif
}
"""


class Extrapolate:
    """Two CUDA grid solves. The second kernel combines outputs on device.
    The timed call uploads each grid plus only one copy of the shared inputs."""

    def __init__(self, a, n, alpha, small_width, large_width):
        self.a = setup(a, n, alpha, width=small_width)
        second = SOURCE.replace(
            "O[o]=G[s]-VT*u[0];O[o+1]=1.-response;O[o+2]=steps;",
            "O[o]=(4.*(G[s]-VT*u[0])-O[o])/3.; O[o+1]=(4.*(1.-response)-O[o+1])/3.; O[o+2]=(O[o+2]<0||steps<0)?-1:O[o+2]+steps;",
        )
        assert second != SOURCE
        self.b = setup(a, n * 2, alpha, width=large_width, source=second)
        self.host = self.a.host
        self.registers = [self.a.registers, self.b.registers]
        # Use the raw argument pointers owned by self.a, except for the fine mesh.
        for i in (0, 2, 3, 4, 5):
            self.b.args[i] = self.a.args[i]

    def __call__(self):
        self.a.upload()
        t = self.b.host[1]
        drv.check(drv.cu.cuMemcpyHtoD_v2(self.b.device[1], drv.P(t.ctypes.data), drv.Z(t.nbytes)))
        self.a.launch()
        self.b.launch()
        return self.a.read()

    def close(self):
        self.b.close()
        self.a.close()

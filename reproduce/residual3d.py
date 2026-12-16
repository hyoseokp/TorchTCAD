"""3D FV residual evaluation only. No Newton solve, no device-speed claim.
Cell-centered Cartesian Si, SI units, zero normal flux, no recombination.
All methods output node-integrated Poisson (C), and electron/hole (A) residuals.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import time,math,json,random,platform,statistics
from pathlib import Path
import numpy as np,torch,numba as nb
import cuda_driver as dr
from model import VT

M=100
N=M**3
h=2.e-9
q=1.602176634e-19
cp=11.7*8.8541878128e-12*VT*h
cv=q*h**3
cn=q*.10*VT*h
ch=q*.045*VT*h

def fields():
    z,y,x=np.ogrid[:M,:M,:M]
    x=(x+.5)/M
    y=(y+.5)/M
    z=(z+.5)/M
    u=.8*np.sin(np.pi*x)*np.cos(2*np.pi*y)+.4*z+.05*np.sin(7*z)
    a=.4*x+.2*y*z
    b=-.25*x+.18*y+.07*z*z
    d=1.e21*(.9+.1*np.cos(3.*x)*np.sin(4*y)*np.cos(5*z))
    return np.stack([u,a,b,d])

@nb.njit(parallel=True,cache=True)
def native_cpu(state,edges,out):
    for i in nb.prange(N):
        u,a,b=state[0,i],state[1,i],state[2,i]
        n=1.e21*math.exp(u+a)
        p=1.e11*math.exp(-u+b)
        for j in range(3):
            stride=1 if j==0 else M if j==1 else M*M
            ix=(i//stride)%M
            start=j*3
            if ix==M-1:
                edges[start,i]=0.;edges[start+1,i]=0.;edges[start+2,i]=0.
            else:
                k=i+stride
                t=state[0,k]-u
                be=t/math.expm1(t) if t!=0 else 1.
                edges[start,i]=-cp*t
                edges[start+1,i]=cn*n*(be+t)*math.expm1(state[1,k]-a)
                edges[start+2,i]=-ch*p*be*math.expm1(state[2,k]-b)
        out[0,i]=cv*(n-p-state[3,i])
        out[1,i]=out[2,i]=0.
    for i in nb.prange(N):
        for j in range(3):
            stride=1 if j==0 else M if j==1 else M*M
            ix=(i//stride)%M
            for r in range(3):
                out[r,i]+=edges[j*3+r,i]-(edges[j*3+r,i-stride] if ix else 0.)

def eager(s):
    u,a,b,d=s.unbind()
    n=1.e21*(u+a).exp()
    p=1.e11*(-u+b).exp()
    out=torch.empty((3,M,M,M),device=s.device,dtype=s.dtype)
    out[0].copy_(cv*(n-p-d))
    out[1:].zero_()
    for dim in [2,1,0]:
        def minus(v):return v.narrow(dim,0,M-1)
        def plus(v):return v.narrow(dim,1,M-1)
        t=plus(u)-minus(u)
        be=torch.where(t==0,1.,t/torch.expm1(t))
        v=(-cp*t,cn*minus(n)*(be+t)*torch.expm1(plus(a)-minus(a)),
           -ch*minus(p)*be*torch.expm1(plus(b)-minus(b)))
        for r in range(3):
            minus(out[r]).add_(v[r])
            plus(out[r]).sub_(v[r])
    return out

SRC=f"""
#define M {M}
#define N {N}
#define CP {cp:.18e}
#define CV {cv:.18e}
#define CN {cn:.18e}
#define CH {ch:.18e}
"""+r"""
extern "C" __global__ void solve(const double* __restrict__ s,double* __restrict__ e,double* __restrict__ out){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=N)return;
#ifdef EDGE
  double u=s[i],a=s[N+i],b=s[2*N+i];
  double n=1.e21*exp(u+a),p=1.e11*exp(-u+b);
  #pragma unroll
  for(int j=0;j<3;j++){
    int stride=j==0?1:(j==1?M:M*M);
    int ix=(i/stride)%M;
    int t0=(3*j)*N+i;
    double fd=0.,fn=0.,fp=0.;
    if(ix<M-1){
      int k=i+stride;
      double t=s[k]-u;
      double be=(t==0.)?1.:t/expm1(t);
      fd=-CP*t;
      fn=CN*n*(be+t)*expm1(s[N+k]-a);
      fp=-CH*p*be*expm1(s[2*N+k]-b);
    }
    e[t0]=fd; e[t0+N]=fn; e[t0+2*N]=fp;
  }
  out[i]=CV*(n-p-s[3*N+i]);
#else
  double z[3]={out[i],0.,0.};
  #pragma unroll
  for(int j=0;j<3;j++){
    int stride=j==0?1:(j==1?M:M*M);
    bool has=((i/stride)%M)!=0;
    #pragma unroll
    for(int r=0;r<3;r++){
      int t=(j*3+r)*N+i;
      z[r]+=e[t]-(has?e[t-stride]:0.);
    }
  }
  out[i]=z[0];out[N+i]=z[1];out[2*N+i]=z[2];
#endif
}
"""

def timing(values):
    return dict(median_ms=statistics.median(values),all_ms=values)

def run():
    s=fields()
    x=s.reshape(4,N)
    edge=np.empty((9,N))
    answer=np.empty((3,N))
    data={'points':N,'edges':3*(M-1)*M*M,'cpu':{},'precision':'FP64','torch':str(torch.__version__),'numba':nb.__version__}
    for nt in sorted(set(min(k,nb.config.NUMBA_NUM_THREADS) for k in [4,8,16])):
        nb.set_num_threads(nt)
        native_cpu(x,edge,answer)
        cpu=[]
        for j in range(9):
            t=time.perf_counter_ns()
            native_cpu(x,edge,answer)
            cpu.append((time.perf_counter_ns()-t)*1.e-6)
        data['cpu'][str(nt)]=timing(cpu)
    inp=torch.as_tensor(s,device='cuda')
    dr.init()
    data['gpu']=dr.info()
    scratch=torch.empty((9,N),device='cuda',dtype=inp.dtype)
    out=torch.empty((3,N),device='cuda',dtype=inp.dtype)
    ptrs=[dr.P(y.data_ptr()) for y in [inp,scratch,out]]
    args=(dr.P*len(ptrs))(*[dr.C.addressof(ptr) for ptr in ptrs])
    fn=[dr.kernel('#define EDGE\n'+SRC)[0],dr.kernel(SRC)[0]]
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    def fused():
        for f in fn:
            dr.check(dr.cu.cuLaunchKernel(f,(N+255)//256,1,1,256,1,1,0,dr.P(stream.cuda_stream),args,None))
        return out
    with torch.cuda.stream(stream):
        for _ in range(4):eager(inp);fused()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        recorded=eager(inp)
    with torch.cuda.stream(stream):
        graph.replay();fused()
        stream.synchronize()
        for name,v in [('pytorch_graph',recorded),('cuda',out)]:
            res=v.cpu().numpy().reshape(3,N)
            rel=np.linalg.norm(res-answer,axis=1)/np.linalg.norm(answer,axis=1)
            data[name+'_relative_l2']=rel.tolist()
            if np.max(rel)>1.e-9:raise ArithmeticError(str(rel))
        data['relative_terminal_free_flux_sum']=[float(abs(v.sum())/np.abs(v).sum()) for v in out.cpu().numpy()[1:]]
        funcs={'pytorch_eager':lambda:eager(inp),'pytorch_graph':graph.replay,'cuda':fused}
        samples={k:[] for k in funcs}
        rng=random.Random(254)
        order=list(funcs)
        for step in range(17):
            rng.shuffle(order)
            for key in order:
                fnc=funcs[key]
                start=torch.cuda.Event(enable_timing=True)
                end=torch.cuda.Event(enable_timing=True)
                start.record(stream)
                for _ in range(6):fnc()
                end.record(stream)
                end.synchronize()
                if step>=2:samples[key].append(start.elapsed_time(end)/6.)
        for k,val in samples.items():data[k]=timing(val)
    print('summary',[s['median_ms'] for s in data['cpu'].values()],data['pytorch_graph']['median_ms'],data['cuda']['median_ms'],data['cuda_relative_l2'])
    Path(__file__).resolve().with_name('residual3d.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':run()

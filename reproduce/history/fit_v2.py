"""Train small positive edge closures using implicit derivatives on the CPU.
Labels are obtained from 512- and 1024-interval FVM sweeps with Richardson extrapolation.
"""
import time, json, os, sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from model import *
import numba
from scipy.optimize import minimize
from pathlib import Path

def fit(n,alpha,a,ref,mode,limit):
    start=time.perf_counter()
    nx=12
    rng=np.random.default_rng(3205)
    w0=dict(U=rng.normal(0,.3,(4,nx)),b=np.zeros(nx),W=rng.normal(0,.002,(nx,n)),c=np.zeros(n))
    if mode=="static":
        w0['U'][:]=0.
        w0['W'][:]=0.
    sizes=[v.size for v in w0.values()]
    def unpack(v):
        return {k:t.reshape(w0[k].shape) for k,t in zip(w0,np.split(v,np.cumsum(sizes)[:-1]))}
    def pack(w):
        return np.concatenate([w[k].ravel() for k in w0])
    h=GATES[1]-GATES[0]
    scale=1.e-3*(16./n)**2
    s=1/scale
    def objective(vec):
        weights=unpack(vec)
        out,jac=cpu(a,n,alpha,weights,grad=True)
        e=out[:,:,0]-ref[:,:,0]
        # Adjacent charge differences regularize the voltage derivative.
        t=0.23/h
        dc=t*np.diff(e,axis=1)
        cost=(np.sum(e*e)+np.sum(dc*dc))*s*s/e.size
        deriv=e.copy()
        deriv[:,1:]+=t*dc
        deriv[:,:-1]-=t*dc
        dl=np.einsum("ij,ijk->ik",deriv,jac)*(2*s*s/e.size)
        hidden=np.tanh(a@weights["U"]+weights["b"])
        soft=np.tanh(hidden@weights["W"]+weights["c"])
        dw=dl*.22*(1.-soft*soft)
        dg=(dw@weights["W"].T)*(1.-hidden**2)
        g=pack(dict(U=a.T@dg,b=dg.sum(axis=0),W=hidden.T@dw,c=dw.sum(axis=0)))
        reg=1e-7
        return cost+reg*(vec@vec),g+2*reg*vec
    result=minimize(objective,pack(w0),method='L-BFGS-B',jac=True,
                    options=dict(maxiter=limit,maxcor=30,ftol=1e-14,gtol=1e-11))
    weights=unpack(result.x)
    weights.update(n=n,alpha=float(alpha))
    return weights,dict(steps=int(result.nit),cost=float(result.fun),evals=int(result.nfev),seconds=time.perf_counter()-start,message=result.message)

from itertools import product
def build():
    numba.set_num_threads(min(10,numba.get_num_threads()))
    base=Path(__file__).resolve().parent
    rng=np.random.default_rng(25017)
    inside=designs(192,74297)
    shell=designs(128,25017)
    shell[np.arange(len(shell)),rng.integers(0,4,size=len(shell))]=rng.choice([-1.,1.],size=len(shell))
    corners=np.array(list(product([-1.,1.],repeat=4)))
    # Additional training samples on the boundary faces and near the vertices.
    near=np.repeat(corners,4,axis=0)*rng.uniform(.82,1.0,(64,4))
    a=np.concatenate([inside,shell,corners,near])
    v=designs(1024,601939)
    cpu(a[:1],16,7.)
    start=time.perf_counter()
    ref=(4*cpu(a,1024,6.)-cpu(a,512,6.))/3
    record={'label_seconds':time.perf_counter()-start,'ntrain':len(a),'nval':len(v)}
    target=(4*cpu(v,1024,6.)-cpu(v,512,6.))/3
    for n,alpha,mode in [(32,7.75,"learned"),(40,7.75,"learned"),(32,7.75,"static"),(24,7.75,"learned")]:
        name=f"{mode}{n}v2"
        weights,log=fit(n,alpha,a,ref,mode,320 if mode=="static" else 1200)
        np.savez(base/(name+'.npz'),**weights)
        log.update(validation=stats(cpu(v,n,alpha,weights),target))
        print(name,log,flush=True)
        record[name]=log
        (base/'training_v2.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
if __name__=='__main__':build()

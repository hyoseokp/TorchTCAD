"""Train small positive edge closures using implicit derivatives on the CPU.
Labels are obtained from 384- and 768-interval FVM sweeps with Richardson extrapolation.
"""
import time, json, os, sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from model import *
import numba
from scipy.optimize import minimize
from pathlib import Path

import numba as nb
@nb.njit(parallel=True,nogil=True,cache=True)
def solve(params,mesh,kg,gate,out,adj,store,ref,ga,skip):
    n=mesh.shape[1]
    for b in nb.prange(len(params)):
        beta,r,d,lam=params[b]
        u=np.zeros(n+1)
        p=np.zeros(n+1)
        v=np.zeros(n+1)
        charge=np.empty(n)
        k=np.empty(n)
        for j in range(n):
            charge[j]=d*math.exp(-mesh[0,j]/lam)
            k[j]=kg[b,j] if kg.shape[1] else mesh[2,j]
        for s in range(len(gate)):
            vg=gate[s]/VT
            steps=-1
            for it in range(MAXITER):
                for j in range(n-1,-1,-1):
                    kl=k[j-1] if j else beta
                    ul=u[j-1] if j else vg
                    kr=k[j]
                    z=u[j]
                    ez=math.exp(z)
                    h=1./ez
                    el=r*ez
                    w=kg[b,j+n] if kg.shape[1] else mesh[1,j]
                    rhs=kl*(ul-z)+kr*(u[j+1]-z)-w*((1.-h)+(el-r)+charge[j])
                    inv=1./(kl+kr*(1.-p[j+1])+w*(el+h))
                    p[j]=kl*inv
                    v[j]=(rhs+kr*v[j+1])*inv
                du=0.
                err=0.
                for j in range(n):
                    du=v[j]+p[j]*du
                    err=max(err,abs(du))
                    u[j]+=min(max(du,-3.),3.)
                if err < TOL:
                    steps=it+1
                    break
            out[b,s,0]=gate[s]-VT*u[0]  # Q_gate/Cox in volts
            out[b,s,1]=1.-p[0]         # C_quasi-static/Cox
            out[b,s,2]=steps
            if store.shape[2]:
                for j in range(store.shape[2]):store[b,s,j]=VT*u[j*skip]
            if adj.shape[2]:
                wnext=0.
                for j in range(n-1,-1,-1):
                    kl=k[j-1] if j else beta
                    wnext=(VT*u[j]-ref[b,s,j]+k[j]*wnext)*p[j]/kl
                    v[j]=wnext
                z=VT*p[0]
                lam0=0.
                for j in range(n):
                    lj=v[j]+p[j]*lam0
                    ln=v[j+1]+p[j+1]*lj
                    tmp=k[j]*(u[j]-u[j+1])
                    ga[b,j]-=VT*(lj-ln)*tmp
                    adj[b,s,j]=z*(1.-p[j+1])*tmp/beta
                    ez=math.exp(u[j])
                    ff=1.-1./ez+r*(ez-1.)+charge[j]
                    ga[b,n+j]-=VT*lj*ff
                    adj[b,s,n+j]=z*ff/beta
                    lam0=lj
                    z*=p[j+1]

def closure(a,mesh,weights):
    if weights is None:return np.empty((len(a),0))
    n=mesh.shape[1]
    y=mlp(a,weights)
    k=mesh[2]*np.exp(y[:,:n])
    shifted=y[:,n:]/mesh[2]
    w=mesh[1]+shifted
    w[:,1:]-=shifted[:,:-1]
    assert np.min(w)>0
    return np.ascontiguousarray(np.concatenate([k,w],axis=1))
    
def solve2(a,n,alpha,weights=None,ref=None,sample_n=32):
    mesh=grid(n,alpha)
    kg=closure(a,mesh,weights)
    out=np.empty((len(a),len(GATES),3))
    jac=np.empty((len(a),len(GATES),2*n if ref is not None else 0))
    store=np.empty((len(a),len(GATES),sample_n))
    ga=np.zeros((len(a),sample_n*2))
    solve(materials(a),mesh,kg,GATES,out,jac,store,ref if ref is not None else store,ga,n//sample_n)
    if not np.isfinite(out).all() or out[...,2].min()<0:raise ArithmeticError('Newton failure')
    return out,store,jac,ga

def fit(n,alpha,a,ref,mode,limit,field_ref,penalty):
    start=time.perf_counter()
    nx=12
    rng=np.random.default_rng(3205)
    w0=dict(U=rng.normal(0,.3,(4,nx)),b=np.zeros(nx),W=rng.normal(0,.002,(nx,2*n)),c=np.zeros(2*n))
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
        out,fields,jac,ga=solve2(a,n,alpha,weights,field_ref,n)
        e=out[:,:,0]-ref[:,:,0]
        # Adjacent charge differences regularize the voltage derivative.
        t=0.23/h
        dc=t*np.diff(e,axis=1)
        cost=(np.sum(e*e)+np.sum(dc*dc))*s*s/e.size
        deriv=e.copy()
        deriv[:,1:]+=t*dc
        deriv[:,:-1]-=t*dc
        dl=np.einsum("ij,ijk->ik",deriv,jac)*(2*s*s/e.size)
        cost+=penalty**2*np.mean((fields-field_ref)**2)*s*s
        dl+=ga*(2*penalty**2*s*s/fields.size)
        dl[:,n:-1]-=dl[:,n+1:].copy()
        dl[:,n:]/=grid(n,alpha)[2]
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
    n=24
    alpha=7.75
    solve2(a[:1],n,alpha,sample_n=n)
    start=time.perf_counter()
    coarse,fc,_,_=solve2(a,384,alpha,sample_n=n)
    fine,ff,_,_=solve2(a,768,alpha,sample_n=n)
    ref=(4*fine-coarse)/3
    field_ref=(4*ff-fc)/3
    record={'label_seconds':time.perf_counter()-start,'ntrain':len(a),'nval':len(v)}
    target,truth,_,_=solve2(v,768,alpha,sample_n=n)
    for penalty in (.15,):
        name='dual24_'+str(int(1000*penalty))
        weights,log=fit(n,alpha,a,ref,'learned',1200,field_ref,penalty)
        np.savez(base/(name+'.npz'),**weights)
        q,state,_,_=solve2(v,n,alpha,weights,sample_n=n)
        err=(state-truth)*1.e3
        log.update(validation=stats(q,target),penalty=penalty,max_mV=float(np.max(np.abs(err))),rms_mV=float(np.sqrt(np.mean(err**2))))
        print(name,log,flush=True)
        record[name]=log
        (base/'training_dual24.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
if __name__=='__main__':build()

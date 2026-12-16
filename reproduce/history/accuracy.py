"""Predefined test set. Fixed limits are experimental, not process specifications."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from model import *
import json,time,numba,hashlib
from pathlib import Path
from itertools import product
root=Path(__file__).resolve().parent
SEED=12655
ALPHA=7.25
METHODS=[("base"+str(n),n,ALPHA) for n in (24,32,48,64,80,96,104,112,120,128,160)]
METHODS += [(m+str(n),n,7.5) for n in (24,32) for m in ["static","learned","samegrid"]]
METHODS += [('rich'+str(n),n,7.25) for n in [16,20,24,32]]
def evaluate(a):
    ref=(4*cpu(a,1024,6.)-cpu(a,512,6.))/3
    records={}
    for key,n,alpha in METHODS:
        if key.startswith('rich'):
            v=cpu(a,n,alpha)
            u=cpu(a,n*2,alpha)
            y=(4*u-v)/3
            y[:,:,2]=np.minimum(u[:,:,2],v[:,:,2])
        else:
            weight=dict(np.load(root/(key+'.npz'))) if key.startswith(('learned','static')) else None
            y=cpu(a,n,alpha,weight)
        rec=stats(y,ref)
        ok=(np.abs(y[...,0]-ref[...,0]).max(axis=1)<=1e-4)&(np.abs(y[...,1]-ref[...,1]).max(axis=1)<=.001)
        rec.update(passed=int(ok.sum()),total=len(a),all_ok=bool(ok.all()))
        records[key]=rec
        print(key,round(rec["q_mV_max"],6),round(rec["c_max"],7),rec["passed"],len(a),flush=True)
    return records

def control():
    # Zero excess doping, semi-infinite analytic first integral, E dE/du = f(u).
    from scipy.optimize import brentq
    a=designs(24,6235,'uniform')
    y=cpu(a,1024,6.)
    z=cpu(a,512,6.)
    rich=(4*y-z)/3
    exact=np.empty_like(y)
    for row,(beta,r,amp,lam) in zip(exact,materials(a)):
        def field(u):
            if abs(u)<1e-5:return u*math.sqrt(1+r+(r-1)*u/3.+(1+r)*u*u/12.)
            return math.copysign(math.sqrt(2*(math.expm1(-u)+u+r*(math.expm1(u)-u))),u)
        for j,vg in enumerate(GATES):
            s=brentq(lambda t:field(t)-beta*(vg/VT-t),-20.,65.,xtol=1e-13)
            slope=(-math.expm1(-s)+r*math.expm1(s))/field(s) if abs(s)>1e-9 else math.sqrt(1+r)
            row[j]=vg-VT*s,slope/(slope+beta),1
    return stats(rich,exact)

def jac_check():
    a=designs(12,752)
    k=grid(32,7.5)[2]*np.ones((len(a),32))
    y,j=cpu(a,32,7.5,grad=True,given=k)
    delta=np.random.default_rng(12).normal(size=k.shape)
    q1=cpu(a,32,7.5,given=k*np.exp(1e-5*delta))
    q2=cpu(a,32,7.5,given=k*np.exp(-1e-5*delta))
    dv=((q1-q2)/(2e-5))[...,0]
    v=np.einsum('bsn,bn->bs',j,delta)
    return float(np.linalg.norm(v-dv)/np.linalg.norm(dv))

if __name__=='__main__':
    numba.set_num_threads(min(10,numba.get_num_threads()))
    a=designs(32768,SEED)
    sample=designs(256,546322)
    test=dict(criteria={'q_mV_max':.1,'c_max':.001},seed=SEED,
              weights={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in root.glob('*.npz') if f.name in ['learned24.npz','learned32.npz','static24.npz','static32.npz']})
    test['analytic_uniform_check']=control()
    test['adjoint_relative_error']=jac_check()
    r1=cpu(sample,512,6.);r2=cpu(sample,1024,6.);r3=cpu(sample,2048,6.)
    test['reference_refinement']=stats((4*r2-r1)/3,(4*r3-r2)/3)
    print('reference',test['reference_refinement'],flush=True)
    for tag,design in [('random',a),('corners',np.array(list(product([-1.,1.],repeat=4)))),('ood',designs(2048,12656,'ood'))]:
        test[tag]=evaluate(design)
        (root/'accuracy.json').write_text(json.dumps(test,indent=2),encoding='utf8')

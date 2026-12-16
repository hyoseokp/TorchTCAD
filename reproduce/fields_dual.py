"""Independent banded solves to check potentials and global electrostatic balance.
The 32, 128 and 1024 interval meshes share alpha and therefore have nested nodes.
"""
from model import *
from scipy.linalg import solve_banded
import json
from pathlib import Path
root=Path(__file__).resolve().parent

def profile(m,n,k,widths):
    x,w,_=grid(n,7.75)
    w=widths
    beta,r,d,lam=m
    doping=d*np.exp(-x/lam)
    z=np.zeros(n+1)
    curves=[]
    imbalance=[]
    bands=np.zeros((3,n))
    bands[0,1:]=bands[2,:-1]=-k[:-1]
    left=np.r_[beta,k[:-1]]
    for v in GATES:
        for _ in range(48):
            u=z[:-1]
            hole=np.exp(-u)
            electron=r*np.exp(u)
            bands[1]=left+k+w*(hole+electron)
            grad=k*np.diff(z)
            rhs=grad-np.r_[beta*(u[0]-v/VT),grad[:-1]]-w*(1-hole+electron-r+doping)
            step=solve_banded((1,1),bands,rhs)
            z[:-1]+=np.clip(step,-3,3)
            if abs(step).max()<1e-10:break
        else:raise RuntimeError("field solve failed")
        Qg=beta*(v/VT-u[0])
        Qs=(w*(1.-np.exp(-u)+r*np.expm1(u)+doping)).sum()
        Qback=k[-1]*u[-1]
        imbalance.append(float(abs(Qg-Qs-Qback)*VT/beta))
        curves.append(z.copy())
    return np.stack(curves),max(imbalance)

if __name__=='__main__':
    a=designs(128,531025)
    output={'seed':531025,'count':len(a)}
    weights=dict(np.load(root/'dual150.npz'))
    from fit_dual import closure,solve2
    fields={}
    for n,key in [(32,'classic32'),(32,'nn32'),(128,'classic128'),(1024,'reference')]:
        k=grid(n,7.75)[2]
        masses=np.broadcast_to(grid(n,7.75)[1],(len(a),n))
        if key=='nn32':
            kw=closure(a,grid(n,7.75),weights)
            k=kw[:,:n]
            masses=kw[:,n:]
            assert k.min()>0 and masses.min()>0 and np.max(masses.sum(axis=1))<L
        else:k=np.broadcast_to(k,(len(a),n))
        curves=[];bal=[]
        for row,edge,mass in zip(materials(a),k,masses):
            u,b=profile(row,n,edge,mass)
            curves.append(u[:,::n//32])
            bal.append(b)
        fields[key]=np.stack(curves)
        output[key]={'balance_max_V':max(bal)}
    for key,u in fields.items():
        e=(u-fields['reference'])*VT*1e3
        stats=output[key]
        stats.update(potential_max_mV=float(abs(e).max()),potential_rms_mV=float(np.sqrt(np.mean(e**2))),
                     surface_max_mV=float(abs(e[:,:,0]).max()),log10_n_max_dec=float(abs(e).max()/(VT*1e3*np.log(10))))
    q=solve2(a,32,7.75,weights)[0]
    output['check_q_V']=float(np.max(abs(GATES[None,:]-VT*fields['nn32'][:,:,0]-q[...,0])))
    print(output,flush=True)
    (root/'fields_dual.json').write_text(json.dumps(output,indent=2))

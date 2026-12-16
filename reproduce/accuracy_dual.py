"""Final preselected dual150 and dual24_150. Same metric thresholds as v1.
Use 6426701 for timing and error linkage, 14027511 for final blind replication.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from fit_dual import solve2
from model import *
import json,time,numba
from pathlib import Path
root=Path(__file__).resolve().parent

def compare(a,do_fields=False):
    ref=(4*cpu(a,1024,6.)-cpu(a,512,6.))/3
    results={}
    for n,key in [(32,'dual150'),(24,'dual24_150'),(32,'samegrid32'),(24,'samegrid24'),
                  (120,'base120'),(128,'base128'),(20,'rich20'),(24,'rich24')]:
        if key.startswith("dual"):
            w=dict(np.load(root/(key+'.npz')))
            y=np.concatenate([solve2(b,n,7.75,w,sample_n=n)[0] for b in np.array_split(a,max(1,len(a)//512))])
        elif key.startswith("rich"):
            u=cpu(a,n*2,7.25)
            v=cpu(a,n,7.25)
            y=(4*u-v)/3
            y[:,:,2]=np.minimum(u[:,:,2],v[:,:,2])
        else:
            y=cpu(a,n,7.75 if key.startswith("same") else 7.25)
        rec=stats(y,ref)
        ok=(np.abs(y[...,0]-ref[...,0]).max(axis=1)<=1e-4)&(np.abs(y[...,1]-ref[...,1]).max(axis=1)<=.001)
        rec.update(passed=int(ok.sum()),total=len(a),all_ok=bool(ok.all()))
        results[key]=rec
        print(key,rec["q_mV_max"],rec["c_max"],rec["passed"],flush=True)
    return results

def field_check(a):
    result={}
    for n,key in [(32,'dual150'),(24,'dual24_150'),(32,'samegrid32'),(24,'samegrid24'),(128,'samegrid128')]:
        nn=32 if n==128 else n
        w=dict(np.load(root/(key+'.npz'))) if key.startswith("dual") else None
        m=1024 if nn==32 else 768
        v=solve2(a,n,7.75,w,sample_n=nn)[1]
        exact=solve2(a,m,7.75,sample_n=nn)[1]
        e=(v-exact)*1000.
        result[key]=dict(max_mV=float(abs(e).max()),rms_mV=float(np.sqrt(np.mean(e**2))),surface_mV=float(abs(e[:,:,0]).max()))
    return result

if __name__=='__main__':
    numba.set_num_threads(min(10,numba.get_num_threads()))
    record={'criteria':{'q_mV_max':.1,'c_max':.001},'timing_seed':6426701,'blind_seed':14027511,'ood_seed':14027512}
    for key,a in [('timing',designs(32768,6426701)),('blind',designs(32768,14027511)),('ood',designs(2048,14027512,'ood'))]:
        print(key,flush=True)
        record[key]=compare(a)
        record[key+'_fields_subset_512']=field_check(a[:512])
        print(record[key+'_fields_subset_512'],flush=True)
        (root/'accuracy_dual.json').write_text(json.dumps(record,indent=2))

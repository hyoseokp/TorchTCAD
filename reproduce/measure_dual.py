"""Run CPU and CUDA on the same host. All times include terminal outputs on host.
Benchmark assumed exclusive access. CPU = Numba nopython FP64 with prange.
CUDA = resident Newton sweep within a single kernel. Record compile separately.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import platform,sys,json,time,random,subprocess,statistics
import numpy as np, numba
from pathlib import Path
from gpu_dual import *
from fit_dual import solve2
root=Path(__file__).resolve().parent

def environment():
    desc=platform.processor()
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            desc=winreg.QueryValueEx(key,"ProcessorNameString")[0]
    smi=subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,utilization.gpu,memory.free","--format=csv,noheader"]).decode().strip()
    return dict(cpu=desc,logical=os.cpu_count(),os=platform.system(),python=sys.version,numpy=np.__version__,
                numba=numba.__version__,gpu=drv.info(),nvidia_smi=smi)

def summarize(ts):
    return dict(median_ms=statistics.median(ts),minimum_ms=min(ts),maximum_ms=max(ts),all_ms=ts)

def timing(fun,n=5):
    times=[]
    for _ in range(n):
        t=time.perf_counter_ns()
        value=fun()
        times.append((time.perf_counter_ns()-t)*1.e-6)
    return summarize(times),value

def gpu_matrix(a,configs):
    count=len(a)
    runs={}
    logs={}
    start=time.perf_counter()
    for label,n,alpha,width,method in configs:
        w=dict(np.load(root/('dual150.npz' if n==32 else 'dual24_150.npz'))) if method=='nn' else None
        t=time.perf_counter()
        op=(Extrapolate(a,n,alpha,width,8 if count>=8192 else 32) if method=='rich' else setup(a,n,alpha,w,method,width=width))
        runs[label]=op
        op()
        logs[label]=dict(n=n,alpha=alpha,width=width,method=method,registers=op.registers,
                         init_and_first_ms=1000*(time.perf_counter()-t),ms=[])
    print('setup',count, 'gpu compilation and allocation',round(time.perf_counter()-start,2),flush=True)
    rng=random.Random(6458)
    labels=list(runs.keys())
    for trial in range(13):
        rng.shuffle(labels)
        for tag in labels:
            op=runs[tag]
            t=time.perf_counter_ns()
            v=op()
            elapsed=(time.perf_counter_ns()-t)*1.e-6
            if trial>=2:logs[tag]['ms'].append(elapsed)
    for tag,op in runs.items():
        log=logs[tag]
        log.update(summarize(log.pop('ms')))
        y=op.host[-1]
        assert np.isfinite(y).all() and np.all(y[...,2]>0)
        log["last_iterations"]=float(y[...,2].mean())
        log["example"]=y[0,:,:2].tolist()
        op.close()
    return logs, {k:v.host[-1] for k,v in runs.items()}

def suite(count):
    a=designs(count,6426701)
    large=count>=8192
    configs=[('serial32',32,7.75,32,'serial'),('uniformWidth32',32,7.75,32,'warp'),
             ('base32',32,7.75,4 if large else 32,'warp'),('nn32',32,7.75,4 if large else 32,'nn'),
             ('serial128',128,7.25,32,'serial'),('base128',128,7.25,8 if large else 32,'warp')]
    if large:
        configs+=[('base'+str(n),n,7.25,8,'warp') for n in (64,80,96,104,112,120,160)]
        configs+=[('nn24',24,7.75,4,'nn'),('base24',24,7.75,4,'warp')]
        configs+=[('base120alt',120,7.25,16,'warp')]
    else:
        configs+=[('base112',112,7.25,32,'warp'),('nn24',24,7.75,32,'nn')]
    configs+=[('extrap'+str(n),n,7.25,4 if large else 32,'rich') for n in (18,20,24,32)]
    logs,states=gpu_matrix(a,configs)
    # Numerical parity vs same discrete model on CPU. Per method, time excludes
    # reference evaluation, JIT and comparison; includes host-side material transform
    # on CPU (reported separately) and output transfer in both settings.
    refs={}
    for label,n,alpha,width,method in configs:
        key=(n,alpha,method=='nn' or method=='rich')
        if key not in refs:
            w=dict(np.load(root/('dual150.npz' if n==32 else 'dual24_150.npz'))) if method=='nn' else None
            refs[key]=((4*cpu(a,2*n,alpha)-cpu(a,n,alpha))/3 if method=='rich' else (solve2(a,n,alpha,w,sample_n=n)[0] if method=='nn' else cpu(a,n,alpha,w)))
        e=np.abs(refs[key][:,:,:2]-states[label][:,:,:2])
        logs[label].update(max_abs_q_V=float(e[:,:,0].max()),max_abs_C=float(e[:,:,1].max()))
        if e[:,:,0].max()>1e-9 or e[:,:,1].max()>2.e-9:raise RuntimeError(label+' parity')
    cpu_runs={}
    for n,alpha in [(32,7.75),(128,7.25)]:
        mesh=grid(n,alpha)
        params=materials(a)
        empty=effective(a,mesh,None)
        dest=np.empty((count,len(GATES),3))
        jac=np.empty((count,len(GATES),0))
        kernel=cpu_functions()
        def solve_prepared():
            kernel(params,mesh,empty,GATES,dest,jac)
            return dest
        cpu_runs[str(n)]={}
        for nt in ([1,4,8,16] if not large else [8,16]):
            nt=min(nt,numba.config.NUMBA_NUM_THREADS)
            numba.set_num_threads(nt)
            solve_prepared()
            r,v=timing(solve_prepared,7 if not large else 5)
            if not np.allclose(v,refs[n,alpha,False],rtol=1e-12,atol=1e-12):
                raise RuntimeError('CPU repeat error')
            cpu_runs[str(n)][str(nt)]=r
        print('timed',count,n,'GPU base',logs[f'base{n}']['median_ms'],'CPU best',min(k['median_ms'] for k in cpu_runs[str(n)].values()),flush=True)
    prepare,_=timing(lambda:materials(a),11)
    report=dict(cpu=cpu_runs,gpu=logs,prepare=prepare)
    return report

if __name__=='__main__':
    env=environment()
    numba.set_num_threads(min(numba.config.NUMBA_NUM_THREADS,8))
    print('setup',env,flush=True)
    t=time.perf_counter()
    cpu(designs(8,6426701),32,7.75)
    data=dict(environment=env,seed=6426701,cpu_init_seconds=time.perf_counter()-t)
    for n in (64,512,32768):
        data[str(n)]=suite(n)
        (root/'performance_dual.json').write_text(json.dumps(data,indent=1),encoding='utf-8')

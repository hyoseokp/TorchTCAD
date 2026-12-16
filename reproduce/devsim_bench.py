"""Matched 1D control-volume Poisson deck for DEVSIM 2.13.0, using dimensionless units.
One dummy gate node, an oxide edge of conductance beta, and n intervals in Si.
The first Si node has the half-cell semiconductor weight. The back is grounded.
"""
import os, sys, time, json
os.environ.update(MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import devsim as d
from model import *

D=dict(device="mos",region="r")
def init(n,alpha):
    mesh=grid(n,alpha)
    x=np.r_[-1.,mesh[0],L]
    coords=np.zeros((n+2,3))
    coords[:,0]=x
    elems=[0,1,0,0,2,n+1]
    for j in range(n+1):elems.extend([1,0,j,j+1])
    d.create_gmsh_mesh(mesh="line",coordinates=coords.ravel().tolist(),physical_names=["s","gate","back"],elements=elems)
    d.add_gmsh_region(mesh="line",gmsh_name="s",region="r",material="Si")
    for side in ("gate","back"):
        d.add_gmsh_contact(mesh="line",gmsh_name=side,name=side,region="r",material="metal")
    d.finalize_mesh(mesh="line")
    d.create_device(mesh="line",device="mos")
    d.circuit_element(name="V1",n1="bias",n2=0,value=0.,acreal=1.,acimag=0.)
    for key in ("u","factor","doping"):d.node_solution(**D,name=key)
    d.edge_from_node_model(**D,node_model="u")
    d.edge_from_node_model(**D,node_model="x")
    xx=np.array(d.get_node_model_values(**D,name="x"))
    assert np.allclose(xx,x)
    volumes=np.array(d.get_node_model_values(**D,name="NodeVolume"))
    d.set_node_values(**D,name="factor",values=(np.r_[0.,mesh[1],0.]/volumes).tolist())
    d.set_parameter(**D,name="beta",value=1.)
    d.set_parameter(**D,name="ratio",value=1.e-14)
    for name,expr in [("charge","factor*((1-exp(-u))+ratio*(exp(u)-1)+doping)"),
                      ("charge:u","factor*(exp(-u)+ratio*exp(u))")]:
        d.node_model(**D,name=name,equation=expr)
    for name,expr in [("coef","ifelse(x@n0 < -0.5, beta, EdgeInverseLength)"),
                      ("flow","coef*(u@n0-u@n1)"),("flow:u@n0","coef"),("flow:u@n1","-coef")]:
        d.edge_model(**D,name=name,equation=expr)
    d.equation(**D,name="P",variable_name="u",node_model="charge",edge_model="flow")
    for side in ("gate","back"):
        c=dict(device="mos",contact=side)
        isgate=(side=="gate")
        d.contact_node_model(**c,name=side+"bc",equation="u-bias" if isgate else "u")
        d.contact_node_model(**c,name=side+"bc:u",equation="1")
        if isgate:d.contact_node_model(**c,name=side+"bc:bias",equation="-1")
        d.contact_equation(**c,name="P",node_model=side+"bc",edge_charge_model="flow",circuit_node="bias" if isgate else "")
    return mesh

def sweep(mat,mesh,ac=True):
    beta,r,amp,lam=mat
    d.set_parameter(**D,name="beta",value=float(beta))
    d.set_parameter(**D,name="ratio",value=float(r))
    d.set_node_values(**D,name="doping",values=np.r_[0.,amp*np.exp(-mesh[0]/lam),0.].tolist())
    d.set_node_values(**D,name="u",values=[0.]*(len(mesh[0])+2))
    ret=np.zeros((len(GATES),2))
    for j,v in enumerate(GATES):
        d.circuit_alter(name="V1",value=float(v/VT))
        d.solve(type="dc",maximum_iterations=48,absolute_error=1e-10,relative_error=1e10)
        ret[j,0]=v-VT*d.get_node_model_values(**D,name="u")[1]
        if ac:
            d.solve(type="ac",frequency=1.)
            ret[j,1]=-d.get_circuit_node_value(node="V1.I",solution="ssac_imag")/(2*math.pi*beta)
    return ret

if __name__=="__main__":
    n,b,reps=map(int,sys.argv[1:4])
    a=designs(b,6426701)
    params=materials(a)
    alpha=7.75 if n==32 else 7.25
    mesh=init(n,alpha)
    sweep(params[0],mesh)
    result={}
    for ac in (False,True):
        key='dc_and_dq' if ac else 'dc'
        times=[]
        for trial in range(reps):
            t=time.perf_counter()
            data=np.stack([sweep(m,mesh,ac) for m in params])
            times.append(time.perf_counter()-t)
        result[key]=times
    ref=cpu(a,n,alpha)
    result.update(n=n,alpha=alpha,count=b,devsim=d.get_parameter(name='info')['version'],solver=d.get_parameter(name='info')['direct_solver'],
                  max_abs_error=np.max(np.abs(data-ref[:,:,:2]),axis=(0,1)).tolist(),
                  sample=data[0].tolist())
    print('comparison',result['max_abs_error'],data[0,0],ref[0,0],flush=True)
    with open(sys.argv[4],'w',encoding="utf8") as f:json.dump(result,f,indent=2)

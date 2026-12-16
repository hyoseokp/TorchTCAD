from fit_dual import *
from model import *
import numpy as np
a=designs(20,7551)
def fieldloss(logk):
    out=np.empty((len(a),len(GATES),3))
    jac=np.empty((len(a),len(GATES),64))
    store=np.empty((len(a),len(GATES),32))
    ga=np.zeros((len(a),64))
    mesh=grid(32,7.75)
    shift=logk[:,32:]/mesh[2]
    mass=mesh[1]+shift
    mass[:,1:]-=shift[:,:-1]
    kg=np.column_stack([np.exp(logk[:,:32])*mesh[2],mass])
    solve(materials(a),mesh,kg,GATES,out,jac,store,ref,ga,1)
    ga[:,32:-1]-=ga[:,33:].copy()
    ga[:,32:]/=mesh[2]
    return .5*np.sum((store-ref)**2),ga
ref=solve2(a,256,7.75)[1]
rng=np.random.default_rng(7512)
logk=rng.normal(size=(len(a),64))*.01
obj,deriv=fieldloss(logk)
errors=[]
for i in range(8):
    delta=rng.normal(size=logk.shape)
    h=1.e-6
    num=(fieldloss(logk+h*delta)[0]-fieldloss(logk-h*delta)[0])/(2*h)
    back=(deriv*delta).sum()
    errors.append(abs(num-back)/max(abs(back),1.e-12))
print(errors)
with open('dual_gradient.json','w') as fp:json.dump({'relative_field_derivative_errors':errors},fp)

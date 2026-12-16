"""A single MOS-capacitor C-V and Q-V curve. Default model uses the learned 32-cell scheme."""
import argparse,csv
from pathlib import Path
from model import *
root=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--mode',choices=['learned32','learned24','base128'],default='learned32')
    parser.add_argument('--p0',type=float,default=1e17,help='bulk majority density in cm^-3')
    parser.add_argument('--eot',type=float,default=1.8,help='nm')
    parser.add_argument('--enrichment',type=float,default=1.,help='relative excess acceptor density at surface')
    parser.add_argument('--decay',type=float,default=1.2,help='decay depth / Debye length')
    parser.add_argument('--out',default='example.csv')
    opt=parser.parse_args()
    if min(opt.p0,opt.eot,opt.decay)<=0:parser.error('Density, EOT and decay length must be positive.')
    x=np.array([[(np.log10(opt.p0)-17)/.8,opt.eot-1.8,opt.enrichment-1,np.log(opt.decay/1.2)/np.log(2.5)]])
    if not np.isfinite(x).all() or np.abs(x).max()>1.0000001:parser.error('Input outside the demonstration domain. See README.md.')
    n={'learned32':32,'learned24':24,'base128':128}[opt.mode]
    alpha=7.75 if n<128 else 7.25
    w=dict(np.load(root/('dual150.npz' if n==32 else 'dual24_150.npz'))) if n<128 else None
    if opt.backend=='cuda':
        from gpu_dual import setup
        op=setup(x,n,alpha,w,threads=32,width=32)
        try:y=op()[0]
        finally:op.close()
    elif w:
        from fit_dual import solve2
        y=solve2(x,n,alpha,w,sample_n=n)[0][0]
    else:y=cpu(x,n,alpha)[0]
    if not np.isfinite(y).all() or y[:,2].min()<0:raise ArithmeticError('invalid sweep')
    cox=EPS/(3*opt.eot*1.e-9)
    with open(opt.out,'w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(['V_eff_V','psi_s_V','Q_gate_C_m2','C_qs_F_m2','Q_div_Cox_V','C_div_Cox','iterations'])
        for vg,(voltage,cnorm,its) in zip(GATES,y):
            writer.writerow([vg,vg-voltage,voltage*cox,cnorm*cox,voltage,cnorm,int(its)])
    print('Wrote',len(y),'biases to',opt.out)
if __name__=='__main__':main()

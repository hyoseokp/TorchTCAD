"""Regenerate the benchmark figure using matplotlib."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, json
from pathlib import Path
from matplotlib.ticker import NullLocator
root=Path(__file__).resolve().parent
perf=json.loads((root/'performance_dual.json').read_text())['32768']
a=json.loads((root/'accuracy_dual.json').read_text())
g=perf['gpu']
raw=[min(v["median_ms"] for v in perf["cpu"]["128"].values())]+[g[k]["median_ms"] for k in ['base128','extrap20','nn32','nn24']]
acc=a["blind"]
field=a['blind_fields_subset_512']
names=['CPU  /  128','CUDA  /  128','CUDA  /  20 + 40','Learned  /  32','Learned  /  24']
colors=['#475568','#2B5F99','#6989AA','#007C73','#007C73']
ink='#142B3B'; muted='#445E6B'; light='#DDE6EA'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':ink})
fig=plt.figure(figsize=(13.8,7.15),facecolor='white')
def label(x,y,s,size=11,b=False,col=ink):
    fig.text(x,y,s,fontsize=size,fontweight='bold' if b else 'normal',color=col,va='center')
label(.04,.939,'TorchTCAD     /     CUDA BENCHMARK                                         1D MOS CAPACITOR     •     FP64',11,True,'#007C73')
label(.04,.862,'Gate charge and quasi-static capacitance in a batch of 32,768 devices',20,True)
label(.04,.801,'33 gate voltages per device    ·    Intel Xeon w3-2435    ·    NVIDIA RTX 5880 Ada    ·    Warm medians with GPU input and output transfers',11,False,muted)
label(.04,.705,'A    Time per batch',15,True)
label(.548,.705,'B    Maximum terminal error on a new batch',15,True)
ax=fig.add_axes([.176,.252,.304,.393])
ay=fig.add_axes([.548,.252,.396,.393])
for canvas in (ax,ay):
    canvas.set_ylim(4.57,-.57)
    canvas.spines[['top','left','right']].set_visible(False)
    canvas.spines['bottom'].set_color(light)
    canvas.tick_params(axis='both',length=0,pad=8)
    canvas.set_xscale('log')
    canvas.xaxis.set_minor_locator(NullLocator())
    canvas.set_axisbelow(True)
    canvas.grid(axis='x',color=light,linewidth=.7)
    canvas.set_yticks(range(5))
    for j in range(4):canvas.axhline(j+.5,color='#E7EEF1',lw=.7)
ax.set_yticklabels(names,fontsize=11)
for i,(val,color) in enumerate(zip(raw,colors)):
    ax.plot([10,val],[i,i],color=color,lw=3.2,solid_capstyle='round')
    ax.scatter(val,i,s=74,color=color,zorder=4)
    ax.annotate(f'{val:.2f}',(val,i),xytext=(9,0),textcoords='offset points',va='center',weight='bold',fontsize=11,color=color)
ax.set_xlim(10,2400)
ax.set_xticks([10,30,100,300,1000],['10','30','100','300','1,000'])
ax.set_xlabel('Elapsed time (ms, log scale)',labelpad=9)
ay.set_yticklabels([])
ay.set_xlim(.08,1.65)
ay.set_xticks([.1,.2,.4,.6,1.,1.5],['0.1','0.2','0.4','0.6','1.0','1.5'])
ay.axvspan(1,1.65,alpha=1,color='#F9EDE7')
ay.axvline(1,color='#A85639',ls='--',lw=1.3)
ay.text(1.04,-.33,'Limit',color='#984126',size=9,weight='bold')
for i,k in enumerate(['base128','base128','rich20','dual150','dual24_150']):
    q=acc[k]['q_mV_max']/.1
    c=acc[k]['c_max']/.001
    off=.135 if abs(q-c)<.05 else 0.
    ay.plot([q,c],[i-off,i+off],color='#B4C9CA',lw=2)
    ay.scatter(q,i-off,c='#2B5F99',marker='o',s=78,zorder=3)
    ay.scatter(c,i+off,c='#007C73',marker='D',s=61,zorder=4)
    ay.annotate(f'{q:.2f}',(q,i-off),xytext=((-17 if off else -2),(5 if off else 9)),textcoords='offset points',ha='center',fontsize=9,color='#2B5F99')
    ay.annotate(f'{c:.2f}',(c,i+off),xytext=((-14 if off else 0),(-12 if off else -15)),textcoords='offset points',ha='center',fontsize=9,color='#007C73')
ay.set_xlabel('Maximum absolute error / limit (log scale, lower is better)',labelpad=9)
label(.04,.133,'Numbers denote grid intervals. The 20 + 40 case uses Richardson extrapolation.',10,False,muted)
label(.548,.133,'●   Q / Cox  (limit 0.1 mV)',10,True,'#2B5F99')
label(.757,.133,'◆   C / Cox  (limit 0.001)',10,True,'#007C73')
label(.04,.062,'The reference uses extrapolated 512- and 1,024-interval solutions. Times exclude compilation, training and file I/O. This is an electrostatics test.',10,False,muted)
fig.savefig(root/'TorchTCAD_MOSCAP.png',dpi=165)

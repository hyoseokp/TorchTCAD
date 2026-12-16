"""Verify archive integrity and numerical statements. Uses the Python standard library."""
import math, csv, json, hashlib, statistics
from pathlib import Path
base = Path(__file__).resolve().parent
def check(ok,k):
    if not ok: raise ValueError(k)
def data(k):
    return json.loads((base/k).read_text(encoding="utf-8-sig"))
for row in (base/'SHA256SUMS').read_text().splitlines():
    sha,name=row.split('  ',1)
    check(hashlib.sha256((base/name).read_bytes()).hexdigest()==sha,'digest '+name)
p=data('performance_dual.json')
a=data('accuracy_dual.json')
for b in ('64','512','32768'):
    bench=p[b]
    g=bench['gpu']
    for tag,val in g.items():
        check(val['median_ms']==statistics.median(val['all_ms']) and len(val['all_ms'])==11,tag)
        check(val['max_abs_q_V']<1e-9 and val['max_abs_C']<2e-9,tag+' parity')
    for n in bench['cpu'].values():
        for t in n.values():check(t['median_ms']==statistics.median(t['all_ms']),'cpu median')
    cpu=min(t['median_ms'] for t in bench['cpu']['128'].values())
    speed=[cpu/g['base128']['median_ms'],g['base128']['median_ms']/g['nn32']['median_ms'],
           cpu/g['nn32']['median_ms'],cpu/g['nn24']['median_ms']]
    print(b,'CPU/CUDA, extra learned, total 32, total 24:',*(round(x,3) for x in speed))
check([round(x,2) for x in speed]==[9.30,3.43,31.89,40.58],'ratios')
for group in ('timing','blind','ood'):
    for key in ('dual150','dual24_150'):
        rec=a[group][key]
        check(rec['all_ok'] and rec['total']==rec['passed']==(2048 if group=='ood' else 32768),'test set')
        check(rec['q_mV_max']<=.1 and rec['c_max']<=.001 and rec['unconverged']==0,'acceptance')
fields=a['blind_fields_subset_512']
check(fields['samegrid128']['rms_mV']<fields['dual150']['rms_mV']<fields['samegrid32']['rms_mV'],'interior comparison')
check(max(data('dual_gradient.json')['relative_field_derivative_errors'])<1e-8,'gradient')
for tag in ('dev32.json','dev128.json'):
    x=data(tag)
    check(x['count']==64 and x['max_abs_error'][0]<1e-12 and x['max_abs_error'][1]<2e-10,tag)
r=data('residual3d.json')
check(r['points']==1000000 and max(r['cuda_relative_l2'])<2e-15,'3D')
check(round(min(t['median_ms'] for t in r['cpu'].values())/r['cuda']['median_ms'],2)==10.30,'3D speed')
for name in ('democpu.csv','demo3060.csv'):
    with (base/name).open(encoding='utf-8') as f:check(len(list(csv.DictReader(f)))==33,name)
print('PASS: checksums, medians, numerical tolerances and recorded speed ratios.')

"""Recompute the article's comparison from saved measurements and draw Fig. 3."""
import csv
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
def read(name):
    with (root/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

methods = ['SuperPoint','XFeat','ORB']
labels = ['Нейросеть SuperPoint','Нейросеть XFeat','Алгоритм ORB']
levels = [1,5,11,21]
def measurements(name,fields,size):
    rows=read(name)
    data = {}
    for r in rows:
        key=tuple(r[k] for k in fields)
        group=(r['method'],int(r['blur_kernel_px']))
        bucket=data.setdefault(group,{})
        assert key not in bucket
        value=float(r['mean_corner_error_px'] or 'inf')
        assert (value<=5)==(r['status']=='ok')
        bucket[key]=value
    base=set(data[methods[0],1])
    assert len(base)==size and len(rows)==12*size
    for m in methods:
        for k in levels:
            assert set(data[m,k])==base
    return data

pot=measurements('pot280/cv_pot_main_results.csv',['video','reference_frame','target_frame'],1440)
own=measurements('results/results_reviewed.csv',['scene','pair'],6)
objects=Counter(v.split('_')[0] for v,_,_ in pot[methods[0],1])
assert len(objects)==40 and set(objects.values())=={36}
draw=np.random.default_rng(42).integers(40,size=(2000,40))
fig,ax=plt.subplots(figsize=(7.1,4.35))
for m,label,marker,color in zip(methods,labels,['o','s','^'],['#285598','#007865','#b64413']):
    rates=[]; intervals=[]
    for k in levels:
        group=pot[m,k]
        counts=Counter(v.split('_')[0] for (v,_,_),e in group.items() if e<=5)
        values=np.array([counts[o] for o in sorted(objects)])
        rates.append(values.sum()/14.4)
        intervals.append(np.quantile(values[draw].sum(axis=1)/14.4,[.025,.975]))
        print(m,k,'POT 3/5/10',*[sum(e<=t for e in group.values()) for t in (3,5,10)],
              'retained',sum(e<=5 and pot[m,1][p]<=5 for p,e in group.items()),
              'pilot',sum(e<=5 for e in own[m,k].values()),
              'tiles',sum(e<=5 for (s,_),e in own[m,k].items() if s=='cafe_tiles'))
    y=np.array(rates)
    lo,hi=np.array(intervals).T
    ax.plot(levels,y,marker=marker,lw=2.4,color=color,label=label,ms=7)
    ax.fill_between(levels,lo,hi,color=color,alpha=.14)
ax.set_xticks(levels,['1','5','11','21'])
ax.set(xlabel='Длина окна усреднения, пиксели',ylabel='Успешные совмещения, %',ylim=(0,100),xlim=(0,22))
ax.tick_params(labelsize=13)
ax.xaxis.label.set_size(14); ax.yaxis.label.set_size(14)
ax.spines[['right','top']].set_visible(False)
ax.grid(axis='y',alpha=.25)
ax.legend(frameon=False,fontsize=12,loc='upper right')
fig.tight_layout()
fig.savefig(root/'results.png',dpi=300)
print('XFeat, ORB (21 px)',Counter((e<=5,pot['ORB',21][p]<=5) for p,e in pot['XFeat',21].items()))

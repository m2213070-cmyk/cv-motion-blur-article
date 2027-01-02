"""Recompute all directional comparisons from saved candidates, without OpenCV."""
import numpy as np, csv,collections
def read(f):return csv.DictReader(open(f+'.csv',encoding='utf-8-sig'))
def pts(r):return np.array([[float(r[c+str(i)]) for c in 'xy'] for i in range(1,5)])
p={(r['video'],r['frame']):pts(r) for r in read('video_points') if r['valid']=='1'}
manual={(r['video'],r['frame']):pts(r) for r in read('manual_ordered') if r['group']!='extra'}
raw=collections.defaultdict(list)
for r in read('direction_raw'):raw[r['video'],r['reference'],r['target'],r['test']].append(r)
assert len(raw)==900
def score(r,mode):
 n,m=int(r['inliers']),max(1,int(r['matches']))
 return {'count':n,'ratio':n/m,'weighted':n*n/m}[mode] if r['h0'] else -1
def err(x,y,r):
 if not r['h0']:return np.inf
 H=np.array([r['h'+str(i)] for i in range(9)],float).reshape(3,3)
 z=x@H[:,:2].T+H[:,2]
 if np.any(abs(z[:,2])<1e-10):return np.inf
 return np.linalg.norm(z[:,:2]/z[:,2:]-y,axis=1).mean()
rows=[];stats=collections.defaultdict(list)
for (v,j,i,k),bank in raw.items():
 assert [r['variant'] for r in bank]=='H1 H21 H5 H11 H15 V21 D21'.split()
 for b,mode in [(1,'count'),(2,'count'),(5,'count'),(7,'count'),(7,'ratio'),(7,'weighted')]:
  r=max(bank[:b],key=lambda r:score(r,mode))
  e=err(p[v,j],p[v,i],r)
  h=err(p[v,j],manual[v,i],r) if (v,i) in manual else np.nan
  t=float(bank[b-1]['cumulative_ms'])
  rows.append([v,i,k,b,mode,r['variant'],e,h,t])
  for group in [k,'all']:stats[group,b,mode].append([e,h,t])
def save(name,head,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(head.split());w.writerows(rows)
save('direction_pairs','video target test bank mode selected error manual_error cumulative_ms',rows)
out=[]
for (k,b,m),a in stats.items():
 e,h,t=np.array(a).T
 out.append([k,b,m,len(e),sum(e<=3),sum(e<=5),np.median(e),np.isfinite(h).sum(),sum(h<=5),np.median(t)])
save('direction_stats','test bank mode trials sr3_count sr5_count median_error manual_n manual_sr5_count median_ms',out)
# Paired bootstrap across series. Every selected series retains its 10 pairs and all six tests.
d=collections.defaultdict(dict)
for v,i,k,b,m,_,e,h,t in rows:d[v,i,k][b,m]=e
series=sorted({x[0] for x in d})
rng=np.random.default_rng(42)
draw=rng.integers(15,size=(5000,15))
out=[]
for base in [1,2,5]:
 for limit in [3,5]:
  delta=np.array([np.mean([int(a[7,'count']<=limit)-int(a[base,'count']<=limit) for (z,i,k),a in d.items() if z==v]) for v in series])*100
  out.append([base,limit,delta.mean(),*np.percentile(delta[draw].mean(axis=1),[2.5,97.5]),sum(delta>0),sum(delta<0)])
save('direction_bootstrap','baseline threshold gain_pp low high improved worse',out)

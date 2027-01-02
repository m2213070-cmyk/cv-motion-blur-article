"""Run in the repository root with Python 3.10+ and NumPy."""
import csv, json, numpy as np
from pathlib import Path
from collections import defaultdict
def read(name):
 with open(name,encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def key(a):return a['video'],int(a['frame']),int(a['reference'])
def pts(a):return np.array([[float(a[c+str(i)]) for c in 'xy'] for i in range(1,5)])
lk={key(a):a for a in read('video_points.csv') if a['valid']=='1'}
nc={key(a):a for a in read('ncc150.csv')}
groups=defaultdict(list); seen=set();rows=[];fixed=[]
for file in ['review20_20.csv','manual_1.csv']:
 for a in read(file):
  k=key(a);assert a['status']=='ok' and k in lk and k in nc and k not in seen;seen.add(k)
  group='extra' if file=='manual_1.csv' else ('flagged' if nc[k]['review']=='1' else 'control')
  p=pts(a);assert ((p>=0)&(p<[480,640])).all()
  order='1234'
  if k==('v55',33,27):
   # Self-intersecting click order TL TR BL BR; match the reference order TL TR BR BL.
   assert p[2,0]<p[3,0] and p[2:,1].min()>p[:2,1].max()
   p=p[[0,1,3,2]];order='1243'
  d=np.roll(p,-1,axis=0)-p
  assert (d[:,0]*np.roll(d[:,1],-1)>d[:,1]*np.roll(d[:,0],-1)).all()
  fixed.append([*k,group,order,*p.flatten()])
  for method,auto in [('LK',lk[k]),('NCC',nc[k])]:
   e=np.linalg.norm(p-pts(auto),axis=1)
   groups[group,method].append(e)
   if group!='extra':groups['review20',method].append(e)
   rows.append([*k,group,method,*e,e.mean(),e.max()])
def write(name,head,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(head.split());w.writerows(rows)
write('manual_ordered','video frame reference group click_order x1 y1 x2 y2 x3 y3 x4 y4',fixed)
write('manual_errors','video frame reference group method d1 d2 d3 d4 mean_px max_px',rows)
stats=[]
for keypair,v in groups.items():
 e=np.array(v);m=e.mean(axis=1)
 stats.append([*keypair,len(e),e.size,e.mean(),np.median(e),np.median(m),sum(m<=3),sum(m<=5),sum(e.max(axis=1)<=5)])
write('manual_summary','group method pairs points mean_point_px median_point_px median_pair_mean_px pairs_mean_le3 pairs_mean_le5 pairs_max_le5',stats)

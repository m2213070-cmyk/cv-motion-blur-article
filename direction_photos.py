"""Repeat the six conditions on the manually annotated photo pairs."""
from direction_run import kernel,cv,np,csv,align
from video_summary import point,projected,dist
import collections
cv.setRNGSeed(42)
orb=cv.ORB_create(nfeatures=2000)
def extract(a,b):
 p,d=orb.detectAndCompute(cv.filter2D(a,-1,kernel(b),borderType=cv.BORDER_REFLECT_101),None)
 return cv.KeyPoint_convert(p) if p else np.empty((0,2)),d
marks={(r['scene'],r['frame']):point(r) for r in csv.DictReader(open('dataset/points.csv',encoding='utf-8-sig'))}
cnt=collections.Counter()
with open('direction_photos.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('pair test bank selected inliers error success'.split())
 for p in csv.DictReader(open('dataset/pairs.csv',encoding='utf-8-sig')):
  s,r,t=p['object_id'],p['reference_frame'],p['target_frame']
  a,b=[cv.imread(f'dataset/{s}_{j}.png',0) for j in (r,t)]
  refs={k:extract(a,k) for k in 'H1 H21 H5 H11 H15 V21 D21'.split()}
  for k in 'H1 H13 H17 H21 V17 D17'.split():
   target=extract(b,k)
   runs=[(key,align(source,target,cv.NORM_HAMMING)) for key,source in refs.items()]
   for n in (1,2,5,7):
    key,z=max(runs[:n],key=lambda item:item[1][1])
    q=projected(marks[s,r],{'h'+str(i):v for i,v in enumerate(z[2:])})
    e=dist(marks[s,t],q) if q is not None else float('inf')
    w.writerow([p['pair_id'],k,n,key,z[1],e,int(e<=5)])
    cnt[n]+=int(e<=5)
print(cnt)

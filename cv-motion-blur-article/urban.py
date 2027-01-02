from video_labels import label
from direction_run import cv,np,align,kernel,csv,ThreadPoolExecutor
import glob,hashlib
anchors={3750:[312,193,356,193,365,350,312,351],3765:[160,83,237,95,235,219,156,217],3780:[144,59,399,61,398,141,145,141],3782:[110,29,422,34,418,134,113,130],3786:[172,133,262,91,262,183,168,210],3788:[136,129,314,30,318,101,135,202]}
def frames(v):return [cv.imread(f,0) for f in sorted(glob.glob(f'urban/{v}_*.jpg'))]
def run(v):
 a=frames(v);r=len(a)//2;p=np.float32(anchors[v]).reshape(4,2)
 rows=[];valid=[];out=[]
 for j,g in enumerate(a):
  q,fb,gap,ok=label(a,r,p,j)
  ok=ok and bool((q[:,1]<g.shape[0]).all())
  if ok and r!=j:valid.append(j)
  rows.append([v,r,j,int(ok),0,fb,gap,hashlib.sha256(g.tobytes()).hexdigest(),*q.ravel()])
 print(v,len(a),len(valid),flush=True)
 cv.setRNGSeed(42)
 model=cv.ORB_create(nfeatures=2000)
 def features(g,k):
  x,d=model.detectAndCompute(cv.filter2D(g,-1,kernel(k)),None)
  return cv.KeyPoint_convert(x) if x else np.empty((0,2)),d
 bank={k:features(a[r],k) for k in 'H1 H21 H5 H11 H15 V21 D21'.split()}
 for idx in np.linspace(0,len(valid)-1,min(10,len(valid))).round().astype(int):
  j=valid[idx];rows[j][4]=1
  q=np.array(rows[j][-8:]).reshape(4,2)
  for k in ['H1','D17','D9','D13']:
   t=features(a[j],k); trials=[]
   for b,f in bank.items():
    z=align(f,t,cv.NORM_HAMMING)
    e=np.inf
    if z[2]!='':
     h=np.array(z[2:]).reshape(3,3);x=p@h[:,:2].T+h[:,2]
     if np.min(abs(x[:,2]))>1e-10:e=np.linalg.norm(x[:,:2]/x[:,2:]-q,axis=1).mean()
    trials.append([v,j,k,b,*z,e])
   best=max(trials,key=lambda t:t[5] if t[6]!='' else -1)
   out.extend([*t,int(t is best)] for t in trials)
 return rows,out
if __name__=='__main__':
 with ThreadPoolExecutor(4) as pool,open('urban_points.csv','w',newline='') as f,open('urban_results.csv','w',newline='') as g:
  w=csv.writer(f);z=csv.writer(g)
  w.writerow('video ref frame valid sample fb gap sha256 x1 y1 x2 y2 x3 y3 x4 y4'.split())
  z.writerow('video frame test variant matches inliers h0 h1 h2 h3 h4 h5 h6 h7 h8 error chosen'.split())
  for rows,out in pool.map(run,anchors):w.writerows(rows);z.writerows(out)

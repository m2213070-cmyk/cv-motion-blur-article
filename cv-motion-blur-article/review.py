import numpy as np,csv,ast
def read(n):return list(csv.DictReader(open(n+'.csv')))
def pt(r):return np.array([float(r[c+str(i)]) for i in range(1,5) for c in 'xy']).reshape(4,2)
P=ast.literal_eval(open('airport.py').read().split('P=')[1].splitlines()[0])
v={(r['video'],r['frame']):pt(r) for r in read('urban_points')}
m={(r['id'],r['frame']):pt(r) for r in read('CV_review')}
for photo in [False,True]:
 ds=[]
 for (i,j),q in m.items():
  if bool(j)==photo:continue
  p=np.array(P[int(i)]).reshape(4,2) if photo else v[i,j]
  d=np.linalg.norm(p-q,axis=1);ds.extend(d);print(i,j,d.round(1))
 print(np.mean(ds),np.median(ds))
 out=[]
 for r in read('airport' if photo else 'urban_results'):
  k=(r['target'],'') if photo else (r['video'],r['frame'])
  if k not in m:continue
  p=m[r['source'],''] if photo else v[k[0],next(x['ref'] for x in read('CV_review') if x['id']==k[0])]
  e=np.inf
  if r['h0']:
   h=np.array([float(r['h'+str(i)]) for i in range(9)]).reshape(3,3)
   z=p@h[:,:2].T+h[:,2];e=np.linalg.norm(z[:,:2]/z[:,2:]-m[k],axis=1).mean()
  for mode,ok in enumerate([r['variant']=='H1',r['chosen']=='1']):
   if ok:out.append([*k,r['test'],mode,float(r['error']),e])
 with open(('photo' if photo else 'city')+'_review.csv','w') as f:
  w=csv.writer(f);w.writerow('id frame test bank_index original manual'.split());w.writerows(out)
 for t in ['H1','D9','D13','D17']:
  a=np.array([x[-2:] for x in out if x[2]==t]).reshape(-1,2,2)
  print(t,a[:,:,1].round(2).tolist() if photo else (a<=5).sum(0).tolist())

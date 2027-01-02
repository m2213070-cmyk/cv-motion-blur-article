import csv,numpy as np
def read(n):return list(csv.DictReader(open(n+'.csv')))
def key(r):return r['video'],r['frame']
m=read('urban_manual66')
P={key(r):np.array([[float(r[c+str(i)]) for c in 'xy'] for i in range(1,5)]) for r in m}
R={v:j for (v,j),r in zip(P,m) if r['is_ref']=='1'}
assert len(P)==66 and len(R)==6 and all(r['status']=='marked' for r in m)
def project(r):
 v,j=key(r);p=P[v,R[v]]
 if not r['h0']:return np.full((4,2),np.inf)
 h=np.array([r['h'+str(i)] for i in range(9)],float).reshape(3,3)
 x=p@h[:,:2].T+h[:,2]
 return x[:,:2]/x[:,2:]
A={}
for r in read('urban_results'):
 v,j=key(r);k=(v,j,r['test']);e=np.linalg.norm(project(r)-P[v,j],axis=1).mean()
 a=A.setdefault(k,[None,None])
 if r['variant']=='H1':a[0]=(e,r)
 if r['chosen']=='1':a[1]=(e,r)
assert len(A)==240
if __name__=='__main__':
 for t in ['H1','D9','D13','D17','all']:
  x=np.array([[a,b] for (_,_,s),((a,_),(b,_)) in A.items() if s==t or t=='all'])
  print(t,(x<=5).sum(0),np.median(x,0))
 for k,((a,_),(b,_)) in A.items():
  if (a<=5)!=(b<=5):print(k,round(a,2),round(b,2))
if __name__=='__main__':
 rows=read('urban_results')
 saved=read('urban_manual_results')
 assert len(rows)==len(saved)==1680
 for r,s in zip(rows,saved):
  assert (key(r),r['test'],r['variant'])==(key(s),s['test'],s['variant'])
  e=np.linalg.norm(project(r)-P[key(r)],axis=1).mean()
  assert np.isclose(e,float(s['manual_error']))
 with open('manual60_summary.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow('condition threshold n orb seven corrected lost median_orb median_seven'.split())
  for t in ['H1','D9','D13','D17','all']:
   x=np.array([[a,b] for (_,_,s),((a,_),(b,_)) in A.items() if s==t or t=='all'])
   for h in [3,5,10]:
    a,b=(x<=h).T
    w.writerow([t,h,len(x),sum(a),sum(b),sum(~a&b),sum(a&~b),*np.median(x,0)])

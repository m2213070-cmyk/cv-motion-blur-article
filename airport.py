from direction_run import cv,np,align,kernel,csv
import matplotlib.pyplot as plt
P={3713:[291,132,370,57,380,325,295,349],3714:[308,134,385,57,401,328,316,352],3715:[139,36,231,123,227,357,126,330],3716:[120,50,213,136,207,371,106,342]}
fig,axes=plt.subplots(2,2,figsize=(6.6,4.6))
model=cv.ORB_create(nfeatures=2000)
def feat(i,b):
 g=cv.imread(f'urban/airport{i}.png',0)
 x,d=model.detectAndCompute(cv.filter2D(g,-1,kernel(b)),None)
 return cv.KeyPoint_convert(x),d
cv.setRNGSeed(42)
with open('airport.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('source target test variant matches inliers h0 h1 h2 h3 h4 h5 h6 h7 h8 error chosen'.split())
 for row,i in enumerate((3713,3715)):
  p,q=[np.float64(P[j]).reshape(4,2) for j in (i,i+1)]
  bank={b:feat(i,b) for b in 'H1 H21 H5 H11 H15 V21 D21'.split()}
  for k in ['H1','D9','D13','D17']:
   t=feat(i+1,k);trials=[]
   for b,s in bank.items():
    z=align(s,t,cv.NORM_HAMMING)
    e=np.inf
    if z[2]!='':
     H=np.array(z[2:]).reshape(3,3);x=p@H[:,:2].T+H[:,2]
     if np.min(abs(x[:,2]))>1e-10:e=np.linalg.norm(x[:,:2]/x[:,2:]-q,axis=1).mean()
    trials.append([i,i+1,k,b,*z,e])
   best=max(trials,key=lambda t:t[5] if t[6]!='' else -1)
   print(i,k,trials[0][-1],best[-1],best[3])
   w.writerows([*t,int(t is best)] for t in trials)
  for col,a in enumerate(axes[row]):
   pts=[p,q][col][[0,1,2,3,0]]
   a.imshow(cv.imread(f'urban/airport{i+col}.png',0),cmap='gray',vmin=0,vmax=255)
   a.plot(*pts.T,'o-',color='#ffbd00',lw=1.6,ms=4,mec='black',mew=.55)
   a.text(.03,.93,str(i+col),transform=a.transAxes,ha='left',va='top',color='white',fontsize=12,bbox=dict(facecolor='black',alpha=.75,pad=3))
   a.axis('off');a.set_ylim(386,6);a.set_xlim(0,480)
fig.subplots_adjust(0,0,1,1,.02,.03)
fig.savefig('airport.pdf',bbox_inches='tight',pad_inches=0)

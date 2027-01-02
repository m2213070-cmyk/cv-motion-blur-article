"""Reproduce the scientific plates and paired audit in the article. Run in repository root."""
import csv, zipfile, numpy as np, cv2 as cv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from direction_run import kernel
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'pdf.fonttype':42,'text.color':'#132d42'})
def read(file):
 with open(file+'.csv',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
p={};ref={}
for r in read('video_points'):
 if r['valid']=='1':
  v=r['video'];ref[v]=int(r['reference'])
  p[v,int(r['frame'])]=np.array([[float(r[c+str(i)]) for c in 'xy'] for i in range(1,5)])
def image(v,i):
 name=f'{v}/{i:03}.jpg'
 for j in range(1,5):
  with zipfile.ZipFile('frames_%d.zip'%j) as z:
   if name in z.namelist():return cv.imdecode(np.frombuffer(z.read(name),np.uint8),0)
 raise KeyError(name)
def plot(ax,img,center,w,h):
 x,y=center; x=np.clip(x,w/2,img.shape[1]-w/2);y=np.clip(y,h/2,img.shape[0]-h/2)
 ax.imshow(img,cmap='gray',vmin=0,vmax=255,interpolation='bilinear')
 ax.set(xlim=(x-w/2,x+w/2),ylim=(y+h/2,y-h/2));ax.axis('off')
def contour(ax,a,pred=False,points=False):
 q=np.vstack((a,a[0]))
 ax.plot(*q.T,color='#ff922c' if pred else '#2fffe2',lw=1.8,ls=(0,(4,2)) if pred else '-',marker='o' if points else None,ms=4,path_effects=[pe.Stroke(linewidth=3.1,foreground='#0e1e2a'),pe.Normal()])
def save(name):
 plt.savefig(name+'.pdf',bbox_inches='tight',pad_inches=.03,dpi=240);plt.close()
fig,axes=plt.subplots(2,2,figsize=(6.1,3.8))
fig.subplots_adjust(wspace=.04,hspace=.22,left=.01,right=.99,top=.93,bottom=0)
for row,v in enumerate(['v54','v02']):
 a=p[v,ref[v]];img=image(v,ref[v])
 for col,w in enumerate([480,max(1.67*np.ptp(a[:,0]),2.65*np.ptp(a[:,1]))]):
  ax=axes[row,col];plot(ax,img,a.mean(0),w,w*.54);contour(ax,a,points=col==1)
  if row==0:ax.set_title(['Участок фасада','Контрольные точки'][col],fontsize=13)
  if not col:ax.text(.97,.92,v+'  ·  '+('день' if row==0 else 'ночь'),transform=ax.transAxes,ha='right',va='top',color='white',fontsize=11,bbox=dict(facecolor='#0e2031',alpha=.9,edgecolor='none',pad=3))
save('facades')
fig,axes=plt.subplots(2,2,figsize=(6,3.75))
fig.subplots_adjust(wspace=.03,hspace=.22,left=.01,right=.99,top=.93,bottom=0)
img=image('v54',12)
for ax,k,title in zip(axes.flat,['H1','H17','V17','D17'],['Без добавленного смаза','По горизонтали','По вертикали','По диагонали']):
 plot(ax,cv.filter2D(img,-1,kernel(k),borderType=cv.BORDER_REFLECT_101),(102,310),190,97)
 ax.set_title(title,fontsize=12,pad=4)
save('directions')
raw={(r['video'],int(r['target']),r['test'],r['variant']):r for r in read('direction_raw')}
pairs={}
for r in read('direction_pairs'):
 if r['mode']=='count':pairs.setdefault((r['video'],int(r['target']),r['test']),{})[int(r['bank'])]=r
def e(z,b):return float(pairs[z][b]['error'])
def delta(z):
 v,i,_=z
 return np.linalg.norm(p[v,i]-p[v,ref[v]],axis=1).mean()
assert len(pairs)==900
with open('paired_audit.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('group trials base_ok seven_ok corrected lost both_ok both_failed'.split())
 for label,subset in [('all',list(pairs)),('motion_gt5',[z for z in pairs if delta(z)>5]),('motion_le5',[z for z in pairs if delta(z)<=5])]+[(k,[z for z in pairs if z[2]==k]) for k in sorted({z[2] for z in pairs})]:
  x,y=np.array([[e(z,1)<=5,e(z,7)<=5] for z in subset]).T
  w.writerow([label,len(x),sum(x),sum(y),sum(~x&y),sum(x&~y),sum(x&y),sum(~x&~y)])
fig,axes=plt.subplots(2,2,figsize=(6.15,5.25))
fig.subplots_adjust(wspace=.04,hspace=.30,left=.03,right=.99,top=.84,bottom=.10)
for row,i in enumerate([12,48]):
 z=('v54',i,'D17');q=p['v54',i]
 img=cv.filter2D(image('v54',i),-1,kernel('D17'),borderType=cv.BORDER_REFLECT_101)
 for col,b in enumerate((1,7)):
  r=raw[z+(pairs[z][b]['selected'],)];H=np.array([r['h'+str(j)] for j in range(9)],float).reshape(3,3)
  a=cv.perspectiveTransform(p['v54',25][None,:,:],H)[0]
  assert abs(np.linalg.norm(a-q,axis=1).mean()-e(z,b))<1e-5
  ax=axes[row,col];plot(ax,img,q.mean(0),92,66);contour(ax,q);contour(ax,a,True)
  ax.set_title(('Кадр %d   ·   %.2f пикс.'%(i,e(z,b))).replace('.',',',1),fontsize=12,pad=4)
for x,t in zip((.264,.75),('Исходный ORB','Выбор из 7 версий')):fig.text(x,.954,t,ha='center',weight='bold',fontsize=13)
fig.legend([Line2D([],[],c='#007e78',lw=2),Line2D([],[],c='#dd6900',lw=2,ls='--')],['Разметка','Перенесённый контур'],loc='lower center',ncol=2,frameon=False,fontsize=11)
save('comparison')
# Recompute the selected transformations for the independent images and verify against saved errors.
from video_eval import align
cv.setRNGSeed(42)
orb=cv.ORB_create(nfeatures=2000)
def extract(a,b):
 q=cv.filter2D(a,-1,kernel(b),borderType=cv.BORDER_REFLECT_101)
 kp,d=orb.detectAndCompute(q,None)
 return q,(cv.KeyPoint_convert(kp),d)
points={(r['scene'],r['frame']):np.array([[float(r[c+str(i)]) for c in 'xy'] for i in range(1,5)]) for r in read('dataset/points')}
saved={(r['pair'],r['test']):r for r in read('direction_photos') if r['bank']=='7'}
fig,axes=plt.subplots(3,2,figsize=(6,6.45))
fig.subplots_adjust(wspace=.03,hspace=.22,left=.01,right=.99,top=.95,bottom=.01)
for row,(s,name,width) in enumerate([('obj_001','Страница',625),('posters','Плакат',375),('cafe_tiles','Колонна',250)]):
 x,y=[cv.imread('dataset/'+s+'_'+n+'.png',0) for n in ('00','01')]
 for col,k in enumerate(['H21','D17']):
  ax=axes[row,col];rec=saved[s+'_00_01',k]
  img,t=extract(y,k)
  z=align(extract(x,rec['selected'])[1],t,cv.NORM_HAMMING)
  q=points[s,'01']
  a=cv.perspectiveTransform(points[s,'00'][None,:,:],np.array(z[2:]).reshape(3,3))[0]
  assert abs(np.linalg.norm(a-q,axis=1).mean()-float(rec['error']))<1e-4
  center=(a.mean(0)+q.mean(0))/2
  if s=='posters': center[0]=width/2
  plot(ax,img,center,width,width*.60)
  contour(ax,q);contour(ax,a,True)
  ax.set_title(name+'  ·  '+('%.2f'%float(rec['error'])).replace('.',',')+' пикс.',fontsize=11.8,pad=3)
for x,t in zip((.25,.75),('По горизонтали, 21','По диагонали, 17')):fig.text(x,.988,t,ha='center',weight='bold',fontsize=12)
save('objects')

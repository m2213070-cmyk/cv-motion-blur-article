"""Run alongside frames_1.zip ... frames_4.zip and video_points.csv. Requires numpy, scipy, Pillow."""
import io,zipfile,csv,random
import numpy as np
from scipy.signal import fftconvolve
from PIL import Image
files={n:z for k in range(1,5) for z in [zipfile.ZipFile(f'frames_{k}.zip')] for n in z.namelist()}
def im(v,i):
 n=f'{v}/{i:03}.jpg'
 return np.array(Image.open(io.BytesIO(files[n].read(n))).convert('L'),float)
refs={};g={};rng=random.Random(2213070)
for a in list(csv.reader(open('video_points.csv')))[1:]:
 v,i,j,_,ok=a[:5]
 if i==j:refs[v]=(int(i),np.array(a[8:],float).reshape(4,2).astype(int))
 elif ok=='1':g.setdefault(v,{})[int(i)]=np.array(a[8:],float).reshape(4,2)
sample={v:rng.sample(list(g[v]),10) for v in g}
def locate(A,B,x,y):
 t=A[y-12:y+13,x-12:x+13];t=t-t.mean()
 l=max(0,x-44);u=max(0,y-44);b=B[u:y+45,l:x+45]
 def sums(m):return fftconvolve(m,np.ones_like(t),'valid')
 s=fftconvolve(b,t[::-1,::-1],'valid')/np.sqrt(np.maximum(1e-10,(sums(b*b)-sums(b)**2/t.size)*(t*t).sum()))
 j,i=np.unravel_index(s.argmax(),s.shape)
 return [l+i+12,u+j+12],s[j,i]
out=[]
for k in range(10):
 for v in g:
  i=sample[v][k];j,p=refs[v];A=im(v,j);B=im(v,i)
  xy,s=zip(*(locate(A,B,x,y) for x,y in p))
  err=np.linalg.norm(np.array(xy)-g[v][i],axis=1)
  out.append([len(out)+1,v,i,j,*np.ravel(xy),round(min(s),4),round(err.mean(),4),round(err.max(),4),int(err.max()>2)])
with open('ncc150.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('task video frame reference x1 y1 x2 y2 x3 y3 x4 y4 min_ncc mean_difference_px max_difference_px review'.split());w.writerows(out)
print([r[0] for r in out if r[-1]],np.median([r[-3] for r in out]))

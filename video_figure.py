"""Generate Fig. 4 from paired observations and measured projections."""
from video_summary import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def draw():
    video='v54';target=12
    pts={(r['video'],int(r['frame'])):r for r in read('video_points.csv')}
    ref=int(pts[video,target]['reference'])
    p=point(pts[video,ref]);q=point(pts[video,target])
    frames=next(a for v,a in clips() if v==video)
    image=cv.filter2D(frames[target],-1,np.full((1,21),1/21,np.float32),borderType=cv.BORDER_REFLECT_101)
    pairs={int(r['reference_kernel']):r for r in read('video_full.csv') if r['video']==video and int(r['target'])==target and r['target_kernel']=='21'}
    fig,axes=plt.subplots(2,2,figsize=(7.2,4.65),gridspec_kw={'height_ratios':[1.15,1]})
    for ax,a,points,title in zip(axes[0],[frames[ref],frames[target]],[p,q],['Опорный кадр','Целевой кадр до смаза']):
        ax.imshow(a,cmap='gray',vmin=0,vmax=255)
        ax.set_xlim(0,479);ax.set_ylim(413,182)
        ax.plot(*points[[0,1,2,3,0]].T,color='#00ffb7',marker='o',ms=4,lw=2)
        ax.set_title(title,fontsize=14)
    for ax,k in zip(axes[1],[1,21]):
        y=projected(p,pairs[k]);err=dist(q,y)
        ax.imshow(image,cmap='gray',vmin=0,vmax=255)
        ax.set_xlim(0,109);ax.set_ylim(344,276)
        ax.plot(*q[[0,1,2,3,0]].T,color='#00ffb7',lw=2.1,marker='o',ms=4)
        ax.plot(*y[[0,1,2,3,0]].T,color='#ffb133',lw=2.3,ls='--',marker='x',ms=6,mew=2)
        ax.set_title(('Без фильтра' if k==1 else 'С фильтром')+f'  ·  {err:.2f} пикс.'.replace('.',',',1),fontsize=14)
    for ax in axes.ravel():ax.axis('off')
    fig.tight_layout(pad=.25,w_pad=.6,h_pad=.8)
    fig.savefig(ROOT/'video_example.png',dpi=230,bbox_inches='tight',pad_inches=.03)
if __name__=='__main__':draw()

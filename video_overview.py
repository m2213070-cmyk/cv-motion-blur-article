"""Show one reference frame from each clip with its four control points."""
from video_summary import clips, read, point, ROOT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    records={r['video']:r for r in read('video_points.csv') if r['frame']==r['reference']}
    fig,axes=plt.subplots(3,5,figsize=(12,10.5))
    for (v,a),ax in zip(clips(),axes.flat):
        r=records[v]
        p=point(r)
        ax.imshow(a[int(r['frame'])],cmap='gray',vmin=0,vmax=255)
        ax.plot(*p[[0,1,2,3,0]].T,color='#00ffc5',lw=1.6,marker='o',ms=2.2)
        ax.set_title(f"{v}  ·  кадр {r['frame']}",fontsize=12)
        ax.axis('off')
    fig.tight_layout(pad=.5,w_pad=.2,h_pad=1)
    fig.savefig(ROOT/'video_overview.jpg',dpi=145,bbox_inches='tight',pad_inches=.05)
if __name__=='__main__':main()

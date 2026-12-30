"""Generate control points on original, unblurred frames. No model predictions are used."""
from video_eval import clips, ROOT, cv, np, csv
from pathlib import Path
import argparse, hashlib

# Manually selected locations on a single facade in the middle frame, in px.
# Order clockwise, starting near the upper left. These are control points, not object boxes.
anchors={
'v02':[200,383,317,384,317,413,200,415],
'v53':[36,316,80,309,80,342,36,345],
'v54':[30,296,73,291,73,327,30,329],
'v55':[32,312,77,306,77,337,32,340],
'v56':[41,297,100,288,100,318,41,323],
'v58':[38,296,93,288,93,316,38,322],
'v60':[282,350,348,356,348,383,282,379],
'v62':[161,430,245,423,245,459,161,462],
'v63':[174,435,252,428,252,466,174,468],
'v64':[160,416,239,409,239,445,160,449],
'v65':[112,398,136,395,136,419,112,422],
'v67':[99,411,125,408,125,432,99,435],
'v68':[99,405,126,402,126,426,99,429],
'v70':[163,334,280,333,280,365,163,366],
'v71':[151,351,281,348,281,382,151,384]}
def flow(a,b,p,window):
    q,s,_=cv.calcOpticalFlowPyrLK(a,b,p,None,winSize=(window,window),maxLevel=3,
                              criteria=(cv.TERM_CRITERIA_COUNT|cv.TERM_CRITERIA_EPS,30,.01))
    return q,bool(s.all())
def label(a,r,p,j):
    if j==r:return p,0.,0.,True
    q,s=flow(a[r],a[j],p,21)
    back,t=flow(a[j],a[r],q,21)
    mid=(j+r)//2
    h,u=flow(a[r],a[mid],p,15)
    alt,w=flow(a[mid],a[j],h,15)
    fb=float(np.max(np.linalg.norm(back-p,axis=1)))
    gap=float(np.max(np.linalg.norm(q-alt,axis=1)))
    ok=s and t and u and w and fb<=1 and gap<=1.5 and cv.isContourConvex(q) and (q>=0).all() and (q<[480,640]).all()
    return q,fb,gap,bool(ok)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('video_points.csv'))
    args=parser.parse_args()
    with args.output.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['video','frame','reference','sample','valid','max_fb_px','max_alt_px','sha256_gray']+[f'{axis}{i}' for i in range(1,5) for axis in 'xy'])
        for v,a in clips():
            r=len(a)//2
            p=np.float32(anchors[v]).reshape(4,2)
            sel=[0,len(a)//4,3*len(a)//4,len(a)-1]
            total=0;bad=[]
            for j,img in enumerate(a):
                q,fb,gap,ok=label(a,r,p,j)
                total+=int(ok)
                if j in sel and not ok:bad.append([j,round(fb,1),round(gap,1)])
                writer.writerow([v,j,r,int(j in sel),int(ok),round(fb,4),round(gap,4),hashlib.sha256(img.tobytes()).hexdigest(),*q.ravel()])
            print(v,total,len(a),bad,flush=True)

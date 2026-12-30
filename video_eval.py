"""Reproduce the video experiment. Run in repository root with the four frame zips."""
import sys, csv, zipfile, time, argparse
from pathlib import Path
import cv2 as cv
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'pot280'))
cv.setNumThreads(1)

def clips():
    for path in sorted(ROOT.glob('frames_?.zip')):
        with zipfile.ZipFile(path) as z:
            for v in sorted({s.split('/')[0] for s in z.namelist()}):
                names=sorted(s for s in z.namelist() if s.startswith(v+'/'))
                yield v,[cv.imdecode(np.frombuffer(z.read(s),np.uint8),0) for s in names]

def align(source, target, norm):
    a,d=source
    b,e=target
    if d is None or e is None: return [0,0]+['']*9
    m=cv.BFMatcher(norm,crossCheck=True).match(d,e)
    if len(m)<4:return [len(m),0]+['']*9
    x=np.float32([a[p.queryIdx] for p in m])
    y=np.float32([b[p.trainIdx] for p in m])
    h,mask=cv.findHomography(x,y,cv.RANSAC,3.)
    if h is None or not np.isfinite(h).all():return [len(m),0]+['']*9
    return [len(m),int(mask.sum()),*h.flatten()]

def run(args):
    import torch
    from cv_compare_models import load_extractors
    from cv_blur_pilot import motion_blur
    torch.set_num_threads(4)
    cv.setRNGSeed(42)
    nets=load_extractors(args.superpoint,args.xfeat)
    start=time.time()
    with torch.inference_mode(),args.output.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['video','reference','target','method','target_kernel','reference_kernel','matches','inliers']+['h'+str(i) for i in range(9)])
        for v,a in clips():
            r=len(a)//2
            for m,(extract,norm) in nets.items():
                refs={k:extract(motion_blur(a[r],k)) for k in (1,21)}
                for j in [0,len(a)//4,3*len(a)//4,len(a)-1]:
                    for k in [1,5,11,21]:
                        target=extract(motion_blur(a[j],k))
                        for b in ([1,21] if k==21 else [1]):
                            w.writerow([v,r,j,m,k,b,*align(refs[b],target,norm)])
            f.flush()
            print(v,round(time.time()-start,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--superpoint',type=Path,required=True)
    p.add_argument('--xfeat',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('video_predictions.csv'))
    run(p.parse_args())

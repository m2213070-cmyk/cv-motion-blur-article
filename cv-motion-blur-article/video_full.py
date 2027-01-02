"""Evaluate both ORB candidates at six target blur lengths. No labels enter the selection."""
from video_eval import cv,np,clips,align,csv,ROOT
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, time

def series(item):
    v,a,r,targets=item
    cv.setRNGSeed(42)
    model=cv.ORB_create(nfeatures=2000)
    def extract(img,k):
        b=cv.filter2D(img,-1,np.full((1,k),1/k,dtype=np.float32),borderType=cv.BORDER_REFLECT_101)
        p,d=model.detectAndCompute(b,None)
        return cv.KeyPoint_convert(p) if p else np.empty((0,2)),d
    refs={k:extract(a[r],k) for k in (1,21)}
    for j in targets:
        for k in (1,5,11,15,17,21):
            t=extract(a[j],k)
            for b,ref in refs.items():
                yield [v,r,j,'ORB',k,b,*align(ref,t,cv.NORM_HAMMING)]

def calculate(item):
    return list(series(item))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('video_full.csv'))
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    with (ROOT/'video_points.csv').open() as f:
        keep={(r['video'],int(r['frame'])) for r in csv.DictReader(f) if r['valid']=='1'}
    def jobs():
        for v,a in clips():
            r=len(a)//2
            yield v,a,r,[j for j in range(len(a)) if j!=r and (v,j) in keep]
    start=time.time()
    with args.output.open('w',newline='') as f,ThreadPoolExecutor(args.workers) as pool:
        w=csv.writer(f)
        w.writerow(['video','reference','target','method','target_kernel','reference_kernel','matches','inliers']+['h'+str(i) for i in range(9)])
        for rows in pool.map(calculate,jobs()):
            w.writerows(rows)
            f.flush()
            print(rows[0][0],round(time.time()-start,1),flush=True)
if __name__=='__main__':main()

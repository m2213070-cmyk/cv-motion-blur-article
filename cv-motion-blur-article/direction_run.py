"""Generate candidates without using target control points. Run from repository root."""
from video_eval import cv,np,clips,align,csv
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
def kernel(tag):
    n=int(tag[1:])
    a={'H':np.ones((1,n)),'V':np.ones((n,1)),'D':np.eye(n)}[tag[0]]
    return np.float32(a/n)
def process(item):
    v,a=item
    cv.setRNGSeed(42)
    model=cv.ORB_create(nfeatures=2000)
    def extract(img,b):
        q=cv.filter2D(img,-1,kernel(b),borderType=cv.BORDER_REFLECT_101)
        p,d=model.detectAndCompute(q,None)
        return cv.KeyPoint_convert(p) if p else np.empty((0,2)),d
    r=len(a)//2
    bank={b:extract(a[r],b) for b in 'H1 H21 H5 H11 H15 V21 D21'.split()}
    rows=[]
    for i in sample[v]:
        for k in 'H1 H13 H17 H21 V17 D17'.split():
            start=perf_counter()
            t=extract(a[i],k)
            t0=perf_counter()
            for b,ref in bank.items():
                z=align(ref,t,cv.NORM_HAMMING)
                rows.append([v,r,i,k,b,*z,1000*(t0-start),1000*(perf_counter()-start)])
    return rows
if __name__=='__main__':
    sample={}
    for x in csv.DictReader(open('ncc150.csv')):
        sample.setdefault(x['video'],[]).append(int(x['frame']))
    with open('direction_raw.csv','w',newline='') as f,ThreadPoolExecutor(4) as pool:
        w=csv.writer(f)
        w.writerow('video reference target test variant matches inliers h0 h1 h2 h3 h4 h5 h6 h7 h8 feature_ms cumulative_ms'.split())
        for rows in pool.map(process,clips()):
            w.writerows(rows);f.flush();print(rows[0][0],flush=True)

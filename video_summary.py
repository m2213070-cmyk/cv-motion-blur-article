"""Audit uniqueness, pair coverage and success rates without downloading the networks."""
import csv, hashlib, argparse
from collections import defaultdict, Counter
from video_eval import ROOT, np, cv, clips
from pathlib import Path

def read(name):
    with (ROOT/name).open() as f:return list(csv.DictReader(f))

def point(row):
    return np.float64([[row['x'+str(i)],row['y'+str(i)]] for i in range(1,5)])

def projected(p,row):
    if not row['h0']:return None
    h=np.array([float(row['h'+str(i)]) for i in range(9)]).reshape(3,3)
    r=np.c_[p,np.ones(len(p))] @ h.T
    z=r[:,2]
    if min(abs(z))<1e-8 or min(z)*max(z)<=0:return None
    return r[:,:2]/z[:,None]

def dist(a,b):return float(np.linalg.norm(a-b,axis=1).mean())

def choose(rows,fields):
    # Propose both homographies for each target, then retain the one supported
    # by more inliers. In a tie retain the original reference. No errors used.
    pairs=defaultdict(dict)
    for r in rows:
        key=tuple(r[i] for i in fields)
        k=int(r.get("reference_kernel",r.get("ref_kernel")))
        assert k not in pairs[key]
        pairs[key][k]=r
    for v in pairs.values():assert set(v)=={1,21}
    return [v[21] if int(v[21]['inliers'])>int(v[1]['inliers']) else v[1] for v in pairs.values()]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check-images',action='store_true')
    parser.add_argument('--output',type=Path,default=Path('video_scores.csv'))
    opt=parser.parse_args()
    frames=read('video_points.csv')
    records={(r['video'],int(r['frame'])):r for r in frames}
    assert len(records)==len(frames)==len(set(r['sha256_gray'] for r in frames))
    if opt.check_images:
        hashes={(v,i):hashlib.sha256(im.tobytes()).hexdigest() for v,a in clips() for i,im in enumerate(a)}
        assert hashes=={k:r['sha256_gray'] for k,r in records.items()}
    allpairs={k for k,r in records.items() if r['valid']=='1' and r['reference']!=r['frame']}
    subset={k for k in allpairs if records[k]['sample']=='1'}
    print('Frames, usable pairs, sample:',len(records),len(allpairs),len(subset))
    scores=defaultdict(dict)
    full=read('video_full.csv')
    chosen=choose(full,('video','target','target_kernel'))
    assert len(full)==len(allpairs)*12==2*len(chosen)
    assert len(subset)==56 and len(allpairs)==1020 and len(records)==1065
    assert len(read('video_predictions.csv'))==900
    with opt.output.open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['set','video','ref','frame','method','target_kernel','ref_kernel','displacement_px','error_px','success'])
        for group,name in [('full','video_full.csv'),('sample','video_predictions.csv'),('choice',None)]:
            for a in (read(name) if name else chosen):
                v=a['video'];key=(v,int(a['target']));ref=int(a['reference'])
                r=records[key]
                assert int(r['reference'])==ref and key[1]!=ref
                if r['valid']!='1':continue
                p=point(records[v,ref]);q=point(r)
                h=projected(p,a)
                error=dist(q,h) if h is not None else float('inf')
                drift=dist(p,q)
                variant=(group,a['method'],int(a['target_kernel']),int(a['reference_kernel']) if group!='choice' else 0)
                assert key not in scores[variant]
                scores[variant][key]=(drift,error)
                out.writerow([group,v,ref,key[1],*variant[1:3],a['reference_kernel'],drift,error,int(error<=5)])
    for variant,rows in sorted(scores.items()):
        ok={k for k,(d,e) in rows.items() if e<=5}
        hard={k for k,(d,e) in rows.items() if d>5}
        print(*variant,len(ok),'/',len(rows),'hard',len(ok&hard),'/',len(hard))
    assert len(scores)==33
    for k in (1,5,11,15,17,21):
        for b in (1,21,0):
            group='full' if b else 'choice'
            r=scores[group,'ORB',k,b]
            for label,es in [('all',[e for d,e in r.values()]),('hard',[e for d,e in r.values() if d>5])]:
                print(k,b,label,'n',len(es),'median',round(float(np.median(es)),3),'at 3px',sum(e<=3 for e in es),'at 5px',sum(e<=5 for e in es))
        selected=[r for r in chosen if int(r['target_kernel'])==k]
        print('Filtered reference selected:',k,sum(r['reference_kernel']=='21' for r in selected))
    photos=read('photo_control.csv')
    assert len(photos)==36
    for method in ('SuperPoint','XFeat','ORB'):
        sample=[r for r in photos if r['method']==method]
        for mode,rows in [('original',[r for r in sample if r['ref_kernel']=='1']),('filtered',[r for r in sample if r['ref_kernel']=='21']),('choice',choose(sample,('pair',)))]:
            assert len(rows)==6
            print('Photos',method,mode,sum(float(r['error_px'])<=5 for r in rows),'/ 6')
    for variant,rows in scores.items():
        assert set(rows)==(allpairs if variant[0]!='sample' else subset)
        if variant[0]=='sample' and variant[1]=='ORB':
            assert all(scores['full','ORB',variant[2],variant[-1]][k]==row for k,row in rows.items())
if __name__=='__main__':main()

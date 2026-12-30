"""Test symmetric filtering on previously hand-labelled still photographs at length 21."""
from video_eval import cv,np,csv,ROOT,argparse,Path,align
from video_summary import dist,point,projected
from cv_blur_pilot import motion_blur
from cv_compare_models import load_extractors
import torch

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--superpoint',type=Path,required=True)
    parser.add_argument('--xfeat',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('photo_control.csv'))
    opt=parser.parse_args()
    torch.set_num_threads(2);cv.setRNGSeed(42)
    nets=load_extractors(opt.superpoint,opt.xfeat)
    base=ROOT/'dataset'
    with (base/'points.csv').open(encoding='utf-8-sig') as f:
        marks={(a['scene'],a['frame']):point(a) for a in csv.DictReader(f)}
    with (base/'pairs.csv').open(encoding='utf-8-sig') as f:
        pairs=list(csv.DictReader(f))
    with torch.inference_mode(),opt.output.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['pair','method','target_kernel','ref_kernel','matches','inliers','error_px','success'])
        for pair in pairs:
            s=pair['object_id'];r=pair['reference_frame'];t=pair['target_frame']
            x=cv.imread(str(base/(s+'_'+r+'.png')),0)
            y=cv.imread(str(base/(s+'_'+t+'.png')),0)
            for m,(extract,norm) in nets.items():
                target=extract(motion_blur(y,21))
                for k in (1,21):
                    result=align(extract(motion_blur(x,k)),target,norm)
                    pts=projected(marks[s,r],{'h'+str(i):v for i,v in enumerate(result[2:])})
                    err=dist(marks[s,t],pts) if pts is not None else float('inf')
                    w.writerow([pair['pair_id'],m,21,k,*result[:2],err,int(err<=5)])
            f.flush()
if __name__=='__main__':main()

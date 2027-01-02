"""Compare SuperPoint, XFeat and ORB on controlled blur pairs."""
import argparse
import csv
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
import torch

from cv_blur_pilot import motion_blur, resize_gray, target_geometry


def load_extractors(superpoint_repo, xfeat_repo):
    sys.path[:0] = [str(superpoint_repo.resolve()), str(xfeat_repo.resolve())]
    from demo_superpoint import SuperPointFrontend
    from modules.xfeat import XFeat

    sp = SuperPointFrontend(str(superpoint_repo / 'superpoint_v1.pth'),
                            nms_dist=4, conf_thresh=.015, nn_thresh=.7, cuda=False)
    xf = XFeat(top_k=2000)
    orb = cv.ORB_create(nfeatures=2000)

    def superpoint(gray):
        h, w = gray.shape
        padded = cv.copyMakeBorder(gray, 0, (-h) % 8, 0, (-w) % 8,
                                   cv.BORDER_REFLECT_101)
        p, d, _ = sp.run(padded.astype(np.float32) / 255)
        if d is None:
            return np.empty((0, 2), np.float32), None
        keep = np.flatnonzero((p[0] < w) & (p[1] < h))[:2000]
        return p[:2, keep].T.astype(np.float32), d[:, keep].T.copy()

    def xfeat(gray):
        features = xf.detectAndCompute(cv.cvtColor(gray, cv.COLOR_GRAY2RGB))[0]
        return features['keypoints'].cpu().numpy(), features['descriptors'].cpu().numpy()

    def orb_features(gray):
        points, desc = orb.detectAndCompute(gray, None)
        return cv.KeyPoint_convert(points) if points else np.empty((0, 2)), desc

    return {'SuperPoint': (superpoint, cv.NORM_L2), 'XFeat': (xfeat, cv.NORM_L2),
            'ORB': (orb_features, cv.NORM_HAMMING)}


def measure(source, target, norm, corners, truth):
    pa, da = source
    pb, db = target
    if da is None or db is None or not len(da) or not len(db):
        return 0, 0, None, 'no_descriptors'
    matches = cv.BFMatcher(norm, crossCheck=True).match(da, db)
    if len(matches) < 4:
        return len(matches), 0, None, 'too_few_matches'
    a = np.float32([pa[m.queryIdx] for m in matches])
    b = np.float32([pb[m.trainIdx] for m in matches])
    estimated, mask = cv.findHomography(a, b, cv.RANSAC, 3.0)
    if estimated is None or mask is None or not np.isfinite(estimated).all():
        return len(matches), 0, None, 'no_homography'
    pts = corners.reshape(-1, 2)
    denominators = pts @ estimated[2, :2] + estimated[2, 2]
    if np.min(denominators) * np.max(denominators) <= 0 or np.min(np.abs(denominators)) < 1e-8:
        return len(matches), int(mask.sum()), None, 'invalid_projection'
    delta = cv.perspectiveTransform(corners, estimated) - cv.perspectiveTransform(corners, truth)
    error = float(np.linalg.norm(delta, axis=2).mean())
    return len(matches), int(mask.sum()), error, 'ok' if error <= 5 else 'over_threshold'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', type=Path)
    parser.add_argument('--superpoint', required=True, type=Path)
    parser.add_argument('--xfeat', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=Path('cv_pilot_results.csv'))
    args = parser.parse_args()
    paths = sorted(p for p in args.images.iterdir()
                   if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if not paths:
        parser.error('No JPG or PNG files in the input folder')
    torch.set_num_threads(2)
    cv.setRNGSeed(42)
    extractors = load_extractors(args.superpoint, args.xfeat)
    rows = []
    with torch.inference_mode():
        for path in paths:
            img = resize_gray(path)
            warped, corners, truth = target_geometry(img)
            targets = {length: motion_blur(warped, length) for length in (1, 5, 11, 21)}
            for name, (extract, norm) in extractors.items():
                source = extract(img)
                for length, target in targets.items():
                    rows.append((path.name, name, length,
                                 *measure(source, extract(target), norm, corners, truth)))
    with args.output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('image', 'method', 'blur_kernel_px', 'matches', 'inliers',
                         'mean_corner_error_px', 'status'))
        writer.writerows(rows)
    print(f'{len(paths)} source images, {len(rows)} measurements: {args.output}')


if __name__ == '__main__':
    main()

"""Evaluate POT video pairs with author-provided corner annotations."""
import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from cv_blur_pilot import motion_blur
from cv_compare_models import load_extractors, measure


def load_views(video, points_file, step):
    points = np.loadtxt(points_file, dtype=np.float32, ndmin=2).reshape(-1, 4, 2)
    capture = cv.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f'Cannot open {video}')
    views = {}
    next_index = 0
    try:
        for index, quad in enumerate(points):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f'Missing frame {index} in {video}')
            if index < next_index:
                continue
            h, w = frame.shape[:2]
            if (not np.isfinite(quad).all() or np.any(quad < 0)
                    or np.any(quad >= [w, h]) or not cv.isContourConvex(quad)
                    or cv.contourArea(quad) < 1):
                continue
            scale = min(1.0, 640 / max(w, h))
            size = (round(w * scale), round(h * scale))
            gray = cv.resize(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), size,
                             interpolation=cv.INTER_AREA)
            scaled = ((quad + .5) * np.float32([size[0] / w, size[1] / h]) - .5)
            views[index] = (gray, scaled)
            next_index = index + step
        if capture.read()[0]:
            raise ValueError(f'More video frames than annotation rows: {video}')
    finally:
        capture.release()
    if 0 not in views or len(views) < 2:
        raise ValueError(f'Need a valid reference and at least one valid target: {video}')
    return views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('videos', nargs='+', type=Path)
    parser.add_argument('--annotations', required=True, type=Path)
    parser.add_argument('--superpoint', required=True, type=Path)
    parser.add_argument('--xfeat', required=True, type=Path)
    parser.add_argument('--step', type=int, default=50, help='Minimum gap between selected frames')
    parser.add_argument('--output', type=Path, default=Path('cv_pot_main_results.csv'))
    parser.add_argument('--pairs-per-video', type=int, default=12)
    args = parser.parse_args()
    if args.step <= 0 or args.pairs_per_video <= 0:
        parser.error('--step must be positive')
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    cv.setRNGSeed(42)
    models = load_extractors(args.superpoint, args.xfeat)
    rows = []
    with torch.inference_mode():
        for video in args.videos:
            try:
                views = load_views(video, args.annotations / f'{video.stem}_gt_points.txt', args.step)
            except ValueError as exc:
                print(f'Skipped {video.stem}: {exc}', flush=True)
                continue
            ref, source_quad = views.pop(0)
            cached = {name: extract(ref) for name, (extract, _) in models.items()}
            positions = np.linspace(0, len(views) - 1, min(len(views), args.pairs_per_video), dtype=int)
            indices = list(views)
            for index in (indices[pos] for pos in positions):
                image, target_quad = views[index]
                truth = cv.getPerspectiveTransform(source_quad, target_quad)
                corners = source_quad.reshape(4, 1, 2)
                for kernel in (1, 5, 11, 21):
                    target = motion_blur(image, kernel)
                    for name, (extract, norm) in models.items():
                        result = measure(cached[name], extract(target), norm, corners, truth)
                        rows.append((video.stem, 0, index, name, kernel, *result))
            print(f'{video.stem}: {len(positions)} pairs', flush=True)
    with args.output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('video', 'reference_frame', 'target_frame', 'method',
                         'blur_kernel_px', 'matches', 'inliers', 'mean_corner_error_px', 'status'))
        writer.writerows(rows)
    print(f'{len(rows)} measurements: {args.output}')


if __name__ == '__main__':
    main()

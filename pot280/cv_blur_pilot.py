"""Пилот оценки гомографии. Вход — папка JPG/PNG, выход — CSV измерений."""
import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np


def resize_gray(path):
    img = cv.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv.IMREAD_GRAYSCALE)
    if img is None or min(img.shape) < 64:
        raise ValueError(f"Unreadable image or side smaller than 64 px: {path}")
    scale = min(1.0, 640 / max(img.shape))
    return cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)


def target_geometry(img):
    h, w = img.shape
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    target = np.float32([[.06, .08], [.92, .04], [.96, .91], [.08, .95]])
    transform = cv.getPerspectiveTransform(corners, target * np.float32([w - 1, h - 1]))
    warped = cv.warpPerspective(img, transform, (w, h), borderMode=cv.BORDER_REFLECT_101)
    return warped, corners.reshape(-1, 1, 2), transform


def motion_blur(img, length):
    kernel = np.full((1, length), 1 / length, dtype=np.float32)
    return cv.filter2D(img, -1, kernel, borderType=cv.BORDER_REFLECT_101)


def evaluate(orb, source, target, corners, truth):
    points_a, desc_a = source
    points_b, desc_b = orb.detectAndCompute(target, None)
    if desc_a is None or desc_b is None:
        return 0, 0, None, 'no_descriptors'
    matcher = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(desc_a, desc_b)
    if len(matches) < 4:
        return len(matches), 0, None, 'too_few_matches'
    a = np.float32([points_a[m.queryIdx].pt for m in matches])
    b = np.float32([points_b[m.trainIdx].pt for m in matches])
    estimated, mask = cv.findHomography(a, b, cv.RANSAC, 3.0)
    if estimated is None or mask is None or abs(np.linalg.det(estimated)) < 1e-12:
        return len(matches), 0, None, 'no_homography'
    projected = cv.perspectiveTransform(corners, estimated)
    expected = cv.perspectiveTransform(corners, truth)
    error = float(np.linalg.norm(projected - expected, axis=2).mean())
    return len(matches), int(mask.sum()), error, 'ok' if error <= 5 else 'over_threshold'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', type=Path)
    parser.add_argument('--output', type=Path, default=Path('pilot_results.csv'))
    args = parser.parse_args()
    paths = sorted(p for p in args.images.iterdir()
                   if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if not paths:
        parser.error('No JPG or PNG files in the input folder')
    cv.setRNGSeed(42)
    orb = cv.ORB_create(nfeatures=2000)
    rows = []
    for path in paths:
        img = resize_gray(path)
        source = orb.detectAndCompute(img, None)
        warped, corners, truth = target_geometry(img)
        for length in (1, 5, 11, 21):
            matches, inliers, error, status = evaluate(
                orb, source, motion_blur(warped, length), corners, truth
            )
            rows.append((path.name, 'ORB', length, matches, inliers, error, status))
    with args.output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('image', 'method', 'blur_kernel_px', 'matches', 'inliers',
                         'mean_corner_error_px', 'status'))
        writer.writerows(rows)
    print(f'{len(paths)} source images, {len(rows)} measurements: {args.output}')


if __name__ == '__main__':
    main()

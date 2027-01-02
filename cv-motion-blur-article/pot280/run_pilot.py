"""Evaluate real image pairs using the extractors from the existing POT-280 experiment."""
import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from cv_blur_pilot import motion_blur
from cv_compare_models import load_extractors


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_frame(root, row):
    path = root / (row["scene"] + "_" + row["frame"] + ".png")
    gray = cv.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv.IMREAD_GRAYSCALE)
    vertices = np.float32([[row[f"x{i}"], row[f"y{i}"]] for i in range(1,5)])
    return gray, vertices


def match(extractor, norm, source, target, source_quad, target_quad):
    points_a, descriptors_a = source
    points_b, descriptors_b = extractor(target)
    if descriptors_a is None or descriptors_b is None or not len(descriptors_a) or not len(descriptors_b):
        return 0, 0, None, "no_descriptors"
    matches = cv.BFMatcher(norm, crossCheck=True).match(descriptors_a, descriptors_b)
    if len(matches) < 4:
        return len(matches), 0, None, "too_few_matches"
    a = np.float32([points_a[m.queryIdx] for m in matches])
    b = np.float32([points_b[m.trainIdx] for m in matches])
    matrix, mask = cv.findHomography(a, b, cv.RANSAC, 3.0)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return len(matches), 0, None, "no_homography"
    denominators = source_quad @ matrix[2, :2] + matrix[2, 2]
    if np.min(np.abs(denominators)) < 1e-8 or denominators.min() * denominators.max() <= 0:
        return len(matches), int(mask.sum()), None, "invalid_projection"
    estimated = cv.perspectiveTransform(source_quad.reshape(1, 4, 2), matrix)[0]
    error = float(np.linalg.norm(estimated - target_quad, axis=1).mean())
    return len(matches), int(mask.sum()), error, "ok" if error <= 5 else "over_threshold"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--superpoint", required=True, type=Path)
    parser.add_argument("--xfeat", required=True, type=Path)
    parser.add_argument("--output", default=Path("results.csv"), type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent / "dataset"
    frames = {(row["scene"], row["frame"]): row for row in read_rows(root / "points.csv")}
    torch.set_num_threads(2)
    cv.setRNGSeed(42)
    models = load_extractors(args.superpoint, args.xfeat)
    with torch.inference_mode(), args.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pair", "scene", "annotation_status", "method", "blur_kernel_px",
                         "matches", "inliers", "mean_corner_error_px", "status"))
        for pair in read_rows(root / "pairs.csv"):
            annotation = pair["annotation_status"]
            scene = pair["object_id"]
            source, source_quad = load_frame(root, frames[scene, pair["reference_frame"]])
            target, target_quad = load_frame(root, frames[scene, pair["target_frame"]])
            for name, (extractor, norm) in models.items():
                reference = extractor(source)
                for kernel in (1, 5, 11, 21):
                    result = match(extractor, norm, reference, motion_blur(target, kernel),
                                   source_quad, target_quad)
                    writer.writerow((pair["pair_id"], scene, annotation, name, kernel, *result))


if __name__ == "__main__":
    main()

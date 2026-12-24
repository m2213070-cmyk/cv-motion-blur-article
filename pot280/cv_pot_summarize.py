"""Combine POT-280 results and produce a summary and a figure."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import statistics

import matplotlib
import numpy as np
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHODS = ('SuperPoint', 'XFeat', 'ORB')
LEVELS = (1, 5, 11, 21)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, nargs='+')
    parser.add_argument('--output-dir', type=Path, default=Path('.'))
    parser.add_argument('--annotations', type=Path)
    args = parser.parse_args()
    rows = []
    for path in args.inputs:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows.extend(csv.DictReader(stream))
    config = {(method, str(level)) for method in METHODS for level in LEVELS}
    keys = [(r['video'], r['reference_frame'], r['target_frame'],
             r['method'], r['blur_kernel_px']) for r in rows]
    pairs = {key[:3] for key in keys}
    if not pairs or len(keys) != len(set(keys)) or set(keys) != {
            (*pair, *setting) for pair in pairs for setting in config}:
        raise ValueError('Expected exactly one measurement per pair, method and blur level')
    baseline_ok = {(r['video'], r['reference_frame'], r['target_frame'], r['method'])
                   for r in rows if r['blur_kernel_px'] == '1' and r['status'] == 'ok'}
    counts = Counter(pair[0].split('_')[0] for pair in pairs)
    objects = sorted(counts)
    weights = np.array([counts[obj] for obj in objects])
    rng = np.random.default_rng(42)
    resampled = rng.integers(len(objects), size=(2000, len(objects)))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'cv_pot_main_results.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    if args.annotations is not None:
        columns = [f'{side}_{axis}{i}' for side in ('ref', 'target')
                   for i in range(1, 5) for axis in ('x', 'y')]
        annotations = {}
        for video, _, _ in pairs:
            if video not in annotations:
                lines = (args.annotations / f'{video}_gt_points.txt').read_text().splitlines()
                annotations[video] = [line.split() for line in lines]
        with (out / 'cv_pot_pairs.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('object', 'video', 'reference_frame', 'target_frame', *columns))
            for video, ref, target in sorted(pairs, key=lambda x: (x[0], int(x[1]), int(x[2]))):
                points = annotations[video]
                writer.writerow((video.split('_')[0], video, ref, target,
                                 *points[int(ref)], *points[int(target)]))

    fig, ax = plt.subplots(figsize=(7, 4))
    with (out / 'cv_pot_summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('method', 'blur_kernel_px', 'pairs', 'estimated',
                         'successful_3px', 'successful_5px', 'successful_10px',
                         'success_percent_5px', 'macro_success_percent_5px',
                         'median_corner_error_px_estimated_only', 'baseline_successful_pairs',
                         'still_successful_after_blur', 'cluster_ci_low_5px',
                         'cluster_ci_high_5px'))
        for method, marker in zip(METHODS, ('o', 's', '^')):
            curve, lower, upper = [], [], []
            for level in LEVELS:
                group = [r for r in rows if r['method'] == method and
                         int(r['blur_kernel_px']) == level]
                valid = [r for r in group if r['mean_corner_error_px']]
                err = [float(r['mean_corner_error_px']) for r in valid]
                successful = [sum(e <= threshold for e in err) for threshold in (3, 5, 10)]
                ok_by_object = Counter(r['video'].split('_')[0] for r in group if r['status'] == 'ok')
                if sum(ok_by_object.values()) != successful[1]:
                    raise ValueError('Threshold and status disagree')
                rate = 100 * successful[1] / len(group)
                macro = 100 * statistics.mean(ok_by_object[obj] / size
                                              for obj, size in counts.items())
                successes = np.array([ok_by_object[obj] for obj in objects])
                draws = 100 * successes[resampled].sum(axis=1) / weights[resampled].sum(axis=1)
                low, high = np.quantile(draws, [.025, .975])
                med = statistics.median(err) if err else ''
                eligible = [r for r in group if (r['video'], r['reference_frame'],
                            r['target_frame'], method) in baseline_ok]
                retained = sum(r['status'] == 'ok' for r in eligible)
                writer.writerow((method, level, len(group), len(valid), *successful,
                                 rate, macro, med, len(eligible), retained, low, high))
                curve.append(rate)
                lower.append(low)
                upper.append(high)
            line, = ax.plot(LEVELS, curve, marker=marker, linewidth=2, label=method)
            ax.fill_between(LEVELS, lower, upper, color=line.get_color(), alpha=.10)
    ax.set_xticks(LEVELS, ['1', '5', '11', '21'])
    ax.set(xlabel='Длина горизонтального ядра смаза, пиксели',
           ylabel='Успешные совмещения, %', ylim=(0, 100))
    ax.grid(axis='y', alpha=.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / 'cv_pot_success.png', dpi=300)
    print(f'{len(counts)} objects, {len({x[0] for x in pairs})} videos, '
          f'{len(pairs)} pairs, {len(rows)} measurements')


if __name__ == '__main__':
    main()

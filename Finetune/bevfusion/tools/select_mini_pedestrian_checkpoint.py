"""Select a detector checkpoint by nuScenes mini validation pedestrian AP.

The official nuScenes mean AP still averages ten classes even when this
experiment predicts only pedestrians. Rank checkpoints by the mean of the
four reported pedestrian distance APs instead.
"""

import argparse
import json
import math
from pathlib import Path


DISTANCES = ('0.5', '1.0', '2.0', '4.0')
KEYS = tuple('object/pedestrian_ap_dist_' + d for d in DISTANCES)


def best_checkpoint(run_dir):
    candidates = []
    for log_path in sorted(run_dir.glob('*.log.json')):
        with log_path.open() as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get('mode') != 'val' or not all(k in row for k in KEYS):
                    continue
                epoch = int(row['epoch'])
                values = [float(row[k]) for k in KEYS]
                if not all(math.isfinite(v) for v in values):
                    continue
                checkpoint = run_dir / ('epoch_%d.pth' % epoch)
                if checkpoint.is_file():
                    candidates.append((sum(values) / len(values), epoch,
                                       checkpoint, log_path))
    if not candidates:
        raise RuntimeError('No saved checkpoint with pedestrian validation AP in %s' % run_dir)
    # Prefer the earliest epoch when the rounded validation AP ties.
    return max(candidates, key=lambda item: (item[0], -item[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--path-only', action='store_true')
    args = parser.parse_args()
    score, epoch, checkpoint, log_path = best_checkpoint(args.run_dir)
    if score <= 0.0:
        raise RuntimeError(
            'No checkpoint in %s achieved positive pedestrian validation AP; '
            'inspect empty-prediction warnings before starting the next stage'
            % args.run_dir)
    if args.path_only:
        print(checkpoint.resolve())
    else:
        print('epoch=%d pedestrian_val_AP=%.4f checkpoint=%s log=%s' %
              (epoch, score, checkpoint, log_path))


if __name__ == '__main__':
    main()

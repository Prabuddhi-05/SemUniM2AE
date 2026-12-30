"""Select a saved nuScenes detector checkpoint by ten-class validation mAP."""

import argparse
import json
import math
from pathlib import Path


def best_checkpoint(run_dir):
    candidates = []
    for log_path in sorted(run_dir.glob('*.log.json')):
        with log_path.open() as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get('mode') != 'val' or 'object/map' not in row:
                    continue
                score = float(row['object/map'])
                if not math.isfinite(score):
                    continue
                epoch = int(row['epoch'])
                checkpoint = run_dir / ('epoch_%d.pth' % epoch)
                if checkpoint.is_file() and checkpoint.stat().st_size:
                    candidates.append((score, -epoch, checkpoint, log_path))
    if not candidates:
        raise RuntimeError('No saved checkpoint with validation object/map in %s' % run_dir)
    return max(candidates, key=lambda item: (item[0], item[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--path-only', action='store_true')
    args = parser.parse_args()
    score, negative_epoch, checkpoint, log_path = best_checkpoint(args.run_dir)
    if args.path_only:
        print(checkpoint.resolve())
    else:
        print('epoch=%d validation_mAP=%.4f checkpoint=%s log=%s' %
              (-negative_epoch, score, checkpoint, log_path))


if __name__ == '__main__':
    main()

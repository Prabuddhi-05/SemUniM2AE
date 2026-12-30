"""Select a completed AGHRI detector checkpoint by validation mAP."""

import argparse
import json
import re
from pathlib import Path


BEST = re.compile(r"Best aghri_mAP is ([0-9.]+) at (\d+) epoch\.")


def select(run_dir):
    matches = []
    for log in run_dir.glob("*_rank0.log"):
        matches.extend((float(score), int(epoch))
                       for score, epoch in BEST.findall(log.read_text(errors="replace")))
    if not matches:
        raise RuntimeError("No validation aghri_mAP in %s" % run_dir)

    score, epoch = max(matches)
    checkpoint = run_dir / f"best_aghri_mAP_epoch_{epoch}.pth"
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise RuntimeError("Missing best checkpoint: %s" % checkpoint)
    return {
        "selection_metric": "validation aghri_mAP",
        "best_val_aghri_mAP": score,
        "detector_epoch": epoch,
        "checkpoint": str(checkpoint.resolve()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = select(args.run_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

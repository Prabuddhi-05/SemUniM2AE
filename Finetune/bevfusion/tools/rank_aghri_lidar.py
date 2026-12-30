"""Rank completed AGHRI SST runs by their best validation aghri_mAP."""

import argparse
import re
from pathlib import Path


BEST = re.compile(r"Best aghri_mAP is ([0-9.]+) at (\d+) epoch\.")
EPOCHS = (10, 20, 30, 40, 50)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--epochs", type=int, nargs="+", default=EPOCHS,
                        help="source pretraining epochs to compare")
    args = parser.parse_args()
    rows = []
    for source_epoch in args.epochs:
        run_dir = args.runs_dir / f"aghri_sst_from_pretrain_e{source_epoch}"
        matches = []
        for log in run_dir.glob("*.log"):
            for score, detector_epoch in BEST.findall(log.read_text(errors="replace")):
                matches.append((float(score), int(detector_epoch)))
        if not matches:
            rows.append((source_epoch, None, None, run_dir))
            continue
        score, detector_epoch = max(matches)
        checkpoint = run_dir / f"best_aghri_mAP_epoch_{detector_epoch}.pth"
        rows.append((source_epoch, score, detector_epoch, checkpoint))

    print("pretrain_epoch  best_val_aghri_mAP  detector_epoch  checkpoint")
    for source_epoch, score, detector_epoch, path in sorted(
        rows, key=lambda row: (-1 if row[1] is None else row[1]), reverse=True
    ):
        if score is None:
            print(f"{source_epoch:>14}  {'PENDING':>18}  {'-':>14}  {path}")
        else:
            status = "" if path.is_file() else " [checkpoint missing]"
            print(f"{source_epoch:>14}  {score:>18.4f}  {detector_epoch:>14}  {path}{status}")


if __name__ == "__main__":
    main()

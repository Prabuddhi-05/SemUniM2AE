"""Select the best completed semantic-masking LiDAR run by validation mAP."""

import argparse
import json
import re
from pathlib import Path


TAGS = ("h100_b100", "h100_b120", "h075_b120", "h050_b120")
BEST = re.compile(r"Best aghri_mAP is ([0-9.]+) at (\d+) epoch\.")


def select(runs_dir, tags=TAGS):
    rows = []
    for tag in tags:
        run_dir = runs_dir / f"aghri_sst_semantic_masking_{tag}_e50"
        matches = []
        for log in run_dir.glob("*_rank0.log"):
            matches.extend((float(score), int(epoch))
                           for score, epoch in BEST.findall(log.read_text(errors="replace")))
        if not matches:
            raise RuntimeError(f"No validation aghri_mAP in {run_dir}")
        score, epoch = max(matches)
        checkpoint = run_dir / f"best_aghri_mAP_epoch_{epoch}.pth"
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise RuntimeError(f"Missing best detector checkpoint: {checkpoint}")
        rows.append({"tag": tag, "best_val_aghri_mAP": score,
                     "detector_epoch": epoch, "checkpoint": str(checkpoint.resolve())})
    rows.sort(key=lambda row: (-row["best_val_aghri_mAP"], row["tag"]))
    return {"selection_metric": "validation aghri_mAP", "selected": rows[0],
            "ranked_variants": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tags", nargs="+", default=TAGS,
                        help="Variant tags to compare (default: original four variants)")
    args = parser.parse_args()
    result = select(args.runs_dir, args.tags)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

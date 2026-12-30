"""Check point alignment and summarize AGHRI image-assisted pseudo-label files."""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ann-file", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--label-dir", required=True, type=Path)
    parser.add_argument("--expected", type=int,
                        help="Expected NPZ count, e.g. pilot --limit 4")
    args = parser.parse_args()

    with args.ann_file.open("rb") as stream:
        infos = pickle.load(stream)["infos"]
    by_token = {str(info["token"]): info for info in infos}
    paths = sorted(args.label_dir.glob("*.npz"))
    if args.expected is not None and len(paths) != args.expected:
        raise ValueError(f"Expected {args.expected} NPZ files, found {len(paths)}")
    if not paths:
        raise ValueError("No label NPZ files found")

    totals = Counter()
    scene_names = set()
    problems = []
    for path in paths:
        token = path.stem
        if token not in by_token:
            problems.append(f"Unknown token: {token}")
            continue
        info = by_token[token]
        points_path = args.data_root / info["lidar_path"]
        raw = np.fromfile(points_path, dtype="<f4")
        if len(raw) % 5:
            problems.append(f"Not Nx5 LiDAR: {points_path}")
            continue
        point_count = len(raw) // 5
        with np.load(path, allow_pickle=False) as data:
            labels = data["labels"]
            support = data["support_views"]
            scores = data["mask_quality"]
            stored_token = str(data["token"])
            stored_count = int(data["point_count"])
        if stored_token != token or stored_count != point_count:
            problems.append(f"Token/count mismatch: {path}")
        if not (len(labels) == len(support) == len(scores) == point_count):
            problems.append(f"Array length mismatch: {path}")
            continue
        if not np.isin(labels, [-1, 0, 1]).all():
            problems.append(f"Invalid class ID: {path}")
        if np.any((labels == 1) & (support < 1)):
            problems.append(f"Human point lacks camera support: {path}")
        record_path = path.with_suffix(".json")
        if not record_path.is_file():
            problems.append(f"Missing manifest: {record_path}")
        else:
            record = json.loads(record_path.read_text())
            if record["token"] != token or record["raw_point_count"] != point_count:
                problems.append(f"Manifest token/count mismatch: {record_path}")
            totals["human_boxes"] += int(record["human_box_count"])
            totals["points_inside_boxes"] += int(record["points_inside_human_boxes"])
            totals["prompts"] += sum(int(c["prompt_count"]) for c in record["camera_records"])
            totals["accepted_masks"] += sum(int(c["accepted_mask_count"]) for c in record["camera_records"])
            totals["camera_frames_missing_2d_annotation"] += sum(
                c.get("annotation_details", {}).get("status") == "missing_frame"
                for c in record["camera_records"]
            )
            totals["camera_frames_timestamp_mismatch"] += sum(
                c.get("annotation_details", {}).get("status") == "timestamp_mismatch"
                for c in record["camera_records"]
            )
            totals["camera_frames_duplicate_annotation_resolved"] += sum(
                c.get("annotation_details", {}).get("status") == "duplicate_resolved_by_timestamp"
                for c in record["camera_records"]
            )
            totals["skipped_placeholder_2d_boxes"] += sum(
                int(c.get("annotation_details", {}).get("skipped_placeholder_boxes", 0))
                for c in record["camera_records"]
            )
        scene_names.add(info["scene_name"])
        totals["scans"] += 1
        totals["points"] += point_count
        totals["human"] += int((labels == 1).sum())
        totals["background"] += int((labels == 0).sum())
        totals["ignore"] += int((labels == -1).sum())
        totals["human_two_or_more_views"] += int(((labels == 1) & (support >= 2)).sum())
        if not np.any(labels == 1):
            totals["scans_with_zero_human_points"] += 1

    summary = {
        **dict(totals),
        "scenes": len(scene_names),
        "human_fraction": totals["human"] / totals["points"] if totals["points"] else 0,
        "problems": problems,
        "note": "Box agreement and mask scores are diagnostics, not point-level accuracy.",
    }
    (args.label_dir / "review_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Inspect 2D-box geometry for scans with 3D-box points but no human labels.

This is a read-only diagnostic. A point inside a 2D prompt rectangle is only a
candidate for a SAM mask hit; it is not proof of mask or point-level accuracy.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

from annotations import FisheyeBoxIndex
from generate import human_boxes, padded_box
from geometry import CAMERA_ORDER, box_membership, project_fisheye, visible_points


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ann-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--per-scan", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    with args.per_scan.open(newline="") as stream:
        candidates = [row for row in csv.DictReader(stream)
                      if int(row["points_inside_boxes"]) > 0 and int(row["human_points"]) == 0]
    with args.ann_file.open("rb") as stream:
        by_token = {str(info["token"]): info for info in pickle.load(stream)["infos"]}
    annotations = FisheyeBoxIndex(args.source_root)
    results = []
    for i, row in enumerate(candidates, 1):
        token = row["token"]
        info = by_token[token]
        raw = np.fromfile(args.data_root / info["lidar_path"], dtype="<f4").reshape(-1, 5)
        xyz = raw[:, :3]
        inside = box_membership(xyz, human_boxes(info)).any(axis=1)
        rect_hit = np.zeros(len(xyz), dtype=bool)
        visible_rect_hit = np.zeros(len(xyz), dtype=bool)
        prompt_count = 0
        for name in CAMERA_ORDER:
            camera = info["cams"][name]
            size = (int(camera["image_width"]), int(camera["image_height"]))
            rects, _, _, _ = annotations.boxes_for(info, name, size)
            prompt_count += len(rects)
            if not rects:
                continue
            pixels, depth, valid = project_fisheye(xyz, camera, size)
            visible, px, py = visible_points(pixels, depth, valid, size, 0.3)
            in_prompt = np.zeros(len(xyz), dtype=bool)
            for rect in rects:
                x0, y0, x1, y1 = np.rint(padded_box(rect, 6.0, size)).astype(int)
                in_prompt |= (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
            rect_hit |= inside & valid & in_prompt
            visible_rect_hit |= inside & visible & in_prompt
        manifest = json.loads((args.label_dir / f"{token}.json").read_text())
        accepted = sum(int(c["accepted_mask_count"]) for c in manifest["camera_records"])
        results.append({
            "token": token, "scene": row["scene"],
            "points_inside_boxes": int(inside.sum()),
            "points_in_any_2d_prompt": int(rect_hit.sum()),
            "visible_points_in_any_2d_prompt": int(visible_rect_hit.sum()),
            "prompt_count": prompt_count, "accepted_mask_count": accepted,
        })
        if i % 50 == 0 or i == len(candidates):
            print(f"Checked {i}/{len(candidates)} zero-label boxed scans", flush=True)

    counts = Counter()
    for row in results:
        counts["zero_label_boxed_scans"] += 1
        if row["prompt_count"] == 0:
            counts["no_2d_prompts"] += 1
        if row["accepted_mask_count"] == 0:
            counts["no_accepted_masks"] += 1
        if row["points_in_any_2d_prompt"] == 0:
            counts["no_box_point_hits_2d_prompt"] += 1
        if row["visible_points_in_any_2d_prompt"] == 0:
            counts["no_visible_box_point_hits_2d_prompt"] += 1
        if row["accepted_mask_count"] > 0 and row["visible_points_in_any_2d_prompt"] > 0:
            counts["accepted_mask_and_visible_box_points_in_prompt_but_zero_human"] += 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "zero_label_projection.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summary = {"counts": dict(counts), "note": __doc__.strip()}
    (args.out_dir / "zero_label_projection_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

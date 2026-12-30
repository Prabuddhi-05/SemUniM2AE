"""Re-run a SAM 2 pilot and measure LiDAR mask support across camera views.

The result is a consistency diagnostic, not a semantic accuracy metric. It
requires visible LiDAR points and at least two cameras with 2D box prompts.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from annotations import FisheyeBoxIndex
from generate import (create_predictor, human_boxes, load_points, padded_box,
                      predict_mask, select_infos)
from geometry import CAMERA_ORDER, box_membership, project_fisheye, visible_points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ann-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.pilot_dir / "run_config.json").read_text())
    if config["prompt_source"] != "2d":
        raise ValueError("Expected 2D box prompts")
    with args.ann_file.open("rb") as stream:
        infos = select_infos(pickle.load(stream)["infos"], 24)
    if len(infos) != 24:
        raise ValueError("Expected 24 records")
    predictor = create_predictor(Path(config["checkpoint"]),
                                 config["sam_config"], config["device"])
    index = FisheyeBoxIndex(args.source_root)
    totals = Counter()
    scan_results = []
    camera_results = []

    for info in infos:
        token = str(info["token"])
        xyz = load_points(args.data_root, info)[:, :3]
        inside = box_membership(xyz, human_boxes(info)).any(axis=1)
        record = json.loads((args.pilot_dir / f"{token}.json").read_text())
        visible_prompted = []
        human_hit = []
        for camera_name in CAMERA_ORDER:
            camera = info["cams"][camera_name]
            with Image.open(args.data_root / camera["data_path"]) as loaded:
                image = loaded.convert("RGB").copy()
            pixels, depth, valid = project_fisheye(xyz, camera, image.size)
            visible, px, py = visible_points(pixels, depth, valid, image.size,
                                             config["depth_tolerance_m"])
            source_rects, _, _, _ = index.boxes_for(info, camera_name, image.size)
            rects = [padded_box(rect, config["prompt_padding_px"], image.size)
                     for rect in source_rects]
            in_rect = np.zeros(len(xyz), dtype=bool)
            for rect in rects:
                in_rect |= ((pixels[:, 0] >= rect[0]) & (pixels[:, 0] <= rect[2])
                            & (pixels[:, 1] >= rect[1]) & (pixels[:, 1] <= rect[3]))
            union = np.zeros((image.height, image.width), dtype=bool)
            if rects:
                predictor.set_image(np.array(image, copy=True))
                for rect in rects:
                    mask, score = predict_mask(predictor, rect)
                    if score < config["min_mask_quality"]:
                        continue
                    x0, y0, x1, y1 = np.rint(rect).astype(int)
                    clipped = np.zeros_like(mask)
                    clipped[y0:y1+1, x0:x1+1] = True
                    union |= mask & clipped
                predictor.reset_predictor()
            hit = visible & inside & union[py, px]
            saved = next(row for row in record["camera_records"]
                         if row["camera"] == camera_name)["positive_lidar_points"]
            if int(hit.sum()) != saved:
                raise ValueError(f"Camera support mismatch: {token}/{camera_name}")
            if rects:
                eligible_camera = visible & inside
                row_camera = {
                    "scene": info["scene_name"], "camera": camera_name,
                    "visible_points_inside_3d_boxes": int(eligible_camera.sum()),
                    "inside_2d_prompt_box": int((eligible_camera & in_rect).sum()),
                    "inside_sam_mask": int(hit.sum()),
                    "prompt_count": len(rects),
                }
                camera_results.append(row_camera)
                for key in ("visible_points_inside_3d_boxes", "inside_2d_prompt_box",
                            "inside_sam_mask"):
                    totals[key] += row_camera[key]
            visible_prompted.append(visible & bool(rects))
            human_hit.append(hit)
        view_count = np.stack(visible_prompted).sum(axis=0)
        hit_count = np.stack(human_hit).sum(axis=0)
        eligible = inside & (view_count >= 2)
        with np.load(args.pilot_dir / f"{token}.npz", allow_pickle=False) as data:
            if not np.array_equal(data["support_views"], hit_count.astype(np.uint8)):
                raise ValueError(f"Saved per-point support differs: {token}")
        row = {
            "scene": info["scene_name"], "token": token,
            "inside_box_points_visible_from_two_or_more_prompted_cameras": int(eligible.sum()),
            "eligible_supported_by_no_camera": int((eligible & (hit_count == 0)).sum()),
            "eligible_supported_by_one_camera": int((eligible & (hit_count == 1)).sum()),
            "eligible_supported_by_two_or_more_cameras": int((eligible & (hit_count >= 2)).sum()),
        }
        for key in row:
            if key.startswith("eligible_") or key.startswith("inside_box_points_"):
                totals[key] += row[key]
        scan_results.append(row)
        print(f"{info['scene_name']}: overlap={row['inside_box_points_visible_from_two_or_more_prompted_cameras']} "
              f"two+support={row['eligible_supported_by_two_or_more_cameras']}", flush=True)

    result = {
        "note": "Only a multi-camera consistency diagnostic; camera FOV, occlusion and 2D box coverage affect agreement.",
        "totals": dict(totals),
        "scans_with_eligible_overlap": sum(row["inside_box_points_visible_from_two_or_more_prompted_cameras"] > 0
                                            for row in scan_results),
        "per_scan": scan_results,
        "per_camera_with_prompts": camera_results,
        "low_2d_projection_coverage_views": [
            row for row in camera_results
            if row["visible_points_inside_3d_boxes"] >= 20
            and row["inside_2d_prompt_box"] / row["visible_points_inside_3d_boxes"] < .3
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"totals": result["totals"],
                      "scans_with_eligible_overlap": result["scans_with_eligible_overlap"]}, indent=2))


if __name__ == "__main__":
    main()

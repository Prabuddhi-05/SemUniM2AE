"""Audit AGHRI weak-label coverage against the boxes used to create labels.

Box agreement is a coverage diagnostic, not an independent accuracy estimate.
This script reads annotations, LiDAR scans, and existing NPZ labels; it never
changes the labels or model checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from generate import human_boxes
from geometry import CAMERA_ORDER, box_membership, project_fisheye


RANGE_MIN = np.array([-23.99, -23.99, -4.99], dtype=np.float32)
RANGE_MAX = np.array([23.99, 23.99, 2.99], dtype=np.float32)
VOXEL_MIN = np.array([-24.0, -24.0, -5.0], dtype=np.float32)
VOXEL_SIZE = np.array([0.24, 0.24, 4.0], dtype=np.float32)
SHAPE = np.array([200, 200, 2], dtype=np.int32)


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def voxel_counts(xyz: np.ndarray, labels: np.ndarray, inside: np.ndarray) -> tuple[int, int, int]:
    """Count occupied, box-containing, and accepted-human voxels after range filtering."""
    keep = np.all((xyz >= RANGE_MIN) & (xyz <= RANGE_MAX), axis=1)
    coords = np.floor((xyz[keep] - VOXEL_MIN) / VOXEL_SIZE).astype(np.int32)
    valid = np.all((coords >= 0) & (coords < SHAPE), axis=1)
    coords = coords[valid]
    if len(coords) == 0:
        return 0, 0, 0
    point_labels = labels[keep][valid]
    point_inside = inside[keep][valid]
    keys = coords[:, 0] + 200 * coords[:, 1] + 40000 * coords[:, 2]
    _, inverse = np.unique(keys, return_inverse=True)
    occupied = int(inverse.max()) + 1
    box_voxels = int(np.count_nonzero(np.bincount(
        inverse, weights=point_inside.astype(np.uint8), minlength=occupied)))
    human_voxels = int(np.count_nonzero(np.bincount(
        inverse, weights=(point_labels == 1).astype(np.uint8), minlength=occupied)))
    return occupied, box_voxels, human_voxels


def scan_record(info: dict, data_root: Path, label_dir: Path) -> tuple[dict, list[dict]]:
    token = str(info["token"])
    raw = np.fromfile(data_root / info["lidar_path"], dtype="<f4")
    if raw.size % 5:
        raise ValueError(f"LiDAR scan is not Nx5: {token}")
    xyz = raw.reshape(-1, 5)[:, :3]
    with np.load(label_dir / f"{token}.npz", allow_pickle=False) as data:
        labels = data["labels"]
        support = data["support_views"]
        stored_token = str(data["token"])
        stored_count = int(data["point_count"])
    if stored_token != token or stored_count != len(xyz) or len(labels) != len(xyz):
        raise ValueError(f"Pseudo-label token/point alignment failed: {token}")
    if len(support) != len(xyz) or not np.isin(labels, (-1, 0, 1)).all():
        raise ValueError(f"Invalid label/support array: {token}")

    boxes = human_boxes(info)
    membership = box_membership(xyz, boxes)
    inside = membership.any(axis=1)
    human = labels == 1
    ignored = labels == -1
    background = labels == 0
    in_box_points = int(inside.sum())
    human_in_box = int(np.count_nonzero(inside & human))
    ignored_in_box = int(np.count_nonzero(inside & ignored))
    background_in_box = int(np.count_nonzero(inside & background))

    # FOV is only an upper bound on possible image support: no occlusion,
    # 2D-box agreement, SAM mask, or temporal consistency is checked here.
    in_box_xyz = xyz[inside]
    in_any_fov = np.zeros(len(in_box_xyz), dtype=bool)
    for camera_name in CAMERA_ORDER:
        camera = info["cams"][camera_name]
        size = (int(camera["image_width"]), int(camera["image_height"]))
        _, _, valid = project_fisheye(in_box_xyz, camera, size)
        in_any_fov |= valid
    fov_count = int(in_any_fov.sum())
    human_in_fov = int(np.count_nonzero(human[inside] & in_any_fov))
    ignored_in_fov = int(np.count_nonzero(ignored[inside] & in_any_fov))

    keep = np.all((xyz >= RANGE_MIN) & (xyz <= RANGE_MAX), axis=1)
    occupied_voxels, box_voxels, human_voxels = voxel_counts(xyz, labels, inside)
    row = {
        "token": token,
        "scene": str(info["scene_name"]),
        "raw_points": len(xyz),
        "points_in_training_range": int(keep.sum()),
        "human_boxes": len(boxes),
        "points_inside_boxes": in_box_points,
        "human_points": int(human.sum()),
        "background_points": int(background.sum()),
        "ignored_points": int(ignored.sum()),
        "human_inside_boxes": human_in_box,
        "ignored_inside_boxes": ignored_in_box,
        "background_inside_boxes": background_in_box,
        "human_outside_boxes": int(np.count_nonzero(human & ~inside)),
        "inside_box_in_any_camera_fov": fov_count,
        "human_inside_box_in_fov": human_in_fov,
        "ignored_inside_box_in_fov": ignored_in_fov,
        "human_points_in_training_range": int(np.count_nonzero(human & keep)),
        "inside_box_points_in_training_range": int(np.count_nonzero(inside & keep)),
        "occupied_voxels": occupied_voxels,
        "box_voxels": box_voxels,
        "human_voxels": human_voxels,
        "human_two_or_more_views": int(np.count_nonzero(human & (support >= 2))),
    }
    box_rows = []
    for box_index in range(len(boxes)):
        member = membership[:, box_index]
        box_rows.append({
            "token": token,
            "scene": str(info["scene_name"]),
            "box_index": box_index,
            "points_inside": int(member.sum()),
            "human_points_inside": int(np.count_nonzero(member & human)),
            "ignored_points_inside": int(np.count_nonzero(member & ignored)),
        })
    return row, box_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ann-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 means all scans")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    with args.ann_file.open("rb") as stream:
        infos = pickle.load(stream)["infos"]
    if args.limit:
        infos = infos[:args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    totals = Counter()
    per_scene = defaultdict(Counter)
    scans = []
    boxes = []
    worker = partial(scan_record, data_root=args.data_root, label_dir=args.label_dir)
    if args.workers == 1:
        results = map(worker, infos)
    else:
        pool = ProcessPoolExecutor(max_workers=args.workers)
        results = pool.map(worker, infos, chunksize=16)
    try:
        for index, (row, box_rows) in enumerate(results, 1):
            scans.append(row)
            boxes.extend(box_rows)
            for key, value in row.items():
                if key not in ("token", "scene"):
                    totals[key] += value
                    per_scene[row["scene"]][key] += value
            if row["human_boxes"] == 0:
                totals["scans_without_human_boxes"] += 1
            elif row["points_inside_boxes"] > 0 and row["human_points"] == 0:
                totals["boxed_scans_with_zero_human_labels"] += 1
            if index % 500 == 0 or index == len(infos):
                print(f"Audited {index}/{len(infos)} scans", flush=True)
    finally:
        if args.workers > 1:
            pool.shutdown()

    box_zero = sum(b["points_inside"] > 0 and b["human_points_inside"] == 0 for b in boxes)
    box_nonempty = sum(b["points_inside"] > 0 for b in boxes)
    box_cov = [b["human_points_inside"] / b["points_inside"]
               for b in boxes if b["points_inside"] > 0]
    scan_cov = [r["human_inside_boxes"] / r["points_inside_boxes"]
                for r in scans if r["points_inside_boxes"] > 0]
    summary = {
        "sources": {"ann_file": str(args.ann_file), "data_root": str(args.data_root),
                    "label_dir": str(args.label_dir)},
        "scans": len(scans), "scenes": len(per_scene),
        "totals": dict(totals),
        "coverage": {
            "box_point_acceptance": ratio(totals["human_inside_boxes"], totals["points_inside_boxes"]),
            "box_point_acceptance_in_training_range": ratio(
                totals["human_points_in_training_range"], totals["inside_box_points_in_training_range"]),
            "in_box_point_any_camera_fov": ratio(
                totals["inside_box_in_any_camera_fov"], totals["points_inside_boxes"]),
            "in_box_fov_point_acceptance": ratio(
                totals["human_inside_box_in_fov"], totals["inside_box_in_any_camera_fov"]),
            "human_voxel_fraction": ratio(totals["human_voxels"], totals["occupied_voxels"]),
            "box_voxel_fraction": ratio(totals["box_voxels"], totals["occupied_voxels"]),
            "box_voxel_acceptance": ratio(totals["human_voxels"], totals["box_voxels"]),
            "boxes_with_points": box_nonempty,
            "boxes_with_points_but_zero_human_labels": box_zero,
            "median_box_acceptance": float(np.median(box_cov)) if box_cov else None,
            "p10_box_acceptance": float(np.percentile(box_cov, 10)) if box_cov else None,
            "median_scan_acceptance": float(np.median(scan_cov)) if scan_cov else None,
            "p10_scan_acceptance": float(np.percentile(scan_cov, 10)) if scan_cov else None,
        },
        "worst_boxed_scans": sorted(
            (r for r in scans if r["points_inside_boxes"] >= 20),
            key=lambda r: r["human_inside_boxes"] / r["points_inside_boxes"]
        )[:20],
        "note": "Boxes were inputs to label generation. These are coverage diagnostics, not independent point-level accuracy.",
    }
    write_csv(args.out_dir / "per_scan.csv", scans)
    write_csv(args.out_dir / "per_box.csv", boxes)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"scans": summary["scans"], "coverage": summary["coverage"]}, indent=2))


if __name__ == "__main__":
    main()

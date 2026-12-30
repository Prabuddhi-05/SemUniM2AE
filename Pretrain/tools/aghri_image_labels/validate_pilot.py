"""Audit a completed AGHRI SAM 2 pseudo-label pilot without point GT.

This checks structural alignment, box coverage, geometry/mask disagreements,
threshold sensitivity and produces contact sheets for qualitative review.
None of these measurements is point-wise semantic precision or recall.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from generate import human_boxes, load_points
from geometry import box_membership


def text_font(size, bold=False):
    family = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{family}", size)


def image_tile(image: Image.Image, caption: str, size=(460, 290)) -> Image.Image:
    width, height = size
    tile = Image.new("RGB", size, "white")
    thumb = image.convert("RGB")
    thumb.thumbnail((width - 12, height - 45), Image.Resampling.LANCZOS)
    tile.paste(thumb, ((width - thumb.width)//2, 34 + (height-40-thumb.height)//2))
    draw = ImageDraw.Draw(tile)
    draw.text((9, 7), caption, fill="#172833", font=text_font(15, True))
    draw.rectangle((0, 0, width-1, height-1), outline="#d0dce2", width=2)
    return tile


def contact_sheets(tiles, directory: Path, prefix: str, columns=4, rows=3):
    directory.mkdir(parents=True, exist_ok=True)
    per_page = columns * rows
    for first in range(0, len(tiles), per_page):
        page = Image.new("RGB", (columns*460, rows*290), "#e9eef1")
        for offset, tile in enumerate(tiles[first:first+per_page]):
            page.paste(tile, ((offset % columns)*460, (offset // columns)*290))
        page.save(directory / f"{prefix}_{first//per_page+1:02d}.png")


def prompt_crops(record: dict, overlay_dir: Path):
    crops = []
    for camera in record["camera_records"]:
        if not camera["prompt_count"]:
            continue
        matches = [row for row in json.loads(Path(camera["annotation_file"]).read_text())
                   if row["File"] == camera["original_image_name"]]
        if len(matches) != 1:
            continue
        overlay = Image.open(overlay_dir / f"{record['token']}_{camera['camera']}.png").convert("RGB")
        for number, item in enumerate(matches[0].get("Labels", []), 1):
            raw = item["BoundingBoxes"]
            if not (isinstance(raw, list) and len(raw) == 4
                    and all(isinstance(value, (int, float)) for value in raw)):
                continue
            x, y, w, h = map(float, raw)
            rect = (max(0, int(x)-24), max(0, int(y)-24),
                    min(overlay.width, int(x+w)+24), min(overlay.height, int(y+h)+24))
            if rect[2] <= rect[0] or rect[3] <= rect[1]:
                continue
            crop = overlay.crop(rect)
            scale = min(420 / crop.width, 240 / crop.height)
            if scale > 1:
                crop = crop.resize((round(crop.width * scale), round(crop.height * scale)),
                                   Image.Resampling.LANCZOS)
            caption = (f"{record['scene_name'][-4:]} "
                       f"{camera['camera'].removeprefix('cam_fish_')} box {number} "
                       f"| view +{camera['positive_lidar_points']}")
            crops.append(image_tile(crop, caption))
    return crops


def transition_counts(directory_a: Path, directory_b: Path, tokens):
    counts = Counter()
    for token in tokens:
        with np.load(directory_a / f"{token}.npz", allow_pickle=False) as left, \
                np.load(directory_b / f"{token}.npz", allow_pickle=False) as right:
            a, b = left["labels"], right["labels"]
            if len(a) != len(b):
                raise ValueError(f"Threshold runs differ in point count: {token}")
            for source in (-1, 0, 1):
                for target in (-1, 0, 1):
                    counts[f"{source}_to_{target}"] += int(((a == source) & (b == target)).sum())
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ann-file", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--validation-dir", required=True, type=Path)
    args = parser.parse_args()
    run_dirs = {name: args.validation_dir / name for name in ("t050", "t070", "t090")}
    for directory in run_dirs.values():
        if not (directory / "review_summary.json").is_file():
            raise ValueError(f"Run review.py first: {directory}")
    with args.ann_file.open("rb") as stream:
        infos = pickle.load(stream)["infos"]
    by_token = {str(info["token"]): info for info in infos}
    tokens = sorted(path.stem for path in args.pilot_dir.glob("*.npz"))
    if len(tokens) != 24:
        raise ValueError(f"Expected 24 saved pilot scans, found {len(tokens)}")

    exact_match = True
    for token in tokens:
        with np.load(args.pilot_dir / f"{token}.npz", allow_pickle=False) as old, \
                np.load(run_dirs["t050"] / f"{token}.npz", allow_pickle=False) as new:
            for key in ("labels", "support_views", "mask_quality", "point_count", "token"):
                exact_match &= bool(np.array_equal(old[key], new[key]))
    if not exact_match:
        raise ValueError("Reproduced 0.5 run differs from saved pilot")

    totals = Counter()
    box_rows = []
    scan_rows = []
    scores = []
    views = []
    crops = []
    for token in tokens:
        info = by_token[token]
        xyz = load_points(args.data_root, info)[:, :3]
        boxes = human_boxes(info)
        inside = box_membership(xyz, boxes)
        expanded = box_membership(xyz, boxes, 0.2)
        inside_any = inside.any(axis=1)
        expanded_any = expanded.any(axis=1)
        with np.load(run_dirs["t050"] / f"{token}.npz", allow_pickle=False) as data:
            labels = data["labels"].copy()
            support = data["support_views"].copy()
        if len(labels) != len(xyz):
            raise ValueError(f"Point count mismatch: {token}")
        if np.any((labels == 1) & ~inside_any):
            raise ValueError(f"Human label outside a 3D box: {token}")
        if np.any((labels == 0) & expanded_any):
            raise ValueError(f"Background label in expanded box: {token}")
        totals["inside_box_ignore"] += int(((labels == -1) & inside_any).sum())
        totals["margin_only_ignore"] += int(((labels == -1) & expanded_any & ~inside_any).sum())
        totals["outside_expanded_ignore"] += int(((labels == -1) & ~expanded_any).sum())
        totals["human_two_or_more_views"] += int(((labels == 1) & (support >= 2)).sum())
        totals["points"] += len(labels)
        totals["human"] += int((labels == 1).sum())
        totals["background"] += int((labels == 0).sum())
        totals["ignore"] += int((labels == -1).sum())
        for number in range(len(boxes)):
            count = int(inside[:, number].sum())
            human = int(((labels == 1) & inside[:, number]).sum())
            box_rows.append({"scene": info["scene_name"], "token": token,
                             "box_index": number, "points_inside": count,
                             "human_points": human,
                             "human_fraction_of_box_points": human/count if count else None})
        record = json.loads((run_dirs["t050"] / f"{token}.json").read_text())
        for camera in record["camera_records"]:
            scores.extend(camera["accepted_mask_scores"])
        camera = max(record["camera_records"], key=lambda item: item["positive_lidar_points"])
        overlay = run_dirs["t050"] / "figures" / f"{token}_{camera['camera']}.png"
        caption = (f"{info['scene_name']} {camera['camera'].removeprefix('cam_fish_')} | "
                   f"{int((labels == 1).sum())} human / {len(boxes)} boxes")
        views.append(image_tile(Image.open(overlay), caption))
        crops.extend(prompt_crops(record, run_dirs["t050"] / "figures"))
        scan_rows.append({"scene": info["scene_name"], "token": token,
                          "human_boxes": len(boxes), "points_inside_boxes": int(inside_any.sum()),
                          "human": int((labels == 1).sum()),
                          "background": int((labels == 0).sum()),
                          "ignore": int((labels == -1).sum())})

    contact_sheets(views, args.validation_dir / "contact_sheets", "views")
    contact_sheets(crops, args.validation_dir / "contact_sheets", "prompts")
    summaries = {name: json.loads((path / "review_summary.json").read_text())
                 for name, path in run_dirs.items()}
    coverage = [row["human_fraction_of_box_points"] for row in box_rows
                if row["human_fraction_of_box_points"] is not None]
    summary = {
        "note": "Diagnostics only. 2D/3D boxes are used to generate labels; no independent point GT exists.",
        "pilot_exactly_reproduced": exact_match,
        "scans": len(tokens), "human_boxes": len(box_rows),
        "counts": dict(totals),
        "box_coverage_quantiles": dict(zip(("min", "q1", "median", "q3", "max"),
                                           map(float, np.quantile(coverage, [0, .25, .5, .75, 1])))),
        "zero_human_boxes": [row for row in box_rows if row["human_points"] == 0],
        "low_coverage_boxes_below_0_3": [row for row in box_rows
                                          if row["human_fraction_of_box_points"] is not None
                                          and row["human_fraction_of_box_points"] < .3],
        "mask_quality_score_quantiles": dict(zip(("min", "q1", "median", "q3", "max"),
                                                 map(float, np.quantile(scores, [0, .25, .5, .75, 1])))),
        "threshold_summaries": {name: {key: value for key, value in data.items()
                                        if key in ("human", "background", "ignore", "accepted_masks",
                                                   "scans_with_zero_human_points", "problems")}
                                for name, data in summaries.items()},
        "transitions_0_5_to_0_7": transition_counts(run_dirs["t050"], run_dirs["t070"], tokens),
        "transitions_0_5_to_0_9": transition_counts(run_dirs["t050"], run_dirs["t090"], tokens),
        "per_box": box_rows, "per_scan": scan_rows,
    }
    args.validation_dir.mkdir(parents=True, exist_ok=True)
    (args.validation_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: summary[key] for key in (
        "pilot_exactly_reproduced", "scans", "human_boxes", "counts",
        "box_coverage_quantiles", "zero_human_boxes", "low_coverage_boxes_below_0_3",
        "mask_quality_score_quantiles", "threshold_summaries",
        "transitions_0_5_to_0_7", "transitions_0_5_to_0_9")}, indent=2))


if __name__ == "__main__":
    main()

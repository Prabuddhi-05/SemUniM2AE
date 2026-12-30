"""Generate conservative AGHRI LiDAR pseudo-labels from 2D boxes + SAM 2.

Output is aligned one-to-one with each original converted five-column LiDAR
file. Labels: 1 human, 0 background, -1 ignore. This is a pilot, not a
validated semantic ground-truth generator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from annotations import FisheyeBoxIndex
from geometry import (
    CAMERA_ORDER, box_membership, project_fisheye, prompt_rectangle,
    visible_points,
)


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_infos(infos: list, limit: int) -> list:
    if limit < 0:
        raise ValueError("--limit must be nonnegative")
    if limit == 0 or limit >= len(infos):
        return infos
    indices = np.unique(np.linspace(0, len(infos) - 1, limit, dtype=np.int64))
    return [infos[int(index)] for index in indices]


def human_boxes(info: dict) -> np.ndarray:
    boxes = np.asarray(info.get("gt_boxes", []), dtype=np.float64).reshape(-1, 7)
    names = np.asarray(info.get("gt_names", []), dtype=object)
    if len(boxes) != len(names):
        raise ValueError("AGHRI box/name count mismatch")
    counts = np.asarray(info.get("num_lidar_pts", np.ones(len(boxes))), dtype=np.int64)
    if len(counts) != len(boxes):
        raise ValueError("AGHRI box/point-count mismatch")
    keep = (names == "human") & (counts > 0)
    result = boxes[keep]
    if len(result) and (not np.isfinite(result).all() or np.any(result[:, 3:6] <= 0)):
        raise ValueError("AGHRI contains invalid human boxes")
    return result


def load_points(data_root: Path, info: dict) -> np.ndarray:
    path = data_root / info["lidar_path"]
    raw = np.fromfile(path, dtype="<f4")
    if len(raw) % 5:
        raise ValueError(f"AGHRI LiDAR file is not Nx5 float32: {path}")
    points = raw.reshape(-1, 5)
    if not np.isfinite(points[:, :3]).all():
        raise ValueError(f"Non-finite LiDAR XYZ: {path}")
    return points


def padded_box(box: np.ndarray, padding: float, image_size: tuple[int, int]) -> np.ndarray:
    width, height = image_size
    x0, y0, x1, y1 = map(float, box)
    return np.array([
        max(0, x0 - padding), max(0, y0 - padding),
        min(width - 1, x1 + padding), min(height - 1, y1 + padding),
    ], dtype=np.float32)


def make_bev(path: Path, points: np.ndarray, boxes: np.ndarray, labels: np.ndarray | None):
    width = height = 800
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    x, y = points[:, 0], points[:, 1]
    px = np.rint((x + 24) / 48 * (width - 1)).astype(int)
    py = np.rint((24 - y) / 48 * (height - 1)).astype(int)
    valid = (px >= 0) & (px < width) & (py >= 0) & (py < height)
    colours = {0: "#999999", -1: "#edb458", 1: "#e62135"}
    if labels is None:
        labels = np.zeros(len(points), dtype=np.int8)
    for label in (0, -1, 1):
        for index in np.flatnonzero(valid & (labels == label)):
            draw.point((int(px[index]), int(py[index])), fill=colours[label])
    for box in boxes:
        cx, cy, _, dx, dy, _, yaw = map(float, box)
        c, s = np.cos(yaw), np.sin(yaw)
        corners = []
        for lx, ly in ((-dx/2, -dy/2), (dx/2, -dy/2), (dx/2, dy/2), (-dx/2, dy/2)):
            xx, yy = cx + c*lx - s*ly, cy + s*lx + c*ly
            corners.append(((xx + 24) / 48 * (width - 1), (24 - yy) / 48 * (height - 1)))
        draw.line(corners + [corners[0]], fill="#00bcd4", width=3)
    image.save(path)


def make_camera_overlay(
    path: Path, image: Image.Image, union_mask: np.ndarray,
    rects: list[np.ndarray], pixels: np.ndarray, visible: np.ndarray,
    labels: np.ndarray | None,
):
    canvas = image.convert("RGB")
    if union_mask.any():
        tint = Image.new("RGB", canvas.size, (255, 35, 35))
        mask = Image.fromarray((union_mask.astype(np.uint8) * 85), mode="L")
        canvas.paste(tint, (0, 0), mask)
    draw = ImageDraw.Draw(canvas)
    if labels is not None:
        for index in np.flatnonzero(visible & (labels == 1)):
            u, v = np.rint(pixels[index]).astype(int)
            draw.ellipse((u-2, v-2, u+2, v+2), fill="#ffef00")
    for rect in rects:
        draw.rectangle(tuple(map(float, rect)), outline="#00f0ff", width=2)
    canvas.save(path)


def create_predictor(checkpoint: Path, config: str, device: str):
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("SAM 2 needs a CUDA GPU for the requested device")
    model = build_sam2(config, str(checkpoint), device=device,
                       apply_postprocessing=False)
    return SAM2ImagePredictor(model)


def predict_mask(predictor, rect: np.ndarray):
    import torch
    with torch.inference_mode():
        masks, scores, _ = predictor.predict(box=rect, multimask_output=True)
    best = int(np.argmax(scores))
    return np.asarray(masks[best], dtype=bool), float(scores[best])


def save_npz_atomic(path: Path, **arrays):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        temporary = Path(tmp.name)
        np.savez_compressed(tmp, **arrays)
    os.replace(temporary, path)


def process_scan(info, args, index, predictor, annotation_index, model_hash):
    token = str(info["token"])
    if tuple(info["cams"]) != CAMERA_ORDER:
        raise ValueError(f"Unexpected camera order for {token}")
    if info.get("sweeps"):
        raise ValueError("AGHRI label pilot expects keyframe LiDAR only")
    output_path = args.out_dir / f"{token}.npz"
    if not args.geometry_only and output_path.exists() and not args.overwrite:
        print(f"[{index}] skip existing {token}", flush=True)
        return None

    points = load_points(args.data_root, info)
    xyz = points[:, :3]
    boxes = human_boxes(info)
    inside = box_membership(xyz, boxes)
    expanded = box_membership(xyz, boxes, args.background_margin_m)
    inside_any = inside.any(axis=1)
    outside_expanded = ~expanded.any(axis=1)
    positive = np.zeros(len(points), dtype=bool)
    mask_hit = np.zeros(len(points), dtype=bool)
    support_views = np.zeros(len(points), dtype=np.uint8)
    best_quality = np.zeros(len(points), dtype=np.float32)
    camera_records = []
    overlay_dir = args.out_dir / "figures"
    make_overlays = index <= args.max_overlay_scans
    if make_overlays:
        overlay_dir.mkdir(exist_ok=True)

    for camera_name in CAMERA_ORDER:
        camera = info["cams"][camera_name]
        image_path = args.data_root / camera["data_path"]
        with Image.open(image_path) as loaded:
            image = loaded.convert("RGB").copy()
        size = image.size
        pixels, depth, valid = project_fisheye(xyz, camera, size)
        visible, px, py = visible_points(pixels, depth, valid, size, args.depth_tolerance_m)
        if args.prompt_source == "2d":
            source_rects, annotation_path, original_name, annotation_details = annotation_index.boxes_for(
                info, camera_name, size
            )
            rects = [padded_box(rect, args.prompt_padding_px, size) for rect in source_rects]
        else:
            annotation_path = None
            original_name = image_path.name
            annotation_details = {"status": "projected3d_prompt"}
            rects = []
            for box_id, box in enumerate(boxes):
                rect = prompt_rectangle(
                    box, camera, size, args.prompt_padding_px,
                    xyz[inside[:, box_id]],
                )
                if rect is not None:
                    rects.append(rect)

        union_mask = np.zeros((size[1], size[0]), dtype=bool)
        camera_positive = np.zeros(len(points), dtype=bool)
        accepted_scores = []
        if predictor is not None and rects:
            # PIL may expose a read-only NumPy view; torchvision expects a
            # writable array when converting this image into a tensor.
            predictor.set_image(np.array(image, copy=True))
            for rect in rects:
                mask, score = predict_mask(predictor, rect)
                if mask.shape != union_mask.shape:
                    raise ValueError(f"SAM 2 mask/image shape mismatch in {camera_name}")
                if score < args.min_mask_quality:
                    continue
                # A box prompt can still produce a mask elsewhere; constrain
                # it to the prompt before accepting any LiDAR points.
                prompt_region = np.zeros_like(mask)
                x0, y0, x1, y1 = np.rint(rect).astype(int)
                prompt_region[y0:y1+1, x0:x1+1] = True
                mask &= prompt_region
                union_mask |= mask
                matched = visible & inside_any & mask[py, px]
                camera_positive |= matched
                best_quality[matched] = np.maximum(best_quality[matched], score)
                accepted_scores.append(round(score, 4))
            predictor.reset_predictor()
        positive |= camera_positive
        support_views += camera_positive.astype(np.uint8)
        mask_hit |= visible & union_mask[py, px]
        camera_records.append({
            "camera": camera_name,
            "image": camera["data_path"],
            "original_image_name": original_name,
            "annotation_file": str(annotation_path) if annotation_path else None,
            "annotation_details": annotation_details,
            "prompt_count": len(rects),
            "accepted_mask_count": len(accepted_scores),
            "accepted_mask_scores": accepted_scores,
            "visible_lidar_points": int(visible.sum()),
            "positive_lidar_points": int(camera_positive.sum()),
        })
        if make_overlays:
            # Geometry-only: yellow = projected points inside a 3D human box.
            # With SAM 2: yellow = points accepted by this camera's mask.
            overlay_positive = inside_any if args.geometry_only else camera_positive
            overlay_labels = np.where(overlay_positive, 1, 0).astype(np.int8)
            make_camera_overlay(
                overlay_dir / f"{token}_{camera_name}.png", image, union_mask,
                rects, pixels, visible, overlay_labels,
            )

    labels = None
    if not args.geometry_only:
        labels = np.full(len(points), -1, dtype=np.int8)
        if len(boxes) or args.no_box_policy == "background":
            labels[outside_expanded & ~mask_hit] = 0
        labels[positive] = 1
        if len(labels) != len(points):
            raise AssertionError("Output labels lost original point alignment")
        save_npz_atomic(
            output_path,
            labels=labels,
            support_views=support_views,
            mask_quality=best_quality.astype(np.float16),
            point_count=np.asarray(len(points), dtype=np.int64),
            token=np.asarray(token),
        )
    if make_overlays:
        make_bev(overlay_dir / f"{token}_bev.png", xyz, boxes, labels)
    counts = {
        "human": int((labels == 1).sum()) if labels is not None else None,
        "background": int((labels == 0).sum()) if labels is not None else None,
        "ignore": int((labels == -1).sum()) if labels is not None else None,
    }
    record = {
        "token": token,
        "scene_name": info["scene_name"],
        "lidar_path": info["lidar_path"],
        "raw_point_count": len(points),
        "human_box_count": len(boxes),
        "points_inside_human_boxes": int(inside_any.sum()),
        "point_labels": counts,
        "camera_records": camera_records,
        "prompt_source": args.prompt_source,
        "checkpoint_sha256": model_hash,
        "model_config": args.sam_config if model_hash else None,
        "geometry_only": args.geometry_only,
    }
    (args.out_dir / f"{token}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(
        f"[{index}] {token} boxes={len(boxes)} inside={inside_any.sum()} "
        f"human={counts['human']} background={counts['background']} ignore={counts['ignore']}",
        flush=True,
    )
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ann-file", required=True, type=Path,
                        help="AGHRI train PKL; use --allow-nontrain for another split")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--source-root", type=Path,
                        help="Raw Updated Dataset_PW root, needed for existing 2D boxes")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, help="SAM 2.1 checkpoint")
    parser.add_argument("--sam-config", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompt-source", choices=("2d", "projected3d"), default="2d")
    parser.add_argument("--geometry-only", action="store_true",
                        help="Draw projections/prompts; do not load SAM 2 or write labels")
    parser.add_argument("--allow-nontrain", action="store_true")
    parser.add_argument("--limit", type=int, default=4,
                        help="Evenly spaced scans; 0 means all records")
    parser.add_argument("--max-overlay-scans", type=int, default=4)
    parser.add_argument("--prompt-padding-px", type=float, default=6.0)
    parser.add_argument("--min-mask-quality", type=float, default=0.5,
                        help="SAM 2 predicted mask-IoU cutoff; not a class probability")
    parser.add_argument("--depth-tolerance-m", type=float, default=0.3)
    parser.add_argument("--background-margin-m", type=float, default=0.2)
    parser.add_argument("--no-box-policy", choices=("ignore", "background"), default="ignore")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if "train" not in args.ann_file.name and not args.allow_nontrain:
        parser.error("Use the train PKL or explicitly pass --allow-nontrain")
    if args.prompt_source == "2d" and not args.source_root:
        parser.error("--source-root is required for existing 2D boxes")
    if not args.geometry_only and (args.checkpoint is None or not args.checkpoint.is_file()):
        parser.error("A local --checkpoint is required for SAM 2 inference")
    if args.limit < 0 or args.max_overlay_scans < 0:
        parser.error("--limit and --max-overlay-scans must be nonnegative")
    for name in ("min_mask_quality", "depth_tolerance_m", "background_margin_m", "prompt_padding_px"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be nonnegative")
    if not 0 <= args.min_mask_quality <= 1:
        parser.error("--min-mask-quality must be in [0,1]")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with args.ann_file.open("rb") as stream:
        data = pickle.load(stream)
    if data.get("metadata", {}).get("version") != "v1.0-aghri":
        raise ValueError("Expected v1.0-aghri PKL")
    infos = select_infos(data["infos"], args.limit)
    annotation_index = FisheyeBoxIndex(args.source_root) if args.prompt_source == "2d" else None
    predictor = None if args.geometry_only else create_predictor(
        args.checkpoint, args.sam_config, args.device
    )
    model_hash = None if args.geometry_only else hash_file(args.checkpoint)
    run_config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    run_config["checkpoint_sha256"] = model_hash
    run_config_path = args.out_dir / "run_config.json"
    if (run_config_path.exists() and not args.overwrite
            and any(args.out_dir.glob("*.npz"))):
        previous = json.loads(run_config_path.read_text())
        if previous != run_config:
            raise ValueError(
                "Output directory already contains labels from a different "
                "run configuration; use a new versioned --out-dir"
            )
    run_config_path.write_text(json.dumps(run_config, indent=2) + "\n")
    print(f"Selected {len(infos)} scans from {len({i['scene_name'] for i in infos})} scenes")
    records = []
    for index, info in enumerate(infos, 1):
        result = process_scan(info, args, index, predictor, annotation_index, model_hash)
        if result is not None:
            records.append(result)
    print(f"Processed {len(records)} scans; output: {args.out_dir}")


if __name__ == "__main__":
    main()

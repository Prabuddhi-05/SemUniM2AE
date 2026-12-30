"""Run a frozen nuScenes PTv3 teacher on AGHRI keyframe LiDAR scans.

The output arrays retain the order and length of each original five-column
AGHRI .bin file. No AGHRI semantic labels are used or assumed.
"""

import argparse
import hashlib
import json
import pickle
import runpy
import sys
from pathlib import Path

import numpy as np
import torch


PEDESTRIAN_CLASS = 6  # Pointcept nuScenes 16-class config.
GRID_SIZE = 0.05


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_teacher(pointcept_root, checkpoint_path, device):
    sys.path.insert(0, str(pointcept_root))
    from pointcept.models import build_model

    config_path = (pointcept_root / "configs/nuscenes/"
                   "semseg-pt-v3m1-0-base.py")
    model_config = runpy.run_path(str(config_path))["model"]
    if model_config["num_classes"] != 16:
        raise ValueError("Expected the official 16-class nuScenes PTv3 config")

    # This preserves checkpoint tensors while making attention feasible on an
    # 8 GB local GPU without compiling FlashAttention.
    backbone = model_config["backbone"]
    backbone["enable_flash"] = False
    backbone["enc_patch_size"] = (128,) * len(backbone["enc_patch_size"])
    backbone["dec_patch_size"] = (128,) * len(backbone["dec_patch_size"])

    model = build_model(model_config)
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    state = {(key[7:] if key.startswith("module.") else key): value
             for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def grid_sample_all_points(coords, grid_size=GRID_SIZE):
    """One deterministic point per 5 cm cell, with inverse to raw order."""
    cells = np.floor(coords / grid_size).astype(np.int32)
    cells -= cells.min(axis=0, keepdims=True)
    _, chosen, inverse = np.unique(
        cells, axis=0, return_index=True, return_inverse=True
    )
    return chosen, inverse, cells[chosen]


def infer_scan(model, points, device):
    coords = np.ascontiguousarray(points[:, :3], dtype=np.float32)
    chosen, inverse, grid_coords = grid_sample_all_points(coords)
    sampled = coords[chosen]
    # Pointcept's nuScenes adapter scales the fourth column by 255. AGHRI
    # stores zero placeholders in that column, so its strength stays zero.
    strength = np.ascontiguousarray(points[chosen, 3:4] / 255.0,
                                    dtype=np.float32)
    features = np.concatenate((sampled, strength), axis=1)
    inputs = {
        "coord": torch.from_numpy(sampled).to(device),
        "grid_coord": torch.from_numpy(grid_coords).to(device),
        "feat": torch.from_numpy(features).to(device),
        "offset": torch.tensor([len(sampled)], dtype=torch.int32, device=device),
    }
    with torch.no_grad():
        logits = model(inputs)["seg_logits"]
        probabilities = torch.softmax(logits.float(), dim=1)
    if probabilities.shape != (len(sampled), 16):
        raise RuntimeError("Teacher logits do not match the sampled points")
    probabilities = probabilities.cpu().numpy()
    human_probability = probabilities[:, PEDESTRIAN_CLASS][inverse]
    predicted_class = probabilities.argmax(axis=1)[inverse]
    confidence = probabilities.max(axis=1)[inverse]
    if len(human_probability) != len(points):
        raise RuntimeError("Teacher output is not aligned with the raw scan")
    return human_probability, predicted_class, confidence, len(sampled)


def choose_rows(infos, limit):
    if limit == 0 or limit >= len(infos):
        return infos
    indices = np.linspace(0, len(infos) - 1, limit, dtype=np.int64)
    return [infos[int(index)] for index in np.unique(indices)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pointcept-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ann-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=24,
                        help="Evenly spaced pilot scans; 0 means the full split")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be non-negative")
    for path in (args.pointcept_root, args.checkpoint, args.ann_file,
                 args.data_root):
        if not path.exists():
            parser.error("Missing input: %s" % path)
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required for PTv3 inference")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with args.ann_file.open("rb") as stream:
        metadata = pickle.load(stream)
    rows = choose_rows(metadata["infos"], args.limit)
    teacher = load_teacher(args.pointcept_root, args.checkpoint, "cuda")
    model_hash = sha256_file(args.checkpoint)
    print("Loaded teacher checkpoint SHA256:", model_hash, flush=True)
    print("Selected %d scans across %d scenes" % (
        len(rows), len({row.get("scene_name", "") for row in rows})), flush=True)

    summary_path = args.out_dir / "summary.jsonl"
    with summary_path.open("w" if args.overwrite else "a") as summary:
        for number, info in enumerate(rows, 1):
            token = info["token"]
            output_path = args.out_dir / (token + ".npz")
            if output_path.exists() and not args.overwrite:
                print("[%d/%d] skip %s" % (number, len(rows), token), flush=True)
                continue
            source = args.data_root / info["lidar_path"]
            raw = np.fromfile(source, dtype="<f4")
            if len(raw) % 5:
                raise ValueError("AGHRI scan is not Nx5 float32: %s" % source)
            points = raw.reshape(-1, 5)
            if not np.isfinite(points[:, :3]).all():
                raise ValueError("Non-finite XYZ coordinates in %s" % source)
            human_prob, pred_class, confidence, sampled_count = infer_scan(
                teacher, points, "cuda"
            )
            np.savez_compressed(
                output_path,
                human_probability=human_prob.astype(np.float16),
                predicted_class=pred_class.astype(np.uint8),
                confidence=confidence.astype(np.float16),
                point_count=np.asarray(len(points), dtype=np.int64),
                token=np.asarray(token),
            )
            record = {
                "token": token,
                "scene_name": info.get("scene_name"),
                "lidar_path": info["lidar_path"],
                "raw_points": len(points),
                "sampled_points": sampled_count,
                "human_fraction_argmax": float(np.mean(pred_class == PEDESTRIAN_CLASS)),
                "human_fraction_p_gt_0_5": float(np.mean(human_prob > 0.5)),
                "human_probability_mean": float(np.mean(human_prob)),
                "human_probability_max": float(np.max(human_prob)),
                "num_human_boxes": int(len(info.get("gt_boxes", []))),
                "teacher_sha256": model_hash,
            }
            summary.write(json.dumps(record) + "\n")
            summary.flush()
            print("[%d/%d] %s: %d raw, %d sampled, %.3f%% human" % (
                number, len(rows), token, len(points), sampled_count,
                100 * record["human_fraction_argmax"]), flush=True)


if __name__ == "__main__":
    main()

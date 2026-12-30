"""Visual and box-based sanity checks for AGHRI teacher pseudo-labels."""

import argparse
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def box_corners(box):
    x, y, _, dx, dy, _, yaw = box[:7]
    local = np.array([
        [dx / 2, dy / 2], [-dx / 2, dy / 2],
        [-dx / 2, -dy / 2], [dx / 2, -dy / 2],
        [dx / 2, dy / 2],
    ])
    c, s = np.cos(yaw), np.sin(yaw)
    return local @ np.array([[c, s], [-s, c]]) + [x, y]


def inside_boxes(coords, boxes):
    inside = np.zeros(len(coords), dtype=bool)
    for box in boxes:
        x, y, z, dx, dy, dz, yaw = box[:7]
        delta = coords - [x, y, z]
        c, s = np.cos(yaw), np.sin(yaw)
        local_x = delta[:, 0] * c + delta[:, 1] * s
        local_y = -delta[:, 0] * s + delta[:, 1] * c
        inside |= ((np.abs(local_x) <= dx / 2) &
                   (np.abs(local_y) <= dy / 2) &
                   (np.abs(delta[:, 2]) <= dz / 2))
    return inside


def make_figure(coords, human_probability, boxes, token, destination):
    selected = human_probability >= 0.5
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
    for ax in axes:
        ax.scatter(coords[:, 0], coords[:, 1], s=0.2, c="0.65", alpha=0.5)
        for box in boxes:
            corners = box_corners(box)
            ax.plot(corners[:, 0], corners[:, 1], c="deepskyblue", lw=1.3)
        ax.set_aspect("equal")
        ax.set_xlim(-24, 24)
        ax.set_ylim(-24, 24)
        ax.set_xlabel("LiDAR x (m)")
        ax.set_ylabel("LiDAR y (m)")
    axes[0].scatter(coords[selected, 0], coords[selected, 1],
                    s=1.5, c="crimson", alpha=0.85)
    axes[0].set_title("Predicted human probability >= 0.5")
    draw = axes[1].scatter(coords[:, 0], coords[:, 1], s=0.8,
                           c=human_probability, cmap="magma", vmin=0, vmax=1)
    axes[1].set_title("Human probability per original point")
    fig.colorbar(draw, ax=axes[1], label="P(human)")
    fig.suptitle(token + " | cyan = AGHRI human boxes")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ann-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--pseudo-dir", type=Path, required=True)
    parser.add_argument("--max-plots", type=int, default=24)
    args = parser.parse_args()

    with args.ann_file.open("rb") as stream:
        infos = pickle.load(stream)["infos"]
    by_token = {info["token"]: info for info in infos}
    figures_dir = args.pseudo_dir / "figures"
    figures_dir.mkdir(exist_ok=True)
    records = []
    for path in sorted(args.pseudo_dir.glob("*.npz")):
        token = path.stem
        if token not in by_token:
            raise ValueError("Pseudo-label token is absent from annotation split: %s" % token)
        info = by_token[token]
        points = np.fromfile(args.data_root / info["lidar_path"],
                             dtype="<f4").reshape(-1, 5)
        with np.load(path) as data:
            probability = data["human_probability"].astype(np.float32)
            predicted_class = data["predicted_class"]
            if str(data["token"]) != token:
                raise ValueError("Token mismatch in %s" % path)
        if len(probability) != len(points) or len(predicted_class) != len(points):
            raise ValueError("Pseudo-label count differs from raw points: %s" % path)
        raw_boxes = np.asarray(info.get("gt_boxes", []), dtype=np.float32)
        boxes = raw_boxes[:, :7] if raw_boxes.size else np.empty((0, 7), dtype=np.float32)
        inside = inside_boxes(points[:, :3], boxes)
        record = {
            "token": token,
            "scene_name": info.get("scene_name"),
            "point_count": len(points),
            "human_boxes": len(boxes),
            "points_inside_boxes": int(inside.sum()),
            "predicted_human_points": int((probability >= 0.5).sum()),
            "human_fraction_inside_boxes": (
                float((probability[inside] >= 0.5).mean()) if inside.any() else None),
            "human_fraction_outside_boxes": (
                float((probability[~inside] >= 0.5).mean()) if (~inside).any() else None),
            "mean_probability_inside_boxes": (
                float(probability[inside].mean()) if inside.any() else None),
            "mean_probability_outside_boxes": (
                float(probability[~inside].mean()) if (~inside).any() else None),
        }
        records.append(record)
        if len(records) <= args.max_plots:
            make_figure(points[:, :3], probability, boxes, token,
                        figures_dir / (token + ".png"))
        print(json.dumps(record), flush=True)
    (args.pseudo_dir / "review_summary.json").write_text(
        json.dumps(records, indent=2) + "\n")
    print("Reviewed %d scans; figures: %s" % (len(records), figures_dir))


if __name__ == "__main__":
    main()

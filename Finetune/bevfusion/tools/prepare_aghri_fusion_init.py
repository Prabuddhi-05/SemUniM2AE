"""Combine the selected AGHRI LiDAR detector with epoch-50 UniM2AE weights."""

import argparse
import json
import os
import tempfile

import torch


def state_from(path):
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Empty or invalid checkpoint: {path}")
    return {
        key[7:] if key.startswith("module.") else key: value
        for key, value in state.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lidar-detector", required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    detector = state_from(args.lidar_detector)
    pretrain = state_from(args.pretrained)
    lidar_count = sum(key.startswith("encoders.lidar.") for key in detector)
    camera_count = sum(key.startswith("encoders.camera.backbone.") for key in pretrain)
    fuser_count = sum(key.startswith("fuser.") for key in pretrain)
    if lidar_count < 100 or camera_count < 100 or fuser_count < 10:
        raise RuntimeError(
            f"Incomplete source checkpoints: LiDAR={lidar_count}, "
            f"camera backbone={camera_count}, MMIM fuser={fuser_count}"
        )

    # Keep all detector tensors, including its fitted one-class decoder/head.
    # The pretraining conversion supplies the camera backbone and MMIM fuser.
    merged = detector.copy()
    copied = []
    for key, tensor in pretrain.items():
        if key.startswith(("encoders.camera.", "fuser.")):
            merged[key] = tensor
            copied.append(key)

    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=os.path.dirname(output), prefix=".fusion_init_", suffix=".pth", delete=False
    ) as temporary:
        temporary_path = temporary.name
    try:
        torch.save({"state_dict": merged}, temporary_path)
        os.replace(temporary_path, output)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)

    report = {
        "lidar_detector": os.path.abspath(args.lidar_detector),
        "pretrained": os.path.abspath(args.pretrained),
        "output": output,
        "detector_tensor_count": len(detector),
        "detector_lidar_tensor_count": lidar_count,
        "pretrain_camera_backbone_tensor_count": camera_count,
        "pretrain_fuser_tensor_count": fuser_count,
        "copied_pretrain_tensor_count": len(copied),
        "merged_tensor_count": len(merged),
    }
    with open(output + ".json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

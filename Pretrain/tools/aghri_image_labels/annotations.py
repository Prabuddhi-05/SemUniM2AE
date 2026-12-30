"""Resolve existing AGHRI fisheye 2D boxes to converted PKL camera frames."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from geometry import CAMERA_ORDER


class FisheyeBoxIndex:
    def __init__(self, source_root: Path):
        self.root = source_root
        names = []
        for split in ("train", "val", "test"):
            path = source_root / "split_lists" / f"{split}.txt"
            names.extend(line.strip() for line in path.read_text().splitlines() if line.strip())
        if len(names) != 65 or len(set(names)) != 65:
            raise ValueError("Expected the 65 ordered AGHRI source scenes")
        self.scene_paths = {}
        for number, name in enumerate(names, 1):
            matches = list(source_root.glob(f"dataset_part*/{name}"))
            matches = [path for path in matches if path.is_dir()]
            if len(matches) != 1:
                raise ValueError(f"Cannot uniquely resolve AGHRI scene {name}: {matches}")
            self.scene_paths[f"aghri-scene-{number:04d}"] = matches[0]
        self._records = {}

    @staticmethod
    def _filename_time(filename: str) -> float:
        stem = Path(filename).stem
        seconds, nanos = stem.split("_", 1)
        return int(seconds) + int(nanos) / (10 ** len(nanos))

    def boxes_for(self, info: dict, camera_name: str, image_size: tuple[int, int]):
        if camera_name not in CAMERA_ORDER:
            raise ValueError(f"Unexpected camera {camera_name}")
        scene_name = info["scene_name"]
        if scene_name not in self.scene_paths:
            raise KeyError(f"Unknown converted scene {scene_name}")
        source_scene = self.scene_paths[scene_name]
        annotation_path = source_scene / "annotations" / f"{camera_name}_ann.json"
        cache_key = (scene_name, camera_name)
        if cache_key not in self._records:
            rows = json.loads(annotation_path.read_text())
            records = {}
            for row in rows:
                filename = row["File"]
                records.setdefault(filename, []).append(row)
            self._records[cache_key] = records
        converted_name = Path(info["cams"][camera_name]["data_path"]).name
        prefix = scene_name + "__"
        if not converted_name.startswith(prefix):
            raise ValueError(f"Converted image name does not start with {prefix}: {converted_name}")
        original_name = converted_name[len(prefix):]
        candidates = self._records[cache_key].get(original_name, [])
        if not candidates:
            return [], annotation_path, original_name, {
                "status": "missing_frame", "duplicate_rows": 0,
                "skipped_placeholder_boxes": 0,
            }
        # One source file contains duplicate filenames with different timestamps
        # and slightly different boxes. Prefer the row whose timestamp matches
        # the actual image filename, not an arbitrary first or last row.
        frame_time = self._filename_time(original_name)
        record = min(candidates, key=lambda row: abs(float(row["Timestamp"]) - frame_time))
        timestamp_offset = abs(float(record["Timestamp"]) - frame_time)
        if timestamp_offset > 0.1:
            return [], annotation_path, original_name, {
                "status": "timestamp_mismatch",
                "duplicate_rows": len(candidates),
                "timestamp_offset_s": timestamp_offset,
                "skipped_placeholder_boxes": 0,
            }
        width, height = image_size
        boxes = []
        skipped_placeholders = 0
        for label in record.get("Labels", []):
            raw = label.get("BoundingBoxes")
            if isinstance(raw, (tuple, list)) and len(raw) == 4 and all(
                isinstance(value, (int, float)) for value in raw
            ):
                positions = [raw]
            elif isinstance(raw, list) and all(
                isinstance(value, dict) and "Position" in value for value in raw
            ):
                positions = [value["Position"] for value in raw]
            else:
                raise ValueError(f"Invalid AGHRI 2D box in {annotation_path}: {raw}")
            for position in positions:
                if len(position) != 4:
                    raise ValueError(f"Invalid AGHRI 2D box position: {position}")
                x, y, w, h = map(float, position)
                if not np.isfinite([x, y, w, h]).all() or w <= 0 or h <= 0:
                    raise ValueError(f"Invalid AGHRI 2D box values: {position}")
                # Two malformed rows contain a plausible person rectangle plus
                # a nearly full-image placeholder. The latter is not a person.
                if w >= 0.8 * width and h >= 0.8 * height:
                    skipped_placeholders += 1
                    continue
                rect = np.array([
                    np.clip(x, 0, width - 1), np.clip(y, 0, height - 1),
                    np.clip(x + w, 0, width - 1), np.clip(y + h, 0, height - 1),
                ], dtype=np.float32)
                if rect[2] - rect[0] >= 2 and rect[3] - rect[1] >= 2:
                    boxes.append(rect)
        return boxes, annotation_path, original_name, {
            "status": "matched" if len(candidates) == 1 else "duplicate_resolved_by_timestamp",
            "duplicate_rows": len(candidates),
            "timestamp_offset_s": timestamp_offset,
            "skipped_placeholder_boxes": skipped_placeholders,
        }

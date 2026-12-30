"""Convert the five AGHRI original-pretraining checkpoints for detection."""

import argparse
import hashlib
import json
from pathlib import Path

from convert import convert


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, nargs="+", default=[10, 20, 30, 40, 50])
    args = parser.parse_args()

    sources = [args.source_dir / f"epoch_{epoch}.pth" for epoch in args.epochs]
    missing = [str(path) for path in sources if not path.is_file()]
    if missing:
        parser.error("Missing pretraining checkpoints: " + ", ".join(missing))

    for epoch, source in zip(args.epochs, sources):
        output_dir = args.target_dir / f"epoch_{epoch}"
        output_dir.mkdir(parents=True, exist_ok=True)
        full = output_dir / "unim2ae-pre.pth"
        lidar = output_dir / "unim2ae-lidar-only-pre.pth"
        manifest = output_dir / "conversion.json"
        source_hash = sha256(source)
        if (full.is_file() and full.stat().st_size > 0 and
                lidar.is_file() and lidar.stat().st_size > 0 and manifest.is_file()):
            old = json.loads(manifest.read_text())
            if old.get("source_sha256") == source_hash:
                print(f"Epoch {epoch}: already converted from this source; skipping", flush=True)
                continue

        print(f"Epoch {epoch}: converting {source}", flush=True)
        weights = convert(str(source), str(full), outputs=("full", "lidar"))
        lidar_keys = [key for key in weights if key.startswith("encoders.lidar.")]
        if not lidar_keys:
            raise RuntimeError(f"Epoch {epoch}: no LiDAR weights were converted")
        if not full.is_file() or not lidar.is_file():
            raise RuntimeError(f"Epoch {epoch}: conversion output is missing")
        record = {
            "epoch": epoch,
            "source": str(source.resolve()),
            "source_sha256": source_hash,
            "full_checkpoint": str(full.resolve()),
            "lidar_checkpoint": str(lidar.resolve()),
            "full_tensor_count": len(weights),
            "lidar_tensor_count": len(lidar_keys),
        }
        manifest.write_text(json.dumps(record, indent=2) + "\n")
        print(f"Epoch {epoch}: {len(lidar_keys)} LiDAR tensors, {len(weights)} total", flush=True)


if __name__ == "__main__":
    main()

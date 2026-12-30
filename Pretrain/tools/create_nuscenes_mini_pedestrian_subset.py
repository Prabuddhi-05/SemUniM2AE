"""Select nuScenes mini training samples with keyframe pedestrian LiDAR points.

Only the PKL index is filtered. Each retained record, including its cameras,
sweeps, calibration, and annotations, is copied unchanged into the output PKL.
"""

import argparse
import json
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np


PEDESTRIAN_IDS = (2, 3, 4, 6)
PRETRAIN_ROOT = Path(__file__).resolve().parents[1]


def load_json(path):
    with path.open() as handle:
        return json.load(handle)


def build_label_paths(data_root):
    version_dir = data_root / 'v1.0-mini'
    keyframe_lidar = {
        record['sample_token']: record
        for record in load_json(version_dir / 'sample_data.json')
        if record['is_key_frame'] and
        record['filename'].startswith('samples/LIDAR_TOP/')
    }
    labels_by_lidar_token = {
        record['sample_data_token']: record['filename']
        for record in load_json(version_dir / 'lidarseg.json')
    }
    return keyframe_lidar, labels_by_lidar_token


def resolve_data_file(data_root, relative_path):
    """Accept both flat and nested v1.0-mini sensor layouts."""
    for candidate in (data_root / relative_path,
                      data_root / 'v1.0-mini' / relative_path):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError('Cannot find %s below %s' %
                            (relative_path, data_root))


def create_subset(source, data_root, output):
    if int(np.__version__.split('.')[0]) >= 2:
        raise RuntimeError(
            'Create the subset with NumPy 1.x. The cluster pretraining '
            'environment cannot unpickle NumPy 2.x arrays.'
        )
    with source.open('rb') as handle:
        original = pickle.load(handle)
    if not isinstance(original, dict) or not isinstance(original.get('infos'), list):
        raise ValueError('Expected a nuScenes info PKL containing an infos list')
    if len(original['infos']) != 323:
        raise ValueError('Expected 323 nuScenes mini training samples; found %d' %
                         len(original['infos']))

    keyframe_lidar, labels_by_lidar_token = build_label_paths(data_root)
    selected = []
    human_point_count = 0
    for info in original['infos']:
        token = info['token']
        if token not in keyframe_lidar:
            raise ValueError('No keyframe LiDAR entry for sample %s' % token)
        lidar_record = keyframe_lidar[token]
        lidar_token = lidar_record['token']
        if lidar_token not in labels_by_lidar_token:
            raise ValueError('No LiDARSeg entry for sample %s' % token)
        if not str(info['lidar_path']).endswith(lidar_record['filename']):
            raise ValueError('LiDAR path differs from sample_data.json for %s' % token)

        point_file = resolve_data_file(data_root, lidar_record['filename'])
        label_file = resolve_data_file(data_root,
                                       labels_by_lidar_token[lidar_token])
        labels = np.fromfile(str(label_file), dtype=np.uint8)
        point_bytes = point_file.stat().st_size
        if point_bytes % (5 * 4) or len(labels) != point_bytes // (5 * 4):
            raise ValueError('LiDAR point/label count mismatch for %s' % token)
        if len(info.get('cams', {})) != 6:
            raise ValueError('Expected six synchronized camera views for %s' % token)

        n_human = int(np.isin(labels, PEDESTRIAN_IDS).sum())
        if n_human:
            selected.append(info)
            human_point_count += n_human

    if len(selected) != 259:
        raise ValueError('Expected 259 pedestrian-positive samples; found %d' %
                         len(selected))
    if len({info['token'] for info in selected}) != len(selected):
        raise ValueError('Duplicate sample token in selected records')

    subset = dict(original)
    subset['infos'] = selected
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError('Output already exists: %s' % output)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=str(output.parent),
                                         prefix=output.name + '.',
                                         suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            pickle.dump(subset, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(str(temporary), str(output))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()

    with output.open('rb') as handle:
        reloaded = pickle.load(handle)
    if (len(reloaded['infos']) != 259 or
            [item['token'] for item in reloaded['infos']] !=
            [item['token'] for item in selected] or
            reloaded['metadata'] != original['metadata']):
        raise ValueError('Saved subset failed verification')
    report = dict(
        source=str(source), output=str(output),
        selection='Keyframe LiDARSeg has at least one pedestrian point',
        raw_pedestrian_ids=list(PEDESTRIAN_IDS),
        original_training_samples=len(original['infos']),
        selected_training_samples=len(selected),
        selected_camera_images=sum(len(info['cams']) for info in selected),
        selected_pedestrian_points=human_point_count,
        tokens=[info['token'] for info in selected],
    )
    output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path,
                        default=PRETRAIN_ROOT / 'data/nuscenes')
    parser.add_argument('--source', type=Path,
                        default=PRETRAIN_ROOT / 'data/nuscenes/nuscenes_infos_train.pkl')
    parser.add_argument('--output', type=Path,
                        default=PRETRAIN_ROOT / 'data/subsets/nuscenes_infos_train_pedestrian_positive.pkl')
    args = parser.parse_args()
    report = create_subset(args.source.resolve(), args.data_root.resolve(),
                           args.output.resolve())
    print('Saved %d of %d training samples, %d camera images, %d pedestrian points to %s' %
          (report['selected_training_samples'],
           report['original_training_samples'],
           report['selected_camera_images'],
           report['selected_pedestrian_points'], report['output']))


if __name__ == '__main__':
    main()

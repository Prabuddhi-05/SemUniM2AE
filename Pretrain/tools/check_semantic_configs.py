"""Resolve the canonical semantic configs and check their experiment settings."""

from pathlib import Path

from mmcv import Config


ROOT = Path(__file__).resolve().parents[1]
METHODS = (
    "original", "semantic_masking", "decoder_semantic",
    "post_mmim_semantic", "semantic_masking_decoder_combined",
)


def main():
    for dataset in ("nuscenes_all", "nuscenes_ped", "aghri"):
        for method in METHODS:
            path = ROOT / "configs" / dataset / f"{dataset}_{method}.py"
            cfg = Config.fromfile(str(path))
            assert cfg.runner.max_epochs == (50 if dataset == "aghri" else 200), path
            assert cfg.data.train.filter_empty_gt is False, path
            train_ann = str(cfg.data.train.ann_file)
            assert train_ann.endswith(
                "aghri_fisheye_lidar_infos_train.pkl" if dataset == "aghri"
                else "nuscenes_infos_train.pkl"
            ), path
            expected_mask = method in (
                "semantic_masking", "semantic_masking_decoder_combined")
            middle = cfg.model.middle_encoder
            assert bool(middle.get("semantic_masking", False)) == expected_mask, path
            if expected_mask:
                assert middle.target_total_mask_ratio == 0.7, path
                assert middle.background_weight == 1.2, path
                if dataset != "nuscenes_all":
                    assert middle.high_priority_weight == 0.10, path
                    expected_ids = (
                        [2, 3, 4, 6]
                        if dataset == "nuscenes_ped" and method == "semantic_masking"
                        else [1]
                    )
                    assert list(middle.high_priority_ids) == expected_ids, path
                else:
                    assert middle.high_priority_weight == 0.75, path
                    assert middle.medium_priority_weight == 0.95, path
                    assert middle.low_priority_weight == 1.05, path
            expected_semantics = method in (
                "decoder_semantic", "post_mmim_semantic",
                "semantic_masking_decoder_combined")
            head = cfg.model.get("semantic_head")
            assert bool(head) == expected_semantics, path
            if expected_semantics:
                assert cfg.model.semantic_attachment == (
                    "post_mmim" if method == "post_mmim_semantic" else "decoder"
                ), path
                assert head.num_classes == (32 if dataset == "nuscenes_all" else 2), path
                assert head.loss_weight == (0.25 if dataset == "nuscenes_all" else 2.0), path
                assert head.in_channels == (
                    195 if method == "post_mmim_semantic" else 131
                ), path
            print(f"OK {dataset}/{method}")


if __name__ == "__main__":
    main()

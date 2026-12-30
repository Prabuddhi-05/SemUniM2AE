model = dict(
    type='UniM2AE',
    semantic_attachment='decoder',
    neck=dict(
        type='SSTv2Decoder',
        d_model=[128, 128, 128, 128, 128, 128],
        nhead=[8, 8, 8, 8, 8, 8],
        num_blocks=6,
        dim_feedforward=[256, 256, 256, 256, 256, 256],
        output_shape=(200, 200, 2),
        num_attached_conv=-1,
        debug=True,
        use_fake_voxels=True),
    bbox_head=dict(
        type='ReconstructionHead',
        in_channels=192,
        feat_channels=192,
        num_chamfer_points=10,
        pred_dims=3,
        only_masked=True,
        relative_error=False,
        loss_weights=dict(
            loss_occupied=1.0,
            loss_num_points_masked=1.0,
            loss_chamfer_src_masked=1.0,
            loss_chamfer_dst_masked=1.0,
            loss_num_points_unmasked=0.0,
            loss_chamfer_src_unmasked=0.0,
            loss_chamfer_dst_unmasked=0.0),
        use_chamfer=True,
        use_num_points=True,
        use_fake_voxels=True),
    train_cfg=dict(
        assigner=dict(
            type='MaxIoUAssigner',
            iou_calculator=dict(type='BboxOverlapsNearest3D'),
            pos_iou_thr=0.6,
            neg_iou_thr=0.3,
            min_pos_iou=0.3,
            ignore_iof_thr=-1),
        allowed_border=0,
        code_weight=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2],
        pos_weight=-1,
        debug=False),
    test_cfg=dict(
        use_rotate_nms=True,
        nms_across_levels=False,
        nms_pre=1000,
        nms_thr=0.2,
        score_thr=0.05,
        min_bbox_size=0,
        max_num=500),
    fusion_module=dict(
        type='MMIM',
        volume_h=200,
        volume_w=200,
        volume_z=2,
        embed_dims=192,
        strides=[1, 1],
        positional_encoding=dict(
            type='SinePositionalEncoding3D', num_feats=64, normalize=True),
        encoder=dict(
            type='DetrTransformerEncoder',
            num_layers=3,
            transformerlayers=dict(
                type='BaseTransformerLayer',
                attn_cfgs=dict(
                    type='MultiScaleDeformableAttention3D',
                    embed_dims=192,
                    num_heads=8,
                    num_levels=2,
                    num_points=4,
                    im2col_step=64,
                    dropout=0.0,
                    batch_first=False,
                    norm_cfg=None,
                    init_cfg=None),
                ffn_cfgs=dict(embed_dims=192),
                feedforward_channels=768,
                ffn_dropout=0.0,
                operation_order=('self_attn', 'norm', 'ffn', 'norm')),
            init_cfg=None)),
    voxel_layer=dict(
        voxel_size=(0.5, 0.5, 4),
        max_num_points=-1,
        point_cloud_range=[-50, -50, -5, 50, 50, 3],
        max_voxels=(-1, -1)),
    voxel_encoder=dict(
        type='DynamicVFE',
        in_channels=5,
        feat_channels=[64, 128],
        with_distance=False,
        voxel_size=(0.5, 0.5, 4),
        with_cluster_center=True,
        with_voxel_center=True,
        return_gt_points=True,
        point_cloud_range=[-50, -50, -5, 50, 50, 3],
        norm_cfg=dict(type='naiveSyncBN1d', eps=0.001, momentum=0.01)),
    middle_encoder=dict(
        type='SSTInputLayerV2Masked',
        window_shape=(16, 16, 1),
        sparse_shape=(200, 200, 2),
        voxel_size=(0.5, 0.5, 4),
        shuffle_voxels=True,
        debug=True,
        drop_info=({
            0: {
                'max_tokens': 30,
                'drop_range': (0, 30)
            },
            1: {
                'max_tokens': 60,
                'drop_range': (30, 60)
            },
            2: {
                'max_tokens': 100,
                'drop_range': (60, 100)
            },
            3: {
                'max_tokens': 200,
                'drop_range': (100, 200)
            },
            4: {
                'max_tokens': 256,
                'drop_range': (200, 100000)
            }
        }, {
            0: {
                'max_tokens': 30,
                'drop_range': (0, 30)
            },
            1: {
                'max_tokens': 60,
                'drop_range': (30, 60)
            },
            2: {
                'max_tokens': 100,
                'drop_range': (60, 100)
            },
            3: {
                'max_tokens': 200,
                'drop_range': (100, 200)
            },
            4: {
                'max_tokens': 256,
                'drop_range': (200, 100000)
            }
        }),
        pos_temperature=10000,
        normalize_pos=False,
        mute=True,
        masking_ratio=0.7,
        drop_points_th=100,
        pred_dims=3,
        use_chamfer=True,
        use_num_points=True,
        use_fake_voxels=True,
        fake_voxels_ratio=0.1,
        semantic_masking=True,
        priority_masking=True,
        target_total_mask_ratio=0.7,
        high_priority_ids=[1],
        medium_priority_ids=[],
        low_priority_ids=[],
        background_ids=[0, -1],
        high_priority_weight=0.1,
        background_weight=1.2,
        debug_semantic_masking=False),
    backbone=dict(
        type='SSTv2',
        d_model=[128, 128, 128, 128, 128, 128, 128, 128],
        nhead=[8, 8, 8, 8, 8, 8, 8, 8],
        num_blocks=8,
        dim_feedforward=[256, 256, 256, 256, 256, 256, 256, 256],
        output_shape=[200, 200],
        num_attached_conv=0,
        conv_kwargs=[
            dict(kernel_size=3, dilation=1, padding=1, stride=1),
            dict(kernel_size=3, dilation=1, padding=1, stride=1),
            dict(kernel_size=3, dilation=2, padding=2, stride=1)
        ],
        conv_in_channel=128,
        conv_out_channel=128,
        debug=True,
        masked=True),
    semantic_head=dict(
        type='PointSemanticHead',
        in_channels=131,
        num_classes=2,
        hidden_channels=128,
        num_layers=2,
        dropout=0.0,
        ignore_index=-1,
        loss_weight=2.0),
    camera_backbone=dict(
        type='MAESwinEncoder',
        img_size=(256, 704),
        patch_size=4,
        in_chans=3,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        drop_path_rate=0.0,
        ape=False,
        patch_norm=True,
        use_checkpoint=True,
        mask_ratio=0.75),
    camera_vtransform=dict(
        type='VolumeTransform',
        volume_h=100,
        volume_w=100,
        volume_z=1,
        embed_dims=256,
        in_channels=768,
        mask_ratio=0.75,
        volume_encoder=dict(
            type='volumeEncoder',
            num_layers=6,
            pc_range=[-50, -50, -5, 50, 50, 3],
            return_intermediate=False,
            transformerlayers=dict(
                type='volumeLayer',
                attn_cfgs=[
                    dict(
                        type='SpatialCrossAttention',
                        pc_range=[-50, -50, -5, 50, 50, 3],
                        deformable_attention=dict(
                            type='MSDeformableAttention3D',
                            embed_dims=256,
                            num_points=4,
                            num_levels=1),
                        embed_dims=256)
                ],
                feedforward_channels=512,
                ffn_dropout=0.1,
                embed_dims=256,
                conv_num=2,
                operation_order=('cross_attn', 'norm', 'ffn', 'norm',
                                 'conv')))),
    camera_decoder=dict(
        type='MAESwinDecoder',
        patch_size=4,
        in_chans=3,
        embed_dim=96,
        depths=[2, 2, 18, 2],
        mlp_ratio=4,
        num_patches=(8, 22),
        decoder_embed_dim=512,
        decoder_depth=1,
        decoder_num_heads=16,
        norm_pix_loss=True))
point_cloud_range = [-50, -50, -5, 50, 50, 3]
number_of_sweeps = 9
lidarseg_version = 'v1.0-mini'
class_names = [
    'car', 'truck', 'trailer', 'bus', 'construction_vehicle', 'bicycle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'barrier'
]
dataset_type = 'NuScenesDataset'
data_root = './data/nuscenes/'
input_modality = dict(
    use_lidar=True,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False)
file_client_args = dict(backend='disk')
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=dict(backend='disk')),
    dict(
        type='LoadPointsFromMultiSweeps',
        sweeps_num=9,
        file_client_args=dict(backend='disk'),
        pad_empty_sweeps=True,
        remove_close=True,
        close_radius=2.0,
        test_mode=True,
        use_dim=[0, 1, 2, 3, 4]),
    dict(
        type='LoadLidarSegLabels',
        label_mapping='pedestrian_binary',
        data_root='./data/nuscenes/',
        version='v1.0-mini',
        ignore_label=-1,
        file_client_args=dict(backend='disk')),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(
        type='ImageAug3D',
        final_dim=[256, 704],
        resize_lim=[0.44, 0.61],
        bot_pct_lim=[0.0, 0.0],
        rand_flip=True,
        is_train=True),
    dict(
        type='GlobalRotScaleTrans',
        rot_range=[-0.3925, 0.3925],
        scale_ratio_range=[0.95, 1.05],
        translation_std=[0, 0, 0]),
    dict(type='RandomFlip3Dv2', flip_ratio_bev_horizontal=0.5, sync_2d=False),
    dict(
        type='PointsRangeFilter',
        point_cloud_range=[-49.95, -49.95, -4.95, 49.95, 49.95, 2.95]),
    dict(
        type='ObjectRangeFilter',
        point_cloud_range=[-49.95, -49.95, -4.95, 49.95, 49.95, 2.95]),
    dict(
        type='ObjectNameFilter',
        classes=[
            'car', 'truck', 'trailer', 'bus', 'construction_vehicle',
            'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone', 'barrier'
        ]),
    dict(
        type='ImageNormalize',
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]),
    dict(type='PointShuffle'),
    dict(
        type='DefaultFormatBundle3D',
        class_names=[
            'car', 'truck', 'trailer', 'bus', 'construction_vehicle',
            'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone', 'barrier'
        ]),
    dict(
        type='Collect3D',
        keys=[
            'points', 'img', 'gt_bboxes_3d', 'gt_labels_3d',
            'point_sem_labels', 'point_sem_valid_mask'
        ],
        meta_keys=[
            'camera_intrinsics', 'camera2ego', 'lidar2ego', 'lidar2camera',
            'camera2lidar', 'lidar2image', 'img_aug_matrix', 'lidar_aug_matrix'
        ])
]
test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=dict(backend='disk')),
    dict(
        type='LoadPointsFromMultiSweeps',
        sweeps_num=9,
        file_client_args=dict(backend='disk'),
        pad_empty_sweeps=True,
        remove_close=True,
        close_radius=2.0,
        test_mode=True,
        use_dim=[0, 1, 2, 3, 4]),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(256, 704),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='ImageAug3D',
                final_dim=[256, 704],
                resize_lim=[0.48, 0.48],
                bot_pct_lim=[0.0, 0.0],
                rand_flip=False,
                is_train=False),
            dict(
                type='GlobalRotScaleTrans',
                rot_range=[0, 0],
                scale_ratio_range=[1.0, 1.0],
                translation_std=[0, 0, 0]),
            dict(type='RandomFlip3Dv2', sync_2d=False),
            dict(
                type='PointsRangeFilter',
                point_cloud_range=[-49.95, -49.95, -4.95, 49.95, 49.95, 2.95]),
            dict(
                type='ImageNormalize',
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
            dict(
                type='DefaultFormatBundle3D',
                class_names=[
                    'car', 'truck', 'trailer', 'bus', 'construction_vehicle',
                    'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone',
                    'barrier'
                ],
                with_label=False),
            dict(
                type='Collect3D',
                keys=['points', 'img'],
                meta_keys=[
                    'camera_intrinsics', 'camera2ego', 'lidar2ego',
                    'lidar2camera', 'camera2lidar', 'lidar2image',
                    'img_aug_matrix', 'lidar_aug_matrix'
                ])
        ])
]
eval_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=dict(backend='disk')),
    dict(
        type='LoadPointsFromMultiSweeps',
        sweeps_num=9,
        file_client_args=dict(backend='disk'),
        pad_empty_sweeps=True,
        remove_close=True,
        close_radius=2.0,
        test_mode=True,
        use_dim=[0, 1, 2, 3, 4]),
    dict(
        type='DefaultFormatBundle3D',
        class_names=[
            'car', 'truck', 'trailer', 'bus', 'construction_vehicle',
            'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone', 'barrier'
        ],
        with_label=False),
    dict(type='Collect3D', keys=['points'])
]
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=12,
    train=dict(
        type='NuScenesDataset',
        data_root='./data/nuscenes/',
        ann_file='./data/nuscenes/nuscenes_infos_train.pkl',
        filter_empty_gt=False,
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(
                type='LoadPointsFromFile',
                coord_type='LIDAR',
                load_dim=5,
                use_dim=5,
                file_client_args=dict(backend='disk')),
            dict(
                type='LoadPointsFromMultiSweeps',
                sweeps_num=9,
                file_client_args=dict(backend='disk'),
                pad_empty_sweeps=True,
                remove_close=True,
                close_radius=2.0,
                test_mode=True,
                use_dim=[0, 1, 2, 3, 4]),
            dict(
                type='LoadLidarSegLabels',
                label_mapping='pedestrian_binary',
                data_root='./data/nuscenes/',
                version='v1.0-mini',
                ignore_label=-1,
                file_client_args=dict(backend='disk')),
            dict(
                type='LoadAnnotations3D',
                with_bbox_3d=True,
                with_label_3d=True),
            dict(
                type='ImageAug3D',
                final_dim=[256, 704],
                resize_lim=[0.44, 0.61],
                bot_pct_lim=[0.0, 0.0],
                rand_flip=True,
                is_train=True),
            dict(
                type='GlobalRotScaleTrans',
                rot_range=[-0.3925, 0.3925],
                scale_ratio_range=[0.95, 1.05],
                translation_std=[0, 0, 0]),
            dict(
                type='RandomFlip3Dv2',
                flip_ratio_bev_horizontal=0.5,
                sync_2d=False),
            dict(
                type='PointsRangeFilter',
                point_cloud_range=[-49.95, -49.95, -4.95, 49.95, 49.95, 2.95]),
            dict(
                type='ObjectRangeFilter',
                point_cloud_range=[-49.95, -49.95, -4.95, 49.95, 49.95, 2.95]),
            dict(
                type='ObjectNameFilter',
                classes=[
                    'car', 'truck', 'trailer', 'bus', 'construction_vehicle',
                    'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone',
                    'barrier'
                ]),
            dict(
                type='ImageNormalize',
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
            dict(type='PointShuffle'),
            dict(
                type='DefaultFormatBundle3D',
                class_names=[
                    'car', 'truck', 'trailer', 'bus', 'construction_vehicle',
                    'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone',
                    'barrier'
                ]),
            dict(
                type='Collect3D',
                keys=[
                    'points', 'img', 'gt_bboxes_3d', 'gt_labels_3d',
                    'point_sem_labels', 'point_sem_valid_mask'
                ],
                meta_keys=[
                    'camera_intrinsics', 'camera2ego', 'lidar2ego',
                    'lidar2camera', 'camera2lidar', 'lidar2image',
                    'img_aug_matrix', 'lidar_aug_matrix'
                ])
        ],
        classes=[
            'car', 'truck', 'trailer', 'bus', 'construction_vehicle',
            'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone', 'barrier'
        ],
        modality=dict(
            use_lidar=True,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        test_mode=False,
        box_type_3d='LiDAR'),
    val=dict(
        type='NuScenesDataset',
        data_root='./data/nuscenes/',
        ann_file='./data/nuscenes/nuscenes_infos_val.pkl',
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(
                type='LoadPointsFromFile',
                coord_type='LIDAR',
                load_dim=5,
                use_dim=5,
                file_client_args=dict(backend='disk')),
            dict(
                type='LoadPointsFromMultiSweeps',
                sweeps_num=9,
                file_client_args=dict(backend='disk'),
                pad_empty_sweeps=True,
                remove_close=True,
                close_radius=2.0,
                test_mode=True,
                use_dim=[0, 1, 2, 3, 4]),
            dict(
                type='MultiScaleFlipAug3D',
                img_scale=(256, 704),
                pts_scale_ratio=1,
                flip=False,
                transforms=[
                    dict(
                        type='ImageAug3D',
                        final_dim=[256, 704],
                        resize_lim=[0.48, 0.48],
                        bot_pct_lim=[0.0, 0.0],
                        rand_flip=False,
                        is_train=False),
                    dict(
                        type='GlobalRotScaleTrans',
                        rot_range=[0, 0],
                        scale_ratio_range=[1.0, 1.0],
                        translation_std=[0, 0, 0]),
                    dict(type='RandomFlip3Dv2', sync_2d=False),
                    dict(
                        type='PointsRangeFilter',
                        point_cloud_range=[
                            -49.95, -49.95, -4.95, 49.95, 49.95, 2.95
                        ]),
                    dict(
                        type='ImageNormalize',
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
                    dict(
                        type='DefaultFormatBundle3D',
                        class_names=[
                            'car', 'truck', 'trailer', 'bus',
                            'construction_vehicle', 'bicycle', 'motorcycle',
                            'pedestrian', 'traffic_cone', 'barrier'
                        ],
                        with_label=False),
                    dict(
                        type='Collect3D',
                        keys=['points', 'img'],
                        meta_keys=[
                            'camera_intrinsics', 'camera2ego', 'lidar2ego',
                            'lidar2camera', 'camera2lidar', 'lidar2image',
                            'img_aug_matrix', 'lidar_aug_matrix'
                        ])
                ])
        ],
        classes=[
            'car', 'truck', 'trailer', 'bus', 'construction_vehicle',
            'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone', 'barrier'
        ],
        modality=dict(
            use_lidar=True,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        test_mode=True,
        box_type_3d='LiDAR'),
    test=dict(
        type='NuScenesDataset',
        data_root='./data/nuscenes/',
        ann_file='./data/nuscenes/nuscenes_infos_val.pkl',
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(
                type='LoadPointsFromFile',
                coord_type='LIDAR',
                load_dim=5,
                use_dim=5,
                file_client_args=dict(backend='disk')),
            dict(
                type='LoadPointsFromMultiSweeps',
                sweeps_num=9,
                file_client_args=dict(backend='disk'),
                pad_empty_sweeps=True,
                remove_close=True,
                close_radius=2.0,
                test_mode=True,
                use_dim=[0, 1, 2, 3, 4]),
            dict(
                type='MultiScaleFlipAug3D',
                img_scale=(256, 704),
                pts_scale_ratio=1,
                flip=False,
                transforms=[
                    dict(
                        type='ImageAug3D',
                        final_dim=[256, 704],
                        resize_lim=[0.48, 0.48],
                        bot_pct_lim=[0.0, 0.0],
                        rand_flip=False,
                        is_train=False),
                    dict(
                        type='GlobalRotScaleTrans',
                        rot_range=[0, 0],
                        scale_ratio_range=[1.0, 1.0],
                        translation_std=[0, 0, 0]),
                    dict(type='RandomFlip3Dv2', sync_2d=False),
                    dict(
                        type='PointsRangeFilter',
                        point_cloud_range=[
                            -49.95, -49.95, -4.95, 49.95, 49.95, 2.95
                        ]),
                    dict(
                        type='ImageNormalize',
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
                    dict(
                        type='DefaultFormatBundle3D',
                        class_names=[
                            'car', 'truck', 'trailer', 'bus',
                            'construction_vehicle', 'bicycle', 'motorcycle',
                            'pedestrian', 'traffic_cone', 'barrier'
                        ],
                        with_label=False),
                    dict(
                        type='Collect3D',
                        keys=['points', 'img'],
                        meta_keys=[
                            'camera_intrinsics', 'camera2ego', 'lidar2ego',
                            'lidar2camera', 'camera2lidar', 'lidar2image',
                            'img_aug_matrix', 'lidar_aug_matrix'
                        ])
                ])
        ],
        classes=[
            'car', 'truck', 'trailer', 'bus', 'construction_vehicle',
            'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone', 'barrier'
        ],
        modality=dict(
            use_lidar=True,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        test_mode=True,
        box_type_3d='LiDAR'))
evaluation = dict(
    interval=201,
    pipeline=[
        dict(
            type='LoadPointsFromFile',
            coord_type='LIDAR',
            load_dim=5,
            use_dim=5,
            file_client_args=dict(backend='disk')),
        dict(
            type='LoadPointsFromMultiSweeps',
            sweeps_num=9,
            file_client_args=dict(backend='disk'),
            pad_empty_sweeps=True,
            remove_close=True,
            close_radius=2.0,
            test_mode=True,
            use_dim=[0, 1, 2, 3, 4]),
        dict(
            type='DefaultFormatBundle3D',
            class_names=[
                'car', 'truck', 'trailer', 'bus', 'construction_vehicle',
                'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone',
                'barrier'
            ],
            with_label=False),
        dict(type='Collect3D', keys=['points'])
    ])
lr = 0.00025
optimizer = dict(
    type='AdamW', lr=0.00025, betas=(0.95, 0.99), weight_decay=0.001)
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
lr_config = dict(
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=1000,
    warmup_ratio=0.1,
    min_lr_ratio=1e-07)
momentum_config = None
runner = dict(type='EpochBasedRunner', max_epochs=200)
checkpoint_config = dict(interval=5, max_keep_ckpts=5)
log_config = dict(
    interval=50,
    hooks=[dict(type='TextLoggerHook'),
           dict(type='TensorboardLoggerHook')])
dist_params = dict(backend='nccl')
log_level = 'INFO'
work_dir = './work_dirs/semantic_nuscenes_ped_semantic_masking_decoder_combined_200e'
load_from = None
resume_from = None
workflow = [('train', 1)]
voxel_size = (0.5, 0.5, 4)
sparse_shape = (200, 200, 2)
encoder_blocks = 8
img_size = (256, 704)
use_chamfer = True
use_num_points = True
use_fake_voxels = True
relative_error = False
masking_ratio = 0.7
masking_ratio_img = 0.75
fake_voxels_ratio = 0.1
semantic_num_classes = 2
semantic_ignore_index = -1
semantic_loss_weight = 2.0
semantic_head_in_channels = 131
semantic_head_hidden_channels = 128
semantic_head_num_layers = 2
semantic_head_dropout = 0.0
loss_weights = dict(
    loss_occupied=1.0,
    loss_num_points_masked=1.0,
    loss_chamfer_src_masked=1.0,
    loss_chamfer_dst_masked=1.0,
    loss_num_points_unmasked=0.0,
    loss_chamfer_src_unmasked=0.0,
    loss_chamfer_dst_unmasked=0.0)
window_shape = (16, 16, 1)
shifts_list = [(0, 0), (8, 8)]
drop_info_training = dict({
    0: dict(max_tokens=30, drop_range=(0, 30)),
    1: dict(max_tokens=60, drop_range=(30, 60)),
    2: dict(max_tokens=100, drop_range=(60, 100)),
    3: dict(max_tokens=200, drop_range=(100, 200)),
    4: dict(max_tokens=256, drop_range=(200, 100000))
})
drop_info_test = dict({
    0: dict(max_tokens=30, drop_range=(0, 30)),
    1: dict(max_tokens=60, drop_range=(30, 60)),
    2: dict(max_tokens=100, drop_range=(60, 100)),
    3: dict(max_tokens=200, drop_range=(100, 200)),
    4: dict(max_tokens=256, drop_range=(200, 100000))
})
drop_info = ({
    0: {
        'max_tokens': 30,
        'drop_range': (0, 30)
    },
    1: {
        'max_tokens': 60,
        'drop_range': (30, 60)
    },
    2: {
        'max_tokens': 100,
        'drop_range': (60, 100)
    },
    3: {
        'max_tokens': 200,
        'drop_range': (100, 200)
    },
    4: {
        'max_tokens': 256,
        'drop_range': (200, 100000)
    }
}, {
    0: {
        'max_tokens': 30,
        'drop_range': (0, 30)
    },
    1: {
        'max_tokens': 60,
        'drop_range': (30, 60)
    },
    2: {
        'max_tokens': 100,
        'drop_range': (60, 100)
    },
    3: {
        'max_tokens': 200,
        'drop_range': (100, 200)
    },
    4: {
        'max_tokens': 256,
        'drop_range': (200, 100000)
    }
})
epochs = 200
fp16 = dict(loss_scale=32.0)
gpu_ids = range(0, 4)

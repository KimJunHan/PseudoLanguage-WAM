# 신규(2026-12-01): 생성 파일 — tools/nuscenes/ggs/make_cfgs_nusc.py 산출(손으로 고치지 말 것). GGS-N 관문, 설계 docs/ggs_planner_design_20261201.md §4.2,
#   준비 docs/ggs_nusc_b2d_prep_20261201.md. 기준 = nuScenes 이전 언어 최종(mcmc_sft/sft_mcmc.py, test_e3_nuim.py). 검사 tools/verify_ggs_nusc/check_cfgs_ggs_nusc_cpu.py.
log_level = 'INFO'
dist_params = dict(backend='nccl')
plugin = True
plugin_dir = 'projects/mmdet3d_plugin/'
num_gpus = 1
batch_size = 8
cumulative_iters = 6
num_iters_per_epoch = 3516
cudnn_benchmark = True
num_epochs = 10
checkpoint_epoch_interval = 1
checkpoint_config = dict(interval=3516, max_keep_ckpts=3)
log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
load_from = './results/hipad_nusc_laq_v2_teacher_stage1/latest.pth'
resume_from = None
workflow = [('train', 1)]
find_unused_parameters = True
fp16 = dict(loss_scale=32.0)
input_shape = (704, 256)
num_cams = 6
det_class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
map_class_names = ['ped_crossing', 'divider', 'boundary']
num_det_classes = 10
num_map_classes = 3
map_roi_size = (30, 60)
map_num_pts = 20
fut_ts = 12
fut_mode = 6
ego_status_dims = 10
ego_fut_ts = 6
ego_fut_cmd = 3
ego_fut_mode = 16
embed_dims = 256
num_groups = 8
num_decoder = 6
num_single_frame_decoder = 1
use_deformable_func = True
strides = [4, 8, 16, 32]
num_levels = 4
num_depth_layers = 3
drop_out = 0.1
decouple_attn = True
point_cloud_range = [-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]
temporal = True
temporal_det = True
temporal_map = True
temporal_ego = True
temporal_plan = True
task_config = dict(with_onedecoder=True)
task_select = ['det', 'map', 'plan', 'ego', 'motion']
query_select = ['det', 'map', 'plan', 'ego']
single_frame_layer = [
    'concat', 'gnn', 'inter_gnn', 'norm', 'split', 'deformable', 'concat',
    'ffn', 'norm', 'qwen_attn', 'split', 'refine'
]
temporal_frame_layer = [
    'concat', 'temp_gnn', 'gnn', 'inter_gnn', 'norm', 'split', 'deformable',
    'concat', 'ffn', 'norm', 'qwen_attn', 'split', 'refine'
]
operation_order = [
    'concat', 'gnn', 'inter_gnn', 'norm', 'split', 'deformable', 'concat',
    'ffn', 'norm', 'qwen_attn', 'split', 'refine', 'concat', 'temp_gnn', 'gnn',
    'inter_gnn', 'norm', 'split', 'deformable', 'concat', 'ffn', 'norm',
    'qwen_attn', 'split', 'refine', 'concat', 'temp_gnn', 'gnn', 'inter_gnn',
    'norm', 'split', 'deformable', 'concat', 'ffn', 'norm', 'qwen_attn',
    'split', 'refine', 'concat', 'temp_gnn', 'gnn', 'inter_gnn', 'norm',
    'split', 'deformable', 'concat', 'ffn', 'norm', 'qwen_attn', 'split',
    'refine', 'concat', 'temp_gnn', 'gnn', 'inter_gnn', 'norm', 'split',
    'deformable', 'concat', 'ffn', 'norm', 'qwen_attn', 'split', 'refine',
    'concat', 'temp_gnn', 'gnn', 'inter_gnn', 'norm', 'split', 'deformable',
    'concat', 'ffn', 'norm', 'qwen_attn', 'split', 'refine'
]
project_dir = '/home1/irteam/data-vol1/src/HiP-AD'
anchor_paths = dict(
    det='/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/nusc_det_900.npy',
    map='/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/nusc_map_100.npy',
    motion='/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/nusc_motion_6.npy')
plan_anchor_paths = '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/nusc_plan_temp_3x16.npy'
plan_anchor_refer = ('temp', '2hz')
plan_anchor_types = [('temp', '2hz')]
qwen_cache_dir = 'data/nuscenes/laq_cache'
model = dict(
    type='SparseDetector',
    qwen_cache_dir='data/nuscenes/laq_cache',
    use_grid_mask=True,
    use_deformable_func=True,
    img_backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        frozen_stages=-1,
        norm_eval=False,
        style='pytorch',
        with_cp=True,
        out_indices=(0, 1, 2, 3),
        norm_cfg=dict(type='BN', requires_grad=True),
        pretrained='ckpts/resnet50-19c8e357.pth'),
    img_neck=dict(
        type='FPN',
        num_outs=4,
        start_level=0,
        out_channels=256,
        add_extra_convs='on_output',
        relu_before_extra_convs=True,
        norm_cfg=dict(type='BN', requires_grad=True),
        no_norm_on_lateral=True,
        in_channels=[256, 512, 1024, 2048]),
    depth_branch=dict(
        type='DenseDepthNet',
        embed_dims=256,
        num_depth_layers=3,
        loss_weight=0.2),
    head=dict(
        type='SparseHead',
        task_config=dict(with_onedecoder=True),
        evaluate_bench2dive=False,
        onedecoder_head=dict(
            type='SparseOneDecoderMeanFlowGGSNusc',
            task_select=['det', 'map', 'plan', 'ego', 'motion'],
            query_select=['det', 'map', 'plan', 'ego'],
            operation_order=[
                'concat', 'gnn', 'inter_gnn', 'norm', 'split', 'deformable',
                'concat', 'ffn', 'norm', 'qwen_attn', 'split', 'refine',
                'concat', 'temp_gnn', 'gnn', 'inter_gnn', 'norm', 'split',
                'deformable', 'concat', 'ffn', 'norm', 'qwen_attn', 'split',
                'refine', 'concat', 'temp_gnn', 'gnn', 'inter_gnn', 'norm',
                'split', 'deformable', 'concat', 'ffn', 'norm', 'qwen_attn',
                'split', 'refine', 'concat', 'temp_gnn', 'gnn', 'inter_gnn',
                'norm', 'split', 'deformable', 'concat', 'ffn', 'norm',
                'qwen_attn', 'split', 'refine', 'concat', 'temp_gnn', 'gnn',
                'inter_gnn', 'norm', 'split', 'deformable', 'concat', 'ffn',
                'norm', 'qwen_attn', 'split', 'refine', 'concat', 'temp_gnn',
                'gnn', 'inter_gnn', 'norm', 'split', 'deformable', 'concat',
                'ffn', 'norm', 'qwen_attn', 'split', 'refine'
            ],
            qwen_token_attn=dict(
                type='QwenTokenAttn',
                embed_dims=256,
                num_heads=8,
                qwen_hidden_dim=1536,
                gate_init=0.0,
                num_layers=6,
                seg_bounds=[900, 1000],
                proj_hidden=512,
                sep_gate_segs=[2],
                num_token_types=7,
                token_type_names=[
                    'context', 'detection', 'tracking', 'motion', 'map',
                    'plan', 'action'
                ],
                route_segs=None),
            num_single_frame_decoder=1,
            plan_anchor_refer=('temp', '2hz'),
            with_command_embed=False,
            with_target_point_embed=False,
            with_supervise_ego_status=True,
            with_ego_instance_feature=True,
            with_incremental_plan_refine=False,
            motion_anchor=
            '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/nusc_motion_6.npy',
            cls_threshold_to_reg=0.05,
            det_instance_bank=dict(
                type='InstanceBank',
                num_anchor=900,
                embed_dims=256,
                anchor=
                '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/nusc_det_900.npy',
                anchor_handler=dict(type='SparseBox3DKeyPointsGenerator'),
                num_temp_instances=600,
                confidence_decay=0.6,
                feat_grad=False,
                class_names=[
                    'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                    'barrier', 'motorcycle', 'bicycle', 'pedestrian',
                    'traffic_cone'
                ],
                zero_velocity_classes=['barrier', 'traffic_cone']),
            map_instance_bank=dict(
                type='PlanMapMemoryInstanceBank',
                num_anchor=100,
                embed_dims=256,
                anchor=
                '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/nusc_map_100_sd.npy',
                anchor_handler=dict(type='SparsePoint3DKeyPointsGenerator'),
                num_temp_instances=0,
                confidence_decay=0.6,
                feat_grad=True),
            ego_instance_bank=dict(
                type='EgoInstanceBank',
                anchor_type='nus',
                embed_dims=256,
                num_temp_instances=1,
                feature_map_scale=(8.0, 22.0)),
            plan_instance_bank=dict(
                type='PlanningInstanceBank',
                embed_dims=256,
                ego_fut_ts=6,
                ego_fut_cmd=3,
                ego_fut_mode=16,
                num_temp_mode=16,
                feature_map_scale=(8.0, 22.0),
                anchor_paths=
                '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/nusc_plan_temp_3x16.npy',
                anchor_types=[('temp', '2hz')]),
            det_anchor_encoder=dict(
                type='SparseBox3DEncoder',
                vel_dims=3,
                embed_dims=[128, 32, 32, 64],
                mode='cat',
                output_fc=False,
                in_loops=1,
                out_loops=4),
            map_anchor_encoder=dict(
                type='SparsePoint3DEncoder',
                embed_dims=256,
                num_sample=20,
                return_points_embed=True),
            plan_diffusion=dict(
                type='MapAlignedPlanTruncatedDiffusion',
                embed_dims=256,
                ego_fut_ts=6,
                num_train_timesteps=1000,
                trunc_steps=50,
                infer_t=8,
                beta_start=0.0001,
                beta_end=0.02,
                norm_scale=(13.0, 29.0),
                norm_offset=(-1.0, 27.0),
                infer_seed=0,
                score_thr=0.4,
                lane_class_ids=(1, 2),
                boundary_class_ids=(2, ),
                search_radius=3.5,
                boundary_margin=0.1,
                clip_to_boundary=True,
                t_sampling='gauss',
                t_std=8.0,
                selective=True),
            plan_anchor_encoder=dict(
                type='SparsePoint3DEncoder',
                embed_dims=256,
                num_sample=6,
                return_points_embed=True),
            custom_op=dict(type='CustomOperation'),
            temp_graph_model=dict(
                type='TemporalSeparateAttention',
                query_select=['det', 'map', 'plan', 'ego'],
                query_list=[['det'], ['map'], ['plan', 'ego']],
                key_list=[['det'], ['map'], ['det', 'map']],
                decouple_list=[True, False, False],
                attn=[
                    dict(
                        type='MultiheadFlashAttention',
                        embed_dims=512,
                        num_heads=8,
                        batch_first=True,
                        dropout=0.1),
                    dict(
                        type='MultiheadFlashAttention',
                        embed_dims=256,
                        num_heads=8,
                        batch_first=True,
                        dropout=0.1),
                    dict(
                        type='MultiheadFlashAttention',
                        embed_dims=256,
                        num_heads=8,
                        batch_first=True,
                        dropout=0.1)
                ]),
            graph_model=dict(
                type='SeparateAttention',
                query_select=['det', 'map', 'plan', 'ego'],
                separate_list=[['det'], ['map']],
                decouple_list=[True, False],
                attn=[
                    dict(
                        type='MultiheadFlashAttention',
                        embed_dims=512,
                        num_heads=8,
                        batch_first=True,
                        dropout=0.1),
                    dict(
                        type='MultiheadFlashAttention',
                        embed_dims=256,
                        num_heads=8,
                        batch_first=True,
                        dropout=0.1)
                ]),
            inter_graph_model=dict(
                type='InteractiveAttention',
                query_select=['det', 'map', 'plan', 'ego'],
                query_list=[['plan', 'ego']],
                key_list=[['det', 'map']],
                decouple_list=[False],
                attn=[
                    dict(
                        type='MultiheadFlashAttention',
                        embed_dims=256,
                        num_heads=8,
                        batch_first=True,
                        dropout=0.1)
                ]),
            norm_layer=dict(type='LN', normalized_shape=256),
            ffn=dict(
                type='AsymmetricFFN',
                in_channels=512,
                pre_norm=dict(type='LN'),
                embed_dims=256,
                feedforward_channels=1024,
                num_fcs=2,
                ffn_drop=0.1,
                act_cfg=dict(type='ReLU', inplace=True)),
            det_deformable=dict(
                type='DeformableFeatureAggregation',
                embed_dims=256,
                num_groups=8,
                num_levels=4,
                num_cams=6,
                attn_drop=0.15,
                use_deformable_func=True,
                use_camera_embed=True,
                residual_mode='cat',
                kps_generator=dict(
                    type='SparseBox3DKeyPointsGenerator',
                    num_learnable_pts=6,
                    fix_scale=[[0, 0, 0], [0.45, 0, 0], [-0.45, 0, 0],
                               [0, 0.45, 0], [0, -0.45, 0], [0, 0, 0.45],
                               [0, 0, -0.45]])),
            map_deformable=dict(
                type='DeformableFeatureAggregation',
                embed_dims=256,
                num_groups=8,
                num_levels=4,
                num_cams=6,
                attn_drop=0.15,
                use_deformable_func=True,
                use_camera_embed=True,
                residual_mode='cat',
                kps_generator=dict(
                    type='SparsePoint3DKeyPointsGenerator',
                    embed_dims=256,
                    num_sample=20,
                    num_learnable_pts=3,
                    fix_height=(0, 0.5, -0.5, 1, -1),
                    ground_height=-1.84023)),
            ego_deformable=dict(
                type='DeformableFeatureAggregation',
                embed_dims=256,
                num_groups=8,
                num_levels=4,
                num_cams=6,
                attn_drop=0.15,
                use_deformable_func=True,
                use_camera_embed=True,
                residual_mode='cat',
                kps_generator=dict(
                    type='SparseBox3DKeyPointsGenerator',
                    num_learnable_pts=12,
                    fix_scale=[[0.45, 0, 0]])),
            plan_deformable=dict(
                type='DeformableFeatureAggregation',
                embed_dims=256,
                num_groups=8,
                num_levels=4,
                num_cams=6,
                attn_drop=0.15,
                use_deformable_func=True,
                use_camera_embed=True,
                residual_mode='cat',
                kps_generator=dict(
                    type='SparsePoint3DKeyPointsGenerator',
                    embed_dims=256,
                    num_sample=6,
                    num_learnable_pts=3,
                    fix_height=(0, 0.5, -0.5, 1, -1),
                    ground_height=-1.84023)),
            det_refine_layer=dict(
                type='SparseBox3DRefinementModule',
                embed_dims=256,
                num_cls=10,
                refine_yaw=True,
                with_quality_estimation=True),
            map_refine_layer=dict(
                type='SparsePoint3DRefinementModule',
                embed_dims=256,
                num_sample=20,
                num_cls=3),
            ego_refine_layer=dict(
                type='EgoStatusRefinementModule',
                embed_dims=256,
                status_dims=10),
            plan_refine_layer=dict(
                type='SparsePlanAlignRefinementModule',
                embed_dims=256,
                ego_fut_ts=6,
                ego_fut_cmd=3,
                ego_fut_mode=16,
                anchor_types=[('temp', '2hz')]),
            motion_refine_layer=dict(
                type='SparseMotionRefinementModule',
                embed_dims=256,
                fut_ts=12,
                fut_mode=6),
            det_sampler=dict(
                type='SparseBox3DTarget',
                num_dn_groups=0,
                num_temp_dn_groups=0,
                dn_noise_scale=[
                    2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5
                ],
                max_dn_gt=32,
                add_neg_dn=True,
                cls_weight=2.0,
                box_weight=0.25,
                reg_weights=[2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
                cls_wise_reg_weights=dict(
                    {9: [2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]})),
            map_sampler=dict(
                type='SparsePoint3DTarget',
                assigner=dict(
                    type='HungarianLinesAssigner',
                    cost=dict(
                        type='MapQueriesCost',
                        cls_cost=dict(type='FocalLossCost', weight=1.0),
                        reg_cost=dict(
                            type='LinesL1Cost',
                            weight=10.0,
                            beta=0.01,
                            permute=True))),
                num_cls=3,
                num_sample=20,
                roi_size=(30, 60)),
            plan_sampler=dict(
                type='SparsePlanTarget',
                ego_fut_ts=6,
                ego_fut_cmd=3,
                ego_fut_mode=16),
            align_sampler=dict(
                type='AlignPlanTarget',
                ego_fut_ts=6,
                ego_fut_cmd=3,
                ego_fut_mode=16),
            motion_sampler=dict(type='SparseMotionTarget'),
            loss_det_cls=dict(
                type='FocalLoss',
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=2.0),
            loss_det_reg=dict(
                type='SparseBox3DLoss',
                loss_box=dict(type='L1Loss', loss_weight=0.25),
                loss_centerness=dict(
                    type='CrossEntropyLoss', use_sigmoid=True),
                loss_yawness=dict(type='GaussianFocalLoss'),
                cls_allow_reverse=[5],
                cns_detach=False),
            loss_map_cls=dict(
                type='FocalLoss',
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=1.0),
            loss_map_reg=dict(
                type='SparseLineLoss',
                loss_line=dict(
                    type='LinesL1Loss', loss_weight=10.0, beta=0.01),
                num_sample=20,
                roi_size=(30, 60)),
            loss_ego_status=dict(type='L1Loss', loss_weight=1.0),
            loss_plan_cls=dict(
                type='FocalLoss',
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=0.5),
            loss_plan_reg=dict(type='L1Loss', loss_weight=1.0),
            loss_motion_cls=dict(
                type='FocalLoss',
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=0.2),
            loss_motion_reg=dict(type='L1Loss', loss_weight=0.1),
            det_reg_weights=[2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            map_reg_weights=[
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                1.0, 1.0, 1.0, 1.0
            ],
            det_decoder=dict(type='SparseBox3DDecoder'),
            map_decoder=dict(type='SparsePoint3DDecoder'),
            plan_decoder=dict(
                type='SparsePlanDecoder',
                ego_fut_ts=6,
                ego_fut_cmd=3,
                ego_fut_mode=16,
                ego_vehicle='nus',
                anchor_types=[('temp', '2hz')],
                anchor_refer=('temp', '2hz'),
                with_rescore=True),
            motion_decoder=dict(type='SparseMotionDecoder'),
            num_stream_groups=6,
            task_specific_ffn_norm=True,
            plan_meanflow=dict(
                type='PlanMeanFlowHeadGGSNusc',
                embed_dims=256,
                ego_fut_ts=6,
                hidden_dims=256,
                num_blocks=3,
                time_scale=1.0,
                prior_t=None,
                n_draws=4,
                t_mu=-0.4,
                t_sigma=1.0,
                ratio_r_neq_t=0.25,
                adaptive_p=1.0,
                adaptive_c=0.001,
                loss_weight=1.0,
                infer_steps=1,
                prior_seed=1000,
                replace_output=True,
                cond_on_pred=True,
                teacher_source='donor',
                calib=dict(
                    sig_r=[0.7300281018559623, 0.0642369113735719],
                    sig_t=[0.9147967373351114, 0.02852510341304019],
                    sig_fut=2.9810361980325957,
                    z_center=[
                        0.9287337990283122, 1.0543786666524226,
                        0.7313958029804581, 0.6243867663494286,
                        0.6580238597230428, 0.5, 0.5
                    ],
                    height=[1.762, 1.78, 1.311, 1.191, 0.965, 1.0, 1.0],
                    range_edges=[0.0, 10.0, 20.0, 30.0, 1000.0],
                    obj_logit0=[[
                        0.7121629373119278, -0.9135596252665072,
                        -2.0116349640765883, -2.6155515990867917
                    ],
                                [
                                    0.4624530714996124, -1.1670559678727679,
                                    -3.0140018636037347, -4.231688123732978
                                ],
                                [
                                    0.71862626586093, -0.872240696736664,
                                    -1.1151415906193203, -2.3025850929940455
                                ],
                                [
                                    0.39129916540377047, -1.1135009011618602,
                                    -2.3978952727983707, 0.0
                                ],
                                [
                                    0.7126018261465092, -1.1706846367092336,
                                    -2.102325835513424, -1.5404450409471488
                                ], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
                    map_sig_lat=[0.593039929304123, 1.4826005655670171],
                    map_sig_long=2.886751345948129,
                    map_logit0=[0.10412571104711789, -0.2354988700682191],
                    lidar_height=1.84019),
                norm_scale=(13.0, 29.0),
                norm_offset=(-1.0, 27.0),
                ggs_enable=True,
                feat_dims=64,
                teacher_dims=256,
                img_dims=256,
                use_teacher_tok=True,
                use_img=True,
                rec_weight=0.1,
                rec_stride=16,
                ego_fwd=0.0))),
    neck_dtype='bf16')
dataset_type = 'NuScenes3DDataset'
data_root = 'data/nuscenes'
anno_root = 'data/infos/'
file_client_args = dict(backend='disk')
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=5, use_dim=5),
    dict(type='ResizeCropFlipImage'),
    dict(type='MultiScaleDepthMapGenerator', downsample=[4, 8, 16]),
    dict(type='BBoxRotation'),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(
        type='NormalizeMultiviewImage',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
    dict(
        type='CircleObjectRangeFilter',
        class_dist_thred=[55, 55, 55, 55, 55, 55, 55, 55, 55, 55]),
    dict(
        type='InstanceNameFilter',
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ]),
    dict(
        type='VectorizeMap',
        roi_size=(30, 60),
        simplify=False,
        normalize=False,
        sample_num=20,
        permute=True),
    dict(
        type='LoadTeacherCacheNusc',
        cache_root='data/nuscenes/laq_cache',
        folders=[
            'context', 'detection', 'tracking', 'motion', 'map', 'plan',
            'action'
        ],
        hidden_dim=1536,
        expect_lens=None,
        meta_expect=dict(
            context=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1'),
            detection=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1'),
            tracking=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1'),
            motion=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1'),
            map=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1'),
            plan=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1'),
            action=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1'))),
    dict(type='NuScenesSparse4DAdaptor'),
    dict(
        type='Collect',
        keys=[
            'img', 'qwen_hidden', 'qwen_mask', 'qwen_type', 'timestamp',
            'projection_mat', 'image_wh', 'gt_depth', 'focal', 'ego_status',
            'ego_status_mask', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_map_labels',
            'gt_map_pts', 'gt_ego_fut_cmd', 'gt_ego_fut_trajs_2hz',
            'gt_ego_fut_masks_2hz', 'gt_agent_fut_trajs', 'gt_agent_fut_masks'
        ],
        meta_keys=[
            'T_global', 'T_global_inv', 'timestamp', 'instance_id',
            'scene_token', 'token', 'stream_group'
        ])
]
test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='ResizeCropFlipImage'),
    dict(
        type='BEVObjectRangeFilter',
        point_cloud_range=[-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]),
    dict(
        type='InstanceNameFilter',
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ]),
    dict(
        type='NormalizeMultiviewImage',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
    dict(
        type='LoadTeacherCacheNusc',
        cache_root='data/nuscenes/laq_cache',
        folders=[
            'context', 'detection', 'tracking', 'motion', 'map', 'plan',
            'action'
        ],
        hidden_dim=1536,
        expect_lens=None,
        meta_expect=dict(
            context=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1'),
            detection=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1'),
            tracking=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1'),
            motion=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1'),
            map=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1'),
            plan=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1'),
            action=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1'))),
    dict(type='NuScenesSparse4DAdaptor'),
    dict(
        type='Collect',
        keys=[
            'img', 'qwen_hidden', 'qwen_mask', 'qwen_type', 'gt_bboxes_3d',
            'gt_labels_3d', 'timestamp', 'projection_mat', 'image_wh',
            'ego_status', 'gt_ego_fut_cmd'
        ],
        meta_keys=[
            'T_global', 'T_global_inv', 'timestamp', 'scene_token', 'token'
        ])
]
eval_pipeline = [
    dict(
        type='BEVObjectRangeFilter',
        point_cloud_range=[-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]),
    dict(
        type='InstanceNameFilter',
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ]),
    dict(
        type='VectorizeMap', roi_size=(30, 60), simplify=True,
        normalize=False),
    dict(
        type='Collect',
        keys=['vectors', 'gt_bboxes_3d', 'gt_labels_3d'],
        meta_keys=['token', 'timestamp'])
]
input_modality = dict(
    use_lidar=True,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False)
data_basic_config = dict(
    type='NuScenes3DDataset',
    data_root='data/nuscenes',
    det_classes=[
        'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
        'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
    ],
    map_classes=['ped_crossing', 'divider', 'boundary'],
    plan_anchor_types=[('temp', '2hz')],
    modality=dict(
        use_lidar=True,
        use_camera=True,
        use_radar=False,
        use_map=False,
        use_external=False))
data_aug_conf = dict(
    resize_lim=(0.4, 0.47),
    final_dim=(256, 704),
    bot_pct_lim=(0.0, 0.0),
    rot_lim=(-5.4, 5.4),
    H=900,
    W=1600,
    rand_flip=True,
    rot3d_range=[0, 0])
data = dict(
    samples_per_gpu=8,
    workers_per_gpu=12,
    train=dict(
        type='NuScenes3DDataset',
        data_root='data/nuscenes',
        det_classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        map_classes=['ped_crossing', 'divider', 'boundary'],
        plan_anchor_types=[('temp', '2hz')],
        modality=dict(
            use_lidar=True,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        ann_file=
        'results/ggs_nusc_20261201/infos/nuscenes_infos_ggsA_train.pkl',
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(
                type='LoadPointsFromFile',
                coord_type='LIDAR',
                load_dim=5,
                use_dim=5),
            dict(type='ResizeCropFlipImage'),
            dict(type='MultiScaleDepthMapGenerator', downsample=[4, 8, 16]),
            dict(type='BBoxRotation'),
            dict(type='PhotoMetricDistortionMultiViewImage'),
            dict(
                type='NormalizeMultiviewImage',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(
                type='CircleObjectRangeFilter',
                class_dist_thred=[55, 55, 55, 55, 55, 55, 55, 55, 55, 55]),
            dict(
                type='InstanceNameFilter',
                classes=[
                    'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                    'barrier', 'motorcycle', 'bicycle', 'pedestrian',
                    'traffic_cone'
                ]),
            dict(
                type='VectorizeMap',
                roi_size=(30, 60),
                simplify=False,
                normalize=False,
                sample_num=20,
                permute=True),
            dict(
                type='LoadTeacherCacheNusc',
                cache_root='data/nuscenes/laq_cache',
                folders=[
                    'context', 'detection', 'tracking', 'motion', 'map',
                    'plan', 'action'
                ],
                hidden_dim=1536,
                expect_lens=None,
                meta_expect=dict(
                    context=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    detection=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    tracking=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    motion=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    map=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    plan=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    action=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'))),
            dict(
                type='LoadTeacherGeomNavsim',
                geom_file=
                'results/ggs_nusc_20261201/teacher_geom_nusc_train.npz',
                source='donor',
                donor_map='results/ggs_nusc_20261201/donor_map_nusc_train.json'
            ),
            dict(
                type='LoadTeacherDonorSlotsNavsim',
                map_file='results/ggs_nusc_20261201/donor_map_nusc_train.json',
                folders=['detection', 'map'],
                cache_root='data/nuscenes/laq_cache',
                hidden_dim=1536,
                expect_lens=None,
                meta_expect=dict(
                    detection=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    map=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'))),
            dict(type='NuScenesSparse4DAdaptor'),
            dict(
                type='Collect',
                keys=[
                    'img', 'qwen_hidden', 'qwen_mask', 'qwen_type',
                    'timestamp', 'projection_mat', 'image_wh', 'gt_depth',
                    'focal', 'ego_status', 'ego_status_mask', 'gt_bboxes_3d',
                    'gt_labels_3d', 'gt_map_labels', 'gt_map_pts',
                    'gt_ego_fut_cmd', 'gt_ego_fut_trajs_2hz',
                    'gt_ego_fut_masks_2hz', 'gt_agent_fut_trajs',
                    'gt_agent_fut_masks', 'teacher_geom_obj',
                    'teacher_geom_map', 'qwen_hidden_ggs', 'qwen_mask_ggs',
                    'qwen_type_ggs'
                ],
                meta_keys=[
                    'T_global', 'T_global_inv', 'timestamp', 'instance_id',
                    'scene_token', 'token', 'stream_group', 'teacher_geom_src',
                    'teacher_slots_src'
                ])
        ],
        test_mode=False,
        data_aug_conf=dict(
            resize_lim=(0.4, 0.47),
            final_dim=(256, 704),
            bot_pct_lim=(0.0, 0.0),
            rot_lim=(-5.4, 5.4),
            H=900,
            W=1600,
            rand_flip=True,
            rot3d_range=[0, 0]),
        with_seq_flag=True,
        sequences_split_num=2,
        keep_consistent_seq_aug=True,
        use_valid_flag=False),
    val=dict(
        type='NuScenes3DDataset',
        data_root='data/nuscenes',
        det_classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        map_classes=['ped_crossing', 'divider', 'boundary'],
        plan_anchor_types=[('temp', '2hz')],
        modality=dict(
            use_lidar=True,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        ann_file=
        'results/ggs_nusc_20261201/infos/nuscenes_infos_ggsB_train.pkl',
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(type='ResizeCropFlipImage'),
            dict(
                type='BEVObjectRangeFilter',
                point_cloud_range=[-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]),
            dict(
                type='InstanceNameFilter',
                classes=[
                    'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                    'barrier', 'motorcycle', 'bicycle', 'pedestrian',
                    'traffic_cone'
                ]),
            dict(
                type='NormalizeMultiviewImage',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(
                type='LoadTeacherCacheNusc',
                cache_root='data/nuscenes/laq_cache',
                folders=[
                    'context', 'detection', 'tracking', 'motion', 'map',
                    'plan', 'action'
                ],
                hidden_dim=1536,
                expect_lens=None,
                meta_expect=dict(
                    context=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    detection=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    tracking=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    motion=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    map=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    plan=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    action=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'))),
            dict(
                type='LoadTeacherGeomNavsim',
                geom_file=
                'results/ggs_nusc_20261201/teacher_geom_nusc_train.npz',
                source='donor',
                donor_map='results/ggs_nusc_20261201/donor_map_nusc_train.json'
            ),
            dict(
                type='LoadTeacherDonorSlotsNavsim',
                map_file='results/ggs_nusc_20261201/donor_map_nusc_train.json',
                folders=['detection', 'map'],
                cache_root='data/nuscenes/laq_cache',
                hidden_dim=1536,
                expect_lens=None,
                meta_expect=dict(
                    detection=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    map=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'))),
            dict(type='NuScenesSparse4DAdaptor'),
            dict(
                type='Collect',
                keys=[
                    'img', 'qwen_hidden', 'qwen_mask', 'qwen_type',
                    'gt_bboxes_3d', 'gt_labels_3d', 'timestamp',
                    'projection_mat', 'image_wh', 'ego_status',
                    'gt_ego_fut_cmd', 'teacher_geom_obj', 'teacher_geom_map',
                    'qwen_hidden_ggs', 'qwen_mask_ggs', 'qwen_type_ggs'
                ],
                meta_keys=[
                    'T_global', 'T_global_inv', 'timestamp', 'scene_token',
                    'token', 'teacher_geom_src', 'teacher_slots_src'
                ])
        ],
        data_aug_conf=dict(
            resize_lim=(0.4, 0.47),
            final_dim=(256, 704),
            bot_pct_lim=(0.0, 0.0),
            rot_lim=(-5.4, 5.4),
            H=900,
            W=1600,
            rand_flip=True,
            rot3d_range=[0, 0]),
        test_mode=True),
    test=dict(
        type='NuScenes3DDataset',
        data_root='data/nuscenes',
        det_classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        map_classes=['ped_crossing', 'divider', 'boundary'],
        plan_anchor_types=[('temp', '2hz')],
        modality=dict(
            use_lidar=True,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        ann_file=
        'results/ggs_nusc_20261201/infos/nuscenes_infos_ggsB_train.pkl',
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(type='ResizeCropFlipImage'),
            dict(
                type='BEVObjectRangeFilter',
                point_cloud_range=[-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]),
            dict(
                type='InstanceNameFilter',
                classes=[
                    'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                    'barrier', 'motorcycle', 'bicycle', 'pedestrian',
                    'traffic_cone'
                ]),
            dict(
                type='NormalizeMultiviewImage',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(
                type='LoadTeacherCacheNusc',
                cache_root='data/nuscenes/laq_cache',
                folders=[
                    'context', 'detection', 'tracking', 'motion', 'map',
                    'plan', 'action'
                ],
                hidden_dim=1536,
                expect_lens=None,
                meta_expect=dict(
                    context=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    detection=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    tracking=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    motion=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    map=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    plan=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    action=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'))),
            dict(
                type='LoadTeacherGeomNavsim',
                geom_file=
                'results/ggs_nusc_20261201/teacher_geom_nusc_train.npz',
                source='donor',
                donor_map='results/ggs_nusc_20261201/donor_map_nusc_train.json'
            ),
            dict(
                type='LoadTeacherDonorSlotsNavsim',
                map_file='results/ggs_nusc_20261201/donor_map_nusc_train.json',
                folders=['detection', 'map'],
                cache_root='data/nuscenes/laq_cache',
                hidden_dim=1536,
                expect_lens=None,
                meta_expect=dict(
                    detection=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'),
                    map=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1'))),
            dict(type='NuScenesSparse4DAdaptor'),
            dict(
                type='Collect',
                keys=[
                    'img', 'qwen_hidden', 'qwen_mask', 'qwen_type',
                    'gt_bboxes_3d', 'gt_labels_3d', 'timestamp',
                    'projection_mat', 'image_wh', 'ego_status',
                    'gt_ego_fut_cmd', 'teacher_geom_obj', 'teacher_geom_map',
                    'qwen_hidden_ggs', 'qwen_mask_ggs', 'qwen_type_ggs'
                ],
                meta_keys=[
                    'T_global', 'T_global_inv', 'timestamp', 'scene_token',
                    'token', 'teacher_geom_src', 'teacher_slots_src'
                ])
        ],
        data_aug_conf=dict(
            resize_lim=(0.4, 0.47),
            final_dim=(256, 704),
            bot_pct_lim=(0.0, 0.0),
            rot_lim=(-5.4, 5.4),
            H=900,
            W=1600,
            rand_flip=True,
            rot3d_range=[0, 0]),
        test_mode=True),
    num_stream_groups=6)
optimizer = dict(
    type='AdamW',
    lr=2e-05,
    weight_decay=0.001,
    paramwise_cfg=dict(
        custom_keys=dict(
            {
                'img_backbone': dict(lr_mult=0.5),
                'motion_anchor_encoder': dict(lr_mult=10.0),
                'motion_refine': dict(lr_mult=10.0),
                'plan_instance_bank': dict(lr_mult=10.0),
                'plan_anchor_encoder': dict(lr_mult=10.0),
                'plan_deformable': dict(lr_mult=10.0),
                'plan_refine': dict(lr_mult=10.0),
                'plan_diffusion': dict(lr_mult=10.0),
                'qwen_token_attn.gate_sep': dict(lr_mult=10.0),
                'onedecoder_head.layers.2.': dict(lr_mult=10.0),
                'onedecoder_head.layers.15.': dict(lr_mult=10.0),
                'onedecoder_head.layers.28.': dict(lr_mult=10.0),
                'onedecoder_head.layers.41.': dict(lr_mult=10.0),
                'onedecoder_head.layers.54.': dict(lr_mult=10.0),
                'onedecoder_head.layers.67.': dict(lr_mult=10.0),
                'onedecoder_head.layers.13.attns.2.': dict(lr_mult=10.0),
                'onedecoder_head.layers.26.attns.2.': dict(lr_mult=10.0),
                'onedecoder_head.layers.39.attns.2.': dict(lr_mult=10.0),
                'onedecoder_head.layers.52.attns.2.': dict(lr_mult=10.0),
                'onedecoder_head.layers.65.attns.2.': dict(lr_mult=10.0),
                'ego_refine': dict(lr_mult=10.0),
                'ego_deformable': dict(lr_mult=10.0),
                'ego_instance_bank': dict(lr_mult=10.0)
            })))
optimizer_config = dict(
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=6,
    grad_clip=dict(max_norm=25, norm_type=2))
lr_config = dict(
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=3000,
    warmup_ratio=0.3333333333333333,
    min_lr_ratio=0.001)
runner = dict(type='IterBasedRunner', max_iters=35160)
eval_mode = dict(
    with_det=True,
    with_tracking=True,
    with_map=True,
    with_motion=True,
    with_planning=False,
    tracking_threshold=0.2,
    tracking_relink=True,
    motion_threshhold=0.2)
eval_config = dict(
    type='NuScenes3DDataset',
    data_root='data/nuscenes',
    det_classes=[
        'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
        'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
    ],
    map_classes=['ped_crossing', 'divider', 'boundary'],
    plan_anchor_types=[('temp', '2hz')],
    modality=dict(
        use_lidar=True,
        use_camera=True,
        use_radar=False,
        use_map=False,
        use_external=False),
    ann_file='data/infos/nuscenes_infos_val.pkl',
    pipeline=[
        dict(
            type='BEVObjectRangeFilter',
            point_cloud_range=[-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]),
        dict(
            type='InstanceNameFilter',
            classes=[
                'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                'barrier', 'motorcycle', 'bicycle', 'pedestrian',
                'traffic_cone'
            ]),
        dict(
            type='VectorizeMap',
            roi_size=(30, 60),
            simplify=True,
            normalize=False),
        dict(
            type='Collect',
            keys=['vectors', 'gt_bboxes_3d', 'gt_labels_3d'],
            meta_keys=['token', 'timestamp'])
    ],
    test_mode=True)
evaluation = dict(
    interval=3516,
    jsonfile_prefix='evaluation/hipad_nusc_ggs_20261201_test_Gshuf',
    eval_mode=dict(
        with_det=True,
        with_tracking=True,
        with_map=True,
        with_motion=True,
        with_planning=False,
        tracking_threshold=0.2,
        tracking_relink=True,
        motion_threshhold=0.2),
    eval_config=dict(
        type='NuScenes3DDataset',
        data_root='data/nuscenes',
        det_classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        map_classes=['ped_crossing', 'divider', 'boundary'],
        plan_anchor_types=[('temp', '2hz')],
        modality=dict(
            use_lidar=True,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        ann_file='data/infos/nuscenes_infos_val.pkl',
        pipeline=[
            dict(
                type='BEVObjectRangeFilter',
                point_cloud_range=[-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]),
            dict(
                type='InstanceNameFilter',
                classes=[
                    'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                    'barrier', 'motorcycle', 'bicycle', 'pedestrian',
                    'traffic_cone'
                ]),
            dict(
                type='VectorizeMap',
                roi_size=(30, 60),
                simplify=True,
                normalize=False),
            dict(
                type='Collect',
                keys=['vectors', 'gt_bboxes_3d', 'gt_labels_3d'],
                meta_keys=['token', 'timestamp'])
        ],
        test_mode=True))
run_name = 'hipad_nusc_ggs_20261201_test_Gshuf'
num_stream_groups = 6
custom_imports = dict(
    imports=[
        'tools.plan_diffusion_map_register', 'tools.plan_meanflow_register',
        'tools.ggs_teacher_register', 'tools.ggs_decoder_register',
        'tools.ggs_nusc_register'
    ],
    allow_failed_imports=False)
teacher_cache_root = 'data/nuscenes/laq_cache'
teacher_folders = [
    'context', 'detection', 'tracking', 'motion', 'map', 'plan', 'action'
]
teacher_expect_lens = None
teacher_meta_expect = dict(
    context=dict(
        prompt_mode='B',
        teacher_chain_verified=True,
        constrained_decoding='answer_grammar_v1'),
    detection=dict(
        prompt_mode='B',
        teacher_chain_verified=True,
        constrained_decoding='answer_grammar_v1'),
    tracking=dict(
        prompt_mode='B',
        teacher_chain_verified=True,
        constrained_decoding='answer_grammar_v1'),
    motion=dict(
        prompt_mode='B',
        teacher_chain_verified=True,
        constrained_decoding='answer_grammar_v1'),
    map=dict(
        prompt_mode='B',
        teacher_chain_verified=True,
        constrained_decoding='answer_grammar_v1'),
    plan=dict(
        prompt_mode='B',
        teacher_chain_verified=True,
        constrained_decoding='answer_grammar_v1'),
    action=dict(
        prompt_mode='B',
        teacher_chain_verified=True,
        constrained_decoding='answer_grammar_v1'))
teacher_loader = dict(
    type='LoadTeacherCacheNusc',
    cache_root='data/nuscenes/laq_cache',
    folders=[
        'context', 'detection', 'tracking', 'motion', 'map', 'plan', 'action'
    ],
    hidden_dim=1536,
    expect_lens=None,
    meta_expect=dict(
        context=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1'),
        detection=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1'),
        tracking=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1'),
        motion=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1'),
        map=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1'),
        plan=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1'),
        action=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1')))

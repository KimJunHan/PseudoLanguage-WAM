# 신규(2026-12-01): 생성 파일 — tools/navsim/ggs/make_cfgs.py 산출(손으로 고치지 말 것). GGS-G1 관문, 설계 docs/ggs_planner_design_20261201.md §4.1.
#   기준 = configs/navsim/v2_teacher/meanflow_20261130 의 mf 군. GGS 관련만 다름(검사 tools/verify_ggs/check_cfgs_ggs_cpu.py).
log_level = 'INFO'
dist_params = dict(backend='nccl')
plugin = True
plugin_dir = 'projects/mmdet3d_plugin/'
navsim_ego_anchor = [
    1.461, 0.0, 0.5385, 1.644033, 0.831604, 0.574927, 0.0, 1.0, 0.0, 0.0, 0.0
]
navsim_ego_size = [5.176, 2.297, 1.777]
navsim_train_frames = 152495
navsim_image_hw = (1080, 1920)
num_gpus = 1
batch_size = 8
cumulative_iters = 6
num_iters_per_epoch = 12906
num_stream_groups = 6
num_epochs = 2
checkpoint_epoch_interval = 1
checkpoint_config = dict(interval=6456, max_keep_ckpts=1)
log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
load_from = './results/grpo_navsim_safe_20261116/runs/full_s2/final_ema.pth'
resume_from = None
workflow = [('train', 1)]
find_unused_parameters = True
fp16 = dict(loss_scale=32.0)
cudnn_benchmark = True
input_shape = (512, 256)
navsim_front_view_idx = 1
num_cams = 3
det_class_names = [
    'vehicle', 'pedestrian', 'bicycle', 'traffic_cone', 'barrier',
    'czone_sign', 'generic_object'
]
map_class_names = ['ped_crossing', 'divider', 'boundary']
num_det_classes = 7
num_map_classes = 3
map_roi_size = (60, 30)
map_num_pts = 20
fut_ts = 12
fut_mode = 6
ego_status_dims = 4
ego_fut_ts = 8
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
    det='/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/navsim_v2_det_900.npy',
    map='/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/navsim_v2_map_100.npy',
    motion=
    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/navsim_v2_motion_6.npy')
plan_anchor_paths = '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/navsim_v2_plan_temp_3x16.npy'
plan_anchor_refer = ('temp', '2hz')
plan_anchor_types = [('temp', '2hz')]
qwen_cache_dir = 'data/navsim/laq_cache'
model = dict(
    type='SparseDetector',
    reset_bank_on_scene_change=True,
    qwen_cache_dir='data/navsim/laq_cache',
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
            type='SparseOneDecoderMeanFlowGGS',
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
            num_stream_groups=6,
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
            num_command=4,
            with_target_point_embed=False,
            with_supervise_ego_status=True,
            with_ego_instance_feature=True,
            with_incremental_plan_refine=False,
            motion_anchor=
            '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/navsim_v2_motion_6.npy',
            cls_threshold_to_reg=0.05,
            det_instance_bank=dict(
                type='InstanceBank',
                num_anchor=900,
                embed_dims=256,
                anchor=
                '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/navsim_v2_det_900.npy',
                anchor_handler=dict(type='SparseBox3DKeyPointsGenerator'),
                num_temp_instances=600,
                confidence_decay=0.6,
                feat_grad=False,
                class_names=[
                    'vehicle', 'pedestrian', 'bicycle', 'traffic_cone',
                    'barrier', 'czone_sign', 'generic_object'
                ],
                zero_velocity_classes=['barrier', 'traffic_cone']),
            map_instance_bank=dict(
                type='PlanMapMemoryInstanceBank',
                num_anchor=100,
                embed_dims=256,
                anchor=
                '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/navsim_v2_map_100.npy',
                anchor_handler=dict(type='SparsePoint3DKeyPointsGenerator'),
                num_temp_instances=0,
                confidence_decay=0.6,
                feat_grad=True),
            ego_instance_bank=dict(
                type='EgoInstanceBank',
                anchor_type='custom',
                custom_anchor=[
                    1.461, 0.0, 0.5385, 1.644033, 0.831604, 0.574927, 0.0, 1.0,
                    0.0, 0.0, 0.0
                ],
                embed_dims=256,
                num_temp_instances=1,
                front_view_idx=1,
                feature_map_scale=(8.0, 16.0)),
            plan_instance_bank=dict(
                type='PlanningInstanceBank',
                embed_dims=256,
                ego_fut_ts=8,
                ego_fut_cmd=3,
                ego_fut_mode=16,
                num_temp_mode=16,
                feature_map_scale=(8.0, 16.0),
                anchor_paths=
                '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/navsim_v2_plan_temp_3x16.npy',
                anchor_types=[('temp', '2hz')],
                front_view_idx=1),
            det_anchor_encoder=dict(
                type='SparseBox3DEncoder',
                vel_dims=2,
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
            plan_anchor_encoder=dict(
                type='SparsePoint3DEncoder',
                embed_dims=256,
                num_sample=8,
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
                num_cams=3,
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
                num_cams=3,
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
                num_cams=3,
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
                num_cams=3,
                attn_drop=0.15,
                use_deformable_func=True,
                use_camera_embed=True,
                residual_mode='cat',
                kps_generator=dict(
                    type='SparsePoint3DKeyPointsGenerator',
                    embed_dims=256,
                    num_sample=8,
                    num_learnable_pts=3,
                    fix_height=(0, 0.5, -0.5, 1, -1),
                    ground_height=-1.84023)),
            det_refine_layer=dict(
                type='SparseBox3DRefinementModule',
                embed_dims=256,
                num_cls=7,
                refine_yaw=True,
                with_quality_estimation=True,
                vz_mode='zero'),
            map_refine_layer=dict(
                type='SparsePoint3DRefinementModule',
                embed_dims=256,
                num_sample=20,
                num_cls=3),
            ego_refine_layer=dict(
                type='EgoStatusRefinementModule',
                embed_dims=256,
                status_dims=4),
            plan_refine_layer=dict(
                type='SparsePlanAlignRefinementModule',
                embed_dims=256,
                ego_fut_ts=8,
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
                    {3: [2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]})),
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
                roi_size=(60, 30)),
            plan_sampler=dict(
                type='SparsePlanTarget',
                ego_fut_ts=8,
                ego_fut_cmd=3,
                ego_fut_mode=16),
            align_sampler=dict(
                type='AlignPlanTarget',
                ego_fut_ts=8,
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
                cns_detach=False,
                cls_allow_reverse=[4]),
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
                roi_size=(60, 30)),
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
                ego_fut_ts=8,
                ego_fut_cmd=3,
                ego_fut_mode=16,
                ego_vehicle='custom',
                ego_size=[5.176, 2.297, 1.777],
                anchor_types=[('temp', '2hz')],
                anchor_refer=('temp', '2hz'),
                with_rescore=True,
                ego_start_yaw=0.0,
                rescore_ego_offset=1.461),
            motion_decoder=dict(type='SparseMotionDecoder'),
            plan_diffusion=dict(
                type='MapAlignedPlanTruncatedDiffusion',
                embed_dims=256,
                ego_fut_ts=8,
                num_train_timesteps=1000,
                trunc_steps=50,
                infer_t=8,
                beta_start=0.0001,
                beta_end=0.02,
                norm_scale=(34.0, 24.0),
                norm_offset=(32.0, -1.0),
                infer_seed=0,
                score_thr=0.4,
                lane_class_ids=(1, 2),
                boundary_class_ids=(2, ),
                search_radius=3.5,
                boundary_margin=0.1,
                clip_to_boundary=True,
                t_sampling='gauss',
                t_std=8.0,
                selective=True,
                forward_axis=0),
            task_specific_ffn_norm=True,
            ego_input_embed=dict(in_dims=4, scale=[10.0, 1.0, 0.2, 1.0]),
            plan_sft_key='gt_ego_plan_sft_2hz',
            plan_meanflow=dict(
                type='PlanMeanFlowHeadGGS',
                embed_dims=256,
                ego_fut_ts=8,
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
                    sig_r=[0.46891123212244695, 0.05299922668792215],
                    sig_t=[0.5778513516201723, 0.025965202459670524],
                    sig_fut=1.956718489875403,
                    z_center=[
                        0.5376915335655212, 0.6513674259185791,
                        0.5315946936607361, 0.23953354358673096,
                        0.13606297969818115, 0.6990609169006348,
                        0.3013971149921417
                    ],
                    height=[
                        1.7740190029144287, 1.780613899230957,
                        1.7380781173706055, 1.2446469068527222,
                        1.0191395282745361, 1.3152272701263428,
                        1.265783667564392
                    ],
                    range_edges=[0.0, 10.0, 20.0, 30.0, 1000.0],
                    obj_logit0=[[
                        0.30099803474803377, -0.38700387804137554,
                        -1.387412859962652, -2.3663840322461063
                    ],
                                [
                                    0.3772521515689904, -0.10916059002795514,
                                    -1.420195912795572, -2.8118094353930627
                                ],
                                [
                                    0.6632942174102643, 0.022989518224698996,
                                    -1.3545456628053103, -1.466337068793427
                                ],
                                [
                                    -0.1321109378402313, -0.9918662514862482,
                                    -2.4823782034346418, -2.373681014677776
                                ],
                                [
                                    -0.4779201873235867, -1.7013754077597862,
                                    -2.321161478566981, -4.1588830833596715
                                ],
                                [
                                    -1.6739764335716716, -1.6462518855568165,
                                    -3.1780538303479453, -0.6931471805599454
                                ],
                                [
                                    0.8605092672521104, -0.28278079681727736,
                                    -0.61707284296021, -1.6094379124341005
                                ]],
                    map_sig_lat=[0.2965200706958774, 0.5930400000000005],
                    map_sig_long=2.886751345948129,
                    map_logit0=[0.822692326169984, 0.6916600213314438]),
                norm_scale=(34.0, 24.0),
                norm_offset=(32.0, -1.0),
                ggs_enable=True,
                feat_dims=64,
                teacher_dims=256,
                img_dims=256,
                use_teacher_tok=True,
                use_img=True,
                rec_weight=0.1,
                rec_stride=16,
                ego_fwd=1.461))),
    neck_dtype='bf16')
dataset_type = 'NavsimDataset'
data_root = 'data/navsim'
anno_root = 'data/infos/navsim_20261019/'
file_client_args = dict(backend='disk')
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(
        type='LoadPointsFromPcdNavsim',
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
        class_dist_thred=[55, 55, 55, 55, 55, 55, 55]),
    dict(type='ObjectHeightRangeFilter', z_range=(-5.0, 10.0)),
    dict(
        type='CameraFOVObjectFilter',
        margin_frac=0.05,
        min_depth=0.1,
        crop_top=0.0,
        expect_cameras=('CAM_L0', 'CAM_F0', 'CAM_R0')),
    dict(
        type='InstanceNameFilter',
        classes=[
            'vehicle', 'pedestrian', 'bicycle', 'traffic_cone', 'barrier',
            'czone_sign', 'generic_object'
        ]),
    dict(
        type='VectorizeMap',
        roi_size=(60, 30),
        simplify=False,
        normalize=False,
        sample_num=20,
        permute=True),
    dict(
        type='LoadTeacherCacheNusc',
        cache_root='data/navsim/laq_cache',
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
            'gt_ego_fut_masks_2hz', 'gt_agent_fut_trajs', 'gt_agent_fut_masks',
            'ego_input', 'gt_ego_plan_sft_2hz'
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
            'vehicle', 'pedestrian', 'bicycle', 'traffic_cone', 'barrier',
            'czone_sign', 'generic_object'
        ]),
    dict(
        type='NormalizeMultiviewImage',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
    dict(
        type='LoadTeacherCacheNusc',
        cache_root='data/navsim/laq_cache',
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
            'ego_status', 'gt_ego_fut_cmd', 'ego_input'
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
            'vehicle', 'pedestrian', 'bicycle', 'traffic_cone', 'barrier',
            'czone_sign', 'generic_object'
        ]),
    dict(
        type='VectorizeMap', roi_size=(60, 30), simplify=True,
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
    type='NavsimDataset',
    data_root='data/navsim',
    det_classes=[
        'vehicle', 'pedestrian', 'bicycle', 'traffic_cone', 'barrier',
        'czone_sign', 'generic_object'
    ],
    map_classes=['lane_centerline', 'road_boundary', 'walkway'],
    plan_anchor_types=[('temp', '2hz')],
    modality=dict(
        use_lidar=True,
        use_camera=True,
        use_radar=False,
        use_map=False,
        use_external=False),
    ego_anchor=[0.0, 0.0, 0.0, 1.6441, 0.8316, 0.575, 0.0, 1.0, 0.0, 0.0, 0.0],
    ego_size=[5.176, 2.297, 1.777],
    image_hw=(1080, 1920),
    map_roi=(30, 60))
data_aug_conf = dict(
    resize_lim=(0.26666666666666666, 0.26666666666666666),
    final_dim=(256, 512),
    bot_pct_lim=(0.0, 0.0),
    rot_lim=(0.0, 0.0),
    H=1080,
    W=1920,
    rand_flip=False,
    rot3d_range=[0, 0])
data = dict(
    num_stream_groups=6,
    samples_per_gpu=8,
    workers_per_gpu=12,
    train=dict(
        type='NavsimTeacherDataset',
        data_root='data/navsim',
        det_classes=[
            'vehicle', 'pedestrian', 'bicycle', 'traffic_cone', 'barrier',
            'czone_sign', 'generic_object'
        ],
        map_classes=['ped_crossing', 'divider', 'boundary'],
        plan_anchor_types=[('temp', '2hz')],
        modality=dict(
            use_lidar=True,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        ego_anchor=[
            1.461, 0.0, 0.5385, 1.644033, 0.831604, 0.574927, 0.0, 1.0, 0.0,
            0.0, 0.0
        ],
        ego_size=[5.176, 2.297, 1.777],
        image_hw=(1080, 1920),
        map_roi=(60, 30),
        ann_file='data/infos/navsim_20261019/navsim_navtrain.pkl',
        num_frames=152495,
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(
                type='LoadPointsFromPcdNavsim',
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
                class_dist_thred=[55, 55, 55, 55, 55, 55, 55]),
            dict(type='ObjectHeightRangeFilter', z_range=(-5.0, 10.0)),
            dict(
                type='CameraFOVObjectFilter',
                margin_frac=0.05,
                min_depth=0.1,
                crop_top=0.0,
                expect_cameras=('CAM_L0', 'CAM_F0', 'CAM_R0')),
            dict(
                type='InstanceNameFilter',
                classes=[
                    'vehicle', 'pedestrian', 'bicycle', 'traffic_cone',
                    'barrier', 'czone_sign', 'generic_object'
                ]),
            dict(
                type='VectorizeMap',
                roi_size=(60, 30),
                simplify=False,
                normalize=False,
                sample_num=20,
                permute=True),
            dict(
                type='LoadTeacherCacheNusc',
                cache_root='data/navsim/laq_cache',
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
                geom_file='results/ggs_20261201/teacher_geom_navtrain.npz',
                source='donor',
                donor_map='results/ggs_20261201/donor_map_navtrain.json'),
            dict(
                type='LoadTeacherDonorSlotsNavsim',
                map_file='results/ggs_20261201/donor_map_navtrain.json',
                folders=['detection', 'map'],
                cache_root='data/navsim/laq_cache',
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
                    'gt_agent_fut_masks', 'ego_input', 'gt_ego_plan_sft_2hz',
                    'teacher_geom_obj', 'teacher_geom_map', 'qwen_hidden_ggs',
                    'qwen_mask_ggs', 'qwen_type_ggs'
                ],
                meta_keys=[
                    'T_global', 'T_global_inv', 'timestamp', 'instance_id',
                    'scene_token', 'token', 'stream_group', 'teacher_geom_src',
                    'teacher_slots_src'
                ])
        ],
        test_mode=False,
        data_aug_conf=dict(
            resize_lim=(0.26666666666666666, 0.26666666666666666),
            final_dim=(256, 512),
            bot_pct_lim=(0.0, 0.0),
            rot_lim=(0.0, 0.0),
            H=1080,
            W=1920,
            rand_flip=False,
            rot3d_range=[0, 0]),
        with_seq_flag=True,
        sequences_split_num=1,
        keep_consistent_seq_aug=True,
        command_groups=3,
        teacher_map_files=[
            '/home1/irteam/data-vol1/nas_mirror/nuscenes_original_junhan/phd_thesis/navsim/teacher/navsim_gt_v2sensor_20261019/teacher_map_navtrain.pkl'
        ],
        ego_input_file=
        'data/infos/navsim_20261019/navsim_ego_input_navtrain.pkl',
        plan_sft_target_file=
        'results/mcmc_sft_navsim/s2e3nuim_gtfilt_vz0_b32_ema_v1/targets_mcmc.npz'
    ),
    val=dict(
        type='NavsimTeacherDataset',
        data_root='data/navsim',
        det_classes=[
            'vehicle', 'pedestrian', 'bicycle', 'traffic_cone', 'barrier',
            'czone_sign', 'generic_object'
        ],
        map_classes=['ped_crossing', 'divider', 'boundary'],
        plan_anchor_types=[('temp', '2hz')],
        modality=dict(
            use_lidar=True,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        ego_anchor=[
            1.461, 0.0, 0.5385, 1.644033, 0.831604, 0.574927, 0.0, 1.0, 0.0,
            0.0, 0.0
        ],
        ego_size=[5.176, 2.297, 1.777],
        image_hw=(1080, 1920),
        map_roi=(60, 30),
        ann_file='data/infos/navsim_20261019/navsim_navtest.pkl',
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(type='ResizeCropFlipImage'),
            dict(
                type='BEVObjectRangeFilter',
                point_cloud_range=[-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]),
            dict(
                type='InstanceNameFilter',
                classes=[
                    'vehicle', 'pedestrian', 'bicycle', 'traffic_cone',
                    'barrier', 'czone_sign', 'generic_object'
                ]),
            dict(
                type='NormalizeMultiviewImage',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(
                type='LoadTeacherCacheNusc',
                cache_root='data/navsim/laq_cache',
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
                geom_file='results/ggs_20261201/teacher_geom_navtrain.npz',
                source='donor',
                donor_map='results/ggs_20261201/donor_map_navtrain.json'),
            dict(
                type='LoadTeacherDonorSlotsNavsim',
                map_file='results/ggs_20261201/donor_map_navtrain.json',
                folders=['detection', 'map'],
                cache_root='data/navsim/laq_cache',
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
                    'gt_ego_fut_cmd', 'ego_input', 'teacher_geom_obj',
                    'teacher_geom_map', 'qwen_hidden_ggs', 'qwen_mask_ggs',
                    'qwen_type_ggs'
                ],
                meta_keys=[
                    'T_global', 'T_global_inv', 'timestamp', 'scene_token',
                    'token', 'teacher_geom_src', 'teacher_slots_src'
                ])
        ],
        data_aug_conf=dict(
            resize_lim=(0.26666666666666666, 0.26666666666666666),
            final_dim=(256, 512),
            bot_pct_lim=(0.0, 0.0),
            rot_lim=(0.0, 0.0),
            H=1080,
            W=1920,
            rand_flip=False,
            rot3d_range=[0, 0]),
        test_mode=True,
        command_groups=3,
        teacher_map_files=[
            '/home1/irteam/data-vol1/nas_mirror/nuscenes_original_junhan/phd_thesis/navsim/teacher/navsim_gt_v2sensor_20261019/teacher_map_navtest.pkl'
        ],
        ego_input_file='data/infos/navsim_20261019/navsim_ego_input_navtest.pkl'
    ),
    test=dict(
        type='NavsimTeacherDataset',
        data_root='data/navsim',
        det_classes=[
            'vehicle', 'pedestrian', 'bicycle', 'traffic_cone', 'barrier',
            'czone_sign', 'generic_object'
        ],
        map_classes=['ped_crossing', 'divider', 'boundary'],
        plan_anchor_types=[('temp', '2hz')],
        modality=dict(
            use_lidar=True,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        ego_anchor=[
            1.461, 0.0, 0.5385, 1.644033, 0.831604, 0.574927, 0.0, 1.0, 0.0,
            0.0, 0.0
        ],
        ego_size=[5.176, 2.297, 1.777],
        image_hw=(1080, 1920),
        map_roi=(60, 30),
        ann_file='data/infos/navsim_20261019/navsim_navtest.pkl',
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(type='ResizeCropFlipImage'),
            dict(
                type='BEVObjectRangeFilter',
                point_cloud_range=[-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]),
            dict(
                type='InstanceNameFilter',
                classes=[
                    'vehicle', 'pedestrian', 'bicycle', 'traffic_cone',
                    'barrier', 'czone_sign', 'generic_object'
                ]),
            dict(
                type='NormalizeMultiviewImage',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(
                type='LoadTeacherCacheNusc',
                cache_root='data/navsim/laq_cache',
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
                geom_file='results/ggs_20261201/teacher_geom_navtrain.npz',
                source='donor',
                donor_map='results/ggs_20261201/donor_map_navtrain.json'),
            dict(
                type='LoadTeacherDonorSlotsNavsim',
                map_file='results/ggs_20261201/donor_map_navtrain.json',
                folders=['detection', 'map'],
                cache_root='data/navsim/laq_cache',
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
                    'gt_ego_fut_cmd', 'ego_input', 'teacher_geom_obj',
                    'teacher_geom_map', 'qwen_hidden_ggs', 'qwen_mask_ggs',
                    'qwen_type_ggs'
                ],
                meta_keys=[
                    'T_global', 'T_global_inv', 'timestamp', 'scene_token',
                    'token', 'teacher_geom_src', 'teacher_slots_src'
                ])
        ],
        data_aug_conf=dict(
            resize_lim=(0.26666666666666666, 0.26666666666666666),
            final_dim=(256, 512),
            bot_pct_lim=(0.0, 0.0),
            rot_lim=(0.0, 0.0),
            H=1080,
            W=1920,
            rand_flip=False,
            rot3d_range=[0, 0]),
        test_mode=True,
        command_groups=3,
        teacher_map_files=[
            '/home1/irteam/data-vol1/nas_mirror/nuscenes_original_junhan/phd_thesis/navsim/teacher/navsim_gt_v2sensor_20261019/teacher_map_navtest.pkl'
        ],
        ego_input_file='data/infos/navsim_20261019/navsim_ego_input_navtest.pkl'
    ))
optimizer = dict(
    type='AdamW',
    lr=2e-06,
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
                'qwen_token_attn.gate_sep': dict(lr_mult=10.0),
                'ego_refine': dict(lr_mult=10.0),
                'ego_deformable': dict(lr_mult=10.0),
                'ego_instance_bank': dict(lr_mult=10.0),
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
                'plan_diffusion': dict(lr_mult=10.0),
                '.plan.': dict(lr_mult=10.0),
                '.ego.': dict(lr_mult=10.0),
                'ego_input_encoder': dict(lr_mult=10.0),
                'plan_meanflow': dict(lr_mult=100.0)
            })))
optimizer_config = dict(
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=6,
    grad_clip=dict(max_norm=25, norm_type=2))
lr_config = dict(policy='Fixed')
runner = dict(type='IterBasedRunner', max_iters=6456)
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
    type='NavsimDataset',
    data_root='data/navsim',
    det_classes=[
        'vehicle', 'pedestrian', 'bicycle', 'traffic_cone', 'barrier',
        'czone_sign', 'generic_object'
    ],
    map_classes=['lane_centerline', 'road_boundary', 'walkway'],
    plan_anchor_types=[('temp', '2hz')],
    modality=dict(
        use_lidar=True,
        use_camera=True,
        use_radar=False,
        use_map=False,
        use_external=False),
    ego_anchor=[0.0, 0.0, 0.0, 1.6441, 0.8316, 0.575, 0.0, 1.0, 0.0, 0.0, 0.0],
    ego_size=[5.176, 2.297, 1.777],
    image_hw=(1080, 1920),
    map_roi=(30, 60),
    ann_file='data/infos/navsim_navtest.pkl',
    pipeline=[
        dict(
            type='BEVObjectRangeFilter',
            point_cloud_range=[-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]),
        dict(
            type='InstanceNameFilter',
            classes=[
                'vehicle', 'pedestrian', 'bicycle', 'traffic_cone', 'barrier',
                'czone_sign', 'generic_object'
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
    interval=1000000000,
    jsonfile_prefix=
    'evaluation/hipad_navsim_laq_v2_teacher_stage3_gtfilt_vz0_b32_sft_mcmc',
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
        type='NavsimTeacherDataset',
        data_root='data/navsim',
        det_classes=[
            'vehicle', 'pedestrian', 'bicycle', 'traffic_cone', 'barrier',
            'czone_sign', 'generic_object'
        ],
        map_classes=['ped_crossing', 'divider', 'boundary'],
        plan_anchor_types=[('temp', '2hz')],
        modality=dict(
            use_lidar=True,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        ego_anchor=[
            1.461, 0.0, 0.5385, 1.644033, 0.831604, 0.574927, 0.0, 1.0, 0.0,
            0.0, 0.0
        ],
        ego_size=[5.176, 2.297, 1.777],
        image_hw=(1080, 1920),
        map_roi=(60, 30),
        ann_file='data/infos/navsim_20261019/navsim_navtest.pkl',
        pipeline=[
            dict(
                type='BEVObjectRangeFilter',
                point_cloud_range=[-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]),
            dict(
                type='InstanceNameFilter',
                classes=[
                    'vehicle', 'pedestrian', 'bicycle', 'traffic_cone',
                    'barrier', 'czone_sign', 'generic_object'
                ]),
            dict(
                type='VectorizeMap',
                roi_size=(60, 30),
                simplify=True,
                normalize=False),
            dict(
                type='Collect',
                keys=['vectors', 'gt_bboxes_3d', 'gt_labels_3d'],
                meta_keys=['token', 'timestamp'])
        ],
        test_mode=True,
        command_groups=3,
        teacher_map_files=[
            '/home1/irteam/data-vol1/nas_mirror/nuscenes_original_junhan/phd_thesis/navsim/teacher/navsim_gt_v2sensor_20261019/teacher_map_navtest.pkl'
        ]))
run_name = 'hipad_navsim_ggs_20261201_Gshuf_s2'
custom_imports = dict(
    imports=[
        'tools.navsim_v2_teacher_register',
        'tools.plan_diffusion_map_register', 'tools.plan_meanflow_register',
        'tools.ggs_teacher_register', 'tools.ggs_decoder_register'
    ],
    allow_failed_imports=False)
teacher_map_root = '/home1/irteam/data-vol1/nas_mirror/nuscenes_original_junhan/phd_thesis/navsim/teacher/navsim_gt_v2sensor_20261019'
teacher_map_train = [
    '/home1/irteam/data-vol1/nas_mirror/nuscenes_original_junhan/phd_thesis/navsim/teacher/navsim_gt_v2sensor_20261019/teacher_map_navtrain.pkl'
]
teacher_map_test = [
    '/home1/irteam/data-vol1/nas_mirror/nuscenes_original_junhan/phd_thesis/navsim/teacher/navsim_gt_v2sensor_20261019/teacher_map_navtest.pkl'
]
navsim_train_scenes = 103288
teacher_cache_root = 'data/navsim/laq_cache'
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
    cache_root='data/navsim/laq_cache',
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
navsim_ds_common = dict(
    type='NavsimTeacherDataset',
    map_classes=['ped_crossing', 'divider', 'boundary'],
    map_roi=(60, 30),
    command_groups=3,
    ego_anchor=[
        1.461, 0.0, 0.5385, 1.644033, 0.831604, 0.574927, 0.0, 1.0, 0.0, 0.0,
        0.0
    ],
    ego_size=[5.176, 2.297, 1.777])
custom_hooks = [
    dict(
        type='FreezeParamsHook',
        trainable_regex=[
            '^head\\.onedecoder_head\\.(plan_|ego_|motion_)',
            '^head\\.onedecoder_head\\.layers\\.\\d+\\.(plan|ego)\\.',
            '^head\\.onedecoder_head\\.qwen_token_attn\\.gate_sep$'
        ],
        trainable_ops=dict(inter_gnn=None, temp_gnn=[2]),
        ref_checkpoint=
        './results/grpo_navsim_safe_20261116/runs/full_s2/final_ema.pth',
        expect_frozen_prefixes=[
            'img_backbone.', 'img_neck.', 'depth_branch.',
            'head.onedecoder_head.det_', 'head.onedecoder_head.map_'
        ],
        expect_trainable_prefixes=[
            'head.onedecoder_head.plan_refine.',
            'head.onedecoder_head.ego_refine.',
            'head.onedecoder_head.motion_refine.',
            'head.onedecoder_head.qwen_token_attn.gate_sep'
        ],
        frozen_alias_prefixes=['head.onedecoder_head.ego_anchor_encoder.'],
        priority='VERY_HIGH'),
    dict(
        type='EMASidecarHook',
        decay=0.997959,
        ramp_steps=196,
        update_every=6,
        max_keep=1,
        priority='ABOVE_NORMAL')
]
ego_input_root = 'data/infos/navsim_20261019/'
sft_lr = 2e-06
mf_gate_iters = 6456
MF_TRAINABLE = [
    '^head\\.onedecoder_head\\.(plan_|ego_|motion_)',
    '^head\\.onedecoder_head\\.layers\\.\\d+\\.(plan|ego)\\.',
    '^head\\.onedecoder_head\\.qwen_token_attn\\.gate_sep$'
]
MF_TRAINABLE_OPS = dict(inter_gnn=None, temp_gnn=[2])
init_ckpt = './results/grpo_navsim_safe_20261116/runs/full_s2/final_ema.pth'
freeze_hook = dict(
    type='FreezeParamsHook',
    trainable_regex=[
        '^head\\.onedecoder_head\\.(plan_|ego_|motion_)',
        '^head\\.onedecoder_head\\.layers\\.\\d+\\.(plan|ego)\\.',
        '^head\\.onedecoder_head\\.qwen_token_attn\\.gate_sep$'
    ],
    trainable_ops=dict(inter_gnn=None, temp_gnn=[2]),
    ref_checkpoint=None,
    expect_frozen_prefixes=[
        'img_backbone.', 'img_neck.', 'depth_branch.',
        'head.onedecoder_head.det_', 'head.onedecoder_head.map_'
    ],
    expect_trainable_prefixes=[
        'head.onedecoder_head.plan_refine.',
        'head.onedecoder_head.ego_refine.',
        'head.onedecoder_head.motion_refine.',
        'head.onedecoder_head.qwen_token_attn.gate_sep'
    ],
    frozen_alias_prefixes=['head.onedecoder_head.ego_anchor_encoder.'],
    priority='VERY_HIGH')
ema_hook = dict(
    type='EMASidecarHook',
    decay=0.997959,
    ramp_steps=196,
    update_every=6,
    max_keep=1,
    priority='ABOVE_NORMAL')
plan_meanflow = dict(
    type='PlanMeanFlowHead',
    embed_dims=256,
    ego_fut_ts=8,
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
    cond_on_pred=True)

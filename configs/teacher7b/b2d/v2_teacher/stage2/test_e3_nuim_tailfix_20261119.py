# 수정(2026-11-25): 교사 7B 전환 준비 — tools/teacher7b/make_q7b_configs.py 가 configs/b2d/v2_teacher/stage2/test_e3_nuim_tailfix_20261119.py 를 펼쳐 만든 7B 교사판(손으로 고치지 말 것).
#   바뀐 것: 교사 캐시 hidden_dim·qwen_hidden_dim 1536→3584, 캐시 루트 *_q7b, meta_expect(hidden_dim·layer), run_name·load_from *_q7b.
#   교사 = Qwen2-VL-7B-Instruct(층 18/28). 원본(2B) config 는 그대로 — 2B 결과 재현용.
log_level = 'INFO'
dist_params = dict(backend='nccl')
plugin = True
plugin_dir = 'projects/mmdet3d_plugin/'
num_gpus = 1
batch_size = 8
cumulative_iters = 4
num_iters_per_epoch = 29344
num_stream_groups = 4
num_epochs = 6
checkpoint_epoch_interval = 20
checkpoint_config = dict(interval=29344, max_keep_ckpts=1)
log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
load_from = './results/hipad_b2d_laq_v2_teacher_stage1_e3_nuim_q7b/iter_176064_ema.pth'
resume_from = None
workflow = [('train', 1)]
fp16 = dict(loss_scale=32.0)
find_unused_parameters = True
cudnn_benchmark = True
input_shape = (640, 352)
num_cams = 6
det_class_names = [
    'car', 'van', 'truck', 'bicycle', 'traffic_sign', 'traffic_cone',
    'traffic_light', 'pedestrian', 'others'
]
map_class_names = ['Broken', 'Solid', 'SolidSolid', 'Center']
num_det_classes = 9
num_map_classes = 4
map_roi_size = (30, 60)
map_num_pts = 20
fut_ts = 6
fut_mode = 6
ego_fut_ts = 6
ego_fut_cmd = 1
ego_fut_mode = 48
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
point_cloud_range = [-15.0, -30.0, -2.0, 15.0, 30.0, 2.0]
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
    det='/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_det_900.npy',
    map='/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_map_100.npy',
    motion='/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_motion_6.npy')
spat_path_6x8_2m = '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_2m.npy'
spat_path_6x8_5m = '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_5m.npy'
plan_anchor_paths = dict({
    ('temp', '5hz'):
    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_2m.npy',
    ('spat', '2m'):
    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_2m.npy',
    ('temp', '2hz'):
    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_5m.npy',
    ('spat', '5m'):
    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_5m.npy',
    ('speed', '5hz', (0, 0.4)):
    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_2m.npy',
    ('speed', '5hz', (0.4, 3)):
    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_2m.npy',
    ('speed', '5hz', (3, 999)):
    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_2m.npy',
    ('speed', '2hz', (0, 0.4)):
    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_5m.npy',
    ('speed', '2hz', (0.4, 3)):
    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_5m.npy',
    ('speed', '2hz', (3, 999)):
    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_5m.npy'
})
plan_speed_refer = ('temp', '5hz')
plan_anchor_refer = ('spat', '2m')
plan_anchor_types = [('temp', '5hz'), ('spat', '2m'), ('temp', '2hz'),
                     ('spat', '5m'), ('speed', '5hz', (0, 0.4)),
                     ('speed', '5hz', (0.4, 3)), ('speed', '5hz', (3, 999)),
                     ('speed', '2hz', (0, 0.4)), ('speed', '2hz', (0.4, 3)),
                     ('speed', '2hz', (3, 999))]
qwen_cache_dir = 'data/bench2drive/laq_cache_q7b'
model = dict(
    type='SparseDetector',
    qwen_cache_dir='data/bench2drive/laq_cache_q7b',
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
        evaluate_bench2dive=True,
        onedecoder_head=dict(
            type='SparseOneDecoder',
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
            num_stream_groups=1,
            qwen_token_attn=dict(
                type='QwenTokenAttn',
                embed_dims=256,
                num_heads=8,
                qwen_hidden_dim=3584,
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
            plan_speed_refer=('temp', '5hz'),
            plan_anchor_refer=('spat', '2m'),
            with_command_embed=True,
            with_target_point_embed=True,
            with_supervise_ego_status=True,
            with_ego_instance_feature=True,
            with_incremental_plan_refine=True,
            motion_anchor=
            '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_motion_6.npy',
            cls_threshold_to_reg=0.05,
            det_instance_bank=dict(
                type='InstanceBank',
                num_anchor=900,
                embed_dims=256,
                anchor=
                '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_det_900.npy',
                anchor_handler=dict(type='SparseBox3DKeyPointsGenerator'),
                num_temp_instances=600,
                confidence_decay=0.6,
                feat_grad=False,
                class_names=[
                    'car', 'van', 'truck', 'bicycle', 'traffic_sign',
                    'traffic_cone', 'traffic_light', 'pedestrian', 'others'
                ],
                zero_velocity_classes=[
                    'traffic_sign', 'traffic_cone', 'traffic_light'
                ]),
            map_instance_bank=dict(
                type='PlanMapMemoryInstanceBank',
                num_anchor=100,
                embed_dims=256,
                anchor=
                '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_map_100.npy',
                anchor_handler=dict(type='SparsePoint3DKeyPointsGenerator'),
                num_temp_instances=0,
                confidence_decay=0.6,
                feat_grad=True),
            ego_instance_bank=dict(
                type='EgoInstanceBank',
                anchor_type='b2d',
                embed_dims=256,
                num_temp_instances=1,
                feature_map_scale=(11.0, 20.0)),
            plan_instance_bank=dict(
                type='PlanningInstanceBank',
                embed_dims=256,
                ego_fut_ts=6,
                ego_fut_cmd=1,
                ego_fut_mode=48,
                num_temp_mode=48,
                feature_map_scale=(11.0, 20.0),
                anchor_paths=dict({
                    ('temp', '5hz'):
                    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_2m.npy',
                    ('spat', '2m'):
                    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_2m.npy',
                    ('temp', '2hz'):
                    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_5m.npy',
                    ('spat', '5m'):
                    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_5m.npy',
                    ('speed', '5hz', (0, 0.4)):
                    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_2m.npy',
                    ('speed', '5hz', (0.4, 3)):
                    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_2m.npy',
                    ('speed', '5hz', (3, 999)):
                    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_2m.npy',
                    ('speed', '2hz', (0, 0.4)):
                    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_5m.npy',
                    ('speed', '2hz', (0.4, 3)):
                    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_5m.npy',
                    ('speed', '2hz', (3, 999)):
                    '/home1/irteam/data-vol1/src/HiP-AD/data/kmeans/b2d_plan_spat_6x8_5m.npy'
                }),
                anchor_types=[('temp', '5hz'), ('spat', '2m'), ('temp', '2hz'),
                              ('spat', '5m'), ('speed', '5hz', (0, 0.4)),
                              ('speed', '5hz', (0.4, 3)),
                              ('speed', '5hz', (3, 999)),
                              ('speed', '2hz', (0, 0.4)),
                              ('speed', '2hz', (0.4, 3)),
                              ('speed', '2hz', (3, 999))]),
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
                num_cls=9,
                refine_yaw=True,
                with_quality_estimation=True),
            map_refine_layer=dict(
                type='SparsePoint3DRefinementModule',
                embed_dims=256,
                num_sample=20,
                num_cls=4),
            ego_refine_layer=dict(
                type='EgoStatusRefinementModule', embed_dims=256),
            plan_refine_layer=dict(
                type='SparsePlanAlignRefinementModule',
                embed_dims=256,
                ego_fut_ts=6,
                ego_fut_cmd=1,
                ego_fut_mode=48,
                anchor_types=[('temp', '5hz'), ('spat', '2m'), ('temp', '2hz'),
                              ('spat', '5m'), ('speed', '5hz', (0, 0.4)),
                              ('speed', '5hz', (0.4, 3)),
                              ('speed', '5hz', (3, 999)),
                              ('speed', '2hz', (0, 0.4)),
                              ('speed', '2hz', (0.4, 3)),
                              ('speed', '2hz', (3, 999))]),
            motion_refine_layer=dict(
                type='SparseMotionRefinementModule',
                embed_dims=256,
                fut_ts=6,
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
                    {5: [2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]})),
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
                num_cls=4,
                num_sample=20,
                roi_size=(30, 60)),
            plan_sampler=dict(
                type='SparsePlanTarget',
                ego_fut_ts=6,
                ego_fut_cmd=1,
                ego_fut_mode=48),
            align_sampler=dict(
                type='AlignPlanTarget',
                ego_fut_ts=6,
                ego_fut_cmd=1,
                ego_fut_mode=48),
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
            loss_motion_reg=dict(type='L1Loss', loss_weight=0.2),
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
                ego_fut_cmd=1,
                ego_fut_mode=48,
                ego_vehicle='b2d',
                anchor_types=[('temp', '5hz'), ('spat', '2m'), ('temp', '2hz'),
                              ('spat', '5m'), ('speed', '5hz', (0, 0.4)),
                              ('speed', '5hz', (0.4, 3)),
                              ('speed', '5hz', (3, 999)),
                              ('speed', '2hz', (0, 0.4)),
                              ('speed', '2hz', (0.4, 3)),
                              ('speed', '2hz', (3, 999))],
                anchor_refer=('spat', '2m'),
                speed_refer=('temp', '5hz'),
                with_rescore=True,
                rescore_ego_offset=0.384),
            motion_decoder=dict(type='SparseMotionDecoder'),
            plan_diffusion=dict(
                type='MapAlignedPlanTruncatedDiffusion',
                embed_dims=256,
                ego_fut_ts=6,
                num_train_timesteps=1000,
                trunc_steps=50,
                infer_t=8,
                beta_start=0.0001,
                beta_end=0.02,
                norm_scale=(31.0, 32.0),
                norm_offset=(0.0, 16.0),
                infer_seed=0,
                score_thr=0.4,
                lane_class_ids=(0, 1, 2, 3),
                boundary_class_ids=(),
                search_radius=3.5,
                boundary_margin=0.1,
                clip_to_boundary=False,
                t_sampling='gauss',
                t_std=8.0,
                selective=True),
            task_specific_ffn_norm=True,
            ego_input_embed=dict(in_dims=4, scale=[10.0, 5.0, 0.4, 1.0]))),
    neck_dtype='bf16')
dataset_type = 'Bench2DriveDataset'
data_root = 'data/bench2drive'
anno_root = 'data/infos/'
file_client_args = dict(backend='disk')
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='B2DLoadPointsFromFile'),
    dict(type='ResizeCropFlipImage'),
    dict(type='B2DMultiScaleDepthMapGenerator', downsample=[4, 8, 16]),
    dict(type='BBoxRotation'),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(
        type='NormalizeMultiviewImage',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
    dict(
        type='CircleObjectRangeFilter',
        class_dist_thred=[55, 55, 55, 55, 55, 55, 55, 55, 55]),
    dict(
        type='InstanceNameFilter',
        classes=[
            'car', 'van', 'truck', 'bicycle', 'traffic_sign', 'traffic_cone',
            'traffic_light', 'pedestrian', 'others'
        ]),
    dict(
        type='VectorizePloyLine',
        roi_size=(30, 60),
        simplify=False,
        normalize=False,
        sample_num=20,
        permute=True),
    dict(
        type='LoadTeacherCacheB2D',
        cache_root='data/bench2drive/laq_cache_q7b',
        folders=[
            'context', 'detection', 'tracking', 'motion', 'map', 'plan',
            'action'
        ],
        hidden_dim=3584,
        expect_lens=None,
        meta_expect=dict(
            context=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1',
                hidden_dim=3584,
                layer=18),
            detection=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1',
                hidden_dim=3584,
                layer=18),
            tracking=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1',
                hidden_dim=3584,
                layer=18),
            motion=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1',
                hidden_dim=3584,
                layer=18),
            map=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1',
                hidden_dim=3584,
                layer=18),
            plan=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1',
                hidden_dim=3584,
                layer=18),
            action=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1',
                hidden_dim=3584,
                layer=18)),
        keyframe_stride=5),
    dict(type='NuScenesSparse4DAdaptor'),
    dict(
        type='Collect',
        keys=[
            'img', 'qwen_hidden', 'qwen_mask', 'qwen_type', 'timestamp',
            'projection_mat', 'image_wh', 'gt_depth', 'focal',
            'gt_ego_fut_cmd', 'target_point', 'ego_status', 'ego_status_mask',
            'gt_bboxes_3d', 'gt_labels_3d', 'gt_map_labels', 'gt_map_pts',
            'gt_agent_fut_trajs', 'gt_agent_fut_masks', 'gt_ego_spat_trajs_2m',
            'gt_ego_spat_masks_2m', 'gt_ego_spat_trajs_5m',
            'gt_ego_spat_masks_5m', 'gt_ego_fut_trajs_2hz',
            'gt_ego_fut_masks_2hz', 'gt_ego_fut_trajs_5hz',
            'gt_ego_fut_masks_5hz', 'ego_input'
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
        point_cloud_range=[-15.0, -30.0, -2.0, 15.0, 30.0, 2.0]),
    dict(
        type='InstanceNameFilter',
        classes=[
            'car', 'van', 'truck', 'bicycle', 'traffic_sign', 'traffic_cone',
            'traffic_light', 'pedestrian', 'others'
        ]),
    dict(
        type='NormalizeMultiviewImage',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
    dict(
        type='LoadTeacherCacheB2D',
        cache_root='data/bench2drive/laq_cache_q7b',
        folders=[
            'context', 'detection', 'tracking', 'motion', 'map', 'plan',
            'action'
        ],
        hidden_dim=3584,
        expect_lens=None,
        meta_expect=dict(
            context=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1',
                hidden_dim=3584,
                layer=18),
            detection=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1',
                hidden_dim=3584,
                layer=18),
            tracking=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1',
                hidden_dim=3584,
                layer=18),
            motion=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1',
                hidden_dim=3584,
                layer=18),
            map=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1',
                hidden_dim=3584,
                layer=18),
            plan=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1',
                hidden_dim=3584,
                layer=18),
            action=dict(
                prompt_mode='B',
                teacher_chain_verified=True,
                constrained_decoding='answer_grammar_v1',
                hidden_dim=3584,
                layer=18)),
        keyframe_stride=5),
    dict(type='NuScenesSparse4DAdaptor'),
    dict(
        type='Collect',
        keys=[
            'img', 'qwen_hidden', 'qwen_mask', 'qwen_type', 'gt_bboxes_3d',
            'gt_labels_3d', 'timestamp', 'projection_mat', 'image_wh',
            'ego_status', 'gt_ego_fut_cmd', 'gt_ego_fut_trajs_2hz',
            'gt_ego_fut_masks_2hz', 'gt_attr_labels', 'target_point',
            'ego_input'
        ],
        meta_keys=[
            'T_global', 'T_global_inv', 'timestamp', 'scene_token', 'token'
        ])
]
eval_pipeline = [
    dict(
        type='BEVObjectRangeFilter',
        point_cloud_range=[-15.0, -30.0, -2.0, 15.0, 30.0, 2.0]),
    dict(
        type='InstanceNameFilter',
        classes=[
            'car', 'van', 'truck', 'bicycle', 'traffic_sign', 'traffic_cone',
            'traffic_light', 'pedestrian', 'others'
        ]),
    dict(
        type='VectorizeMap', roi_size=(30, 60), simplify=True,
        normalize=False),
    dict(
        type='Collect',
        keys=[
            'vectors', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_agent_fut_trajs',
            'gt_agent_fut_masks', 'gt_ego_fut_trajs', 'gt_ego_fut_masks',
            'gt_ego_fut_cmd', 'fut_boxes', 'gt_attr_labels', 'target_point'
        ],
        meta_keys=['token', 'timestamp'])
]
inference_only_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='ResizeCropFlipImage'),
    dict(
        type='NormalizeMultiviewImage',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
    dict(type='NuScenesSparse4DAdaptor'),
    dict(
        type='Collect',
        keys=[
            'img', 'gt_ego_fut_cmd', 'projection_mat', 'timestamp', 'image_wh',
            'target_point'
        ],
        meta_keys=['T_global', 'T_global_inv', 'timestamp', 'scene_token'])
]
input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False)
data_basic_config = dict(
    type='Bench2DriveDataset',
    data_root='data/bench2drive',
    det_classes=[
        'car', 'van', 'truck', 'bicycle', 'traffic_sign', 'traffic_cone',
        'traffic_light', 'pedestrian', 'others'
    ],
    map_classes=['Broken', 'Solid', 'SolidSolid', 'Center'],
    modality=dict(
        use_lidar=False,
        use_camera=True,
        use_radar=False,
        use_map=False,
        use_external=False),
    plan_anchor_types=[('temp', '5hz'), ('spat', '2m'), ('temp', '2hz'),
                       ('spat', '5m'), ('speed', '5hz', (0, 0.4)),
                       ('speed', '5hz', (0.4, 3)), ('speed', '5hz', (3, 999)),
                       ('speed', '2hz', (0, 0.4)), ('speed', '2hz', (0.4, 3)),
                       ('speed', '2hz', (3, 999))])
data_aug_conf = dict(
    resize_lim=(0.4, 0.47),
    final_dim=(352, 640),
    bot_pct_lim=(0.0, 0.0),
    rot_lim=(-5.4, 5.4),
    H=900,
    W=1600,
    rand_flip=True,
    rot3d_range=[0, 0])
data = dict(
    num_stream_groups=4,
    samples_per_gpu=8,
    workers_per_gpu=6,
    train=dict(
        type='Bench2DriveDataset',
        data_root='data/bench2drive',
        det_classes=[
            'car', 'van', 'truck', 'bicycle', 'traffic_sign', 'traffic_cone',
            'traffic_light', 'pedestrian', 'others'
        ],
        map_classes=['Broken', 'Solid', 'SolidSolid', 'Center'],
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        plan_anchor_types=[('temp', '5hz'), ('spat', '2m'), ('temp', '2hz'),
                           ('spat', '5m'), ('speed', '5hz', (0, 0.4)),
                           ('speed', '5hz', (0.4, 3)),
                           ('speed', '5hz', (3, 999)),
                           ('speed', '2hz', (0, 0.4)),
                           ('speed', '2hz', (0.4, 3)),
                           ('speed', '2hz', (3, 999))],
        ann_file='data/infos/b2d_infos_train.pkl',
        map_file='data/infos/b2d_map_infos.pkl',
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(type='B2DLoadPointsFromFile'),
            dict(type='ResizeCropFlipImage'),
            dict(type='B2DMultiScaleDepthMapGenerator', downsample=[4, 8, 16]),
            dict(type='BBoxRotation'),
            dict(type='PhotoMetricDistortionMultiViewImage'),
            dict(
                type='NormalizeMultiviewImage',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(
                type='CircleObjectRangeFilter',
                class_dist_thred=[55, 55, 55, 55, 55, 55, 55, 55, 55]),
            dict(
                type='InstanceNameFilter',
                classes=[
                    'car', 'van', 'truck', 'bicycle', 'traffic_sign',
                    'traffic_cone', 'traffic_light', 'pedestrian', 'others'
                ]),
            dict(
                type='VectorizePloyLine',
                roi_size=(30, 60),
                simplify=False,
                normalize=False,
                sample_num=20,
                permute=True),
            dict(
                type='LoadTeacherCacheB2D',
                cache_root='data/bench2drive/laq_cache_q7b',
                folders=[
                    'context', 'detection', 'tracking', 'motion', 'map',
                    'plan', 'action'
                ],
                hidden_dim=3584,
                expect_lens=None,
                meta_expect=dict(
                    context=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    detection=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    tracking=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    motion=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    map=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    plan=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    action=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18)),
                keyframe_stride=5),
            dict(type='NuScenesSparse4DAdaptor'),
            dict(
                type='Collect',
                keys=[
                    'img', 'qwen_hidden', 'qwen_mask', 'qwen_type',
                    'timestamp', 'projection_mat', 'image_wh', 'gt_depth',
                    'focal', 'gt_ego_fut_cmd', 'target_point', 'ego_status',
                    'ego_status_mask', 'gt_bboxes_3d', 'gt_labels_3d',
                    'gt_map_labels', 'gt_map_pts', 'gt_agent_fut_trajs',
                    'gt_agent_fut_masks', 'gt_ego_spat_trajs_2m',
                    'gt_ego_spat_masks_2m', 'gt_ego_spat_trajs_5m',
                    'gt_ego_spat_masks_5m', 'gt_ego_fut_trajs_2hz',
                    'gt_ego_fut_masks_2hz', 'gt_ego_fut_trajs_5hz',
                    'gt_ego_fut_masks_5hz', 'ego_input'
                ],
                meta_keys=[
                    'T_global', 'T_global_inv', 'timestamp', 'instance_id',
                    'scene_token', 'token', 'stream_group'
                ])
        ],
        test_mode=False,
        data_aug_conf=dict(
            resize_lim=(0.4, 0.47),
            final_dim=(352, 640),
            bot_pct_lim=(0.0, 0.0),
            rot_lim=(-5.4, 5.4),
            H=900,
            W=1600,
            rand_flip=True,
            rot3d_range=[0, 0]),
        with_seq_flag=True,
        sequences_split_num=2,
        keep_consistent_seq_aug=True,
        ego_input_file='data/infos/b2d_20261106/b2d_ego_input_train.pkl'),
    val=dict(
        type='Bench2DriveDataset',
        data_root='data/bench2drive',
        det_classes=[
            'car', 'van', 'truck', 'bicycle', 'traffic_sign', 'traffic_cone',
            'traffic_light', 'pedestrian', 'others'
        ],
        map_classes=['Broken', 'Solid', 'SolidSolid', 'Center'],
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        plan_anchor_types=[('temp', '5hz'), ('spat', '2m'), ('temp', '2hz'),
                           ('spat', '5m'), ('speed', '5hz', (0, 0.4)),
                           ('speed', '5hz', (0.4, 3)),
                           ('speed', '5hz', (3, 999)),
                           ('speed', '2hz', (0, 0.4)),
                           ('speed', '2hz', (0.4, 3)),
                           ('speed', '2hz', (3, 999))],
        ann_file='data/infos/b2d_infos_val.pkl',
        map_file='data/infos/b2d_map_infos.pkl',
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(type='ResizeCropFlipImage'),
            dict(
                type='BEVObjectRangeFilter',
                point_cloud_range=[-15.0, -30.0, -2.0, 15.0, 30.0, 2.0]),
            dict(
                type='InstanceNameFilter',
                classes=[
                    'car', 'van', 'truck', 'bicycle', 'traffic_sign',
                    'traffic_cone', 'traffic_light', 'pedestrian', 'others'
                ]),
            dict(
                type='NormalizeMultiviewImage',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(
                type='LoadTeacherCacheB2D',
                cache_root='data/bench2drive/laq_cache_q7b',
                folders=[
                    'context', 'detection', 'tracking', 'motion', 'map',
                    'plan', 'action'
                ],
                hidden_dim=3584,
                expect_lens=None,
                meta_expect=dict(
                    context=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    detection=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    tracking=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    motion=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    map=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    plan=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    action=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18)),
                keyframe_stride=5),
            dict(type='NuScenesSparse4DAdaptor'),
            dict(
                type='Collect',
                keys=[
                    'img', 'qwen_hidden', 'qwen_mask', 'qwen_type',
                    'gt_bboxes_3d', 'gt_labels_3d', 'timestamp',
                    'projection_mat', 'image_wh', 'ego_status',
                    'gt_ego_fut_cmd', 'gt_ego_fut_trajs_2hz',
                    'gt_ego_fut_masks_2hz', 'gt_attr_labels', 'target_point',
                    'ego_input'
                ],
                meta_keys=[
                    'T_global', 'T_global_inv', 'timestamp', 'scene_token',
                    'token'
                ])
        ],
        data_aug_conf=dict(
            resize_lim=(0.4, 0.47),
            final_dim=(352, 640),
            bot_pct_lim=(0.0, 0.0),
            rot_lim=(-5.4, 5.4),
            H=900,
            W=1600,
            rand_flip=True,
            rot3d_range=[0, 0]),
        test_mode=True,
        ego_input_file='data/infos/b2d_20261106/b2d_ego_input_val.pkl'),
    test=dict(
        type='Bench2DriveDataset',
        data_root='data/bench2drive',
        det_classes=[
            'car', 'van', 'truck', 'bicycle', 'traffic_sign', 'traffic_cone',
            'traffic_light', 'pedestrian', 'others'
        ],
        map_classes=['Broken', 'Solid', 'SolidSolid', 'Center'],
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        plan_anchor_types=[('temp', '5hz'), ('spat', '2m'), ('temp', '2hz'),
                           ('spat', '5m'), ('speed', '5hz', (0, 0.4)),
                           ('speed', '5hz', (0.4, 3)),
                           ('speed', '5hz', (3, 999)),
                           ('speed', '2hz', (0, 0.4)),
                           ('speed', '2hz', (0.4, 3)),
                           ('speed', '2hz', (3, 999))],
        ann_file='data/infos/b2d_infos_val.pkl',
        map_file='data/infos/b2d_map_infos.pkl',
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(type='ResizeCropFlipImage'),
            dict(
                type='BEVObjectRangeFilter',
                point_cloud_range=[-15.0, -30.0, -2.0, 15.0, 30.0, 2.0]),
            dict(
                type='InstanceNameFilter',
                classes=[
                    'car', 'van', 'truck', 'bicycle', 'traffic_sign',
                    'traffic_cone', 'traffic_light', 'pedestrian', 'others'
                ]),
            dict(
                type='NormalizeMultiviewImage',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(
                type='LoadTeacherCacheB2D',
                cache_root='data/bench2drive/laq_cache_q7b',
                folders=[
                    'context', 'detection', 'tracking', 'motion', 'map',
                    'plan', 'action'
                ],
                hidden_dim=3584,
                expect_lens=None,
                meta_expect=dict(
                    context=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    detection=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    tracking=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    motion=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    map=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    plan=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18),
                    action=dict(
                        prompt_mode='B',
                        teacher_chain_verified=True,
                        constrained_decoding='answer_grammar_v1',
                        hidden_dim=3584,
                        layer=18)),
                keyframe_stride=5),
            dict(type='NuScenesSparse4DAdaptor'),
            dict(
                type='Collect',
                keys=[
                    'img', 'qwen_hidden', 'qwen_mask', 'qwen_type',
                    'gt_bboxes_3d', 'gt_labels_3d', 'timestamp',
                    'projection_mat', 'image_wh', 'ego_status',
                    'gt_ego_fut_cmd', 'gt_ego_fut_trajs_2hz',
                    'gt_ego_fut_masks_2hz', 'gt_attr_labels', 'target_point',
                    'ego_input'
                ],
                meta_keys=[
                    'T_global', 'T_global_inv', 'timestamp', 'scene_token',
                    'token'
                ])
        ],
        data_aug_conf=dict(
            resize_lim=(0.4, 0.47),
            final_dim=(352, 640),
            bot_pct_lim=(0.0, 0.0),
            rot_lim=(-5.4, 5.4),
            H=900,
            W=1600,
            rand_flip=True,
            rot3d_range=[0, 0]),
        test_mode=True,
        ego_input_file='data/infos/b2d_20261106/b2d_ego_input_val.pkl'))
optimizer = dict(
    type='AdamW',
    lr=0.0002,
    weight_decay=0.01,
    paramwise_cfg=dict(custom_keys=dict(img_backbone=dict(lr_mult=0.5))),
    constructor='GroupedOptimizerConstructor')
optimizer_config = dict(
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=4,
    grad_clip=dict(max_norm=25, norm_type=2))
lr_config = dict(
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=2000,
    warmup_ratio=0.3333333333333333,
    min_lr_ratio=0.001)
runner = dict(type='IterBasedRunner', max_iters=176064)
eval_mode = dict(
    with_det=False,
    with_tracking=False,
    with_map=False,
    with_motion=False,
    with_planning=True,
    tracking_threshold=0.2,
    motion_threshhold=0.2)
evaluation = dict(
    interval=586880,
    jsonfile_prefix='val/',
    eval_mode=dict(
        with_det=False,
        with_tracking=False,
        with_map=False,
        with_motion=False,
        with_planning=True,
        tracking_threshold=0.2,
        motion_threshhold=0.2))
run_name = 'hipad_b2d_laq_v2_teacher_stage2_e3_nuim_q7b'
custom_imports = dict(
    imports=[
        'tools.b2d_teacher_register', 'tools.plan_diffusion_map_register'
    ],
    allow_failed_imports=False)
teacher_cache_root = 'data/bench2drive/laq_cache_q7b'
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
    type='LoadTeacherCacheB2D',
    cache_root='data/bench2drive/laq_cache_q7b',
    folders=[
        'context', 'detection', 'tracking', 'motion', 'map', 'plan', 'action'
    ],
    hidden_dim=3584,
    expect_lens=None,
    meta_expect=dict(
        context=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1',
            hidden_dim=3584,
            layer=18),
        detection=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1',
            hidden_dim=3584,
            layer=18),
        tracking=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1',
            hidden_dim=3584,
            layer=18),
        motion=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1',
            hidden_dim=3584,
            layer=18),
        map=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1',
            hidden_dim=3584,
            layer=18),
        plan=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1',
            hidden_dim=3584,
            layer=18),
        action=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1',
            hidden_dim=3584,
            layer=18)),
    keyframe_stride=5)
plan_diffusion = dict(
    type='MapAlignedPlanTruncatedDiffusion',
    embed_dims=256,
    ego_fut_ts=6,
    num_train_timesteps=1000,
    trunc_steps=50,
    infer_t=8,
    beta_start=0.0001,
    beta_end=0.02,
    norm_scale=(31.0, 32.0),
    norm_offset=(0.0, 16.0),
    infer_seed=0,
    score_thr=0.4,
    lane_class_ids=(0, 1, 2, 3),
    boundary_class_ids=(),
    search_radius=3.5,
    boundary_margin=0.1,
    clip_to_boundary=False,
    t_sampling='gauss',
    t_std=8.0,
    selective=True)
custom_hooks = [
    dict(
        type='EMASidecarHook',
        decay=0.999801,
        ramp_steps=2005,
        update_every=4,
        max_keep=3,
        priority='ABOVE_NORMAL')
]
b2d_train_frames = 234769
ego_input_root = 'data/infos/b2d_20261106/'
teacher_cache_root_eval = 'data/bench2drive/laq_cache_q7b'
teacher_loader_eval = dict(
    type='LoadTeacherCacheB2D',
    cache_root='data/bench2drive/laq_cache_q7b',
    folders=[
        'context', 'detection', 'tracking', 'motion', 'map', 'plan', 'action'
    ],
    hidden_dim=3584,
    expect_lens=None,
    meta_expect=dict(
        context=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1',
            hidden_dim=3584,
            layer=18),
        detection=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1',
            hidden_dim=3584,
            layer=18),
        tracking=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1',
            hidden_dim=3584,
            layer=18),
        motion=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1',
            hidden_dim=3584,
            layer=18),
        map=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1',
            hidden_dim=3584,
            layer=18),
        plan=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1',
            hidden_dim=3584,
            layer=18),
        action=dict(
            prompt_mode='B',
            teacher_chain_verified=True,
            constrained_decoding='answer_grammar_v1',
            hidden_dim=3584,
            layer=18)),
    keyframe_stride=5)

# 수정(2026-11-10): 사용자 결정 "인지 고정" — nuImages 2단계 E3(./train_e3_nuim.py) 재학습, 인지 가중치를 1단계 값에 고정.
#   근거: results/diag_nusc_graft_20261110 — 1단계 인지 + 최종 계획 가중치 이식은 인지 지표가 1단계와 같지만 계획 L2 가 1.35 m 로 무너진다
#   → 인지를 고정한 채 계획·자차·모션·언어 경로만 다시 학습한다.
#   ./train_e3_nuim.py 와 모델·데이터·손실·lr·lr 배수·일정·fp16·배치(1 GPU, 8 × 누적 6 = 유효 48)·35,160 micro-iter·EMA 가 같고 아래만 다르다.
#   (1) FreezeParamsHook(mmdet3d_plugin/apis/freeze_params_hook.py): 아래 FROZEN_PERCEP_TRAINABLE·trainable_ops 에 걸리지 않는 파라미터는
#       requires_grad=False(기울기·Adam 갱신·weight decay 없음), 동결 모듈의 BN 은 eval(running stats 고정).
#       동결 = img_backbone · img_neck · depth_branch · det_*/map_* 모듈(인스턴스 뱅크 anchor·instance_feature, 앵커 인코더, deformable, refine)
#             · 디코더 층 det/map 과제별 FFN·norm(layers.N.det/.map) · gnn(검출·지도 자기 어텐션, det/map 만 참여) · temp_gnn 의 det/map 그룹(attns.0/1)
#             · fc_before/fc_after(검출 decouple 어텐션 전용) · qwen_token_attn.gate(det/map 구간 언어 게이트; plan/ego 는 gate_sep 사용).
#       (ego_anchor_encoder 는 det_anchor_encoder 와 같은 모듈 객체라 함께 동결 — 원 2단계에서는 기본 lr 로 학습되던 공유 인코더.)
#       학습 = plan_*/ego_*/motion_* 모듈(ego_anchor_encoder 제외) · layers.N.plan/.ego · inter_gnn(계획·자차 → 검출·지도, 6 층 전체) · temp_gnn attns.2(계획·자차 그룹)
#             · 언어 경로(qwen_token_proj K/V 사영, token_type_embed, attn, gate_sep).
#       주의: 언어 경로의 사영·어텐션은 det/map 행도 함께 쓴다(게이트 gate 는 동결) → 검출·지도 출력은 이 경로로만 1단계와 달라질 수 있다.
#             (gnn·deformable·FFN·norm·refine 은 det/map 행이 plan/ego 행을 보지 않는다 — separate_attn.py 구간 분리.)
#       기준 체크포인트 = 1단계 EMA(load_from 과 같은 파일): 시작·체크포인트마다·끝에서 동결 텐서·EMA 가 이 파일과 비트 동일한지 검사(어긋나면 멈춤).
#   (2) EMASidecarHook 은 동결 키를 평균하지 않는다(ema_sidecar_hook.py 수정) — EMA 체크포인트의 인지도 1단계와 비트 동일.
#   부수 효과(레시피 차이): 백본 BN 이 train(배치 통계) → eval(이동 통계) 순전파, 기울기 자르기(max_norm 25)의 노름이 학습 파라미터만으로 계산됨.
_base_ = ["./train_e3_nuim.py"]

cumulative_iters = 6  # base 와 같은 값(재기재)
stage1_ckpt = "./results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth"  # base load_from 과 같은 파일

FROZEN_PERCEP_TRAINABLE = [
    r"^head\.onedecoder_head\.(plan_|ego_|motion_)",          # 계획·자차·모션 모듈 전체(뱅크·앵커 인코더·deformable·refine·확산 t_mlp)
    r"^head\.onedecoder_head\.layers\.\d+\.(plan|ego)\.",     # E3 계획·자차 과제별 FFN·norm
# 수정(2026-11-10): 사용자 결정 "공유 언어 경로도 고정" — qwen_token_proj·token_type_embed·attn 은 det/map 행도 쓰므로 동결(인지 출력 = 1단계 비트 동일), 계획 게이트 gate_sep 만 학습.
    r"^head\.onedecoder_head\.qwen_token_attn\.gate_sep$",  # 이전: (qwen_token_proj\.|token_type_embed$|attn\.|gate_sep$)  # 언어 경로(사용자 결정)
]
FROZEN_PERCEP_TRAINABLE_OPS = dict(inter_gnn=None, temp_gnn=[2])  # 층 번호는 operation_order 로 푼다(inter_gnn 층 전체, temp_gnn attns.2)

freeze_hook = dict(
    type="FreezeParamsHook",
    trainable_regex=FROZEN_PERCEP_TRAINABLE,
    trainable_ops=FROZEN_PERCEP_TRAINABLE_OPS,
    ref_checkpoint=stage1_ckpt,
    expect_frozen_prefixes=["img_backbone.", "img_neck.", "depth_branch.", "head.onedecoder_head.det_",
                            "head.onedecoder_head.map_", "head.onedecoder_head.fc_before", "head.onedecoder_head.fc_after"],
    expect_trainable_prefixes=["head.onedecoder_head.plan_refine.", "head.onedecoder_head.ego_refine.",
                               "head.onedecoder_head.motion_refine.",
                               "head.onedecoder_head.qwen_token_attn.gate_sep"],
    frozen_alias_prefixes=["head.onedecoder_head.ego_anchor_encoder."],  # = det_anchor_encoder 같은 객체(unified_decoder.py:279) → 함께 동결
    priority="VERY_HIGH",  # EMASidecarHook(ABOVE_NORMAL) 보다 먼저 before_run(동결 키 전달)
)

# base(./train_e3.py) 의 EMA 설정 그대로 + 동결 훅(리스트는 통째로 바뀌므로 EMA 를 다시 적는다)
custom_hooks = [freeze_hook,
                dict(type="EMASidecarHook", decay=0.9985, ramp_steps=267, update_every=cumulative_iters,
                     max_keep=3, priority="ABOVE_NORMAL")]

load_from = stage1_ckpt

run_name = "hipad_nusc_laq_v2_teacher_stage2_e3_nuim_frozenpercep"

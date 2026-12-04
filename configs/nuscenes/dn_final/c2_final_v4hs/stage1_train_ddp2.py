# 수정(2026-12-04 10시대): 추가 등록 D — GPU0 을 NAVSIM v4HS 교사 SFT 에 넘김(사용자 12-04 09:4x "권장안대로하자"), 1 단계 GPU 3 장 → 2 장(GPU 2·3). 새 파일.
#   = ./stage1_train_ddp3.py(추가 등록 C 해시 고정, 무수정) 상속. 바뀐 것: samples_per_gpu 16 → 24 (실효 배치 2 × 24 × 누적 1 = 48 = 3 × 16 × 1),
#   num_gpus·batch_size 변수(기록용), 실행 이름. lr 3e-4·max_iters 58,533·예열 667·cosine·EMA 0.99985/2,667·저장 586·정밀도 혼합 조리법(백본 fp16 정적 ×32 +
#   StrictGradientCumulativeFp16OptimizerHook, neck bf16, 나머지 fp32)·workers_per_gpu 12·num_stream_groups 1 은 상속 그대로.
#   샘플러(GroupInBatchSampler): 전역 슬롯 수 = world × batch = 48 그대로, 슬롯 s 의 장면 순서 = 같은 seed 순열의 s, s+48, … → 3×16 과 슬롯별 장면 배정이 같다.
#   등가가 아닌 점(사전 등록 ADDENDUM-D 에 명시): GPU 별 BN 배치 16 → 24 표본(SyncBN 아님; 백본 BN norm_eval=False·FPN BN·ego/plan 뱅크 BN2d),
#   rank 별 증강 난수 배정(seed_rank_offset 없음 → 같은 증강 열이 3 rank × 16 슬롯 → 2 rank × 24 슬롯), reduce_mean 을 쓰지 않는 손실의 rank 별 정규화 분할.
_base_ = ["./stage1_train_ddp3.py"]
num_gpus = 2  # 수정: 3 → 2 (추가 등록 D)
batch_size = 24  # 수정: 16 → 24 (실효 48 유지)
data = dict(samples_per_gpu=24)  # 수정: 16 → 24 (추가 등록 D)
run_name = "hipad_nusc_c2final_v4hs_stage1_ddp2"  # 수정: 추가 등록 D

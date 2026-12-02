# 수정(2026-11-26): 사용자 지시 "DN 관문" — 갈래 A(DN 끔 = 현재 언어 1단계). 설계·판정 규칙 docs/nusc_dn_gate_20261126.md.
#   ../train.py(언어 1단계 1 GPU × batch 16 × 누적 4, 스트림 그룹 4 = 4-GPU DDP 판 train_e0_nuim_ddp4.py 와 등가인 원 레시피)를 상속하고
#   (1) 백본 초기값 = nuImages R50(../train_e0_nuim_ddp4.py 와 같은 가중치·방식; 공유 FFN·norm 은 ../train.py 기본값 그대로),
#   (2) 학습 장면 = train 에서 판정용 부분집합(장면 4 번째마다 175 장면)을 뺀 525 장면(tools/nusc_dn_gate_split.py),
#   (3) 짧은 일정(아래 gate_epochs, 문서 §3 에 측정 전 고정)만 바꾼다. EMA 없음(원 가중치로 판정, 두 갈래 같음).
#   정밀도·lr·손실·디코더·언어 융합은 ../train.py 와 같다(백본·FPN 만 혼합 정밀도 — 10-18 사용자 결정, 디코더·손실·DN 은 fp32).
_base_ = ["../train.py"]
gate_epochs = 6
gate_train_samples = 21096                       # results/nusc_trainsub/stride4/excl_meta.json n_samples
batch_size = 16
num_iters_per_epoch = gate_train_samples // batch_size   # 1,318 micro-iter(= optimizer step 330)
runner = dict(type="IterBasedRunner", max_iters=num_iters_per_epoch * gate_epochs)
checkpoint_config = dict(interval=num_iters_per_epoch * gate_epochs, max_keep_ckpts=1)
evaluation = dict(interval=num_iters_per_epoch * gate_epochs)
model = dict(img_backbone=dict(
    pretrained=None,
    init_cfg=dict(type="Pretrained", prefix="backbone.",
                  checkpoint="ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth")))
data = dict(train=dict(ann_file="results/nusc_trainsub/stride4/nuscenes_infos_train_excl_s4.pkl"))
custom_imports = dict(imports=["tools.det_dn_register"], allow_failed_imports=False)   # 두 갈래 같은 import(끔 갈래는 쓰지 않음)
run_name = "hipad_nusc_dn_gate_off"

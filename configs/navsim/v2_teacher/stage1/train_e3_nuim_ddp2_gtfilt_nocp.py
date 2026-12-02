# 수정(2026-11-09): VRAM→속도(docs/vram_speed_nocp_20261109.md) — 현 gtfilt 레시피(./train_e3_nuim_ddp2_gtfilt.py)와 수식이 같은 "체크포인팅 끔" 변형.
#   바꾸는 것: (1) img_backbone.with_cp=False — 역전파 때 ResNet 블록 forward 재계산을 없앤다(GPU 당 메모리 +3.3 GB, 측정 18.6 → 21.9 GB).
#   (2) BackboneBNMomentumCompatHook — 재계산이 없어지면 블록 BN 이동 통계 갱신이 micro-iter 당 2 회 → 1 회로 줄므로 momentum 0.1 → 0.19 로
#       종전 2 회 갱신과 같은 수식을 유지(stem bn1 은 0.1 그대로). 손실·기울기·optimizer·EMA·데이터 순서는 불변(측정: 첫 iter 손실 차 2e-5 =
#       같은 설정 반복 차와 같은 크기).
#   run_name·평가 이름은 gtfilt 와 같다 — 같은 런을 이 config 로 이어 가는(resume) 용도. 체크포인트 키·모양 동일. 체인 교체는 사용자 결정.
_base_ = ["./train_e3_nuim_ddp2_gtfilt.py"]
model = dict(img_backbone=dict(with_cp=False))
custom_hooks = [dict(type="EMASidecarHook", decay=0.999798, ramp_steps=1984, update_every=2, max_keep=3, priority="ABOVE_NORMAL"),
                dict(type="BackboneBNMomentumCompatHook", base_momentum=0.1, prefix="layer", priority="VERY_HIGH")]

# 수정(2026-12-03): 새 파일 — 단일 모델 규칙(사용자 12-03): S1·L1 디코더를 nuScenes·NAVSIM 평가 config 에 그대로 넣었을 때의 출력 동일성(CPU).
#   두 데이터셋 계획 앵커는 temp_2hz 하나뿐(속도 앵커 없음) → decode 의 speed_dict 가 비어 rescore_speed(S1 이 바꾸는 유일한 함수)가 불리지 않는다.
#   이 구조적 무효를 무작위 입력 500 장면으로 확인: 원 SparsePlanDecoder 대 SparsePlanDecoderS1·S1L1(exclude_classes=()) 출력 비트 동일,
#   box·splat(nuScenes 배포 σ_v 0.0, λ 1.0) 두 재채점 모드 모두.
import copy, os, sys, importlib
import torch
ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
sys.path.insert(0, ROOT); os.chdir(ROOT); sys.argv = sys.argv[:1]
from mmcv import Config
importlib.import_module("projects.mmdet3d_plugin")
importlib.import_module("tools.b2d_rescore_fix_register_20261130")
importlib.import_module("tools.b2d_improve.b2d_s1_register_20261203")
importlib.import_module("tools.b2d_improve.b2d_l1_register_20261203")
from mmdet.core.bbox.builder import build_bbox_coder
CFGS = {"nuscenes": "configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py",
        "navsim": "configs/navsim/v2_teacher/ggs_20261201/ft_G_s1.py"}
fails = []
for ds, cf in CFGS.items():
    base = Config.fromfile(cf).model.head.onedecoder_head.plan_decoder.to_dict()
    M, T, C = base["ego_fut_mode"], base["ego_fut_ts"], base["ego_fut_cmd"]; NG = len(base["anchor_types"])
    assert all(tuple(a)[0] != "speed" for a in base["anchor_types"]), base["anchor_types"]
    for mode in ("box", "splat"):
        b = dict(base, rescore_mode=mode)
        if mode == "splat":
            b.update(splat_sigma_v=0.0, splat_penalty=1.0)
        decs = {n: build_bbox_coder(dict(copy.deepcopy(b), type=n, **({} if n == "SparsePlanDecoder" else dict(exclude_classes=()))))
                for n in ("SparsePlanDecoder", "SparsePlanDecoderS1", "SparsePlanDecoderS1L1")}
        g = torch.Generator().manual_seed(7); ok = True; nk = 0
        for _ in range(500):
            A = 30
            da = torch.zeros(1, A, 11); da[..., :2] = (torch.rand(1, A, 2, generator=g) - 0.5) * 30
            da[..., 3:6] = torch.log(torch.tensor([4.5, 1.9, 1.5])); da[..., 6] = 1.0
            dc = torch.randn(1, A, 10, generator=g)
            mc = torch.randn(1, A, 6, generator=g); mp = torch.randn(1, A, 6, 12, 2, generator=g) * 0.5
            cls = torch.randn(1, C * M, NG, generator=g)
            reg = torch.rand(1, C * M, NG * T * 2, generator=g) * 2.0
            cmd = torch.zeros(1, C); cmd[0, int(torch.randint(C, (1,), generator=g))] = 1
            data = dict(gt_ego_fut_cmd=cmd)
            outs = {}
            for n, d in decs.items():
                det = dict(classification=[dc.clone()], prediction=[da.clone()]); mot = dict(classification=[mc.clone()], prediction=[mp.clone()])
                pl = dict(classification=[cls.clone()], prediction=[reg.clone()])
                outs[n] = d.decode(dict(), det, mot, pl, data)[0]
            r = outs["SparsePlanDecoder"]
            for n in ("SparsePlanDecoderS1", "SparsePlanDecoderS1L1"):
                for k in r:
                    if torch.is_tensor(r[k]):
                        ok &= torch.equal(r[k], outs[n][k]); nk += 1
        print(("PASS" if ok else "FAIL"), ds, mode, f"keys×scenes {nk}"); (fails.append((ds, mode)) if not ok else None)
print("ALL PASS" if not fails else f"FAIL {fails}")
sys.exit(1 if fails else 0)

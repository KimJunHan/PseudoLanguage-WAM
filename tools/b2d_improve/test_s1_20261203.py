# 수정(2026-12-03): 새 파일 — SparsePlanDecoderS1 CPU 시험.
#   T1 경로 선택 불변: 무작위 300 장면에서 S1 과 RescoreFix(fix_a) 의 공간·시간 경로(plan_spat_*, plan_temp_*)·plan_modes 가 비트 동일(S1 은 속도 경로만 바꿈).
#   T2 정지 규칙 보존: 자차 바로 앞(2.5 m) 정지 차량 → 세 구간 모두 0.5–1.0 s 안 충돌 → 궤적 0(원본과 같음).
#   T3 지평: 8 m 앞 정지 차량 + 고속 구간만 1.5 s 뒤 닿음 → 5 Hz 원 판정은 충돌 없음, S1 은 고속 구간 벌점 → 고속이 아닌 구간 선택.
#   T4 늦은 전부 충돌: 세 구간 모두 ≥ 1.5 s 에 충돌 → 궤적 0 아님, 가장 늦게 충돌하는 구간 선택.
#   T5 'others' 제외 상속: 바로 앞 흙더미(클래스 8)는 무시 → 0 궤적 아님.
import copy, os, sys
import torch
ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
sys.path.insert(0, ROOT); os.chdir(ROOT)
sys.argv = sys.argv[:1]
import importlib
from mmcv import Config
importlib.import_module("projects.mmdet3d_plugin")
importlib.import_module("tools.b2d_rescore_fix_register_20261130")
importlib.import_module("tools.b2d_improve.b2d_s1_register_20261203")
from mmdet.core.bbox.builder import build_bbox_coder
pd_s1 = Config.fromfile(f"{ROOT}/configs/b2d/improve_20261203/test_e3_nuim_s1.py").model.head.onedecoder_head.plan_decoder.to_dict()
pd_fa = Config.fromfile(f"{ROOT}/configs/b2d/agent_fix/test_e3_nuim_fix_a.py").model.head.onedecoder_head.plan_decoder.to_dict()
AT = pd_s1["anchor_types"]; NG = len(AT); M = pd_s1["ego_fut_mode"]; T = pd_s1["ego_fut_ts"]
fails = []


def check(n, c, m=""):
    print(("PASS " if c else "FAIL ") + n + ("" if c else f" — {m}")); (fails.append(n) if not c else None)


def scene(g, A=30, objs=(), speeds=None):
    plan_pred = torch.zeros(1, M, NG, T, 2)
    plan_pred[:] = torch.rand(1, M, NG, T, 2, generator=g) * torch.tensor([0.4, 2.5]) + torch.tensor([-0.2, 0.0])
    if speeds is not None:   # 속도 구간 궤적을 지정 속도의 직진으로(step 단위 증분)
        for gi, at in enumerate(AT):
            if at[0] == "speed":
                b = [(0, 0.4), (0.4, 3), (3, 999)].index(at[2]); dt = 0.2 if at[1] == "5hz" else 0.5
                plan_pred[0, :, gi, :, 0] = 0.0; plan_pred[0, :, gi, :, 1] = speeds[b] * dt
    cls = torch.randn(1, M, NG, generator=g)
    if speeds is not None:
        for gi, at in enumerate(AT):
            if at[0] == "speed":
                cls[0, :, gi] = {(0, 0.4): 0.0, (0.4, 3): 1.0, (3, 999): 2.0}[at[2]]   # 고속 구간 선호
    da = torch.zeros(1, A, 11); da[..., :2] = (torch.rand(1, A, 2, generator=g) - 0.5) * 40 + torch.tensor([0, 60.0])
    da[..., 3:6] = torch.log(torch.tensor([4.5, 1.9, 1.5])); da[..., 6] = 1.0; da[..., 7] = 0.0
    dc = torch.randn(1, A, 9, generator=g) - 1.0
    if objs:
        dc[:] = -8.0
    mp = torch.zeros(1, A, 6, 6, 2); mc = torch.randn(1, A, 6, generator=g)
    for i, (xy, lab) in enumerate(objs):
        da[0, i, :2] = torch.tensor(xy); dc[0, i, lab] = 4.0
    det = dict(classification=[dc], prediction=[da]); mot = dict(classification=[mc], prediction=[mp])
    return det, mot, dict(classification=[cls.reshape(1, M, NG)], prediction=[plan_pred.reshape(1, M, NG * T * 2)])


def run(dec, sc):
    det, mot, pl = sc
    o = dec.decode(dict(), copy.deepcopy(det), copy.deepcopy(mot), copy.deepcopy(pl), dict(gt_ego_fut_cmd=torch.ones(1, 1)))[0]
    return o, dict(dec.fix_last)


s1 = build_bbox_coder(copy.deepcopy(pd_s1)); fa = build_bbox_coder(copy.deepcopy(pd_fa))
g = torch.Generator().manual_seed(1203)
ok = True
for _ in range(300):
    sc = scene(g)
    o1, _ = run(s1, sc); o2, _ = run(fa, sc)
    for k in o1:
        if k.startswith("plan_spat") or k.startswith("plan_temp") or k == "plan_modes":
            ok &= torch.equal(o1[k], o2[k])
check("T1 경로 선택 불변(300 장면)", ok)

v = [0.2, 2.0, 8.0]
o, f = run(s1, scene(g, objs=[((0.0, 2.5), 0)], speeds=v))
check("T2 바로 앞 차량 → 0 궤적", torch.all(o["plan_speed_5hz"] == 0).item() and f["zero"], str(f))
o, f = run(s1, scene(g, objs=[((0.0, 15.0), 0)], speeds=v))
o5, f5 = run(fa, scene(torch.Generator().manual_seed(7), objs=[((0.0, 15.0), 0)], speeds=v))
sel_end = float(o["plan_speed_5hz"][-1, 1])
check("T3 원 5 Hz 판정은 충돌 못 봄", not any(f["col5"]), str(f))
check("T3 S1 은 고속 구간 벌점 → 느린 구간", f["t_first"][2] < 6 and f["t_first"][2] >= 2 and abs(sel_end - 8.0 * 1.2) > 1e-3 and not f["zero"], f"{f} end {sel_end}")
o, f = run(s1, scene(g, objs=[((0.0, 7.5), 0)], speeds=[1.2, 2.0, 2.6]))
check("T4 늦은 전부 충돌 → 0 아님, 가장 늦은 구간", (f["decision"] == "allcol_late_keep_latest" and not f["zero"]
                                                 and abs(float(o["plan_speed_5hz"][-1, 1]) - 1.2 * 1.2) < 1e-4), f"{f} {o['plan_speed_5hz'][-1]}")
o, f = run(s1, scene(g, objs=[((0.0, 2.5), 8)], speeds=v))
check("T5 흙더미 제외 → 0 아님", not f["zero"], str(f))
importlib.import_module("tools.b2d_improve.b2d_l1_register_20261203")
s1l1 = build_bbox_coder(dict(copy.deepcopy(pd_s1), type="SparsePlanDecoderS1L1"))
ftr = build_bbox_coder(dict(copy.deepcopy(pd_fa), type="SparsePlanDecoderFixTrace"))
ok1 = ok2 = True; okp = True
g = torch.Generator().manual_seed(99)
for i in range(200):
    sc = scene(g) if i % 2 else scene(g, objs=[((0.0, 3.0 + 0.05 * i), 0)], speeds=[0.2, 2.0, 8.0])
    a, fa1 = run(s1, sc); b, fb = run(s1l1, sc); c, _ = run(fa, sc); d, _ = run(ftr, sc)
    ok1 &= all(torch.equal(a[k], b[k]) for k in a if torch.is_tensor(a[k])) and fa1 == fb
    ok2 &= all(torch.equal(c[k], d[k]) for k in c if torch.is_tensor(c[k]))
check("T6 S1L1 = S1 출력·판정 비트 동일(200)", ok1)
check("T7 FixTrace = RescoreFix 출력 비트 동일(200)", ok2)
# T8 path_t_first: 바로 앞 차량 → 직진 경로 충돌, 옆 3.5 m 평행 경로 충돌 없음
sc = scene(g, objs=[((0.0, 6.0), 0)], speeds=[0.2, 2.0, 8.0]); run(s1l1, sc)
P = torch.zeros(2, 6, 2); P[:, :, 1] = 1.25 * torch.arange(1, 7); P[1, :, 0] = 3.5
tf = s1l1.path_t_first(P)
check("T8 path_t_first 직진 충돌·옆 3.5 m 없음", tf[0] < 6 and tf[1] == 6, str(tf))
ob = s1l1.objects(); check("T9 objects 1 개(car)", len(ob) == 1 and ob[0]["label"] == 0 and abs(ob[0]["y"] - 6.0) < 1e-5, str(ob))
print("FAILS", fails)
sys.exit(1 if fails else 0)

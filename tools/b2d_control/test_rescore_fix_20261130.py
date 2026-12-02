# 수정(2026-11-30): 새 파일 — SparsePlanDecoderRescoreFix CPU 시험(tools/b2d_rescore_fix_register_20261130.py).
#   T1 동치: 수정 모두 끔 → 원본 SparsePlanDecoder 와 decode() 출력이 비트 동일(무작위 장면 300 개, all_col 장면 포함).
#   T2 (a): 자차 바로 앞 정지 물체 — 클래스 car 면 all_col → 0 궤적(원본과 같음), 클래스 others 면 all_col 아님(궤적 유지).
#           others 가 아닌 물체가 함께 있으면 그 물체로는 여전히 rescore(제외는 클래스 단위).
#   T3 (c): all_col 원판정 열(틱)을 넣어 최근 N 다수결이 맞는지, 창이 차기 전에는 원판정, N 은 홀수 ≥ 3 만 허용.
#   T4 (b) 그림자: 동작 불변(그림자 켬/끔 출력 동일), 겹침 물체 수 기록.
#   T5 config: configs/b2d/agent_fix/*.py 가 적재되고 plan_decoder 가 새 클래스·인자로 만들어지며 나머지는 test_e3_nuim 과 같다.
import copy, os, sys
import numpy as np
import torch

ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from mmcv import Config  # noqa: E402
importlib = __import__("importlib")
importlib.import_module("projects.mmdet3d_plugin")
FIX = importlib.import_module("tools.b2d_rescore_fix_register_20261130")
from mmdet.core.bbox.builder import build_bbox_coder  # noqa: E402

BASE_CFG = f"{ROOT}/configs/b2d/v2_teacher/stage2/test_e3_nuim.py"
fails = []


def check(name, cond, msg=""):
    print(("PASS " if cond else "FAIL ") + name + (f" — {msg}" if msg and not cond else ""))
    if not cond:
        fails.append(name)


pd_cfg = Config.fromfile(BASE_CFG).model.head.onedecoder_head.plan_decoder.to_dict()
NG = len(pd_cfg["anchor_types"]); M = pd_cfg["ego_fut_mode"]; T = pd_cfg["ego_fut_ts"]
OTHERS = 8


def make_dec(**fix):
    c = copy.deepcopy(pd_cfg)
    if fix is not None and fix.get("_orig"):
        return build_bbox_coder(c)
    c["type"] = "SparsePlanDecoderRescoreFix"; c.update(fix)
    return build_bbox_coder(c)


def scene(g, A=30, near=None, label=None, speed=5.0):
    """무작위 장면. near=(x, y) 면 물체 0 을 그 위치(라이다 좌표, y 전진)에 정지 물체로 둔다."""
    plan_pred = torch.zeros(1, M, NG * T * 2)
    steps = torch.rand(1, M, NG, T, 2, generator=g) * torch.tensor([0.4, speed * 0.5]) + torch.tensor([-0.2, 0.0])
    plan_pred[:] = steps.reshape(1, M, NG * T * 2)
    plan_cls = torch.randn(1, M, NG, generator=g)
    det_anchor = torch.zeros(1, A, 11)
    det_anchor[..., :2] = (torch.rand(1, A, 2, generator=g) - 0.5) * 40
    det_anchor[..., 3:6] = torch.log(torch.tensor([4.5, 1.9, 1.5]))
    yaw = torch.rand(1, A, generator=g) * 6.28
    det_anchor[..., 6], det_anchor[..., 7] = torch.sin(yaw), torch.cos(yaw)
    det_cls = torch.randn(1, A, 9, generator=g) - 1.0
    mot_pred = (torch.rand(1, A, 6, 6, 2, generator=g) - 0.5) * 2.0
    mot_cls = torch.randn(1, A, 6, generator=g)
    if near is not None:
        det_anchor[0, 0, :2] = torch.tensor(near)
        det_anchor[0, 0, 6], det_anchor[0, 0, 7] = 1.0, 0.0     # yaw π/2(y 방향)
        det_cls[0, 0] = -6.0; det_cls[0, 0, label] = 4.0
        mot_pred[0, 0] = 0.0                                     # 정지
    det = dict(classification=[det_cls], prediction=[det_anchor])
    mot = dict(classification=[mot_cls], prediction=[mot_pred])
    planning = dict(classification=[plan_cls.reshape(1, M, NG)], prediction=[plan_pred])
    return det, mot, planning


def run(dec, det, mot, planning):
    out = dec.decode(dict(), copy.deepcopy(det), copy.deepcopy(mot), copy.deepcopy(planning), dict(gt_ego_fut_cmd=torch.ones(1, 1)))
    return out[0]


def same(o1, o2):
    return all(k in o2 and torch.equal(o1[k], o2[k]) for k in o1 if torch.is_tensor(o1[k])) and set(o1) == set(o2)


# ---------------------------------------------------------------- T1
g = torch.Generator().manual_seed(20261130)
orig = make_dec(_orig=True); fix0 = make_dec()
n_eq = n_zero = 0
for i in range(300):
    near = (0.0, float(torch.rand(1, generator=g) * 6)) if i % 3 == 0 else None
    det, mot, planning = scene(g, near=near, label=int(torch.randint(0, 9, (1,), generator=g)) if near else None)
    o1, o2 = run(orig, det, mot, planning), run(fix0, det, mot, planning)
    n_eq += same(o1, o2)
    n_zero += bool(torch.all(o1["plan_speed_5hz"] == 0))
check("T1 수정 끔 = 원본(decode 출력 비트 동일)", n_eq == 300, f"{n_eq}/300")
check("T1 시험 장면에 all_col(0 궤적) 사례가 있음", n_zero >= 10, f"0 궤적 {n_zero}")
print(f"     (0 궤적 장면 {n_zero}/300)")

# ---------------------------------------------------------------- T2
g = torch.Generator().manual_seed(7)
fixa = make_dec(exclude_classes=[OTHERS])
res = {}
for lab in (0, OTHERS):
    det, mot, planning = scene(g, A=1, near=(0.0, 3.0), label=lab)
    res[lab] = (run(orig, det, mot, planning), run(fixa, det, mot, planning))
z = lambda o: bool(torch.all(o["plan_speed_5hz"] == 0))
check("T2 car 정면 정지 물체: 원본 0 궤적", z(res[0][0]))
check("T2 car 정면 정지 물체: (a) 도 0 궤적(car 는 제외 안 함)", z(res[0][1]))
check("T2 others 정면 정지 물체: 원본 0 궤적(흙더미 정지 재현)", z(res[OTHERS][0]))
check("T2 others 정면 정지 물체: (a) 는 0 궤적 아님", not z(res[OTHERS][1]))
det, mot, planning = scene(g, A=2, near=(0.0, 3.0), label=OTHERS)
det["prediction"][0][0, 1] = det["prediction"][0][0, 0].clone(); det["prediction"][0][0, 1, 1] = 2.0
det["classification"][0][0, 1] = -6.0; det["classification"][0][0, 1, 0] = 4.0; mot["prediction"][0][0, 1] = 0.0
check("T2 others + car 가 함께 정면: (a) 도 0 궤적(car 로 판정)", z(run(fixa, det, mot, planning)))

# ---------------------------------------------------------------- T3
d = make_dec(allcol_debounce=5)
seq = [1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1]
effs = []
for b in seq:
    d._hist.append(bool(b))
    effs.append(sum(d._hist) * 2 > len(d._hist) if len(d._hist) == 5 else bool(b))
exp = [bool(b) for b in seq[:4]] + [sum(seq[i - 4:i + 1]) >= 3 for i in range(4, len(seq))]
check("T3 다수결 규칙(수식 대조)", effs == exp, f"{effs} vs {exp}")
# 실제 rescore_speed 경로로: 정면 car(all_col) 와 빈 장면을 번갈아 → 원판정 1,0,1,0,... 다수결 N=5
d = make_dec(allcol_debounce=5)
g = torch.Generator().manual_seed(11)
detC, motC, planC = scene(g, A=1, near=(0.0, 3.0), label=0)
detE, motE, planE = scene(g, A=1, near=(30.0, 30.0), label=0)
outs, raws, effs = [], [], []
for t, (det, mot, pl) in enumerate([(detC, motC, planC), (detE, motE, planE)] * 5):
    o = run(d, det, mot, pl); raws.append(d.fix_last["all_col_raw"]); effs.append(d.fix_last["all_col_eff"]); outs.append(z(o))
exp = [raws[i] if i < 4 else sum(raws[i - 4:i + 1]) * 2 > 5 for i in range(len(raws))]
check("T3 rescore_speed 원판정이 교대(1,0,…)", raws == [True, False] * 5, str(raws))
check("T3 rescore_speed 다수결 판정", effs == exp, f"{effs} vs {exp}")
check("T3 0 궤적 여부 = 다수결 판정", outs == effs, f"{outs} vs {effs}")
for bad in (2, 4, 1):
    try:
        make_dec(allcol_debounce=bad); ok = False
    except ValueError:
        ok = True
    check(f"T3 allcol_debounce={bad} 거부", ok)

# ---------------------------------------------------------------- T4
g = torch.Generator().manual_seed(3)
a = make_dec(exclude_classes=[OTHERS]); b = make_dec(exclude_classes=[OTHERS], shadow_unavoidable=True)
eq = 0; seen = 0
for i in range(60):
    det, mot, planning = scene(g, near=(0.0, 1.0 if i % 2 else 3.0), label=0)
    o1, o2 = run(a, det, mot, planning), run(b, det, mot, planning)
    eq += same(o1, o2); seen += b.fix_last.get("n_overlap0", 0) > 0
check("T4 그림자 기록은 출력 불변", eq == 60, f"{eq}/60")
check("T4 자차와 겹친 물체(y=1 m) 기록됨", seen >= 30, f"{seen}")

# ---------------------------------------------------------------- T5
for name, kw in (("test_e3_nuim_fix_a", dict(exclude_classes=[OTHERS], allcol_debounce=0)),
                 ("test_e3_nuim_fix_ac", dict(exclude_classes=[OTHERS], allcol_debounce=9))):
    p = f"{ROOT}/configs/b2d/agent_fix/{name}.py"
    c = Config.fromfile(p); base = Config.fromfile(BASE_CFG)
    pdc = c.model.head.onedecoder_head.plan_decoder
    dc = build_bbox_coder(pdc.to_dict())
    ok = type(dc).__name__ == "SparsePlanDecoderRescoreFix" and dc.exclude_classes == tuple(kw["exclude_classes"]) \
        and dc.allcol_debounce == kw["allcol_debounce"] and dc.shadow_unavoidable and dc.rescore_ego_offset == 0.384
    check(f"T5 {name}: 새 디코더·인자", ok, str(pdc))
    d1 = c._cfg_dict.to_dict(); d2 = base._cfg_dict.to_dict()
    for k in ("type", "exclude_classes", "allcol_debounce", "shadow_unavoidable"):
        d1["model"]["head"]["onedecoder_head"]["plan_decoder"].pop(k, None); d2["model"]["head"]["onedecoder_head"]["plan_decoder"].pop(k, None)
    ci1, ci2 = d1.pop("custom_imports"), d2.pop("custom_imports")
    check(f"T5 {name}: 나머지 = test_e3_nuim", d1 == d2)
    check(f"T5 {name}: custom_imports = 원본 + 등록 모듈", ci1["imports"] == ci2["imports"] + ["tools.b2d_rescore_fix_register_20261130"], str(ci1))
    names = c.get("det_class_names")
    check(f"T5 {name}: 클래스 {OTHERS} = others", names is not None and names[OTHERS] == "others", str(names))

print("실패: " + (", ".join(fails) if fails else "없음"))
sys.exit(1 if fails else 0)

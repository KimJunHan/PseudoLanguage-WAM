# 수정(2026-11-24): 사용자 지시 "증류 정합 분류 비용을 교사 확률 가중으로(지도·검출)" — 새 CPU 시험(GPU 사용 없음).
#   models/distill/soft_match.py 의 SoftMatchPerceptionDistillSparseDetector 를 검사한다.
#   (1) 원-핫 동치: 교사 확률이 원-핫이면 검출·지도 정합 비용이 기존 표본기 prepare(SparseBox3DTarget.prepare·SparsePoint3DTarget.prepare)
#       와 비트까지 같다(극단 로짓 ±1e4 포함), 지도 순열 번호도 같다.
#   (2) 배경 정답 차단: 같은 자리의 교사 배경 정답(최대 확률 0.01)과 실제 정답(0.98)이 있을 때 학생 확신 질의(p≈0.99)의 짝이
#       종전 비용에서는 배경, 새 비용에서는 실제(검출·지도 각각).
#   (3) 손실 유한·기록 키: 실제 학습 config 의 학생 헤드(교사 없이)로 _distill_losses 를 무작위 출력에 돌려 손실 유한·역전파 기울기 유한,
#       기록 키 2 개 존재·[0, 1]; 교사 확률이 원-핫이면 부모 클래스(종전 정합)와 손실이 비트까지 같다.
# 사용: source /home1/irteam/data-vol1/hipad_env.sh; CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/test_softmatch_distill_cpu.py
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, ".")
import numpy as np
import torch
from mmcv import Config
from mmdet.core.bbox.builder import build_sampler
from scipy.optimize import linear_sum_assignment

CFG = "configs/nuscenes/v2_teacher/stage2/radar_distill/train_e3_nuim_rdistill_softmatch.py"
cfg = Config.fromfile(CFG)          # custom_imports → tools.softmatch_distill_register (등록 확인 겸)
from mmdet.models import DETECTORS, build_detector  # noqa: E402

SM = DETECTORS.get("SoftMatchPerceptionDistillSparseDetector")
PD = DETECTORS.get("PerceptionDistillSparseDetector")
assert SM is not None and issubclass(SM, PD), "새 클래스 등록 실패"
from projects.mmdet3d_plugin.models.common.box3d import X, Y, Z, W, L, H, SIN_YAW, COS_YAW, VX, VY  # noqa: E402,F401
from projects.mmdet3d_plugin.models.common.sync_free import gather_to_host  # noqa: E402

dec_cfg = cfg.model.head.onedecoder_head
DS = build_sampler(dec_cfg.det_sampler)
MS = build_sampler(dec_cfg.map_sampler)
fails = []


def check(name, ok, extra=""):
    print(("[OK] " if ok else "[실패] ") + name + (f" — {extra}" if extra else ""), flush=True)
    if not ok:
        fails.append(name)


def det_boxes(n, g):
    return torch.cat([torch.rand(n, 3, generator=g) * 60 - 30, torch.rand(n, 3, generator=g) * 4 + 0.3,
                      torch.rand(n, 1, generator=g) * 6.28 - 3.14, torch.randn(n, 2, generator=g)], -1)


def assign(st, sampler):
    mats = sampler.cost_mats(st, gather_to_host(st["costs"]))
    return [None if m is None else linear_sum_assignment(m) for m in mats]


# ---------------- (1) 원-핫 동치 ----------------
g = torch.Generator().manual_seed(0)
B, Q, K, C = 3, 900, 100, 10
for trial, scale in enumerate([3.0, 1e4]):
    cls = torch.randn(B, Q, C, generator=g) * scale
    reg = torch.cat([torch.rand(B, Q, 3, generator=g) * 60 - 30, torch.randn(B, Q, 3, generator=g),
                     torch.randn(B, Q, 2, generator=g), torch.randn(B, Q, 2, generator=g)], -1)
    labels = [torch.randint(0, C, (K,), generator=g) for _ in range(B)]
    boxes = [det_boxes(K, g) for _ in range(B)]
    gt = DS.pack_gt(labels, boxes, cls.device)
    st0 = DS.prepare(cls, reg, labels, boxes, gt=gt)
    oh = torch.nn.functional.one_hot(torch.cat(labels), C).float()
    st1 = SM._det_prepare_soft(DS, cls, reg, labels, gt, oh)
    a0, a1 = assign(st0, DS), assign(st1, DS)
    same_assign = all((x[0] == y[0]).all() and (x[1] == y[1]).all() for x, y in zip(a0, a1))
    check(f"검출 원-핫 비용 비트 동일(로짓 배율 {scale:g})", torch.equal(st0["costs"][0], st1["costs"][0])
          and st0["costs"][0].dtype == st1["costs"][0].dtype, f"최대 차 {(st0['costs'][0] - st1['costs'][0]).abs().max().item()}")
    check(f"검출 원-핫 정합 동일(로짓 배율 {scale:g})", same_assign)

Bm, Qm, Km = 2, 100, 50
for scale in [3.0, 1e4]:
    cls = torch.randn(Bm, Qm, 3, generator=g) * scale
    reg = torch.rand(Bm, Qm, 40, generator=g) * 30 - 15
    labels = [torch.randint(0, 3, (Km,), generator=g) for _ in range(Bm)]
    lines = torch.rand(Bm * Km, 20, 2, generator=g) * 30 - 15
    perm = torch.full((Bm * Km, 38, 20, 2), 1e5); perm[:, 0] = lines; perm[:, 1] = lines.flip(1)
    pts = [perm[b * Km:(b + 1) * Km].flatten(2, 3) for b in range(Bm)]
    gt = MS.pack_gt(labels, pts, cls.device)
    st0 = MS.prepare(cls, reg, labels, pts, gt=gt)
    oh = torch.nn.functional.one_hot(torch.cat(labels), 3).float()
    st1 = SM._map_prepare_soft(MS, cls, reg, labels, gt, oh)
    check(f"지도 원-핫 비용 비트 동일(로짓 배율 {scale:g})", torch.equal(st0["costs"][0], st1["costs"][0]),
          f"최대 차 {(st0['costs'][0] - st1['costs'][0]).abs().max().item()}")
    check(f"지도 원-핫 순열 번호 동일(로짓 배율 {scale:g})", torch.equal(st0["perm"], st1["perm"]))

# ---------------- (2) 배경 정답이 확신 질의를 가져가지 못함 ----------------
# 검출: 질의0 = 확신(차 p≈0.99) 상자 A, 질의1 = 배경(p≈0.005) 상자 A+0.3 m.
#       정답0 = 교사 배경(차 확률 0.01) 상자 A(질의0 과 같은 자리), 정답1 = 교사 실제(차 0.98) 상자 A+0.3 m.
A = det_boxes(1, g)[0]
A2 = A.clone(); A2[0] += 0.3; A2[1] += 0.3
enc = lambda b: torch.cat([b[:3], b[3:6].log(), b[6:7].sin(), b[6:7].cos(), b[7:9]])
qreg = torch.stack([enc(A), enc(A2)])[None]
qcls = torch.full((1, 2, 10), -8.0); qcls[0, 0, 0] = 4.6; qcls[0, 1, 0] = -5.3
lab = [torch.tensor([0, 0])]; bx = [torch.stack([A, A2])]
gt = DS.pack_gt(lab, bx, qcls.device)
tprob = torch.zeros(2, 10); tprob[0, 0] = 0.01; tprob[1, 0] = 0.98
for name, st, want in [("종전", DS.prepare(qcls, qreg, lab, bx, gt=gt), 0),
                       ("새 비용", SM._det_prepare_soft(DS, qcls, qreg, lab, gt, tprob), 1)]:
    c = st["costs"][0].reshape(2, 2).numpy()
    r, k = linear_sum_assignment(c)
    check(f"검출 {name}: 확신 질의의 짝 = {'배경' if want == 0 else '실제'} 정답", k[0] == want, f"비용(질의×정답) {c.round(3).tolist()}")

# 지도: 같은 구성(선, 차선 클래스)
Lp = torch.rand(1, 20, 2, generator=g) * 10
qreg = torch.cat([Lp.flatten(1), (Lp + 0.3).flatten(1)])[None]
qcls = torch.tensor([[[-8., 4.6, -8.], [-8., -5.3, -8.]]])
P2 = torch.full((2, 38, 20, 2), 1e5)
P2[0, 0] = Lp[0]; P2[0, 1] = Lp[0].flip(0); P2[1, 0] = Lp[0] + 0.3; P2[1, 1] = (Lp[0] + 0.3).flip(0)
lab2 = [torch.tensor([1, 1])]; pts2 = [P2.flatten(2, 3)]
g2 = MS.pack_gt(lab2, pts2, qcls.device)
tprob = torch.tensor([[0.0, 0.01, 0.0], [0.0, 0.98, 0.0]])
for name, st, want in [("종전", MS.prepare(qcls, qreg, lab2, pts2, gt=g2), 0),
                       ("새 비용", SM._map_prepare_soft(MS, qcls, qreg, lab2, g2, tprob), 1)]:
    c = st["costs"][0].reshape(2, 2).numpy()
    r, k = linear_sum_assignment(c)
    check(f"지도 {name}: 확신 질의의 짝 = {'배경' if want == 0 else '실제'} 정답", k[0] == want, f"비용(질의×정답) {c.round(3).tolist()}")

# ---------------- (3) 손실 유한·기록 키·원-핫이면 부모와 손실 동일 ----------------
mc = cfg.model.copy()
dl = mc.pop("distill_loss"); mc.pop("distill_teacher"); mc.type = "SparseDetector"
with torch.random.fork_rng(devices=[]):
    torch.manual_seed(0)
    base = build_detector(mc)


def make(cls_):
    m = cls_.__new__(cls_)
    m.__dict__ = base.__dict__.copy()          # 같은 헤드 공유(교사 적재 없이 손실 경로만 시험)
    d = dict(dl)
    m.d_det_topk, m.d_map_topk = d["det_topk"], d["map_topk"]
    m.d_w_det_cls, m.d_w_det_box, m.d_w_map_cls, m.d_w_map_line = d["w_det_cls"], d["w_det_box"], d["w_map_cls"], d["w_map_line"]
    m.d_gamma = d["gamma"]; m.d_map_closed_thr = list(d["map_closed_thr"]); m.d_layers = d["layers"]
    return m


dec = base.head.onedecoder_head
nd, nm = len(dec.det_reg_weights), len(dec.map_reg_weights)
NL = 6
Bt, Qd, Qmap = 2, 900, 100


def student_outs(seed):
    gg = torch.Generator().manual_seed(seed)
    det = dict(classification=[(torch.randn(Bt, Qd, 10, generator=gg) * 3).requires_grad_() for _ in range(NL)],
               prediction=[torch.cat([torch.rand(Bt, Qd, 3, generator=gg) * 60 - 30, torch.randn(Bt, Qd, nd - 3, generator=gg)],
                                     -1).requires_grad_() for _ in range(NL)])
    mp = dict(classification=[(torch.randn(Bt, Qmap, 3, generator=gg) * 3).requires_grad_() for _ in range(NL)],
              prediction=[(torch.rand(Bt, Qmap, nm, generator=gg) * 30 - 15).requires_grad_() for _ in range(NL)])
    return [det, mp]


def teacher_outs(seed, onehot):
    gg = torch.Generator().manual_seed(seed)
    dc = torch.randn(Bt, Qd, 10, generator=gg) * 3
    mcl = torch.randn(Bt, Qmap, 3, generator=gg) * 3
    if onehot:   # 로짓 ±1e4 → sigmoid 가 정확히 0·1
        dc = torch.where(torch.nn.functional.one_hot(dc.argmax(-1), 10).bool(), 1e4, -1e4)
        mcl = torch.where(torch.nn.functional.one_hot(mcl.argmax(-1), 3).bool(), 1e4, -1e4)
    dr = torch.cat([torch.rand(Bt, Qd, 3, generator=gg) * 60 - 30, torch.randn(Bt, Qd, 3, generator=gg) * 0.5,
                    torch.randn(Bt, Qd, 2, generator=gg), torch.randn(Bt, Qd, 3, generator=gg)], -1)
    return dict(det_cls=dc, det_reg=dr, det_q=torch.randn(Bt, Qd, 2, generator=gg),
                map_cls=mcl, map_reg=torch.rand(Bt, Qmap, 40, generator=gg) * 30 - 15)


sm, pd = make(SM), make(PD)
outs = student_outs(1)
L = sm._distill_losses(outs, teacher_outs(2, onehot=False))
loss = sum(v for k, v in L.items() if "loss" in k)
loss.backward()
grads = [p.grad for o in outs for k in ("classification", "prediction") for p in o[k]]
check("손실 유한(교사 확률 연속)", all(torch.isfinite(v).all() for v in L.values()), {k: round(float(v), 4) for k, v in L.items()})
check("기울기 유한", all(gr is not None and torch.isfinite(gr).all() for gr in grads))
for k in ("distill_t_det_conf_junk_frac", "distill_t_map_conf_junk_frac"):
    check(f"기록 키 {k} 존재·[0,1]", k in L and 0.0 <= float(L[k]) <= 1.0, f"{float(L[k]):.4f}" if k in L else "없음")
check("새 클래스가 이전 순전파 정합 보관을 비움", sm._sm_last is None)

# 기록 키 반응: 교사 확률 전부 < 0.1(로짓 −4), 학생 점수 전부 > 0.5(로짓 +3) → 짝지어진 확신 질의는 모두 배경 정답 = 1
oj = student_outs(5)
for o in oj:
    o["classification"] = [torch.full_like(c, 3.0) for c in o["classification"]]
tj = teacher_outs(6, onehot=False); tj["det_cls"] = torch.full_like(tj["det_cls"], -4.0); tj["map_cls"] = torch.full_like(tj["map_cls"], -4.0)
Lj = sm._distill_losses(oj, tj)
check("기록 키 반응(모두 배경 정답 → 1.0)", float(Lj["distill_t_det_conf_junk_frac"]) == 1.0 and float(Lj["distill_t_map_conf_junk_frac"]) == 1.0,
      f"{float(Lj['distill_t_det_conf_junk_frac'])}, {float(Lj['distill_t_map_conf_junk_frac'])}")

o1, o2 = student_outs(3), student_outs(3)
t = teacher_outs(4, onehot=True)
L1 = sm._distill_losses(o1, t)
L0 = pd._distill_losses(o2, t)
eq = all(torch.equal(torch.as_tensor(L0[k]), torch.as_tensor(L1[k])) for k in L0)
check("교사 확률 원-핫이면 부모(종전 정합)와 증류 손실 비트 동일", eq,
      {k: (float(L0[k]), float(L1[k])) for k in L0 if "loss" in k})

print("\n결과:", "모두 통과" if not fails else f"실패 {len(fails)}: {fails}")
sys.exit(1 if fails else 0)

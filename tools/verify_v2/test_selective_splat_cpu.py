# 수정(2026-11-10): 사용자 결정 "선택적 Gaussian splatting(가·나·다) 구현" — CPU 시험(새 파일, GPU·학습 없음).
#   사용(저장소 루트): OPENBLAS_CORETYPE=SkylakeX PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python tools/verify_v2/test_selective_splat_cpu.py
#   (0) 끔(기본값) 비트 동일: 수정 전 소스로 만든 results/diag_nusc_splat_20261110/ref_off_before.pt 와 수정 후 소스 출력이 torch.equal
#       (확산 학습·평가, 계획 후처리(상자 rescore 가 실제로 모드를 억제하는 입력 포함), 계획 손실·기울기). 기준 파일은 수정 전 소스 사본
#       (scratch 의 원본 트리)에서 tools/verify_v2/splat_ref_io.py --save 로 만들었다.
#   (1) 공용 함수: 능선 높이 = c·단면 exp(−h²/2σ²), Minkowski 1차원 정확, 충돌 핵(중심 1, 불확실성 → 낮고 넓게).
#   (2) 나: 곧은 차선 → 타원 방향 = 차선, 지도에서 멀면 α → 0(eps = z), 낮은 점수 → α 비례 감소. 경계: c = 1 이면 절대 넘지 않음·감쇠,
#       c < 1 이면 덜 감쇠, 경계 없음 → x_t 그대로(감쇠 없음). 평가 결정성.
#   (3) 가: 경로 위 물체 → 높은 비용, 낮은 확신도 → 비례해 낮음, 문턱 미달 → 0, 벌점이 충돌 모드를 내린다, 값 없으면 오류.
#   (4) 다: 손실 유한·기울기, 경로 위 물체 → 기울기 한 걸음에 충돌 손실 감소, 유효 마스크 0 → 0, 경계 위 → 경계 손실 큼,
#       방향 정렬 → ≈ 0 / 수직 → ≈ α.
import math
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import torch

_orig_load = torch.load
def _load(*a, **kw):
    kw.setdefault("weights_only", False)
    return _orig_load(*a, **kw)
torch.load = _load

import projects.mmdet3d_plugin  # noqa: F401
import tools.plan_diffusion_map_register  # noqa: F401
from projects.mmdet3d_plugin.models.common import gaussian_splat as GS
from projects.mmdet3d_plugin.models.decoder.noise_t.plan_diffusion_map import MapAlignedPlanTruncatedDiffusion
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import splat_ref_io as R  # noqa: E402

FAIL = []
REF = "results/diag_nusc_splat_20261110/ref_off_before.pt"


def check(name, ok, info=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f" — {info}" if info else ""), flush=True)
    if not ok:
        FAIL.append(name)


def test_off_bit_identical():
    print("(0) 끔(기본값) = 수정 전 소스와 비트 동일", flush=True)
    ref = torch.load(REF)
    out = R.run_all()
    check("키 집합 같음", set(ref) == set(out), str(set(ref) ^ set(out)))
    bad = [k for k in ref if k in out and not torch.equal(ref[k], out[k])]
    check(f"{len(ref)} 텐서 모두 torch.equal", not bad, str(bad))
    sup = int((ref["decodecol_0_plan_mode_probs"] < 1e-30).sum())
    check("기준 입력에서 상자 rescore 가 실제로 모드를 억제(시험이 그 경로를 지남)", sup > 0, f"억제 모드 {sup}")


def line_map(lines, M=None, P=20):
    """lines: [(class, score, p0, p1)] → map_memory (B=1)."""
    M = M or len(lines)
    pts = torch.zeros(1, M, P, 2); sc = torch.zeros(1, M, 3)
    for i, (c, s, p0, p1) in enumerate(lines):
        t = torch.linspace(0, 1, P)[:, None]
        pts[0, i] = torch.as_tensor(p0, dtype=torch.float32) * (1 - t) + torch.as_tensor(p1, dtype=torch.float32) * t
        sc[0, i, c] = s
    return {"pts": pts, "scores": sc}


def test_common():
    print("(1) 공용 splat 함수", flush=True)
    pts = torch.zeros(1, 1, 30, 2); pts[0, 0, :, 1] = torch.linspace(-30, 60, 30)   # x = 0 의 곧은 선
    x = torch.tensor([[[0.0, 10.0], [1.75, 10.0], [3.5, 10.0], [0.0, 13.3]]])
    for c in (1.0, 0.6):
        rho, J = GS.polyline_splat(x, pts, torch.tensor([[c]]), 1.75)
        exp = torch.tensor([c, c * math.exp(-0.5), c * math.exp(-2.0), c])
        check(f"곧은 선 c={c}: 능선 높이 c, 단면 exp(−h²/2σ²)", torch.allclose(rho[0, :, 0], exp, atol=2e-3),
              f"{rho[0, :, 0].tolist()}")
        ang = 0.5 * torch.atan2(2 * J[0, :, 0, 1], J[0, :, 0, 0] - J[0, :, 1, 1])
        check("구조 텐서 방향 = 선 방향(+y)", bool((ang.abs() - math.pi / 2).abs().max() < 1e-4))
    sa = GS.box_cov(4.0, 0.0001, torch.tensor(0.0)); sb = GS.box_cov(2.0, 0.0001, torch.tensor(0.0))
    sc_ = GS.minkowski_cov(sa, sb)
    check("Minkowski 1차원 정확: (a+e)²/3", abs(float(sc_[0, 0]) - 3.0 ** 2 / 3) < 1e-3, f"{float(sc_[0, 0]):.4f}")
    ego_cov = GS.box_cov(4.5, 1.9, torch.full((1, 1, 1), math.pi / 2))
    ag_cov = GS.box_cov(4.5, 1.9, torch.full((1, 1, 1, 1), math.pi / 2))
    ego = torch.zeros(1, 1, 1, 2); ag = torch.zeros(1, 1, 1, 1, 2)
    w = torch.ones(1, 1, 1, 1)
    p0 = GS.splat_collision_prob(ego, ego_cov, ag, ag_cov, w, None)
    p1 = GS.splat_collision_prob(ego, ego_cov, ag, ag_cov, w, torch.tensor([2.0]))
    far = GS.splat_collision_prob(ego, ego_cov, ag + torch.tensor([3.5, 0.0]), ag_cov, w, None)
    far_u = GS.splat_collision_prob(ego, ego_cov, ag + torch.tensor([3.5, 0.0]), ag_cov, w, torch.tensor([2.0]))
    check("충돌 핵: 같은 중심 = 1(− 수치), 불확실성 → 중심 낮아짐·옆 차로 높아짐",
          abs(float(p0) - 1) < 1e-5 and float(p1) < float(p0) and float(far_u) > float(far),
          f"P0 {float(p0):.4f} P(σ=2) {float(p1):.4f} 옆차로 {float(far):.4f}→{float(far_u):.4f}")


def nm_splat(**kw):
    d = dict(R.DIFF_KW); d.update(noise_mode="splat"); d.update(kw)
    return MapAlignedPlanTruncatedDiffusion(**d)


def test_noise():
    print("(2) 나: 지도 splat 잡음", flush=True)
    m = nm_splat()
    check("splat_sigma 기본 = search_radius/2 = 1.75 m", m.splat_sigma == 1.75)
    try:
        nm_splat(selective=False); bad = False
    except AssertionError:
        bad = True
    check("selective=False 와 함께 쓰면 오류", bad)
    th = math.radians(30.0); u = np.array([math.sin(th), math.cos(th)])
    nrm = np.array([-u[1], u[0]])
    lanes = [(1, 0.95, (sg * 1.75 * nrm - 40 * u).astype(np.float32), (sg * 1.75 * nrm + 60 * u).astype(np.float32))
             for sg in (-1.0, 1.0)]                                       # 중앙선 양쪽 1.75 m 의 두 구분선
    mp = line_map(lanes)
    K = 400
    P = torch.as_tensor(np.stack([u * s for s in np.linspace(2, 30, K)]), dtype=torch.float32)[None]   # 두 구분선 사이 중앙선 위
    z = torch.randn(1, K, 1, 2, generator=torch.Generator().manual_seed(0))
    r0 = torch.zeros(1, K, 1)                      # r = 0 → α > 0 이면 항상 정렬 타원
    eps = m._splat_eps(z, P[:, :, None], mp, r0)
    a, b, c = m._aniso_cov(torch.as_tensor(u[None], dtype=torch.float32))
    l11 = a.sqrt(); l21 = b / l11; l22 = (c - l21 ** 2).sqrt()
    exp = torch.stack([l11 * z[..., 0], l21 * z[..., 0] + l22 * z[..., 1]], -1)
    check("곧은 차선(30°) 사이: eps = chol(Σ_n(u)) z (방향 = 차선)", torch.allclose(eps, exp, atol=2e-3),
          f"최대차 {float((eps - exp).abs().max()):.2e}")
    rho, J = GS.polyline_splat(P, mp["pts"], torch.tensor([[0.95, 0.95]]), 1.75)
    alpha = GS.union_prob(rho, -1)
    check("차로 중앙 α = 1 − (1 − 0.95·e^{−1/2})² ≈ 0.81", bool((alpha[0, 20:-20] - (1 - (1 - 0.95 * math.exp(-0.5)) ** 2)).abs().max() < 0.01),
          f"{float(alpha[0, K // 2]):.4f}")
    Pfar = P + torch.tensor([20.0, 0.0])
    eps_far = m._splat_eps(z, Pfar[:, :, None], mp, torch.full((1, K, 1), 0.01))
    check("지도에서 멀면(20 m) α ≈ 0 → eps = z (r=0.01)", torch.equal(eps_far, z))
    mp_lo = line_map([(c_, 0.45, p0, p1) for c_, _, p0, p1 in lanes])
    rho_lo, _ = GS.polyline_splat(P, mp_lo["pts"], torch.tensor([[0.45, 0.45]]), 1.75)
    a_lo = GS.union_prob(rho_lo, -1)
    check("낮은 점수(0.45) → α 비례해 낮음", float(a_lo[0, K // 2]) < float(alpha[0, K // 2]) * 0.6,
          f"{float(a_lo[0, K // 2]):.3f} vs {float(alpha[0, K // 2]):.3f}")
    mp_sub = line_map([(c_, 0.35, p0, p1) for c_, _, p0, p1 in lanes])
    eps_sub = m._splat_eps(z, P[:, :, None], mp_sub, r0 + 1e-9)
    check("점수 < score_thr(0.4) → 제외(eps = z)", torch.equal(eps_sub, z))

    # 경계 감쇠
    print("    경계 감쇠", flush=True)
    N = 2000
    g = torch.Generator().manual_seed(1)
    mean = torch.zeros(1, N, 1, 2); mean[..., 1] = 10.0
    disp = torch.randn(1, N, 1, 2, generator=g) * torch.tensor([4.0, 4.0])
    x = mean + disp
    for c in (1.0, 0.6):
        bm = line_map([(2, c, (2.0, -20.0), (2.0, 40.0))])               # x = 2 의 경계(평균점은 왼쪽 2 m)
        f, att = m._soft_boundary(mean, x, bm)
        xt = mean + f[..., None] * (x - mean)
        cross = (x[..., 0] > 2.0)
        if c == 1.0:
            check("c=1: 감쇠 뒤 경계를 넘는 점 0 개", int((xt[..., 0] > 2.0).sum()) == 0,
                  f"원래 넘는 점 {int(cross.sum())}")
            f1 = f
        else:
            check("c=0.6: 넘는 점의 남는 비율이 c=1 보다 큼(선택적)", bool((f[cross] >= f1[cross] - 1e-6).all())
                  and float(f[cross].mean()) > float(f1[cross].mean()), f"평균 f {float(f[cross].mean()):.3f} vs {float(f1[cross].mean()):.3f}")
        check(f"c={c}: 경계 쪽으로 가는 변위는 감쇠(f<1), 반대쪽(x 감소)은 그대로", bool((f[cross] < 1).all())
              and bool((f[(disp[..., 0] < 0)] == 1).all()) and bool((~att[(disp[..., 0] < 0)]).all()))
    nb = line_map([(1, 0.9, (2.0, -20.0), (2.0, 40.0))])                 # 경계 클래스 없음(구분선만)
    f, att = m._soft_boundary(mean, x, nb)
    check("경계 클래스 없음 → 감쇠 없음(f = 1, att False)", bool((f == 1).all()) and not bool(att.any()))
    # 모듈 전체: 경계 없음·지도 먼 곳이면 x_t = 부모(등방 잡음, 같은 시드)
    m.eval(); m0 = MapAlignedPlanTruncatedDiffusion(**R.DIFF_KW).eval()
    an = R.make_anchor(1)
    far = line_map([(1, 0.9, (300.0, 0.0), (300.0, 50.0))])
    with torch.no_grad():
        x1, _ = m(an.clone(), map_memory=far); x0, _ = m0(an.clone(), map_memory=None)
    check("지도가 멀면(300 m) splat 출력 = 지도 없음 출력(비트 동일)", torch.equal(x1, x0))
    with torch.no_grad():
        xa, _ = m(an.clone(), map_memory=mp); xb, _ = m(an.clone(), map_memory=mp)
    check("평가 결정성(고정 시드)", torch.equal(xa, xb))
    m.train(); torch.manual_seed(0)
    xt, _ = m(an.clone().requires_grad_(True), map_memory=mp)
    check("학습 모드 유한", bool(torch.isfinite(xt).all()))


def test_rescore():
    print("(3) 가: 선택적 점유 splatting rescore", flush=True)
    dec, _ = R.build_head()
    pd = dec.plan_decoder
    T = 6
    t = torch.arange(1, T + 1).float()
    straight = torch.stack([torch.zeros(T), 2.0 * t], -1)                 # 전방 2 m/step
    left = torch.stack([-1.0 * t ** 1.3, 2.0 * t], -1)
    reg = torch.stack([straight, left])[None]                             # (1, 2, T, 2)
    cls = torch.zeros(1, 2)
    A, Km = 3, 6
    anc = torch.zeros(1, A, 11)
    anc[0, :, :2] = torch.tensor([[0.0, 8.0], [30.0, 30.0], [-30.0, 5.0]])
    anc[..., 3] = math.log(4.5); anc[..., 4] = math.log(1.9); anc[..., 7] = 1.0
    mreg = torch.zeros(1, A, Km, 12, 2)
    mcls = torch.full((1, A, Km), 0.5)

    def run(conf):
        c2, allc = pd.rescore_splat(cls.clone(), reg, mcls, mreg, anc, conf, sigma_v=0.5, penalty=1.0)
        return c2, pd._splat_last_P
    c_hi, P_hi = run(torch.tensor([[0.95, 0.9, 0.9]]))
    check("경로 위 정지 물체(c=0.95, σ_v=0.5) → 직진 모드 비용 > 0.5, 비켜 가는 모드보다 큼", float(P_hi[0, 0]) > 0.5 and float(P_hi[0, 0]) > float(P_hi[0, 1]),
          f"P = {P_hi[0].tolist()}")
    check("벌점이 충돌 모드 점수를 내림(λ log(1−P))", float(c_hi[0, 0]) < float(c_hi[0, 1]))
    # 수정(2026-11-10): 검토 — 순위 점수 = logsigmoid(logit) + λ log(1 − P_m)
    exp_sc = torch.nn.functional.logsigmoid(cls) + 1.0 * torch.log((1 - P_hi).clamp_min(1e-6))
    check("점수 = logsigmoid(logit) + λ·log(1−P) (float32)", torch.allclose(c_hi, exp_sc, atol=1e-6) and c_hi.dtype == torch.float32)
    from mmcv.utils import build_from_cfg
    from mmdet.core.bbox.builder import BBOX_CODERS
    pcfg = dict(R.build_head()[1].model.head.onedecoder_head.plan_decoder)
    try:
        build_from_cfg(dict(pcfg, rescore_mode="splat"), BBOX_CODERS); bad = False
    except ValueError:
        bad = True
    check("생성 시점: splat 인데 σ_v·λ 가 None → ValueError", bad)
    ok_box = build_from_cfg(dict(pcfg, rescore_mode="box"), BBOX_CODERS).rescore_mode == "box"
    ok_spl = build_from_cfg(dict(pcfg, rescore_mode="splat", splat_sigma_v=0.5, splat_penalty=1.0), BBOX_CODERS).rescore_mode == "splat"
    check("box(덤프 경로)·값 있는 splat 은 생성됨", ok_box and ok_spl)
    c_lo, P_lo = run(torch.tensor([[0.3, 0.9, 0.9]]))
    check("낮은 확신도(0.3) → 비용이 비례해 낮음(≈ 0.3/0.95)", abs(float(P_lo[0, 0]) / float(P_hi[0, 0]) - 0.3 / 0.95) < 0.05,
          f"{float(P_lo[0, 0]):.3f} / {float(P_hi[0, 0]):.3f}")
    c_th, P_th = run(torch.tensor([[0.1, 0.9, 0.9]]))
    check("문턱(0.15) 미달 물체 → 비용 0(멀리 있는 물체만)", float(P_th[0, 0]) < 1e-3, f"{float(P_th[0, 0]):.2e}")
    try:
        pd.rescore_splat(cls.clone(), reg, mcls, mreg, anc, torch.tensor([[0.9, 0.9, 0.9]]))
        bad = False
    except ValueError:
        bad = True
    check("splat_sigma_v·splat_penalty 없으면 오류(기본값 없음)", bad)
    # decode 경로(select 분기)
    det_output, motion_output, plan_output, data = R.make_collide_inputs()
    pd.rescore_mode, pd.splat_sigma_v, pd.splat_penalty = "splat", 0.5, 1.0
    with torch.no_grad():
        res = pd.decode(None, det_output, motion_output, plan_output, data)
    pd.rescore_mode, pd.splat_sigma_v, pd.splat_penalty = "box", None, None
    ok = all(torch.isfinite(r["plan_mode_probs"]).all() and abs(float(r["plan_mode_probs"].sum()) - 1) < 1e-5 for r in res)
    check("decode(rescore_mode=splat) 유한·확률 합 1", ok)


def test_loss():
    print("(4) 다: splat 계획 손실", flush=True)
    from mmcv import Config
    from mmdet.models import build_detector
    cfg = Config.fromfile("configs/nuscenes/v2_teacher/stage2/train_e3_nuim_frozen_percep_splat.py")
    cfg.model.pretrained = None
    torch.manual_seed(0)
    dec = build_detector(cfg.model).head.onedecoder_head
    po = R.make_plan_output(requires_grad=True)
    data = R.make_data()
    L = dec.loss_plan(None, None, None, po, data)
    keys = ["plan_loss_splat_col", "plan_loss_splat_bound", "plan_loss_splat_dir"]
    check("손실 키 3 개 + 종전 키", all(k in L for k in keys) and "plan_loss_temp_reg" in L, str(sorted(L)))
    tot = sum(L.values()); tot.backward()
    gt0 = dec._splat_gt(data, torch.device("cpu"))
    per = [dec.loss_plan_splat([c], [r], None, data, gt0)[0] for c, r in zip(po["classification"], po["prediction"])]
    batched = dec.loss_plan_splat(po["classification"], po["prediction"], None, data, gt0)
    check("층 묶음 계산 = 층별 계산(6 층, 1e-6)", all(abs(float(per[l][k]) - float(batched[l][k])) < 1e-6
          for l in range(len(per)) for k in per[l]))
    check("유한·기울기 유한", all(bool(torch.isfinite(torch.as_tensor(v)).all()) for v in L.values())
          and bool(torch.isfinite(po["prediction"][-1].grad).all()), {k: round(float(L[k]), 5) for k in keys}.__repr__())
    # 기하 시험: 감독 모드 궤적 P 를 직접 만들어 loss_plan_splat 에 넣는다
    T = 6
    B = 1
    P = torch.stack([torch.zeros(T), 2.0 * torch.arange(1, T + 1).float()], -1)[None]   # 전방 직진

    def call(Pt, data):
        reg_delta = torch.diff(torch.cat([torch.zeros(1, 1, 2), Pt], 1), dim=1)
        # 감독 모드 하나만 있는 출력(명령 0 그룹 모드 0 = 정답 모드) — 다른 모드는 멀리
        N = 3 * 16
        r = torch.full((1, N, T, 2), 50.0); r[0, 0] = reg_delta[0]
        d = dict(data); d["gt_ego_fut_cmd"] = torch.tensor([[1.0, 0, 0]])
        d["gt_ego_fut_trajs_2hz"] = reg_delta.detach().clone(); d["gt_ego_fut_masks_2hz"] = torch.ones(1, T)
        gt = dec._splat_gt(d, Pt.device)
        return dec.loss_plan_splat([torch.zeros(1, N, 1)], [r.reshape(1, N, T * 2)], (torch.zeros(1, 1, dtype=torch.long),
                                   torch.ones(1, 1, dtype=torch.bool)), d, gt)[0]

    def mk(agent_xy=None, valid=1.0, bounds=(), divs=()):
        d = {"gt_bboxes_3d": [], "gt_agent_fut_trajs": [], "gt_agent_fut_masks": [], "gt_map_pts": [], "gt_map_labels": []}
        if agent_xy is None:
            d["gt_bboxes_3d"].append(torch.zeros(0, 9)); d["gt_agent_fut_trajs"].append(torch.zeros(0, 12, 2))
            d["gt_agent_fut_masks"].append(torch.zeros(0, 12))
        else:
            bx = torch.zeros(1, 9); bx[0, :2] = torch.tensor(agent_xy); bx[0, 3] = 4.5; bx[0, 4] = 1.9; bx[0, 6] = math.pi / 2
            d["gt_bboxes_3d"].append(bx); d["gt_agent_fut_trajs"].append(torch.zeros(1, 12, 2))
            d["gt_agent_fut_masks"].append(torch.full((1, 12), valid))
        lines = [(2, p0, p1) for p0, p1 in bounds] + [(1, p0, p1) for p0, p1 in divs]
        pts = torch.zeros(len(lines), 38, 20, 2)
        for i, (_, p0, p1) in enumerate(lines):
            tt = torch.linspace(0, 1, 20)[:, None]
            pts[i, :] = (torch.tensor(p0) * (1 - tt) + torch.tensor(p1) * tt)
        d["gt_map_pts"].append(pts); d["gt_map_labels"].append(torch.tensor([c for c, _, _ in lines], dtype=torch.long))
        return d

    d_ag = mk(agent_xy=(0.0, 6.0))
    Pv = P.clone().requires_grad_(True)
    o = call(Pv, d_ag)
    o["plan_loss_splat_col"].backward()
    with torch.no_grad():
        o2 = call(Pv - 0.5 * Pv.grad / Pv.grad.norm().clamp_min(1e-12), d_ag)
    check("경로 위 정지 물체 → 충돌 손실 큼, 기울기 한 걸음에 감소",
          float(o["plan_loss_splat_col"]) > 0.1 and float(o2["plan_loss_splat_col"]) < float(o["plan_loss_splat_col"]),
          f"{float(o['plan_loss_splat_col']):.4f} → {float(o2['plan_loss_splat_col']):.4f}")
    o0 = call(P, mk(agent_xy=(0.0, 6.0), valid=0.0))
    check("정답 유효 마스크 0 → 충돌 손실 0(선택적)", float(o0["plan_loss_splat_col"]) == 0.0)
    ob_on = call(P, mk(bounds=[((0.0, -10.0), (0.0, 40.0))]))
    ob_off = call(P, mk(bounds=[((6.0, -10.0), (6.0, 40.0))]))
    check("경계선 위를 달림 → 경계 손실 ≈ 1, 6 m 옆 → ≈ 0",
          float(ob_on["plan_loss_splat_bound"]) > 0.9 and float(ob_off["plan_loss_splat_bound"]) < 0.01,
          f"{float(ob_on['plan_loss_splat_bound']):.3f} / {float(ob_off['plan_loss_splat_bound']):.2e}")
    divs = [((-1.75, -10.0), (-1.75, 40.0)), ((1.75, -10.0), (1.75, 40.0))]
    # 수정(2026-11-10): 검토 — 짧은 step(정지 뒤 출발) 시점은 방향 손실에서 빠지고 기울기가 유계
    Pstop = torch.stack([torch.tensor([0.3, 0.3, 0.301, 0.302, 0.302, 0.303]), torch.tensor([0.0, 0.0, 2.0, 4.0, 6.0, 8.0])], -1)[None]
    Pstop = Pstop.clone().requires_grad_(True)
    o_st = call(Pstop, mk(divs=divs))
    o_st["plan_loss_splat_dir"].backward()
    check("짧은 step 시점 제외: 방향 손실·기울기 유한·유계(|∇| < 10)", bool(torch.isfinite(Pstop.grad).all())
          and float(Pstop.grad.abs().max()) < 10.0, f"|∇|max {float(Pstop.grad.abs().max()):.3e}")
    od_al = call(P, mk(divs=divs))
    Pperp = torch.stack([2.0 * torch.arange(1, T + 1).float(), torch.full((T,), 5.0)], -1)[None]
    od_pp = call(Pperp, mk(divs=[((x, -10.0), (x, 40.0)) for x in np.arange(-2, 14, 3.5)]))
    check("구분선과 같은 방향 → 방향 손실 ≈ 0, 수직 → ≈ 0.5·α 수준",
          float(od_al["plan_loss_splat_dir"]) < 1e-3 and float(od_pp["plan_loss_splat_dir"]) > 0.2,
          f"{float(od_al['plan_loss_splat_dir']):.2e} / {float(od_pp['plan_loss_splat_dir']):.3f}")


if __name__ == "__main__":
    torch.set_num_threads(8)
    test_off_bit_identical()
    test_common()
    test_noise()
    test_rescore()
    test_loss()
    print(f"\n결과: 실패 {len(FAIL)}" + (f" {FAIL}" if FAIL else " — 모두 통과"))
    sys.exit(1 if FAIL else 0)

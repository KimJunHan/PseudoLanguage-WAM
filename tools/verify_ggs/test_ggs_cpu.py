# 신규(2026-12-01): GGS 교사 Gaussian 특징 장 CPU 시험(docs/ggs_planner_design_20261201.md §6). GPU 안 씀.
#   사용: source /home1/irteam/data-vol1/hipad_env.sh; CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/verify_ggs/test_ggs_cpu.py [--skip-build] [--skip-toy]
#   1 래스터화 미분 가능(gradcheck float64: 점·평균·공분산·불투명도·특징)·알파 합성 식(가림·투과율)·정렬 불변
#   2 EWA 투영: 평균 = 투영 행렬, 공분산 = 몬테카를로 투영 공분산(작은 Σ)
#   3 교사 기하 → Gaussian: 좌표·미래 매듭·정지/미상 처리·지도 좌우 부호·PSD·거리 비례 σ·보정 로짓 구간
#   4 꺼짐 스위치: ggs_enable=False → 부모와 state_dict 키·모양 동일 / 켜짐 + 게이트 0 → forward·sample·loss 비트 동일
#   5 JVP 가 렌더를 지남: torch.func.jvp = 중앙 유한 차분(float64), 렌더 항이 z 에 실제로 의존
#   6 교사 출처: off → 렌더 0·교사 기하와 무관 / real 은 교사 기하에 의존 / 섞기 로더(real·donor·고정점·누락·검사 기록)
#   7 카메라 렌더·재구성 손실: 모양·유한·기울기가 특징 장으로 흐름
#   8 (--skip-toy 없으면) toy: 정답이 교사 물체 위치에 달린 문제에서 real 교사 조건이 섞인 교사보다 1 스텝 오차가 작다(배관 확인용, 판정 아님)
#   9 (--skip-build 없으면) NAVSIM MeanFlow 평가 config 로 검출기 빌드: 꺼짐 = mf 모델 state_dict 키 동일, 켜짐 = plan_meanflow.ggs_* 만 추가
import json
import math
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import tools.ggs_teacher_register  # noqa: F401,E402
from projects.mmdet3d_plugin.models.decoder.noise_t import ggs_teacher as G  # noqa: E402
from projects.mmdet3d_plugin.models.decoder.noise_t.plan_meanflow import PlanMeanFlowHead  # noqa: E402
from projects.mmdet3d_plugin.models.decoder.noise_t.ggs_loading import LoadTeacherGeomNavsim  # noqa: E402

FAIL = []
torch.set_num_threads(min(8, os.cpu_count() or 1))


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAIL.append(name)


# 시험용 보정값(형식 검사용 합성값 — 실제 값은 navtrain 보정 스크립트가 만든다)
CALIB = dict(sig_r=[0.5, 0.05], sig_t=[0.3, 0.02], sig_fut=0.5, z_center=[0.8, 0.9, 0.7, 0.3, 0.5, 0.6, 0.5],
             height=[1.6, 1.8, 1.4, 0.6, 1.0, 1.2, 1.0], range_edges=[0.0, 10.0, 20.0, 30.0, 1000.0],
             obj_logit0=np.log(np.full((7, 4), 0.3) / 0.7).tolist(), map_sig_lat=[0.5, 0.7], map_sig_long=3.0, map_logit0=[0.0, 0.0])


def rand_teacher(B, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    obj = torch.full((B, 8, 16), float("nan"), dtype=dtype)
    obj[..., 0] = (torch.rand(B, 8, generator=g) > 0.3).to(dtype)
    obj[..., 1] = torch.randint(0, 7, (B, 8), generator=g).to(dtype)
    obj[..., 2] = torch.rand(B, 8, generator=g, dtype=dtype) * 40 - 5
    obj[..., 3] = torch.rand(B, 8, generator=g, dtype=dtype) * 20 - 10
    obj[..., 4] = 1 + 4 * torch.rand(B, 8, generator=g, dtype=dtype)
    obj[..., 5] = 0.5 + 1.5 * torch.rand(B, 8, generator=g, dtype=dtype)
    hd = torch.rand(B, 8, generator=g, dtype=dtype) * 6.28 - 3.14
    obj[..., 6] = torch.where(torch.rand(B, 8, generator=g) > 0.2, hd, torch.full_like(hd, float("nan")))
    mot = torch.randint(0, 3, (B, 8), generator=g).to(dtype)
    obj[..., 7] = mot
    obj[..., 8] = 5 * torch.rand(B, 8, generator=g, dtype=dtype)
    for j in range(3):
        f = torch.randn(B, 8, 2, generator=g, dtype=dtype) * (j + 1) * 2
        f = torch.where((mot == 1)[..., None], f, torch.zeros_like(f) if j < 3 else f)
        f = torch.where((mot == 2)[..., None], torch.full_like(f, float("nan")), f)
        obj[..., 9 + 2 * j:11 + 2 * j] = f
    obj[..., 15] = torch.randint(0, 5, (B, 8), generator=g).to(dtype)
    mp = torch.full((B, 17), float("nan"), dtype=dtype)
    mp[:, 0] = 1.0
    lat = 1 + 5 * torch.rand(B, 12, generator=g, dtype=dtype)
    lat = torch.where(torch.rand(B, 12, generator=g) > 0.3, lat, torch.full_like(lat, float("nan")))
    mp[:, 4:16] = lat
    return obj, mp


# ---------------------------------------------------------------- 1 래스터화
def test_render():
    torch.manual_seed(0)
    G_, P, K, C = 2, 5, 4, 3
    pts = torch.randn(G_, P, 2, dtype=torch.float64, requires_grad=True)
    mean = torch.randn(G_, K, 2, dtype=torch.float64, requires_grad=True)
    Lr = (torch.randn(G_, K, 2, 2, dtype=torch.float64) * 0.3 + torch.eye(2, dtype=torch.float64)).requires_grad_(True)
    op = torch.rand(G_, K, dtype=torch.float64).mul(0.8).requires_grad_(True)
    ft = torch.randn(G_, K, C, dtype=torch.float64, requires_grad=True)
    order = torch.rand(G_, K, dtype=torch.float64)
    valid = torch.tensor([[True, True, False, True], [True, True, True, True]])

    def f(pts, mean, Lr, op, ft):
        cov = Lr @ Lr.transpose(-1, -2) + 0.1 * torch.eye(2, dtype=torch.float64)
        o, A = G.render_alpha(pts, mean, cov, op, ft, order, valid)
        return o, A
    ok = torch.autograd.gradcheck(f, (pts, mean, Lr, op, ft), eps=1e-6, atol=1e-6)
    check("1a 래스터화 gradcheck(점·평균·공분산·불투명도·특징, float64)", ok)
    # 식: 한 점에 Gaussian 둘, 앞(order 작음) 이 뒤를 가린다
    p = torch.zeros(1, 1, 2, dtype=torch.float64)
    m = torch.zeros(1, 2, 2, dtype=torch.float64)
    cv = torch.eye(2, dtype=torch.float64)[None, None].expand(1, 2, 2, 2)
    a = torch.tensor([[0.6, 0.5]], dtype=torch.float64)
    fe = torch.tensor([[[1.0], [10.0]]], dtype=torch.float64)
    o, A = G.render_alpha(p, m, cv, a, fe, torch.tensor([[0.0, 1.0]], dtype=torch.float64), torch.ones(1, 2, dtype=torch.bool))
    exp_o = 0.6 * 1.0 + (1 - 0.6) * 0.5 * 10.0
    check("1b 알파 합성 식 F = f1 w1 + (1 − w1) w2 f2, A = 1 − (1 − w1)(1 − w2)", abs(o.item() - exp_o) < 1e-12
          and abs(A.item() - (1 - 0.4 * 0.5)) < 1e-12, f"{o.item():.6f} vs {exp_o:.6f}")
    o2, _ = G.render_alpha(p, m, cv, a.flip(-1), fe.flip(1), torch.tensor([[1.0, 0.0]], dtype=torch.float64), torch.ones(1, 2, dtype=torch.bool))
    check("1c 입력 순서와 무관(정렬 키만 따름)", torch.allclose(o, o2, atol=0, rtol=0))
    o3, A3 = G.render_alpha(p, m, cv, a, fe, torch.tensor([[0.0, 1.0]], dtype=torch.float64), torch.zeros(1, 2, dtype=torch.bool))
    check("1d 무효 Gaussian 만 있으면 렌더 0·A 0", float(o3.abs().max()) == 0.0 and float(A3.abs().max()) == 0.0)
    far = G.render_alpha(torch.full((1, 1, 2), 100.0, dtype=torch.float64), m, cv, a, fe, torch.tensor([[0.0, 1.0]], dtype=torch.float64),
                         torch.ones(1, 2, dtype=torch.bool))[1]
    check("1e 먼 점은 A ≈ 0", float(far) < 1e-12)


# ---------------------------------------------------------------- 2 EWA
def test_ewa():
    torch.manual_seed(1)
    Kc = torch.tensor([[800.0, 0, 320], [0, 800.0, 180], [0, 0, 1]], dtype=torch.float64)
    # ego(x 전방, y 왼쪽, z 위) → 카메라(x 오른쪽, y 아래, z 전방)
    Rc = torch.tensor([[0, -1.0, 0], [0, 0, -1.0], [1.0, 0, 0]], dtype=torch.float64)
    t = torch.tensor([0.0, 1.5, -1.0], dtype=torch.float64)
    P = torch.eye(4, dtype=torch.float64)
    P[:3, :3] = Kc @ Rc; P[:3, 3] = Kc @ t
    mean3 = torch.tensor([[[15.0, 2.0, 0.5]]], dtype=torch.float64)
    A_ = torch.randn(3, 3, dtype=torch.float64) * 0.05
    cov3 = (A_ @ A_.T + 0.01 * torch.eye(3, dtype=torch.float64))[None, None]
    uv, cov2, w, front = G.ewa_project(mean3, cov3, P[None, None], eps_px=0.0)
    h = P @ torch.cat([mean3[0, 0], torch.ones(1, dtype=torch.float64)])
    check("2a EWA 평균 = 투영 행렬 사영", torch.allclose(uv[0, 0, 0], h[:2] / h[2]) and bool(front.all()))
    S = torch.distributions.MultivariateNormal(mean3[0, 0], cov3[0, 0]).sample((200000,))
    hs = torch.cat([S, torch.ones(len(S), 1, dtype=torch.float64)], 1) @ P.T
    uvs = hs[:, :2] / hs[:, 2:3]
    emp = torch.cov(uvs.T)
    rel = ((emp - cov2[0, 0, 0]).norm() / emp.norm()).item()
    check("2b EWA 공분산 = 몬테카를로 사영 공분산(1 차 근사, 상대 < 3 %)", rel < 0.03, f"상대 {rel:.4f}")
    behind = torch.tensor([[[-5.0, 0.0, 0.5]]], dtype=torch.float64)
    check("2c 카메라 뒤 Gaussian 은 front = False", not bool(G.ewa_project(behind, cov3, P[None, None])[3].any()))


# ---------------------------------------------------------------- 3 교사 기하
def test_teacher_geom():
    obj = torch.full((1, 8, 16), float("nan"), dtype=torch.float64)
    obj[0, :, 0] = 0
    # 물체 0: 이동, 미래 모두 있음 / 물체 1: 정지, 미래 nan / 물체 2: 미상 운동, 2 s 만 있음
    obj[0, 0] = torch.tensor([1, 0, 10, 2, 4.5, 1.9, 0.0, 1, 5, 5, 0, 10, 0, 15, 0, 3], dtype=torch.float64)
    obj[0, 1] = torch.tensor([1, 1, 20, -3, 0.6, 0.6, float("nan"), 0, 0, float("nan"), float("nan"), float("nan"), float("nan"),
                              float("nan"), float("nan"), 4], dtype=torch.float64)
    obj[0, 2] = torch.tensor([1, 0, 5, 5, 4, 2, 1.57, 2, float("nan"), float("nan"), float("nan"), 1, 1, float("nan"), float("nan"), 1],
                             dtype=torch.float64)
    mp = torch.full((1, 17), float("nan"), dtype=torch.float64); mp[0, 0] = 1
    mp[0, 4:8] = torch.tensor([1.5, 1.8, 5.0, 6.0], dtype=torch.float64)
    gs = G.teacher_gaussians(obj, mp, CALIB)
    k = gs["obj_knots"][0]
    check("3a 이동 물체 매듭 = 현재 + 누적 변위(0/1/2/3 s)", torch.allclose(k[0], torch.tensor([[10, 2], [15, 2], [20, 2], [25, 2]], dtype=k.dtype)))
    check("3b 정지 물체·미래 nan → 현재 위치 유지", torch.allclose(k[1], torch.tensor([[20.0, -3.0]] * 4, dtype=k.dtype)))
    check("3c 미상 운동 → 알려진 2 s 만 쓰고 나머지는 직전 위치 유지", torch.allclose(k[2], torch.tensor([[5, 5], [5, 5], [6, 6], [6, 6]], dtype=k.dtype)))
    cov = gs["obj_cov3"][0]
    ev = torch.linalg.eigvalsh(cov[:3])
    check("3d 공분산 PSD(양정치)", bool((ev > 0).all()))
    # 물체 0(방위 0, r≈10.2): 반경 σ_r² + 상자 L²/12 가 x 방향
    r0 = math.hypot(10, 2)
    u = torch.tensor([10, 2], dtype=torch.float64) / r0
    var_r = (u @ cov[0, :2, :2] @ u).item()
    exp_r = (0.5 + 0.05 * r0) ** 2 + (u[0] ** 2 * 4.5 ** 2 / 12 + u[1] ** 2 * 1.9 ** 2 / 12).item()
    check("3e 반경 방향 분산 = σ_r(r)² + 상자 항", abs(var_r - exp_r) < 1e-9, f"{var_r:.4f} vs {exp_r:.4f}")
    u1 = torch.tensor([20.0, -3.0], dtype=torch.float64); r1 = u1.norm(); u1 = u1 / r1; v1 = torch.stack([-u1[1], u1[0]])
    err1 = (0.5 + 0.05 * r1) ** 2 * torch.outer(u1, u1) + (0.3 + 0.02 * r1) ** 2 * torch.outer(v1, v1)
    check("3f 방위 미상 → 상자 항 등방(max(L,W)²/12 · I)", torch.allclose(cov[1, :2, :2] - err1, torch.eye(2, dtype=torch.float64) * 0.6 ** 2 / 12))
    check("3g 보정 로짓 구간(10–20 m 구간 = 열 1)", abs(gs["obj_logit0"][0, 0].item() - CALIB["obj_logit0"][0][1]) < 1e-12)
    mm = gs["map_mean3"][0]
    check("3h 지도: 0 m 단면 div_l → +y, div_r → −y, bnd 같은 규칙", torch.allclose(mm[:4, 1], torch.tensor([1.5, -1.8, 5.0, -6.0], dtype=mm.dtype))
          and bool(gs["map_valid"][0, :4].all()) and not bool(gs["map_valid"][0, 4:].any()))
    check("3i 무효 물체는 valid False", not bool(gs["obj_valid"][0, 3:].any()))
    tau = torch.tensor([0.5, 3.5], dtype=torch.float64)
    im = G.interp_obj_means(gs["obj_knots"], tau)[0, 0]
    check("3j 시각 보간(0.5 s)·외삽(3.5 s, 2→3 s 기울기)", torch.allclose(im, torch.tensor([[12.5, 2], [27.5, 2]], dtype=im.dtype)))
    try:
        G.validate_calib(dict(CALIB, obj_logit0=[[0.0]]))
        check("3k 잘못된 보정 dict 는 예외", False)
    except ValueError:
        check("3k 잘못된 보정 dict 는 예외", True)


# ---------------------------------------------------------------- 공통: 머리 만들기
def make_heads(seed=0, dims=32, dtype=torch.float64, **kw):
    torch.manual_seed(seed)
    par = PlanMeanFlowHead(embed_dims=dims, ego_fut_ts=8, hidden_dims=dims, num_blocks=2)
    torch.manual_seed(seed)
    gg = G.PlanMeanFlowHeadGGS(embed_dims=dims, ego_fut_ts=8, hidden_dims=dims, num_blocks=2, calib=CALIB, feat_dims=16,
                               teacher_dims=24, img_dims=20, **kw)
    with torch.no_grad():
        for p in par.parameters():
            p.add_(0.1 * torch.randn_like(p))
    sd = par.state_dict()
    miss = gg.load_state_dict(sd, strict=False)
    return par.to(dtype), gg.to(dtype), miss


def make_ctx(gg, B, seed=0, dtype=torch.float64, obj=None, mp=None):
    if obj is None:
        obj, mp = rand_teacher(B, seed, dtype)
    g = torch.Generator().manual_seed(seed + 7)
    ot = torch.randn(B, 8, 24, generator=g, dtype=dtype); mt = torch.randn(B, 12, 24, generator=g, dtype=dtype)
    oi = torch.randn(B, 8, 20, generator=g, dtype=dtype); mi = torch.randn(B, 12, 20, generator=g, dtype=dtype)
    gs, fld, ctx = gg.build_context(obj, mp, ot, mt, oi, mi)
    return gs, fld, ctx


# ---------------------------------------------------------------- 4 꺼짐 스위치
def test_off_switch():
    torch.manual_seed(0)
    par = PlanMeanFlowHead(embed_dims=32, ego_fut_ts=8, hidden_dims=32, num_blocks=2)
    torch.manual_seed(0)
    off = G.PlanMeanFlowHeadGGS(embed_dims=32, ego_fut_ts=8, hidden_dims=32, num_blocks=2, ggs_enable=False)
    sp, so = par.state_dict(), off.state_dict()
    check("4a ggs_enable=False: state_dict 키·모양·값 = 부모", list(sp) == list(so) and all(torch.equal(sp[k], so[k]) for k in sp))
    par, gg, miss = make_heads()
    check("4b 켜짐: 부모 가중치 적재 시 빠진 키 = ggs_* 뿐", all(k.startswith("ggs_") for k in miss.missing_keys) and not miss.unexpected_keys,
          f"빠짐 {len(miss.missing_keys)}")
    B, M = 3, 4
    R = B * M
    gs, fld, ctx = make_ctx(gg, B)
    gctx = dict(ctx=ctx, row2s=torch.arange(B).repeat_interleave(M))
    g = torch.Generator().manual_seed(3)
    z = torch.randn(R, 16, generator=g, dtype=torch.float64); h = torch.randn(R, 32, generator=g, dtype=torch.float64)
    y = torch.randn(R, 16, generator=g, dtype=torch.float64)
    t = torch.rand(R, generator=g, dtype=torch.float64); r = t * torch.rand(R, generator=g, dtype=torch.float64)
    with torch.no_grad():
        a, b = par(z, r, t, h, y), gg(z, r, t, h, y, gctx)
        sa, sb = par.sample(z, h, y), gg.sample(z, h, y, gctx)
    check("4c 게이트 0: forward 비트 동일", torch.equal(a, b))
    check("4d 게이트 0: 1 스텝 표본 비트 동일", torch.equal(sa, sb))
    x = torch.randn(R, 16, generator=g, dtype=torch.float64); e = torch.randn(R, 16, generator=g, dtype=torch.float64)
    valid = torch.ones(R, 16, dtype=torch.float64)
    la, _ = par.meanflow_loss(x, e, h, y, valid, t=t, r=r)
    lb, _ = gg.meanflow_loss(x, e, h, y, valid, t=t, r=r, gctx=gctx)
    check("4e 게이트 0: MeanFlow 손실 비트 동일(JVP 포함)", torch.equal(la, lb), f"{la.item():.6e} vs {lb.item():.6e}")
    try:
        gg(z, r, t, h, y, None)
        check("4f 켜짐인데 문맥 없으면 예외(조용히 부모 경로로 가지 않음)", False)
    except RuntimeError:
        check("4f 켜짐인데 문맥 없으면 예외(조용히 부모 경로로 가지 않음)", True)


# ---------------------------------------------------------------- 5 JVP
def test_jvp():
    par, gg, _ = make_heads(seed=1)
    with torch.no_grad():
        gg.ggs_cond.gate.normal_(0, 0.5)
        gg.ggs_field.op_delta.weight.normal_(0, 0.1)
    B, M = 2, 3
    R = B * M
    gs, fld, ctx = make_ctx(gg, B, seed=2)
    gctx = dict(ctx={k: (v.detach() if torch.is_tensor(v) else v) for k, v in ctx.items()}, row2s=torch.arange(B).repeat_interleave(M))
    g = torch.Generator().manual_seed(4)
    # 경유점이 교사 Gaussian 근처를 지나도록 정규화 공간에서 작은 값
    z = 0.3 * torch.randn(R, 16, generator=g, dtype=torch.float64); h = torch.randn(R, 32, generator=g, dtype=torch.float64)
    y = torch.randn(R, 16, generator=g, dtype=torch.float64)
    t = torch.rand(R, generator=g, dtype=torch.float64) * 0.8 + 0.1; r = t * 0.5
    v = torch.randn(R, 16, generator=g, dtype=torch.float64)
    jv = gg.dudt_jvp(z, r, t, h, y, v, gctx)
    eps = 1e-6
    with torch.no_grad():
        fd = (gg(z + eps * v, r, t + eps, h, y, gctx) - gg(z - eps * v, r, t - eps, h, y, gctx)) / (2 * eps)
    err = (jv - fd).abs().max().item()
    check("5a JVP(렌더 포함) = 중앙 유한 차분(float64)", err < 1e-7, f"최대차 {err:.2e}")
    with torch.no_grad():
        dz = (gg.ggs_cond(gg._denorm(z + 1e-3 * v), gctx["ctx"], gctx["row2s"]) - gg.ggs_cond(gg._denorm(z), gctx["ctx"], gctx["row2s"])).abs().max().item()
    check("5b 렌더 조건이 z 에 실제로 의존(∂/∂z ≠ 0)", dz > 0, f"{dz:.2e}")
    # 손실 기울기가 특징 장(교사 토큰 사영·불투명도)으로 흐름
    gs2, fld2, ctx2 = make_ctx(gg, B, seed=2)
    gctx2 = dict(ctx=ctx2, row2s=torch.arange(B).repeat_interleave(M))
    x = torch.randn(R, 16, generator=g, dtype=torch.float64); e = torch.randn(R, 16, generator=g, dtype=torch.float64)
    loss, _ = gg.meanflow_loss(x, e, h, y, torch.ones(R, 16, dtype=torch.float64), t=t, r=r, gctx=gctx2)
    loss.backward()
    gnorm = lambda m: sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)  # noqa: E731
    check("5c 손실 기울기가 교사 토큰 사영·불투명도·게이트로 흐름",
          gnorm(gg.ggs_field.tok_proj) > 0 and gg.ggs_field.op_delta.weight.grad.abs().sum() > 0 and gg.ggs_cond.gate.grad.abs().sum() > 0)


# ---------------------------------------------------------------- 6 교사 출처
def test_sources():
    _, gr, _ = make_heads(seed=2)
    _, go, _ = make_heads(seed=2, teacher_source="off")
    go.load_state_dict(gr.state_dict())
    with torch.no_grad():
        gr.ggs_cond.gate.normal_(0, 0.5); go.ggs_cond.gate.copy_(gr.ggs_cond.gate)
    B = 2
    o1, m1 = rand_teacher(B, 10); o2, m2 = rand_teacher(B, 11)
    traj = torch.stack([torch.linspace(2, 30, 8), torch.zeros(8)], -1).to(torch.float64)[None].expand(B, -1, -1).contiguous()
    row = torch.arange(B)
    outs = {}
    for name, head in (("real", gr), ("off", go)):
        for tag, (o, m) in (("a", (o1, m1)), ("b", (o2, m2))):
            _, _, ctx = make_ctx(head, B, seed=0, obj=o, mp=m)
            with torch.no_grad():
                outs[name + tag] = (head.ggs_cond.render_rows(traj, ctx, row), head.ggs_cond(traj, ctx, row))
    check("6a off: 렌더 특징·불투명도 모두 0", float(outs["offa"][0].abs().max()) == 0.0)
    check("6b off: 조건이 교사 기하와 무관(두 교사에서 비트 동일)", torch.equal(outs["offa"][1], outs["offb"][1]))
    check("6c real: 조건이 교사 기하에 의존(두 교사에서 다름)", not torch.equal(outs["reala"][1], outs["realb"][1]))
    A = outs["reala"][0][..., -1]  # (B,T,P)
    check("6d real: 렌더 불투명도 ∈ [0, 1)", float(A.min()) >= 0.0 and float(A.max()) < 1.0, f"최대 {float(A.max()):.3f}")
    # 로더
    with tempfile.TemporaryDirectory() as d:
        toks = np.array(["t0", "t1", "t2"])
        obj = np.random.default_rng(0).normal(size=(3, 8, 16)).astype(np.float32)
        mp = np.random.default_rng(1).normal(size=(3, 17)).astype(np.float32)
        f = os.path.join(d, "geom.npz"); np.savez(f, tokens=toks, obj=obj, mp=mp)
        dm = os.path.join(d, "donor.json"); json.dump(dict(donor={"t0": "t1", "t1": "t2", "t2": "t0"}, checks=dict(ok=True)), open(dm, "w"))
        bad = os.path.join(d, "bad.json"); json.dump(dict(donor={"t0": "t0"}, checks=dict(ok=False)), open(bad, "w"))
        fx = os.path.join(d, "fix.json"); json.dump(dict(donor={"t0": "t0"}, checks=dict(ok=True)), open(fx, "w"))
        lr = LoadTeacherGeomNavsim(f, "real"); ld = LoadTeacherGeomNavsim(f, "donor", dm)
        a, b = lr(dict(token="t0")), ld(dict(token="t0"))
        check("6e 로더 real = 자기 token 기하", np.array_equal(a["teacher_geom_obj"], obj[0]) and np.array_equal(a["teacher_geom_map"], mp[0]))
        check("6f 로더 donor = 공여 token 기하(자기와 다름)", np.array_equal(b["teacher_geom_obj"], obj[1]) and b["teacher_geom_src"] == "t1")
        errs = 0
        for fn in (lambda: LoadTeacherGeomNavsim(f, "donor", bad), lambda: LoadTeacherGeomNavsim(f, "donor", fx)(dict(token="t0")),
                   lambda: lr(dict(token="zz")), lambda: LoadTeacherGeomNavsim(f, "donor", None)):
            try:
                fn()
            except (ValueError, RuntimeError, KeyError):
                errs += 1
        check("6g 로더 예외: 검사 기록 없음·고정점·누락 token·donor 표 없음(건너뛰지 않음)", errs == 4, f"{errs}/4")


# ---------------------------------------------------------------- 7 카메라 렌더·재구성 손실
def test_camera():
    _, gg, _ = make_heads(seed=3, dtype=torch.float32)
    gg = gg.float()
    B, N = 2, 3
    gs, fld, ctx = make_ctx(gg, B, seed=5, dtype=torch.float32)
    Kc = torch.tensor([[400.0, 0, 256], [0, 400.0, 128], [0, 0, 1]])
    P = torch.zeros(B, N, 4, 4)
    for n, yaw in enumerate([0.9, 0.0, -0.9]):     # 왼앞·앞·오른앞
        c, s = math.cos(yaw), math.sin(yaw)
        Rz = torch.tensor([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
        Rc = torch.tensor([[0, -1.0, 0], [0, 0, -1.0], [1.0, 0, 0]]) @ Rz
        P[:, n, :3, :3] = Kc @ Rc; P[:, n, :3, 3] = Kc @ torch.tensor([0.0, 1.5, 0.0]); P[:, n, 3, 3] = 1
    tgt = torch.randn(B, N, 20, 256 // 16, 512 // 16)
    loss = gg.rec_loss(gs, fld, P, (512, 256), tgt)
    loss.backward()
    Fr, A = G.camera_render(torch.cat([torch.cat([gs["obj_knots"][:, :, 0], gs["obj_z"][..., None]], -1), gs["map_mean3"]], 1),
                            torch.cat([gs["obj_cov3"], gs["map_cov3"]], 1), torch.cat([fld["obj_op"], fld["map_op"]], 1),
                            torch.cat([fld["obj_feat"], fld["map_feat"]], 1), torch.cat([gs["obj_valid"], gs["map_valid"]], 1), P, (512, 256))
    check("7a 카메라 렌더 모양 (B,N,h,w,C)·유한", tuple(Fr.shape) == (B, N, 16, 32, 16) and bool(torch.isfinite(Fr).all()), str(tuple(Fr.shape)))
    check("7b 재구성 손실 유한·양수·덮인 화소 있음", bool(torch.isfinite(loss)) and loss.item() > 0 and float((A > 0.05).float().mean()) > 0,
          f"손실 {loss.item():.4f}, 덮인 비율 {float((A > 0.05).float().mean()):.3f}")
    check("7c 재구성 기울기가 특징 장(교사 토큰 사영)·재구성 사영으로 흐름",
          gg.ggs_field.tok_proj[1].weight.grad.abs().sum() > 0 and gg.ggs_rec.weight.grad.abs().sum() > 0)


# ---------------------------------------------------------------- 8 toy
def test_toy(steps=1500):
    """조건 h 는 자차 정보만, 정답 궤적의 횡 위치 = 교사 물체 y 를 피해 반대쪽 2 m. real 교사 조건 vs 섞인 교사(다른 표본 교사).
    배관 확인용(판정 아님): real 이 섞기보다 1 스텝 오차가 분명히 작아야 렌더 조건 경로가 정보를 나른다."""
    res = {}
    for mode in ("real", "shuf"):
        torch.manual_seed(0)
        gg = G.PlanMeanFlowHeadGGS(embed_dims=16, ego_fut_ts=8, hidden_dims=64, num_blocks=2, calib=CALIB, feat_dims=16,
                                   teacher_dims=8, img_dims=8, use_img=False, rec_weight=0.0, ratio_r_neq_t=0.5)
        opt = torch.optim.Adam(gg.parameters(), lr=2e-3)
        gen = torch.Generator().manual_seed(1)

        def batch(n, gen):
            obj = torch.full((n, 8, 16), float("nan")); obj[..., 0] = 0
            yo = (torch.rand(n, generator=gen) * 2 - 1) * 2.0          # 물체 횡 위치 ±2 m
            obj[:, 0] = 0; obj[:, 0, 0] = 1; obj[:, 0, 1] = 0; obj[:, 0, 2] = 12.0; obj[:, 0, 3] = yo
            obj[:, 0, 4] = 4.5; obj[:, 0, 5] = 1.9; obj[:, 0, 6] = 0.0; obj[:, 0, 7] = 0; obj[:, 0, 8] = 0
            obj[:, 0, 9:15] = 0.0; obj[:, 0, 15] = 3
            mp = torch.full((n, 17), float("nan")); mp[:, 0] = 0
            xs = torch.linspace(2.5, 20, 8)
            side = -torch.sign(yo) * 2.0
            gt = torch.stack([xs[None].expand(n, 8), side[:, None] * torch.sin(xs / 20 * math.pi)[None]], -1)
            return obj, mp, gt
        for it in range(steps):
            obj, mp, gt = batch(64, gen)
            if mode == "shuf":
                obj = obj.roll(1, 0)
            gs, fld, ctx = gg.build_context(obj, mp, torch.zeros(64, 8, 8), torch.zeros(64, 12, 8))
            x = ((gt - gg.ggs_norm_offset) / gg.ggs_norm_scale).reshape(64, 16)
            e = x + 0.15 * torch.randn(64, 16, generator=gen)          # 정답 근처 사전(1 스텝 수송 학습 쉬움)
            e = torch.randn(64, 16, generator=gen) * 0.15 + ((torch.stack([torch.linspace(2.5, 20, 8), torch.zeros(8)], -1) - gg.ggs_norm_offset)
                                                             / gg.ggs_norm_scale).reshape(1, 16)
            h = torch.zeros(64, 16); y = torch.zeros(64, 16)
            loss, _ = gg.meanflow_loss(x, e, h, y, torch.ones(64, 16), gctx=dict(ctx=ctx, row2s=torch.arange(64)))
            opt.zero_grad(); loss.backward(); opt.step()
        gtest = torch.Generator().manual_seed(99)
        obj, mp, gt = batch(512, gtest)
        if mode == "shuf":
            obj = obj.roll(1, 0)
        with torch.no_grad():
            gs, fld, ctx = gg.build_context(obj, mp, torch.zeros(512, 8, 8), torch.zeros(512, 12, 8))
            e = torch.randn(512, 16, generator=gtest) * 0.15 + ((torch.stack([torch.linspace(2.5, 20, 8), torch.zeros(8)], -1) - gg.ggs_norm_offset)
                                                                / gg.ggs_norm_scale).reshape(1, 16)
            xs = gg.sample(e, torch.zeros(512, 16), torch.zeros(512, 16), dict(ctx=ctx, row2s=torch.arange(512)))
            pred = gg._denorm(xs)
        res[mode] = (pred - gt).norm(dim=-1).mean().item()
    check("8 toy: real 교사 렌더 조건의 1 스텝 오차 < 섞인 교사 × 0.5(렌더 경로가 교사 정보를 나름)", res["real"] < 0.5 * res["shuf"],
          f"real {res['real']:.3f} m, shuf {res['shuf']:.3f} m")
    return res


# ---------------------------------------------------------------- 9 빌드
def test_build():
    from mmcv import Config
    from mmdet.models import build_detector
    import importlib
    mf_cfg = "configs/navsim/v2_teacher/meanflow_20261130/test_mf.py"
    cm = Config.fromfile(mf_cfg)
    importlib.import_module(os.path.dirname(cm.plugin_dir).replace("/", "."))
    torch.manual_seed(0)
    mm = build_detector(cm.model)
    cg = Config.fromfile(mf_cfg)
    pm = dict(cg.model.head.onedecoder_head.plan_meanflow)
    pm.update(type="PlanMeanFlowHeadGGS", ggs_enable=False)
    cg.model.head.onedecoder_head.plan_meanflow = pm
    torch.manual_seed(0)
    moff = build_detector(cg.model)
    sm, so = mm.state_dict(), moff.state_dict()
    check("9a NAVSIM 빌드, ggs_enable=False: state_dict 키·모양 = mf 모델", list(sm) == list(so) and all(sm[k].shape == so[k].shape for k in sm))
    pm2 = dict(pm, ggs_enable=True, calib=CALIB, teacher_dims=256, img_dims=256, feat_dims=64)
    cg.model.head.onedecoder_head.plan_meanflow = pm2
    mon = build_detector(cg.model)
    son = mon.state_dict()
    extra = [k for k in son if k not in sm]
    n_extra = sum(son[k].numel() for k in extra)
    check("9b 켜짐: 추가 키 = plan_meanflow.ggs_* 뿐, 기존 키 모두 있음",
          all(k.startswith("head.onedecoder_head.plan_meanflow.ggs_") for k in extra) and all(k in son for k in sm),
          f"추가 {len(extra)} 개, 매개변수 {n_extra:,}")
    print(json.dumps(dict(ggs_params=n_extra)), flush=True)


if __name__ == "__main__":
    test_render()
    test_ewa()
    test_teacher_geom()
    test_off_switch()
    test_jvp()
    test_sources()
    test_camera()
    if "--skip-toy" not in sys.argv:
        test_toy()
    if "--skip-build" not in sys.argv:
        test_build()
    print("\n결과:", "모두 통과" if not FAIL else f"실패 {len(FAIL)} 개: {FAIL}")
    sys.exit(1 if FAIL else 0)

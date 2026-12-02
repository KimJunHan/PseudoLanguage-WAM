# 신규(2026-11-30): MeanFlow 계획 머리 CPU 시험(docs/meanflow_planner_20261130.md §5).
#   사용: source /home1/irteam/data-vol1/hipad_env.sh; CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/verify_meanflow/test_plan_meanflow_cpu.py [--skip-build]
#   1 JVP 정확성(유한 차분 대비)·no_grad 안 JVP 가 기울기 그래프를 만들지 않음
#   2 MeanFlow 항등식: 점 질량 자료의 해석적 평균 속도 u = (z − x0)/t 에서 손실 = 0(틀린 u 는 > 0)
#   3 toy 학습: 조건별 점 질량(1 스텝 표본 오차 작음) + 같은 조건 두 모드 ±x0(1 스텝 표본이 두 덩어리로 갈림 — x0 회귀는 평균 0 으로 붕괴)
#   4 사전 분포 = MapAlignedPlanTruncatedDiffusion eval forward(infer_t = prior_t, 같은 z·r)와 비트 동일(지도 있음/없음, splat·segment)
#   5 모양·결정성(같은 입력 두 번 → 비트 동일, 1·2 스텝)
#   6 (--skip-build 없으면) NAVSIM config 로 검출기 빌드: plan_meanflow=None → 부모와 state_dict 키·모양 동일, 켜면 plan_meanflow.* 만 추가,
#     GRPO ckpt 적재 시 빠진 키 = plan_meanflow.* 뿐
import math
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
import tools.plan_meanflow_register  # noqa: F401,E402
from projects.mmdet3d_plugin.models.decoder.noise_t.plan_meanflow import (  # noqa: E402
    PlanMeanFlowHead, meanflow_sample_prior)
from projects.mmdet3d_plugin.models.decoder.noise_t.plan_diffusion_map import MapAlignedPlanTruncatedDiffusion  # noqa: E402

FAIL = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAIL.append(name)


def rand_head(seed=0, **kw):
    torch.manual_seed(seed)
    h = PlanMeanFlowHead(embed_dims=32, ego_fut_ts=8, hidden_dims=32, num_blocks=2, **kw).double()
    with torch.no_grad():  # 0 초기화 층도 무작위로(미분 시험용)
        for p in h.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return h


def test_jvp():
    h = rand_head()
    R, D = 7, 16
    z, y, v = torch.randn(R, D).double(), torch.randn(R, D).double(), torch.randn(R, D).double()
    hh = torch.randn(R, 32).double().requires_grad_(True)
    t = torch.rand(R).double() * 0.8 + 0.1
    r = t * torch.rand(R).double()
    dudt = h.dudt_jvp(z, r, t, hh, y, v)
    eps = 1e-6
    with torch.no_grad():
        fd = (h(z + eps * v, r, t + eps, hh, y) - h(z - eps * v, r, t - eps, hh, y)) / (2 * eps)
    err = (dudt - fd).abs().max().item()
    check("1a JVP = 중앙 유한 차분 (float64)", err < 1e-7, f"최대차 {err:.2e}")
    check("1b no_grad JVP 출력에 기울기 그래프 없음", not dudt.requires_grad)
    # float32 에서도(실제 학습 정밀도) 상대 오차 작음
    hf = rand_head().float()
    d32 = hf.dudt_jvp(z.float(), r.float(), t.float(), hh.detach().float(), y.float(), v.float())
    rel = ((d32.double() - dudt).norm() / dudt.norm()).item()
    check("1c float32 JVP ≈ float64", rel < 1e-4, f"상대 {rel:.2e}")
    # u 쪽 기울기가 매개변수로 흐른다
    loss, _ = h.meanflow_loss(z, torch.randn(R, D).double(), hh, y, torch.ones(R, D).double())
    loss.backward()
    g = sum(p.grad.abs().sum().item() for p in h.parameters() if p.grad is not None)
    check("1d 손실 기울기가 머리 매개변수·조건 h 로 흐름", g > 0 and hh.grad is not None and hh.grad.abs().sum() > 0)


class Analytic(PlanMeanFlowHead):
    """점 질량 x0 의 해석적 평균 속도 u(z, r, t) = (z − x0)/t (scale 배로 틀리게 할 수 있음)."""

    def __init__(self, x0, wrong=0.0):
        super().__init__(embed_dims=8, ego_fut_ts=8, hidden_dims=8, num_blocks=1, adaptive_p=0.0)
        self.x0, self.wrong = x0, wrong

    def forward(self, z, r, t, h, y):
        return (z - self.x0) / t[:, None] + self.wrong * (t - r)[:, None] * z


def test_identity():
    torch.manual_seed(1)
    R, D = 4096, 16
    x0 = torch.randn(1, D).double()
    x = x0.expand(R, D)
    e = torch.randn(R, D).double()
    t = torch.rand(R).double() * 0.98 + 0.02
    r = torch.where(torch.rand(R) < 0.5, t, t * torch.rand(R).double())
    ones, h, y = torch.ones(R, D).double(), torch.zeros(R, 8).double(), torch.zeros(R, D).double()
    l_ok, _ = Analytic(x0).meanflow_loss(x, e, h, y, ones, t=t, r=r)
    l_bad, _ = Analytic(x0, wrong=0.3).meanflow_loss(x, e, h, y, ones, t=t, r=r)
    check("2a 해석적 평균 속도에서 MeanFlow 손실 = 0", l_ok.item() < 1e-20, f"{l_ok.item():.2e}")
    check("2b 틀린 u 는 손실 > 0", l_bad.item() > 1e-3, f"{l_bad.item():.3e}")
    # 1 스텝 표본 = x0 정확히
    xs = Analytic(x0).sample(e[:16], h[:16], y[:16])
    check("2c 해석적 u 의 1 스텝 표본 = x0", (xs - x0).abs().max().item() < 1e-12)


def train_toy(bimodal, steps=1500, seed=0):
    torch.manual_seed(seed)
    D, C = 16, 32
    head = PlanMeanFlowHead(embed_dims=C, ego_fut_ts=8, hidden_dims=64, num_blocks=2, cond_on_pred=False)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.0)
    x0 = torch.zeros(D); x0[0::2] = 0.0; x0[1::2] = torch.linspace(0.1, 0.8, 8)  # '옆으로 비켜가기' 모양(정규화 단위)
    hA, hB = torch.randn(C), torch.randn(C)
    for _ in range(steps):
        R = 256
        which = torch.rand(R) < 0.5
        h = torch.where(which[:, None], hA, hB)
        if bimodal:   # 같은 조건(hA)에서 두 모드 ±x0
            h = hA.expand(R, C)
            x = torch.where(which[:, None], x0, -x0)
        else:         # 조건마다 하나(hA → x0, hB → −x0)
            x = torch.where(which[:, None], x0, -x0)
        e = 0.3 * torch.randn(R, D)   # 사전 표준편차 0.3(정규화) — 두 모드(±x0)를 덮도록 기본 prior_t 49 의 0.17 보다 넓게
        loss, _ = head.meanflow_loss(x, e, h, torch.zeros(R, D), torch.ones(R, D))
        opt.zero_grad(); loss.backward(); opt.step()
    torch.manual_seed(123)
    n = 512
    e = 0.3 * torch.randn(n, D)
    with torch.no_grad():
        if bimodal:
            xs = head.sample(e, hA.expand(n, C), torch.zeros(n, D))
            dp, dm = (xs - x0).norm(dim=-1), (xs + x0).norm(dim=-1)
            near = torch.minimum(dp, dm)
            frac_p = (dp < dm).float().mean().item()
            return near, frac_p, x0
        xa = head.sample(e, hA.expand(n, C), torch.zeros(n, D))
        xb = head.sample(e, hB.expand(n, C), torch.zeros(n, D))
        return (xa - x0).norm(dim=-1), (xb + x0).norm(dim=-1), x0


def test_toy():
    ea, eb, x0 = train_toy(False)
    s = x0.norm().item()
    check("3a 조건별 점 질량: 1 스텝 표본 중앙 오차 < 0.1·|x0|", ea.median().item() < 0.1 * s and eb.median().item() < 0.1 * s,
          f"A {ea.median().item():.3f}, B {eb.median().item():.3f}, |x0| {s:.3f}")
    near, frac, x0 = train_toy(True)
    check("3b 두 모드: 1 스텝 표본이 가까운 모드까지 중앙 오차 < 0.25·|x0| (평균 0 으로 붕괴하지 않음)",
          near.median().item() < 0.25 * s, f"중앙 {near.median().item():.3f}, |x0| {s:.3f}")
    check("3c 두 모드: 양쪽 모드 비율 0.25–0.75", 0.25 < frac < 0.75, f"+x0 비율 {frac:.3f}")


def make_mapdiff(noise_mode, infer_t):
    kw = dict(embed_dims=32, ego_fut_ts=8, num_train_timesteps=1000, trunc_steps=50, infer_t=infer_t, norm_scale=(34.0, 24.0),
              norm_offset=(32.0, -1.0), infer_seed=0, score_thr=0.4, lane_class_ids=(1, 2), boundary_class_ids=(2,),
              t_sampling="gauss", t_std=8.0, selective=True, forward_axis=0, noise_mode=noise_mode)
    return MapAlignedPlanTruncatedDiffusion(**kw).eval()


def fake_map(B, M=12, P=20, seed=5):
    g = torch.Generator().manual_seed(seed)
    x = torch.linspace(-5, 60, P)
    pts = torch.zeros(B, M, P, 2)
    for m in range(M):
        off = (m - M / 2) * 3.5
        pts[:, m, :, 0] = x
        pts[:, m, :, 1] = off + 0.02 * x * torch.randn(1, generator=g)
    scores = torch.rand(B, M, 3, generator=g)
    return dict(pts=pts, scores=scores)


def test_prior():
    B, N = 2, 48
    g = torch.Generator().manual_seed(3)
    anchor = torch.stack([torch.linspace(1, 30, 8), torch.linspace(0, 4, 8)], -1).reshape(1, 1, 16).repeat(B, N, 1)
    anchor = anchor + torch.randn(B, N, 16, generator=g)
    for mode in ("splat", "segment"):
        for with_map in (True, False):
            diff = make_mapdiff(mode, infer_t=49)
            mm = fake_map(B) if with_map else None
            ref, _ = diff(anchor, map_memory=mm)               # eval: 고정 시드 z(시드 0), r(시드 1)
            g0 = torch.Generator().manual_seed(0); z = torch.randn((B, N, 8, 2), generator=g0)
            g1 = torch.Generator().manual_seed(1); r = torch.rand((B, N, 8), generator=g1)
            got = meanflow_sample_prior(diff, anchor, mm, 49, z, r)
            check(f"4 사전 = 지도 정렬 잡음 eval forward(t=49, {mode}, 지도 {'있음' if with_map else '없음'}) 비트 동일",
                  torch.equal(got, ref), f"최대차 {(got - ref).abs().max().item():.2e}")
    # 사전 크기(정보): t=49 표준편차(m)
    diff = make_mapdiff("splat", 49)
    s1 = diff.sqrt_1mab[49].item()
    print(f"     [정보] prior_t 49: sqrt(1−ᾱ) = {s1:.4f} → 전진 {s1 * 34:.2f} m · 횡 {s1 * 24:.2f} m (1σ, 지도 없을 때)")


def test_shapes_det():
    h = rand_head(seed=4, infer_steps=1).float()
    R, D = 48, 16
    e, y, hh = torch.randn(R, D), torch.randn(R, D), torch.randn(R, 32)
    a, b = h.sample(e, hh, y), h.sample(e, hh, y)
    check("5a 1 스텝 모양·결정성", a.shape == (R, D) and torch.equal(a, b))
    h.infer_steps = 2
    c, d = h.sample(e, hh, y), h.sample(e, hh, y)
    check("5b 2 스텝 모양·결정성·1 스텝과 다름", c.shape == (R, D) and torch.equal(c, d) and not torch.equal(a, c))
    z0 = PlanMeanFlowHead(embed_dims=32, ego_fut_ts=8, hidden_dims=32)
    check("5c 초기화 직후 u ≡ 0 (출력층 0 초기화) → 1 스텝 표본 = 사전 표본", torch.equal(z0.sample(e, hh, y), e))


def test_build():
    from mmcv import Config
    from mmdet.models import build_detector
    import importlib
    base_cfg = "configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py"
    mf_cfg = "configs/navsim/v2_teacher/meanflow_20261130/test_mf.py"
    cb, cm = Config.fromfile(base_cfg), Config.fromfile(mf_cfg)
    importlib.import_module(os.path.dirname(cb.plugin_dir).replace("/", "."))
    torch.manual_seed(0)
    mb = build_detector(cb.model)
    cm_off = Config.fromfile(mf_cfg); cm_off.model.head.onedecoder_head.plan_meanflow = None
    mo = build_detector(cm_off.model)
    mm = build_detector(cm.model)
    sb, so, sm = mb.state_dict(), mo.state_dict(), mm.state_dict()
    check("6a 꺼짐(plan_meanflow=None): state_dict 키·모양 = 기존 모델", list(sb) == list(so)
          and all(sb[k].shape == so[k].shape for k in sb))
    check("6b 꺼짐: plan_meanflow 속성 None·forward 는 부모 경로", mo.head.onedecoder_head.plan_meanflow is None)
    extra = [k for k in sm if k not in sb]
    check("6c 켜짐: 추가 키 = plan_meanflow.* 뿐, 기존 키 모두 있음", all(k.startswith("head.onedecoder_head.plan_meanflow.") for k in extra)
          and all(k in sm for k in sb), f"추가 {len(extra)} 개, 머리 매개변수 {sum(sm[k].numel() for k in extra):,}")
    # 수정(2026-11-30): 추가 군 mf_gmn(§8) — σ 표 적재·state_dict 키 불변·사전 표본 통계
    import numpy as np
    cg = Config.fromfile("configs/navsim/v2_teacher/meanflow_20261130/test_gmn.py")
    mg = build_detector(cg.model)
    dg = mg.head.onedecoder_head
    sgz = np.load("results/meanflow_20261130/gmn_sigma.npz")["sigma"]
    check("6e gmn: σ 표 적재(48,8,2)·비저장 버퍼(state_dict 키 = mf 와 같음)",
          torch.equal(dg.plan_meanflow.gmn_sigma, torch.as_tensor(sgz)) and list(mg.state_dict()) == list(sm))
    g = torch.Generator().manual_seed(0)
    n = 4000
    anc = dg.plan_instance_bank.anchor.detach().float()[None].expand(n, -1, -1)
    z = torch.randn((n, 48, 8, 2), generator=g)
    e = dg._mf_gmn_prior(anc, dg.plan_meanflow.gmn_sigma[None].expand(n, -1, -1, -1), z)
    sc = dg.plan_diffusion.norm_scale
    emp = ((e - anc).reshape(n, 48, 8, 2) / sc).std(0)
    rel = ((emp - dg.plan_meanflow.gmn_sigma).abs() / dg.plan_meanflow.gmn_sigma).max().item()
    mean_ok = ((e - anc).reshape(n, 48, 8, 2) / sc).mean(0).abs().max().item()
    check("6f gmn 사전: 앵커 중심(평균 차 작음)·표준편차 = σ 표(상대 오차 < 8 %)", rel < 0.08 and mean_ok < 0.01, f"상대 {rel:.3f}, 평균 {mean_ok:.4f}")
    ck = "results/grpo_navsim_safe_20261116/runs/full_s0/final_ema.pth"
    if os.path.exists(ck):
        st = torch.load(ck, map_location="cpu", weights_only=False)
        st = st.get("state_dict", st)
        miss = [k for k in sm if k not in st]
        unexp = [k for k in st if k not in sm]
        check("6d GRPO s0 ckpt 적재: 빠진 키 = plan_meanflow.* 뿐, 남는 키 = 기존 모델과 같음",
              all(k.startswith("head.onedecoder_head.plan_meanflow.") for k in miss)
              and sorted(unexp) == sorted(k for k in st if k not in sb), f"빠짐 {len(miss)}, 남음 {len(unexp)}")


if __name__ == "__main__":
    test_jvp()
    test_identity()
    test_prior()
    test_shapes_det()
    test_toy()
    if "--skip-build" not in sys.argv:
        test_build()
    print("\n결과:", "모두 통과" if not FAIL else f"실패 {len(FAIL)} 개: {FAIL}")
    sys.exit(1 if FAIL else 0)

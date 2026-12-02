# 수정(2026-11-28): 사용자 결정(11-28) "언어 조건 Gaussian" — CPU 검사(새 파일). GPU 없이 도는 작은 입력 시험.
"""검사
  1. splat_collision_prob_cov(Σ_u = σ_u(t)² I) 가 splat_collision_prob 와 비트 단위 같다(끔 = 종전).
  2. rescore_splat_cond(raw_scale = w_delta = None) 가 SparsePlanDecoder.rescore_splat 점수·P 와 비트 단위 같다(실제 기록 표본).
  3. cond_cov = box_cov(√12 s) (같은 회전 규약), 양정치; mixture_nll = torch MultivariateNormal 혼합; 머리 초기 출력 = 전역 초기값.
  4. 판독 감싸기(install_readout_hook): forward 출력이 감싸기 전과 비트 단위 같다(직접 사영·미리 계산한 kv 두 경로),
     (out − F)[검출 행] = g ⊙ A_lang, A_mask 는 교사 토큰 값과 무관(언어 정보 0), row_offset ≠ 0 호출은 기록하지 않는다.
사용: CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 nice -n 10 PYTHONPATH=. python tools/lang_cond_gaussian/smoke_cpu.py
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_world_model"))
sys.path.insert(0, os.path.join(ROOT, "tools/lang_cond_gaussian"))
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))

from projects.mmdet3d_plugin.models.common.gaussian_splat import splat_collision_prob, box_cov  # noqa: E402
from projects.mmdet3d_plugin.models.common import lang_cond_gaussian as LC  # noqa: E402


def check1():
    g = torch.Generator().manual_seed(0)
    B, M, A, K, T = 2, 5, 7, 3, 6
    exy = torch.randn(B, M, T, 2, generator=g) * 5
    ecov = box_cov(4.5, 1.9, torch.rand(B, M, T, generator=g) * 6)
    axy = torch.randn(B, A, K, T, 2, generator=g) * 5
    acov = box_cov(torch.rand(B, A, 1, 1, generator=g) * 4 + 0.5, torch.rand(B, A, 1, 1, generator=g) * 2 + 0.3,
                   torch.rand(B, A, K, T, generator=g) * 6)
    w = torch.rand(B, A, K, T, generator=g) / K
    for sv in (0.0, 0.5, 2.0):
        sig = sv * 0.5 * torch.arange(1, T + 1, dtype=torch.float32)
        P0 = splat_collision_prob(exy, ecov, axy, acov, w, sig)
        cov_u = ((sig * sig)[:, None, None] * torch.eye(2)).expand(B, A, K, T, 2, 2)
        P1 = LC.splat_collision_prob_cov(exy, ecov, axy, acov, w, cov_u)
        assert torch.equal(P0, P1), (sv, (P0 - P1).abs().max())
    assert torch.equal(splat_collision_prob(exy, ecov, axy, acov, w, None), LC.splat_collision_prob_cov(exy, ecov, axy, acov, w, None))
    print("[1] splat_collision_prob_cov(등방) ≡ splat_collision_prob (비트 단위, σ_v 0/0.5/2 + None)")


def check2(n=150):
    import argparse
    import gate_sweep_guidance as GS
    pd = GS.setup(argparse.Namespace(config="configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py"))
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    # 이 저장소가 만든 로컬 기록(외부 입력 아님)
    d = torch.load(os.path.join(ROOT, "results/eval_prevfinal_m0_ema_det_sel/splat_rescore_trainsel/dump.pt"), map_location="cpu",
                   weights_only=False)
    cnt = 0
    for s in d["samples"][:n]:
        r = s["cmd_rec"]
        if not r["conf"].numel():
            continue
        args = (r["cls"][None].float(), r["reg"][None, :, :6].float(), r["mcls"][None], r["mreg"][None], r["anchors"][None], r["conf"][None])
        for sv in (0.0, 0.5, 2.0):
            for lam in (1.0, 4.0):
                sc0, _ = pd.rescore_splat(args[0].clone(), *args[1:], sigma_v=sv, penalty=lam)
                p0 = pd._splat_last_P
                sc1, p1 = LC.rescore_splat_cond(pd, args[0].clone(), *args[1:], penalty=lam, sigma_v=sv)
                assert torch.equal(sc0, sc1) and torch.equal(p0, p1), (s["idx"], sv, lam, (sc0 - sc1).abs().max())
        # 켬: 0 이 아닌 δ·Σ 는 값이 바뀌어야 하고 유한해야 한다
        A = r["conf"].numel()
        sc2, p2 = LC.rescore_splat_cond(pd, args[0].clone(), *args[1:], penalty=1.0, raw_scale=torch.zeros(1, A, 4), w_delta=torch.ones(1, A))
        assert torch.isfinite(sc2).all() and ((p2 >= 0) & (p2 <= 1)).all()
        cnt += 1
    print(f"[2] rescore_splat_cond(끔) ≡ pd.rescore_splat (비트 단위, 실제 기록 {cnt} 표본 × σ_v 3 × λ 2), 켬 경로 유한·[0,1]")


def check3():
    g = torch.Generator().manual_seed(1)
    sp = torch.rand(50, generator=g) * 3 + 0.05; so = torch.rand(50, generator=g) * 2 + 0.05; yaw = torch.rand(50, generator=g) * 7 - 3.5
    c1 = LC.cond_cov(sp, so, yaw); c2 = box_cov(12 ** 0.5 * sp, 12 ** 0.5 * so, yaw)
    assert torch.allclose(c1, c2, rtol=1e-5, atol=1e-6)
    assert (torch.linalg.eigvalsh(c1) > 0).all()
    # 매개변수화: 어떤 raw 든 s ≥ S_MIN
    raw = torch.randn(30, 4, generator=g) * 20
    a, b = LC.scales_from_raw(raw, 0.5 * torch.arange(1, 7.0))
    assert (a >= LC.S_MIN).all() and (b >= LC.S_MIN).all() and torch.isfinite(a).all()
    # 혼합 NLL
    N, K, T = 4, 3, 6
    y = torch.randn(N, T, 2, generator=g); mu = torch.randn(N, K, T, 2, generator=g)
    p = torch.softmax(torch.randn(N, K, generator=g), -1)
    s1 = torch.rand(N, T, generator=g) + 0.2; s2 = torch.rand(N, T, generator=g) + 0.2; yw = torch.randn(N, K, T, generator=g)
    _, nll = LC.mixture_nll(y, torch.ones(N, T), mu, p, s1, s2, yw)
    cov = LC.cond_cov(s1[:, None], s2[:, None], yw)
    ref = -torch.logsumexp(torch.log(p)[..., None] + torch.distributions.MultivariateNormal(mu, covariance_matrix=cov).log_prob(y[:, None]), 1)
    assert torch.allclose(nll, ref, atol=1e-4), (nll - ref).abs().max()
    # 머리 초기 출력 = 초기값
    init = LC.inv_softplus(torch.tensor([0.45, 0.5, 0.45, 0.5]))
    h = LC.LangCondGaussHead(init_raw=init, init_delta=0.3).eval()
    r0, d0 = h(torch.randn(5, 256), torch.randn(5, 256))
    assert torch.allclose(r0, init.expand(5, 4)) and torch.allclose(d0, torch.full((5,), 0.3))
    print("[3] cond_cov = box_cov(√12 s)·양정치, s ≥ S_MIN, 혼합 NLL = MultivariateNormal 혼합, 머리 초기 출력 = 전역 초기값")


def check4():
    from mmcv.cnn.bricks.registry import ATTENTION
    from mmcv.runner import BaseModule
    import projects.mmdet3d_plugin  # noqa: F401  (등록)
    from projects.mmdet3d_plugin.models.decoder.language_fusion.qwen_token_attn import QwenTokenAttn
    from dump_query_feats import install_readout_hook, det_gate

    if "CpuMHAForSmoke" not in ATTENTION.module_dict:
        @ATTENTION.register_module()
        class CpuMHAForSmoke(BaseModule):
            """MultiheadFlashAttention 과 같은 호출 규약(identity + attn) 의 CPU 대역 — 시험 전용."""
            def __init__(self, embed_dims, num_heads, **kw):
                super().__init__()
                self.m = torch.nn.MultiheadAttention(embed_dims, num_heads, batch_first=True)

            def forward(self, query, key=None, value=None, identity=None, key_padding_mask=None, **kw):
                kpm = None if key_padding_mask is None else ~key_padding_mask
                return identity + self.m(query, key, value, key_padding_mask=kpm, need_weights=False)[0]

    torch.manual_seed(0)
    mod = QwenTokenAttn(embed_dims=16, num_heads=2, qwen_hidden_dim=32, proj_hidden=24, seg_bounds=[6, 8], num_layers=3,
                        num_token_types=3, token_type_names=["a", "b", "c"],
                        attn_cfg=dict(type="CpuMHAForSmoke", embed_dims=16, num_heads=2)).eval()
    with torch.no_grad():
        mod.gate.normal_(); mod.token_type_embed.normal_()
    q = torch.randn(1, 10, 16); qh = torch.randn(1, 20, 32); qh2 = torch.randn(1, 20, 32)
    qt = torch.randint(0, 3, (1, 20))
    with torch.no_grad():
        ref_direct = mod(q, qh, None, layer_idx=2, qwen_type=qt)
        kv, qtl = mod.project_kv(qh, qt, q.dtype)
        ref_kv = mod(q, qh, None, layer_idx=2, kv=kv, mask_all_valid=True, qwen_type=qtl)
        ref_off = mod(q[:, 6:], qh, None, layer_idx=2, kv=kv, mask_all_valid=True, qwen_type=qtl, row_offset=6)
    state = {}
    orig = install_readout_hook(mod, 6, state)
    with torch.no_grad():
        o1 = mod(q, qh, None, layer_idx=2, qwen_type=qt)
        assert torch.equal(o1, ref_direct)
        li, F_, A_l, A_m, O_ = state["last"]
        g = det_gate(mod, li)
        assert torch.allclose(O_ - F_, g * A_l, atol=1e-6), ((O_ - F_) - g * A_l).abs().max()
        state.clear()
        o2 = mod(q, qh, None, layer_idx=2, kv=kv, mask_all_valid=True, qwen_type=qtl)
        assert torch.equal(o2, ref_kv)
        A_m1 = state["last"][3]
        state.clear(); del_last = None
        o3 = mod(q[:, 6:], qh, None, layer_idx=2, kv=kv, mask_all_valid=True, qwen_type=qtl, row_offset=6)
        assert torch.equal(o3, ref_off) and "last" not in state, "row_offset ≠ 0 호출이 기록됐다"
        # 가림 판독은 교사 토큰 값과 무관(언어 정보 0), 언어 판독은 달라져야 한다
        kv2, qtl2 = mod.project_kv(qh2, qt, q.dtype)
        state.clear()
        mod(q, qh2, None, layer_idx=2, kv=kv2, mask_all_valid=True, qwen_type=qtl2)
        assert torch.equal(state["last"][3], A_m1), "가림 판독이 교사 토큰에 의존한다"
        assert not torch.allclose(state["last"][2], A_l), "언어 판독이 교사 토큰에 무관하다"
    mod.forward = orig
    print("[4] 판독 감싸기: forward 출력 비트 동일(직접·kv 경로·row_offset), (out − F) = g⊙A_lang, A_mask 교사 토큰 무관, row_offset≠0 미기록"
          f"{'' if del_last is None else ''}")


if __name__ == "__main__":
    check1(); check3(); check4(); check2()
    print("[완료] 모든 CPU 검사 통과")

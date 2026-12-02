# 수정(2026-11-12): B2D GRPO 정책·이점 CPU 단위 시험 — 새 파일.
"""1 B2D 자차 접선 축: 정규직교, 정지 모드 종축 = +y(B2D 전방), 움직이는 모드 = 접선
   2 출력 공간 기울기 정확도(NAVSIM G2-4 와 같은 판정, 6 경유점, fp64): ar1.loss_rl_torch 의 ∂L/∂μ
     = −(σ_ref²/N) Σ A log N(η(μ)) 의 autograd (기저·σ 고정), 고곡률 입력, 교차항 오류 심은 손실은 검출
   3 이점·단계: ①–④ 판정, RLOO 합 0, ③ L_g(q*·가중 0.1·τ* = GT), ④·②·C1 의 A = 0, B1 은 L_g 없음, L_cls 목표 softmax(r/0.1)
   4 η 결정성(같은 (seed, step, token, mode) → 같은 표본), 후보 배열 순서 [48 ξ=0, M×G]
사용: PYTHONPATH=. python tools/b2d/grpo/tests/test_policy_adv_cpu.py
"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE.parent))
import b2d_advantage as AD  # noqa: E402
import b2d_policy as P  # noqa: E402

ar1 = P.ar1


def t1_basis():
    mu = np.zeros((3, 6, 2))
    mu[1, :, 0] = np.arange(1, 7)                     # +x 로 움직임
    mu[2, 3:, 1] = [1, 2, 3]                          # 앞 3 점 정지, 뒤에서 +y
    E = P.ego_axis_basis_b2d(mu)
    assert np.allclose(np.einsum("...ij,...kj->...ik", E, E), np.eye(2), atol=1e-12)
    assert np.allclose(E[0, :, 0], [0, 1]) and np.allclose(E[0, :, 1], [-1, 0])     # 정지 → 종 +y, 횡 −x(왼쪽)
    assert np.allclose(E[1, :, 0], [1, 0])
    assert np.allclose(E[2, :, 0], [0, 1])
    print("1 B2D 축: 통과")


def t2_grad():
    import torch
    rng = np.random.default_rng(0)
    worst, worst_bad = 0.0, np.inf
    for variant in ("B1", "Full"):
        for kappa in (0.5, 1.0, 2.0, 4.0):
            sig = P.sigma_table(kappa)
            for _ in range(50):
                N = 4
                th = np.cumsum(rng.uniform(0.3, 0.5, (N, 6)), 1)          # 경유점당 ≥ 0.3 rad 회전(고곡률)
                E = np.stack([np.stack([np.cos(th), np.sin(th)], -1), np.stack([-np.sin(th), np.cos(th)], -1)], -2)
                mu0 = rng.normal(0, 3, (N, 6, 2))
                eta = rng.standard_normal((N, 6, 2))
                tau = np.stack([ar1.sample_tau(mu0[i], E[i], sig, eta[i]) for i in range(N)])
                A = np.repeat(rng.normal(0, 1, (N, 1, 1)), 6, 1).repeat(2, 2)
                if variant == "Full":
                    A = A * rng.uniform(0.2, 2.0, (N, 6, 2))
                mu = torch.tensor(mu0, dtype=torch.float64, requires_grad=True)
                g = torch.autograd.grad(ar1.loss_rl_torch(mu, E, sig, eta, A, 0.15, N), mu)[0].numpy()
                mu2 = torch.tensor(mu0, dtype=torch.float64, requires_grad=True)
                e2 = ar1.innovations_torch(torch.as_tensor(tau), mu2, E, sig)
                ref = -(0.15 ** 2 / N) * (torch.as_tensor(A) * (-0.5 * e2 ** 2)).sum()
                r = torch.autograd.grad(ref, mu2)[0].numpy()
                assert np.isfinite(g).all() and np.isfinite(r).all()
                scale = np.abs(r).max() + 1e-300
                worst = max(worst, float(np.abs(g - r).max() / scale))
                # 일부러 틀린 교차항(경유점 k 의 기저로 μ_{k−1} 사영)
                Eb = E.copy()
                Eb[:, :-1] = E[:, 1:]
                mu3 = torch.tensor(mu0, dtype=torch.float64, requires_grad=True)
                p = (torch.as_tensor(E) / torch.as_tensor(sig)[..., None] * mu3[..., None, :]).sum(-1)
                pb = (torch.as_tensor(Eb) / torch.as_tensor(sig)[..., None] * mu3[..., None, :]).sum(-1)
                br = torch.cat([p[:, :1], p[:, 1:] - 0.8 * pb[:, :-1]], 1)
                c = torch.as_tensor(ar1.c_diag(0.8, 6))
                bad = -(0.15 ** 2 / N) * (torch.as_tensor(A) * torch.as_tensor(eta) / c[:, None] * br).sum()
                gb = torch.autograd.grad(bad, mu3)[0].numpy()
                worst_bad = min(worst_bad, float(np.abs(gb - r).max() / scale))
    assert worst <= 1e-12, worst
    assert worst_bad > 1e-3, worst_bad
    print(f"2 기울기 정확도(fp64, 최대 상대 {worst:.1e}; 틀린 교차항 최소 {worst_bad:.2e} 로 검출): 통과")


def _out(r48, rpol):
    return dict(r=np.concatenate([r48, np.asarray(rpol, float).reshape(-1)]))


def t3_advantage():
    rng = np.random.default_rng(1)
    M, G = 4, 8
    mu48 = rng.normal(0, 3, (48, 6, 2))
    gt = mu48[17] + 0.01
    r48 = rng.uniform(0, 1, 48)
    # ① + ② 섞임
    rp = np.zeros((M, G)); rp[0] = rng.uniform(0, 1, G); rp[1] = 0.3; rp[2] = 0.0; rp[3] = 1.0
    a = AD.scene_advantage(_out(r48, rp), M, G, mu48, gt, "Full")
    assert a["stage"].tolist() == [1, 2, 2, 2]
    assert abs(a["Ahat"][0].sum()) < 1e-12 and np.allclose(a["Ahat"][1:], 0)
    i = 3
    assert abs(a["Ahat"][0, i] - (rp[0, i] - (rp[0].sum() - rp[0, i]) / 7)) < 1e-12
    assert a["A"].shape == (M, G, 6, 2) and np.allclose(a["A"][0, :, 2, 1], a["Ahat"][0]) and a["Lg"] is None
    # ③ 전부 0
    a3 = AD.scene_advantage(_out(r48, np.zeros((M, G))), M, G, mu48, gt, "Full")
    assert (a3["stage"] == 3).all() and np.allclose(a3["A"], 0)
    assert a3["Lg"]["q_star"] == 17 and abs(a3["Lg"]["weight"] - 0.1) < 1e-12 and np.allclose(a3["Lg"]["tau_star"], gt)
    assert AD.scene_advantage(_out(r48, np.zeros((M, G))), M, G, mu48, gt, "B1")["Lg"] is None
    # ④ 동점 성공
    a4 = AD.scene_advantage(_out(r48, np.full((M, G), 0.7)), M, G, mu48, gt, "Full")
    assert (a4["stage"] == 4).all() and np.allclose(a4["A"], 0) and a4["Lg"] is None
    # C1: RL 없음
    c1 = AD.scene_advantage(_out(r48, rp), M, G, mu48, gt, "C1")
    assert np.allclose(c1["A"], 0) and c1["Lg"] is None
    # L_cls 목표
    t = a["cls_target"]
    z = np.exp((r48 - r48.max()) / 0.1)
    assert np.allclose(t, z / z.sum()) and abs(t.sum() - 1) < 1e-12
    # 무작위 500 장면: 한 앵커는 정확히 한 단계
    for _ in range(500):
        rp = rng.choice([0.0, 0.5, 1.0, rng.uniform()], (M, G))
        if rng.uniform() < 0.3:
            rp[:] = rp[0, 0]
        s = AD.stages(rp)
        for g in range(M):
            if rp[g].std() > 1e-6:
                assert s[g] == 1
            elif rp.std() > 1e-6:
                assert s[g] == 2
            else:
                assert s[g] == (3 if rp.mean() <= 1e-6 else 4)
    print("3 이점·단계: 통과")


def t4_rng_order():
    mu48 = np.random.default_rng(2).normal(0, 2, (48, 6, 2))
    top = P.top_modes(np.r_[np.zeros(40), np.arange(8.0)], 4)
    assert top.tolist() == [47, 46, 45, 44]
    assert P.top_modes(np.zeros(48), 4).tolist() == [0, 1, 2, 3]       # 동점 → 색인 순
    sig = P.sigma_table(1.0)
    c1, E1, e1 = P.policy_candidates(mu48, top, "folderA_00005", sig, 0, 7, 8)
    c2, _, e2 = P.policy_candidates(mu48, top, "folderA_00005", sig, 0, 7, 8)
    c3, _, _ = P.policy_candidates(mu48, top, "folderA_00005", sig, 1, 7, 8)
    assert np.array_equal(c1, c2) and not np.array_equal(c1, c3)
    assert c1.shape == (48 + 32, 6, 2) and np.array_equal(c1[:48], mu48)
    tau = c1[48:].reshape(4, 8, 6, 2)
    back = ar1.innovations(tau[1], mu48[top[1]], E1[top[1]], sig)
    assert np.allclose(back, e1[1], atol=1e-9)
    print("4 η 결정성·후보 순서·혁신 복원: 통과")


if __name__ == "__main__":
    for f in (t1_basis, t2_grad, t3_advantage, t4_rng_order):
        f()
    print("test_policy_adv_cpu: 4/4 통과")

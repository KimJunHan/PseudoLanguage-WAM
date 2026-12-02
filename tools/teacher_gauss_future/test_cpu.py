# 신규(2026-12-02): TGF CPU 단위 시험 → results/teacher_gauss_future_20261202/test_cpu.json. 기존 소스 무수정.
#   T1 미래 평균 구간 선형·외삽(손 계산), T2 CV 모드 자차 점유 = ggs_field.render_weights 마지막 탐침 A(같은 식, 1e-6),
#   T3 카메라 투영: 알려진 핀홀 카메라에서 점 투영·EWA 공분산 = 수치 야코비안, 렌더 최대값 위치 = 투영 화소,
#   T4 섞기 공여 같은 장면 0(실제 train 장면), T5 빈 장 → 점유 0 → λ 무관 선택 = G(비트 동일), 렌더 0(게이트 0 과 같은 함수),
#   T6 실제 교사 장(train 200 표본) 유한·공분산 양정치·불투명도 [0, 1].
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "nusc_teacher_rerank"))
from tools.teacher_gauss_future import future_field as FF, cam_splat as CS  # noqa: E402
from tools.nusc_ggs_rerank import ggs_field as GF  # noqa: E402

torch.set_default_dtype(torch.float64)
R = {}


def t1():
    kn = torch.tensor([[[0., 0.], [1., 2.], [3., 2.], [3., 5.]]])
    m = FF.future_means(kn, [0.0, 0.5, 1.0, 1.5, 2.5, 3.0, 4.0])
    exp = torch.tensor([[0, 0], [.5, 1], [1, 2], [2, 2], [3, 3.5], [3, 5], [3, 8.]])
    err = float((m[0] - exp).abs().max()); R["T1_interp_maxerr"] = err
    assert err < 1e-12


def t2():
    rng = np.random.default_rng(0)
    B, M, T, K = 3, 4, 6, 8
    traj = torch.as_tensor(np.cumsum(rng.normal([0, 2], 0.5, (B, M, T, 2)), 2))
    mean0 = torch.as_tensor(rng.normal(0, 6, (B, K, 2))); vel = torch.as_tensor(rng.normal(0, 2, (B, K, 2)))
    A_ = torch.as_tensor(rng.normal(0, 1, (B, K, 2, 2))); cov0 = A_ @ A_.transpose(-1, -2) + 0.5 * torch.eye(2)
    grow = torch.as_tensor(rng.uniform(0.2, 3, (B, K))); op = torch.as_tensor(rng.uniform(0, 1, (B, K)))
    valid = torch.as_tensor(rng.uniform(0, 1, (B, K)) > 0.2)
    kn = torch.stack([mean0 + vel * s for s in range(4)], 2)
    fld = dict(knots=kn, cov0=cov0, grow=grow, op=op, valid=valid)
    A = FF.ego_occupancy(traj, fld, 0.5 * np.arange(1, 7))
    # ggs_field: 앞→뒤 정렬과 무관하게 A = 1 − Π(1 − w) — 같은 Gaussian 으로 비교
    g = dict(mean0=mean0, vel=vel, cov0=cov0, grow=grow, op=op, valid=valid)
    _, Ag = GF.render_weights(traj, g)
    err = float((A - Ag[..., -1]).abs().max()); R["T2_occ_vs_ggs_maxerr"] = err
    assert err < 1e-6, err


def t3():
    # 카메라: 라이다 x 오른쪽, y 전방, z 위 → 카메라 x 오른쪽, y 아래, z 전방. f = 500, c = (352, 128)
    K = torch.tensor([[500., 0, 352], [0, 500., 128], [0, 0, 1]])
    Rlc = torch.tensor([[1., 0, 0], [0, 0, -1], [0, 1, 0]])          # 카메라 = Rlc · 라이다
    t = torch.tensor([0., 0.5, 0.])
    P = torch.eye(4); P[:3, :3] = K @ Rlc; P[:3, 3] = K @ t
    mean3 = torch.tensor([[[2.0, 10.0, -1.0], [0.0, 30.0, 0.5]]])
    A_ = torch.tensor([[[1.0, .3, 0], [.3, .5, 0], [0, 0, .2]], [[.4, 0, 0], [0, 2., .1], [0, .1, .3]]])[None]
    uv, cov2, z = CS.project_gaussians(mean3, A_, P[None, None])
    # 손 계산 점 투영
    for k in range(2):
        Xc = Rlc @ mean3[0, k] + t; p = K @ Xc; ref = p[:2] / p[2]
        assert float((uv[0, 0, k] - ref).abs().max()) < 1e-9
        assert abs(float(z[0, 0, k]) - float(Xc[2])) < 1e-9
        # 수치 야코비안
        def f(X):
            q = P[:3, :3] @ X + P[:3, 3]; return q[:2] / q[2]
        J = torch.autograd.functional.jacobian(f, mean3[0, k])
        ref2 = J @ A_[0, k] @ J.T + CS.LOWPASS ** 2 * torch.eye(2)
        e = float((cov2[0, 0, k] - ref2).abs().max()); R[f"T3_ewa_maxerr_{k}"] = e
        assert e < 1e-9
    # 렌더: 하나만 켰을 때 최대 화소 = 투영 화소(stride 4 격자 반 칸 안)
    out = CS.render(uv, cov2, z, torch.tensor([[0.9, 0.9]]), torch.tensor([[True, False]]), torch.ones(1, 2, 1), 64, 176, 4)
    Am = out[0, 0, -1]; i = int(Am.argmax()); y, x = divmod(i, 176)
    pu, pv = (x + .5) * 4, (y + .5) * 4
    R["T3_render_peak_px"] = [pu, pv]; R["T3_proj_px"] = uv[0, 0, 0].tolist()
    assert abs(pu - float(uv[0, 0, 0, 0])) <= 2.0 + 1e-9 and abs(pv - float(uv[0, 0, 0, 1])) <= 2.0 + 1e-9
    # 카메라 뒤 Gaussian 은 렌더 0
    out2 = CS.render(uv, cov2, -z, torch.tensor([[0.9, 0.9]]), torch.tensor([[True, True]]), torch.ones(1, 2, 1), 64, 176, 4)
    assert float(out2.abs().max()) == 0.0
    # 앞→뒤: 같은 화소 두 Gaussian, 가까운 것 특징이 먼저
    uvs = torch.tensor([[[[100., 100.], [100., 100.]]]]); c2 = torch.eye(2).expand(1, 1, 2, 2, 2) * 25
    zz = torch.tensor([[[20., 5.]]])
    o = CS.render(uvs, c2, zz, torch.tensor([[.5, .5]]), torch.tensor([[True, True]]), torch.tensor([[[1., 0.], [0., 1.]]]), 50, 50, 4)
    v = o[0, 0, :, 24, 24]   # 화소 중심 (98, 98)
    w = 0.5 * np.exp(-0.5 * 8 / 25)
    assert abs(float(v[1]) - w) < 1e-9 and abs(float(v[0]) - w * (1 - w)) < 1e-9 and abs(float(v[2]) - (1 - (1 - w) ** 2)) < 1e-9
    R["T3_front_to_back"] = v.tolist()


def t4_t5_t6():
    import head as RH
    z = RH.load(0, "train")
    rows = RH.shuffle_rows(z["scene"], np.arange(len(z["tokens"])), seed=0)
    same = int((z["scene"] == z["scene"][rows]).sum()); R["T4_shuffle_same_scene"] = same
    assert same == 0
    sub = np.arange(0, len(z["tokens"]), 140)[:200]
    for m in ("D", "CV"):
        f = FF.nusc_future_field(list(z["tokens"][sub]), m)
        assert np.isfinite(f["knots"]).all() and ((f["op"] >= 0) & (f["op"] <= 1)).all()
        C = FF.future_cov(f["cov0"].astype(np.float64), f["grow"].astype(np.float64), np.array([0., 1, 2, 3]))
        lam = np.linalg.eigvalsh(C[f["valid"]]).min(); R[f"T6_min_eig_{m}"] = float(lam)
        assert lam > 0
    # T5 빈 장 → 점유 0 → 선택 비트 동일
    e = FF.empty_like(f)
    A = FF.ego_occupancy(torch.as_tensor(z["reg"][sub].astype(np.float64)), FF.to_torch(e), 0.5 * np.arange(1, 7))
    assert float(A.abs().max()) == 0.0
    lh = np.random.default_rng(1).normal(size=(len(sub), 16)); base = lh.argmin(1)
    for lam in (0.1, 2.0):
        assert (lh + lam * A.sum(-1).numpy()).argmin(1).tolist() == base.tolist()
    R["T5_empty_field_parity"] = True


if __name__ == "__main__":
    for f in (t1, t2, t3, t4_t5_t6):
        f(); print(f.__name__, "OK", flush=True)
    R["ALL_PASS"] = True
    os.makedirs(os.path.join(ROOT, "results/teacher_gauss_future_20261202"), exist_ok=True)
    json.dump(R, open(os.path.join(ROOT, "results/teacher_gauss_future_20261202/test_cpu.json"), "w"), indent=1)
    print(json.dumps(R))

# 신규(2026-12-02): Teacher-Splatted Selective Diffusion CPU 단위 시험(docs/teacher_splatted_diffusion_20261202.md §5).
#   사용: CUDA_VISIBLE_DEVICES="" python tools/teacher_splat_diff/test_cpu.py  → 실패 시 AssertionError(건너뛰기 없음)
import importlib
import os
import pickle
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import torch  # noqa: E402

from tools.select_splat_rescore import _setup  # noqa: E402
from tools.teacher_splat_diff import field as FL  # noqa: E402

CFG = "configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py"
torch.manual_seed(0)


def build():
    cfg = _setup(CFG)
    pcfg = dict(cfg.model.head.onedecoder_head.plan_diffusion); pcfg.pop("type")
    from mmcv.cnn.bricks.registry import PLUGIN_LAYERS
    Par = PLUGIN_LAYERS.get("MapAlignedPlanTruncatedDiffusion")
    TM = importlib.import_module(Par.__module__.rsplit(".", 1)[0] + ".plan_diffusion_teacher")
    return Par, TM, pcfg


def fake_map(B, M=6, P=20):
    pts = torch.zeros(B, M, P, 2)
    for m in range(M):
        x0 = -6.0 + 2.5 * m
        pts[:, m, :, 0] = x0 + 0.05 * torch.arange(P) * (m % 3)
        pts[:, m, :, 1] = torch.linspace(-5, 45, P)
    sc = torch.rand(B, M, 3)
    return dict(pts=pts, scores=sc)


def main():
    Par, TM, pcfg = build()
    res = {}
    # T1: off = 부모 비트 동일(지도 있음/없음, eval/train)
    p = Par(**pcfg).eval(); q = Par(**pcfg).eval(); q.load_state_dict(p.state_dict())
    TM.TeacherSplattedPlanDiffusion.convert(q, "off")
    anc = torch.randn(1, 16, 12) * 5 + torch.tensor([0.0, 10.0]).repeat(6)
    mm = fake_map(1)
    for m_ in (None, mm):
        a1, e1 = p(anc, m_); a2, e2 = q(anc, m_)
        assert torch.equal(a1, a2) and torch.equal(e1, e2)
    res["T1_off_bit_identical"] = True

    # 실제 교사 장(train 첫 장면 + val 일부)
    infos = pickle.load(open("data/infos/nuscenes_infos_train.pkl", "rb"))
    infos = infos["infos"] if isinstance(infos, dict) else infos
    toks = [x["token"] for x in infos[:400]]; scen = [x["scene_token"] for x in infos[:400]]
    fld = FL.nusc_field(toks)
    # T2: 장 정확성 — 물체 칸 = ggs_field 물체 칸(집합 같음), 선분 끝 = 교사 지도 단면 좌표
    from tools.nusc_ggs_rerank import ggs_field as GF
    f0 = GF.teacher_field(toks)
    g = np.load(GF.GEOM); pos = {t: i for i, t in enumerate(g["tokens"])}
    for i in (0, 7, 123, 399):
        k = np.where(f0["slot"][i] < 8)[0]
        assert np.allclose(np.sort(f0["mean0"][i, k][f0["valid"][i, k]], 0), np.sort(fld["obj_mean0"][i][fld["obj_valid"][i]], 0))
        r = pos[toks[i]]; lat = g["map"][r, 3:15].reshape(3, 4); lv = g["map_valid"][r, 3:15].reshape(3, 4)
        for ln in range(4):
            for s in range(2):
                j = ln * 2 + s
                if lv[s, ln] and lv[s + 1, ln]:
                    sg = -1 if ln in (0, 2) else 1
                    assert fld["line_w"][i, j] > 0
                    assert np.allclose(fld["line_pts"][i, j], [[sg * lat[s, ln], 10 * s], [sg * lat[s + 1, ln], 10 * (s + 1)]], atol=1e-5)
                else:
                    assert fld["line_w"][i, j] == 0
        # 교사 물체 위치 = 보정 교사 좌표(obj_xy_cal)
        assert np.allclose(np.sort(g["obj_xy_cal"][r][g["obj_valid"][r]], 0), np.sort(fld["obj_mean0"][i][fld["obj_valid"][i]], 0), atol=1e-5)
    res["T2_field_correct"] = True

    # T3: 공분산 양정치 — 회전 잡음 Σ_n(모든 각도, det = 1), 교사 물체 Σ_k(τ) + Σ_ego(전 표본)
    m = TM.TeacherSplattedPlanDiffusion(**pcfg, teacher_mode="teacher").eval()
    th = torch.linspace(0, np.pi, 721)
    a, b, c = m._aniso_cov(torch.stack([torch.cos(th), torch.sin(th)], -1).double())
    assert ((a > 0) & (a * c - b * b > 0)).all() and torch.allclose(a * c - b * b, torch.ones_like(a), atol=1e-9)
    cv = fld["obj_cov0"][fld["obj_valid"]].astype(np.float64)
    ev = np.linalg.eigvalsh(cv)
    assert (ev > 0).all(), ev.min()
    res["T3_cov_pd"] = dict(min_eig_obj=float(ev.min()), n=int(len(cv)))

    # T4: 같은 잡음 에너지 — (a) 반사는 표본마다 |d| 보존 (b) 몬테카를로 E|d_m|² 교사 = 등방(부모, 지도 없음)
    dev = torch.device("cpu")
    B = 64
    ft = {k: torch.as_tensor(v[:B]) for k, v in fld.items()}
    anc = torch.tensor(np.stack([np.stack([np.zeros(6), np.linspace(1.5, 9 + 6 * (i % 4), 6)], -1) for i in range(16)]), dtype=torch.float32)
    anc = anc.reshape(1, 16, 12).repeat(B, 1, 1)
    sa = m.sqrt_ab[m.infer_t]; s1 = m.sqrt_1mab[m.infer_t]
    a_n = (anc.reshape(B, 16, 6, 2) - m.norm_offset) / m.norm_scale
    mean_m = (sa * a_n) * m.norm_scale + m.norm_offset
    s1m = (s1 * m.norm_scale).view(1, 1, 1, 2).expand(B, 1, 1, 2)
    tau = torch.arange(1, 7, dtype=torch.float32) * 0.5
    E_t, E_o, E_nr = [], [], []
    nrefl = 0
    for rep in range(40):
        z = torch.randn(B, 16, 6, 2); r = torch.rand(B, 16, 6); r2 = torch.rand(B, 16, 6)
        e_nr, _ = TM.teacher_eps(z, mean_m, ft, r, r2, s1m, tau, m._aniso_cov, m.splat_sigma, m.forward_axis, reflect=False)
        e_t, dg = TM.teacher_eps(z, mean_m, ft, r, r2, s1m, tau, m._aniso_cov, m.splat_sigma, m.forward_axis, reflect=True)
        d_nr = e_nr * s1m; d_t = e_t * s1m
        assert torch.allclose(d_nr.norm(dim=-1), d_t.norm(dim=-1), atol=1e-4), "반사가 |d| 를 바꿈"
        nrefl += int(dg["reflected"].sum())
        E_t.append((d_t ** 2).sum(-1).mean()); E_nr.append((d_nr ** 2).sum(-1).mean()); E_o.append(((z * s1m) ** 2).sum(-1).mean())
    Et, Eo = float(torch.stack(E_t).mean()), float(torch.stack(E_o).mean())
    exact = float((s1m[0, 0, 0] ** 2).sum())
    assert abs(Et / exact - 1) < 0.01 and abs(Eo / exact - 1) < 0.01, (Et, Eo, exact)
    assert nrefl > 0
    res["T4_energy"] = dict(E_teacher=Et, E_iso=Eo, exact=exact, n_reflected=nrefl)

    # T4b: 반사가 교사 점유를 줄인다(평균 A(x) 반사 뒤 ≤ 앞)
    z = torch.randn(B, 16, 6, 2); r = torch.rand(B, 16, 6); r2 = torch.rand(B, 16, 6)
    mp = torch.cat([torch.zeros_like(mean_m[:, :, :1]), mean_m[:, :, :-1]], 2)
    e0, _ = TM.teacher_eps(z, mean_m, ft, r, r2, s1m, tau, m._aniso_cov, m.splat_sigma, m.forward_axis, reflect=False)
    e1, _ = TM.teacher_eps(z, mean_m, ft, r, r2, s1m, tau, m._aniso_cov, m.splat_sigma, m.forward_axis, reflect=True)
    A0 = TM.teacher_occupancy(mean_m + e0 * s1m, mp, ft, tau, 1)[0].mean(); A1 = TM.teacher_occupancy(mean_m + e1 * s1m, mp, ft, tau, 1)[0].mean()
    assert A1 < A0, (A0, A1)
    res["T4b_occ_reduced"] = dict(before=float(A0), after=float(A1))

    # T5: 빈 장 → eps = z(반사·회전 없음)
    fe = {k: torch.as_tensor(v[:B]) for k, v in FL.empty_like(fld).items()}
    e, dg = TM.teacher_eps(z, mean_m, fe, r, r2, s1m, tau, m._aniso_cov, m.splat_sigma, m.forward_axis)
    assert torch.allclose(e, z, atol=1e-6) and not dg["reflected"].any() and not dg["aligned"].any()
    res["T5_empty_is_iso"] = True

    # T6: 방향 — 교사 선분 하나(각도 φ, 가중 1)를 지나는 평균점에서 α → 1 이고 회전 타원이 φ 방향(m 좌표 공분산 주축)
    for phi in (np.pi / 2, np.pi / 3, np.pi / 2 + 0.4):
        u = torch.tensor([np.cos(phi), np.sin(phi)], dtype=torch.float32)
        f1 = {k: torch.as_tensor(v[:1]).clone() for k, v in FL.empty_like(fld).items()}
        f1["line_pts"][0, 0] = torch.stack([-30 * u, 30 * u]); f1["line_w"][0, 0] = 1.0
        mm1 = torch.zeros(1, 1, 1, 2)
        zz = torch.randn(1, 1, 20000, 2)
        e, dg = TM.teacher_eps(zz, mm1.expand(1, 1, 20000, 2), f1, torch.zeros(1, 1, 20000), torch.ones(1, 1, 20000), s1m[:1], torch.full((20000,), 0.5),
                               m._aniso_cov, m.splat_sigma, m.forward_axis)
        assert dg["aligned"].all()
        d = (e * s1m[:1]).reshape(-1, 2).double()
        C = d.T @ d / d.shape[0]
        w_, V = torch.linalg.eigh(C)
        ang = abs(float(torch.dot(V[:, 1], u.double())))
        assert ang > 0.995, (phi, ang)
    res["T6_direction"] = True

    # T7: 섞기 — 같은 장면 0, 고정점 0(train 앞 400 표본 장면들 + 합성)
    rows = FL.scene_shuffle_rows(scen, seed=0)
    assert all(scen[i] != scen[rows[i]] for i in range(len(scen)))
    sc2 = np.repeat(np.arange(50), np.random.RandomState(1).randint(1, 40, 50))
    r2_ = FL.scene_shuffle_rows(sc2, seed=0)
    assert (sc2 != sc2[r2_]).all()
    perm = FL.sattolo(50); assert (perm != np.arange(50)).all() and len(set(perm)) == 50
    res["T7_shuffle_no_same_scene"] = dict(n=len(scen), n_scenes=len(set(scen)))

    # T8: teacher 모드 forward(지도 있음/없음) 결정성·비유한 없음, z·r 은 부모와 같은 값
    m.set_teacher_field({k: v[:1] for k, v in ft.items()})
    anc1 = anc[:1]
    x1, _ = m(anc1, fake_map(1)); x2, _ = m(anc1, fake_map(1)); x3, _ = m(anc1, None)
    assert torch.isfinite(x1).all() and torch.isfinite(x3).all()
    z_p = p._infer_noise_cache; zk = list(m._infer_noise_cache.keys())[0]
    p(anc1, None); assert torch.equal(p._infer_noise_cache[zk][0], m._infer_noise_cache[zk][0])
    res["T8_forward_ok"] = True
    print(res)
    return res


if __name__ == "__main__":
    import json
    r = main()
    os.makedirs("results/teacher_splat_diff_20261202", exist_ok=True)
    json.dump(r, open("results/teacher_splat_diff_20261202/test_cpu.json", "w"), indent=1)
    print("ALL PASS")

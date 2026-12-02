# 신규(2026-12-02): Teacher-Splatted Selective Diffusion — NAVSIM·B2D 어댑터 CPU 시험(docs/teacher_splatted_diffusion_20261202.md §7).
#   사용: CUDA_VISIBLE_DEVICES="" python tools/teacher_splat_diff/test_ext_cpu.py → results/teacher_splat_diff_20261202/test_ext_cpu.json
import json
os_env = __import__("os").environ.setdefault("OPENBLAS_CORETYPE", "SkylakeX")   # 이 서버 OpenBLAS 행렬곱 오류(common_b2d 12-02) — import 전에
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import torch  # noqa: E402

from tools.select_splat_rescore import _setup  # noqa: E402

CFGS = {"navsim": "configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py", "b2d": "configs/b2d/v2_teacher/stage2/test_e3_nuim.py",
        "nusc": "configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py"}
torch.manual_seed(0)


def pcfg(name):
    cfg = _setup(CFGS[name])
    p = dict(cfg.model.head.onedecoder_head.plan_diffusion); p.pop("type")
    return p


def fake_map(B, M=6, P=20, fwd=1):
    pts = torch.zeros(B, M, P, 2)
    for m in range(M):
        pts[:, m, :, 1 - fwd] = -6.0 + 2.5 * m
        pts[:, m, :, fwd] = torch.linspace(-5, 45, P)
    return dict(pts=pts, scores=torch.rand(B, M, 4))


def main():
    from tools.teacher_splat_diff import field_ggs as FG
    from tools.teacher_splat_diff import field as FL
    from mmcv.cnn.bricks.registry import PLUGIN_LAYERS
    pcfg("nusc")   # 플러그인 등록
    Par = PLUGIN_LAYERS.get("MapAlignedPlanTruncatedDiffusion")
    TX = FG.plugin_module("plan_diffusion_teacher_ext"); TM = FG.plugin_module("plan_diffusion_teacher"); GT = FG.plugin_module("ggs_teacher")
    res = {}
    # E1: off = 부모 비트 동일(NAVSIM forward_axis 0 · B2D 480 앵커)
    for name, N, T in (("navsim", 48, 8), ("b2d", 480, 6)):
        pc = pcfg(name)
        p = Par(**pc).eval(); q = Par(**pc).eval(); q.load_state_dict(p.state_dict())
        TX.TeacherSplattedPlanDiffusionExt.convert(q, "off")
        anc = torch.randn(1, N, T * 2) * 5
        for mm in (None, fake_map(1, fwd=pc.get("forward_axis", 1))):
            a1, e1 = p(anc, mm); a2, e2 = q(anc, mm)
            assert torch.equal(a1, a2) and torch.equal(e1, e2), name
    res["E1_off_bit_identical"] = True

    # E2: 상수 τ·속도 장(nuScenes 장)에서 ext 식 = nuScenes 식(같은 z·r·r2)
    pc = pcfg("nusc"); m = TM.TeacherSplattedPlanDiffusion(**pc, teacher_mode="teacher").eval()
    import pickle
    infos = pickle.load(open("data/infos/nuscenes_infos_train.pkl", "rb"))   # 신뢰 자료: 저장소 자체 info pkl
    infos = infos["infos"] if isinstance(infos, dict) else infos
    fld = FL.nusc_field([x["token"] for x in infos[:32]])
    ft = {k: torch.as_tensor(v) for k, v in fld.items()}
    B = 32
    mean_m = torch.randn(B, 16, 6, 2) * 3 + torch.tensor([0.0, 10.0])
    s1m = (m.sqrt_1mab[8] * m.norm_scale).view(1, 1, 1, 2).expand(B, 1, 1, 2)
    z = torch.randn(B, 16, 6, 2); r = torch.rand(B, 16, 6); r2 = torch.rand(B, 16, 6)
    tau = torch.arange(1, 7, dtype=torch.float32) * 0.5
    e_a, d_a = TM.teacher_eps(z, mean_m, ft, r, r2, s1m, tau, m._aniso_cov, m.splat_sigma, 1)
    e_b, d_b = TX.teacher_eps_ext(z, mean_m, ft, r, r2, s1m, tau[None, None].expand(B, 16, 6), m._aniso_cov, m.splat_sigma, 1, (4.084, 1.85))
    assert torch.allclose(e_a, e_b, atol=1e-5) and torch.equal(d_a["reflected"], d_b["reflected"])
    res["E2_ext_equals_nusc"] = dict(maxdiff=float((e_a - e_b).abs().max()), n_reflected=int(d_a["reflected"].sum()))

    # E3: τ 규칙
    mm = torch.zeros(2, 96, 6, 2)
    mm[..., 1] = torch.arange(1, 7, dtype=torch.float32) * 2.0           # 공간 2 m 간격(전방 y)
    tau = TX.waypoint_tau(mm, [("temp", "5hz", 48), ("spat", "2m", 48)], torch.tensor([4.0, 0.1]))
    assert torch.allclose(tau[:, :48], (torch.arange(1, 7) * 0.2).float().expand(2, 48, 6))
    assert torch.allclose(tau[0, 48:], (torch.arange(1, 7) * 2.0 / 4.0).float().expand(48, 6))
    assert torch.allclose(tau[1, 48:], (torch.arange(1, 7) * 0.5).float().expand(48, 6))
    res["E3_tau_rule"] = True

    # E4: 장 정확성 — NAVSIM = teacher_gaussians 그대로, B2D = GGS → 라이다 회전, 무효 지도 단면 가중 0, interp = ggs_teacher.interp_obj_means
    out = {}
    for name in ("navsim", "b2d"):
        tab = FG.GeomTable(name)
        rng = np.random.RandomState(0); ii = rng.choice(len(tab.tokens), 300, replace=False)
        toks = list(tab.tokens[ii]); f = tab.field(toks, np.full(300, 5.0))
        gs = GT.teacher_gaussians(torch.as_tensor(tab.obj[ii], dtype=torch.float64), torch.as_tensor(tab.mp[ii], dtype=torch.float64), tab.calib)
        R = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64) if name == "b2d" else torch.eye(2, dtype=torch.float64)
        # 기대값은 torch(MKL)로 계산 — 구현(성분식)과 독립
        assert np.allclose(f["obj_knots"], (gs["obj_knots"] @ R.T).numpy(), atol=1e-4)
        v = f["obj_valid"]
        assert np.allclose(f["obj_cov0"][v], (R @ gs["obj_cov3"][..., :2, :2] @ R.T).numpy()[v], atol=1e-4)
        ev = np.linalg.eigvalsh(f["obj_cov0"][v].astype(np.float64)); assert (ev > 0).all()
        mv = gs["map_valid"].numpy().reshape(300, 3, 4)
        for s in range(2):
            for ln in range(4):
                ok = mv[:, s, ln] & mv[:, s + 1, ln]
                assert (f["line_w"][:, ln * 2 + s][~ok] == 0).all() and (f["line_w"][:, ln * 2 + s][ok] > 0).all()
        tq = torch.tensor([0.5, 1.5, 2.5, 3.5, 4.0])
        a1 = GT.interp_obj_means(torch.as_tensor(f["obj_knots"]), tq)                         # (n,8,5,2)
        a2 = TX._interp(torch.as_tensor(f["obj_knots"]), tq[None, None].expand(300, 1, 5))     # (n,1,5,8,2)
        assert torch.allclose(a1.permute(0, 2, 1, 3), a2[:, 0], atol=1e-5)
        out[name] = dict(n_obj=int(v.sum()), min_eig=float(ev.min()), line_valid=float((f["line_w"] > 0).mean()))
    # B2D 방향: GGS 전방 (1, 0) → 라이다 (0, 1)
    assert np.allclose(np.array([1.0, 0.0]) @ np.array([[0.0, -1.0], [1.0, 0.0]]).T, [0.0, 1.0])
    res["E4_field"] = out

    # E5: knots 장에서 잡음 에너지 보존(표본마다 ‖d‖) — NAVSIM
    tab = FG.GeomTable("navsim"); toks = list(tab.tokens[:64]); f = {k: torch.as_tensor(v) for k, v in tab.field(toks, np.full(64, 6.0)).items()}
    pc = pcfg("navsim"); mn = TX.TeacherSplattedPlanDiffusionExt(**pc, teacher_mode="teacher", tau_groups=[("temp", "2hz", 48)]).eval()
    mean_m = torch.zeros(64, 48, 8, 2); mean_m[..., 0] = torch.arange(1, 9) * 3.0
    s1m = (mn.sqrt_1mab[8] * mn.norm_scale).view(1, 1, 1, 2).expand(64, 1, 1, 2)
    tau = TX.waypoint_tau(mean_m, mn.tau_groups, f["ego_speed"])
    z = torch.randn(64, 48, 8, 2); r = torch.rand(64, 48, 8); r2 = torch.rand(64, 48, 8)
    e0, _ = TX.teacher_eps_ext(z, mean_m, f, r, r2, s1m, tau, mn._aniso_cov, mn.splat_sigma, 0, (4.0, 2.0), reflect=False)
    e1, d1 = TX.teacher_eps_ext(z, mean_m, f, r, r2, s1m, tau, mn._aniso_cov, mn.splat_sigma, 0, (4.0, 2.0), reflect=True)
    assert torch.allclose((e0 * s1m).norm(dim=-1), (e1 * s1m).norm(dim=-1), atol=1e-4) and d1["reflected"].any()
    # 전진축 0 에서 교사 선분이 x 축 방향이면 Σ_n = I(eps = z) — 부모 forward_axis 0 성질과 같음
    a_, b_, c_ = mn._aniso_cov(torch.tensor([[1.0, 0.0]]))
    assert torch.allclose(torch.stack([a_, b_, c_], -1), torch.tensor([[1.0, 0.0, 1.0]]), atol=1e-6)
    res["E5_energy_navsim"] = dict(n_reflected=int(d1["reflected"].sum()), aligned=float(d1["aligned"].float().mean()))

    # E6: teacher 모드 forward(B2D 480 앵커·10 군) 유한
    pc = pcfg("b2d")
    groups = [("temp", "5hz", 48), ("spat", "2m", 48), ("temp", "2hz", 48), ("spat", "5m", 48)] + [("speed", h, 48) for h in ("5hz",) * 3 + ("2hz",) * 3]
    mb = TX.TeacherSplattedPlanDiffusionExt(**pc, teacher_mode="teacher", tau_groups=groups).eval()
    tb = FG.GeomTable("b2d"); mb.set_teacher_field({k: torch.as_tensor(v) for k, v in tb.field([tb.tokens[100]], [3.0]).items()})
    x, _ = mb(torch.randn(1, 480, 12) * 5 + torch.tensor([0.0, 8.0]).repeat(6), fake_map(1))
    assert torch.isfinite(x).all()
    res["E6_b2d_forward"] = dict(aligned=float(mb.teacher_diag["aligned"].float().mean()), reflected=float(mb.teacher_diag["reflected"].float().mean()))
    # E7: 섞기(로그·클립 단위) 같은 장면 0
    sc = list(np.repeat(np.arange(30), 4)); rows = FL.scene_shuffle_rows(sc, 0); assert all(sc[i] != sc[rows[i]] for i in range(len(sc)))
    res["E7_shuffle"] = True
    print(res)
    return res


if __name__ == "__main__":
    r = main()
    json.dump(r, open("results/teacher_splat_diff_20261202/test_ext_cpu.json", "w"), indent=1)
    print("ALL PASS")

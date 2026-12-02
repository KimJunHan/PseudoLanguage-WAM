# 수정(2026-11-25): 사용자 지시 "언어 세계 모델 확장 — (3) 확산 계획기 결합" — CPU 단위 시험(새 파일, GPU·학습 없음).
#   사용(저장소 루트): PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python tools/teacher_world_model/test_teacher_future_splat_cpu.py
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import projects.mmdet3d_plugin  # noqa: F401,E402
from projects.mmdet3d_plugin.models.common import gaussian_splat as GS  # noqa: E402
from projects.mmdet3d_plugin.models.common import teacher_future_splat as TF  # noqa: E402

FAIL = []


def check(name, ok, info=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f" — {info}" if info else ""), flush=True)
    if not ok:
        FAIL.append(name)


def ego_boxes(traj):
    yaw = GS.traj_yaw(torch.cat([traj.new_zeros(traj.shape[:-2] + (1, 2)), traj], -2), torch.pi / 2)[..., 1:]
    return traj, GS.box_cov(4.084 * 1.1, 1.85 * 1.1, yaw)


def main():
    torch.manual_seed(0)
    tt = torch.arange(1, 7, dtype=torch.float32) * 0.5
    # (1) 보간: 교사 시점에서 정확, 0.5 s = 중점, 범위 밖 오류
    xy = torch.tensor([[[1.0, 2.0]]]); fut = torch.tensor([[[[0.0, 5.0], [1.0, 10.0], [3.0, 15.0]]]])
    mu = TF.interp_teacher_track(xy, fut, tt)
    exp = torch.tensor([[1.0, 4.5], [1.0, 7.0], [1.5, 9.5], [2.0, 12.0], [3.0, 14.5], [4.0, 17.0]])
    check("보간 값", torch.allclose(mu[0, 0], exp), str(mu[0, 0].tolist()))
    try:
        TF.interp_teacher_track(xy, fut, torch.tensor([3.5])); check("외삽 거부", False)
    except ValueError:
        check("외삽 거부", True)
    # (2) 물체별 σ 가 모두 같으면 gaussian_splat.splat_collision_prob(K = 1, 공통 σ_u) 와 같은 값
    B, M, A, T = 2, 5, 4, 6
    traj = torch.cumsum(torch.randn(B, M, T, 2) * 0.5 + torch.tensor([0.0, 2.0]), -2)
    exy, ecov = ego_boxes(traj)
    axy = torch.randn(B, A, 2) * 5 + torch.tensor([0.0, 8.0]); afut = torch.cumsum(torch.randn(B, A, 3, 2), -2)
    lw = torch.rand(B, A, 2) * 3 + 0.5; hc = torch.nn.functional.normalize(torch.randn(B, A, 2), dim=-1)
    mv = torch.rand(B, A) > 0.5
    tab = {"mov": [0.7, 0.7, 0.7, 0.7], "sta": [0.7, 0.7, 0.7, 0.7]}
    mu, cov, sg = TF.teacher_agent_gaussians(axy, afut, lw[..., 0], lw[..., 1], hc, mv, tt, tab)
    w = torch.rand(B, A)
    P1 = TF.teacher_collision_prob(exy, ecov, mu, cov, sg, w)
    P2 = GS.splat_collision_prob(exy, ecov, mu[:, :, None], cov[:, :, None], w[:, :, None, None].expand(B, A, 1, T),
                                 torch.full((T,), 0.7))
    check("공통 σ 에서 splat_collision_prob 과 일치", torch.allclose(P1, P2, atol=1e-6), f"max diff {float((P1 - P2).abs().max()):.2e}")
    # (3) 교차해 들어오는 물체: 미래 사용 시 2 s 근처에서 높고, 정지 가정(변위 0)이면 낮다; 존재 확률 0 이면 0
    traj = torch.stack([torch.zeros(6), tt * 5.0], -1)[None, None]            # 자차 5 m/s 직진
    exy, ecov = ego_boxes(traj)
    oxy = torch.tensor([[[-10.0, 10.0]]]); ofut = torch.tensor([[[[5.0, 0.0], [10.0, 0.0], [15.0, 0.0]]]])   # 5 m/s 로 오른쪽 이동
    one = torch.ones(1, 1); lw1 = torch.tensor([[4.5]]), torch.tensor([[1.9]]); hc1 = torch.tensor([[[1.0, 0.0]]])
    tab = {"mov": [0.3, 0.5, 0.8, 1.2], "sta": [0.3, 0.3, 0.3, 0.3]}
    mu, cov, sg = TF.teacher_agent_gaussians(oxy, ofut, *lw1, hc1, torch.tensor([[True]]), tt, tab)
    Pf = TF.teacher_collision_prob(exy, ecov, mu, cov, sg, one)[0, 0]
    mu0, cov0, sg0 = TF.teacher_agent_gaussians(oxy, torch.zeros_like(ofut), *lw1, hc1, torch.tensor([[True]]), tt, tab)
    Ps = TF.teacher_collision_prob(exy, ecov, mu0, cov0, sg0, one)[0, 0]
    check("교차 물체: 미래 사용 시 2 s 에서 최대", int(Pf.argmax()) == 3 and float(Pf.max()) > 0.5, str([round(v, 3) for v in Pf.tolist()]))
    check("교차 물체: 정지 가정이면 낮음", float(Ps.max()) < 0.05, f"{float(Ps.max()):.4f}")
    P0 = TF.teacher_collision_prob(exy, ecov, mu, cov, sg, torch.zeros(1, 1))
    check("존재 확률 0 → 0", float(P0.abs().max()) == 0.0)
    # 이동 방향으로 박스 yaw: 1 s 이후 yaw ≈ 0 (오른쪽 이동)
    yaw = GS.traj_yaw(torch.cat([oxy[..., None, :], mu], -2), torch.zeros(1, 1))
    check("이동 방향 yaw", float(yaw[..., 1:].abs().max()) < 1e-5)
    # 콘(head 0,0) → yaw 0, 오류 없음
    _, cvc, _ = TF.teacher_agent_gaussians(oxy, torch.zeros_like(ofut), torch.tensor([[0.4]]), torch.tensor([[0.4]]),
                                           torch.zeros(1, 1, 2), torch.tensor([[False]]), tt, tab)
    check("콘 공분산 등방", torch.allclose(cvc[0, 0, 0], torch.eye(2) * 0.4 ** 2 / 12, atol=1e-7))
    # 불확실성 증가 → 중심 겹침 값은 낮아진다(질량 보존)
    sgb = sg * 3
    Pb = TF.teacher_collision_prob(exy, ecov, mu, cov, sgb, one)[0, 0]
    check("불확실성 크면 최대값 낮음", float(Pb.max()) < float(Pf.max()))
    # (4) novel_mask
    nm = TF.novel_mask(torch.tensor([[[0.0, 10.0], [5.0, 5.0]]]), torch.tensor([[True, True]]),
                       torch.tensor([[[0.5, 10.5], [5.0, 9.0]]]), torch.tensor([[0.5, 0.9]]))
    check("novel_mask", nm.tolist() == [[False, True]])
    nm2 = TF.novel_mask(torch.tensor([[[0.0, 10.0]]]), torch.tensor([[True]]), torch.tensor([[[0.5, 10.5]]]), torch.tensor([[0.1]]))
    check("novel_mask: 문턱 미달 검출은 무시", nm2.tolist() == [[True]])
    # (5) 유도 한 걸음: P_max 감소, 상한 지킴. 대칭 정점(물체 중심이 자차 경로 위 정확히 같은 점)에서는 기울기가 0 이라
    #     물체를 종방향 0.7 m 어긋나게 둔다(실제 후보는 잡음 앵커라 정확한 대칭이 거의 없음 — 문서 §5.4 한계).
    oxy2 = oxy + torch.tensor([0.0, 0.7])
    mu2, cov2, sg2 = TF.teacher_agent_gaussians(oxy2, ofut, *lw1, hc1, torch.tensor([[True]]), tt, tab)
    ecf = lambda yaw: GS.box_cov(4.084 * 1.1, 1.85 * 1.1, yaw)  # noqa: E731
    new, pm0 = TF.teacher_guidance_step(traj, ecf, mu2, cov2, sg2, one, eta=0.5, max_step=0.5)
    pm1 = TF.teacher_collision_prob(new, ego_boxes(new)[1], mu2, cov2, sg2, one).max(-1).values
    check("유도 → 충돌 확률 감소", float(pm1) < float(pm0), f"{float(pm0):.3f} → {float(pm1):.3f}")
    check("유도 상한", float((new - traj).norm(dim=-1).max()) <= 0.5 + 1e-5)
    check("float32·유한", new.dtype == torch.float32 and bool(torch.isfinite(new).all()))
    # 검토 B: 정지 후보(전부 0)·반복 경유점에서도 NaN 없음, 전방 오프셋 반영
    for nm_, tr in (("정지 후보", torch.zeros(1, 1, 6, 2)),
                    ("반복 경유점", torch.tensor([[[[0.0, 2.0], [0.0, 2.0], [0.0, 4.0], [0.0, 4.0], [0.0, 6.0], [0.0, 6.0]]]]))):
        nw, _ = TF.teacher_guidance_step(tr, ecf, mu2, cov2, sg2, one, eta=0.5, max_step=0.5, ego_offset=0.5)
        check(f"유도 유한({nm_})", bool(torch.isfinite(nw).all()))
    # 검토 B: 시간에 따라 변하되 물체 공통인 σ 에서도 splat_collision_prob 과 일치
    B, M, A, T = 2, 5, 4, 6
    traj3 = torch.cumsum(torch.randn(B, M, T, 2) * 0.5 + torch.tensor([0.0, 2.0]), -2)
    exy3, ecov3 = ego_boxes(traj3)
    axy3 = torch.randn(B, A, 2) * 5 + torch.tensor([0.0, 8.0]); afut3 = torch.cumsum(torch.randn(B, A, 3, 2), -2)
    tab3 = {"mov": [0.3, 0.9, 1.6, 2.5], "sta": [0.3, 0.9, 1.6, 2.5]}
    mu3, cov3, sg3 = TF.teacher_agent_gaussians(axy3, afut3, torch.full((B, A), 4.0), torch.full((B, A), 1.8),
                                                torch.nn.functional.normalize(torch.randn(B, A, 2), dim=-1), torch.rand(B, A) > 0.5, tt, tab3)
    w3 = torch.rand(B, A)
    Pa = TF.teacher_collision_prob(exy3, ecov3, mu3, cov3, sg3, w3)
    Pb = GS.splat_collision_prob(exy3, ecov3, mu3[:, :, None], cov3[:, :, None], w3[:, :, None, None].expand(B, A, 1, T), sg3[0, 0])
    check("시간 가변·공통 σ 일치", torch.allclose(Pa, Pb, atol=1e-6), f"max diff {float((Pa - Pb).abs().max()):.2e}")
    print("실패:", FAIL if FAIL else "없음")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()

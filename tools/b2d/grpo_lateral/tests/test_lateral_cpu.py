# 수정(2026-11-24): B2D GRPO 횡 이탈 보상 항 CPU 단위 시험 — 새 파일.
"""손으로 만든 장면으로 b2d_reward_lateral 을 시험한다(CPU).
  1 GT 궤적 자체 → 횡 이탈 0, 계수 1, r = 기존 r (직선·곡선·회피 꺾임·정지 구간 포함 GT)
  2 횡 오프셋 δ 에 대해 단조: 직선 GT 에서 D = δ 정확, 곡선 GT(반경 30 m) 에서 D 엄격 증가, 계수 = max(0, 1 − D) 비증가, 1 m 에서 0
  3 종방향 차이(느림·빠름·끝 너머)는 벌하지 않는다(D = 0), 원점 뒤 연장도 0
  4 GT 회피 기동: GT 를 따라 꺾은 후보 0, 꺾지 않고 직진한 후보 > 0
  5 정지 GT(S < 1 m) → 계수 1
  6 r = r_base × f_lat, 충돌 후보는 여전히 0, 기존 키(progress·no_new_coll)는 기존 frame_rewards 와 비트 동일
  7 score_job 이 spawn 풀(2 작업자)에서 돌아 같은 값을 낸다(학습 루프 경로의 피클·sys.path 확인)
  8 이점 함수(scene_advantage)·L_cls 목표가 새 출력에서 동작(48 + M·G 후보, 값 범위 [0,1])
  9 (검토 A) 정지 직전 꼬리(마지막 선분 수 cm, 뒤로 밀림): 실제 val 꼬리 (0.027, 17.243) → (0.026, 17.22) 등에서 GT 를 1.3 배 더 따라간 후보 D ≈ 0
    (옛 규칙 = 마지막 선분 방향 반직선이면 D 큼 — 대조로 같이 잼), 시작 쪽 꼬리도 대칭
  10 (검토 B) 대칭 진행: ρ 0.5/1/1.3/2/2.5 → 0.5/1/0.7/0/0, ρ ≤ 1 이면 기존 progress_ratio 와 같음, 곡선 GT 지나침, prog_sym=False 면 기존 진행
사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/b2d/grpo_lateral/tests/test_lateral_cpu.py
"""
import concurrent.futures as cf
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "grpo"))
import b2d_advantage as AD  # noqa: E402
import b2d_reward as RW  # noqa: E402
import b2d_reward_lateral as RL  # noqa: E402

ROOT = HERE.parents[3]
VEH = 14


def obj(x, y, w=2.0, l=4.0):
    box = np.array([x, y, 0.0, w, l, 1.5, -np.pi / 2, 0.0, 0.0], np.float32)
    attr = np.zeros(34, np.float32)
    attr[12:18] = 1.0
    attr[27] = VEH
    return box, attr


def scene(*objs):
    if not objs:
        return np.zeros((0, 9), np.float32), np.zeros((0, 34), np.float32)
    b, a = zip(*objs)
    return np.stack(b), np.stack(a)


def straight(step=2.0):
    return np.stack([np.zeros(6), step * np.arange(1, 7)], -1)


def arc(R=30.0, step=2.0):
    """왼쪽으로 도는 반경 R 원호(원점 출발, +y 전방, 중심 (−R, 0)). 반환 GT (6,2), 법선(왼쪽) (6,2)."""
    th = step * np.arange(1, 7) / R
    p = np.stack([-R + R * np.cos(th), R * np.sin(th)], -1)
    n = np.stack([-np.cos(th), -np.sin(th)], -1)        # 중심 쪽(왼쪽) 단위 법선
    return p, n


def swerve():
    return np.array([[0, 2], [0.5, 4], [1.5, 6], [2.5, 8], [3.0, 10], [3.0, 12]], float)


def D(c, gt):
    return RL.lateral_dists(c, gt)[0].mean()


def t1_gt_zero():
    gts = [straight(), arc()[0], swerve(), np.array([[0, 2], [0, 4], [0, 4], [0, 4], [0, 6], [0, 8]], float)]
    boxes, attr = scene()
    for gt in gts:
        d, st = RL.lateral_dists(gt, gt)
        assert not st and np.abs(d).max() < 1e-12, d
        out = RL.frame_rewards_lateral(gt[None], gt, boxes, attr)
        assert out["lat_factor"][0] == 1.0 and out["r"][0] == out["r_base"][0] == 1.0, out
    print("1 GT 자체 → 0: 통과")


def t2_monotone():
    deltas = np.array([0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.99, 1.0, 1.5, 2.0, 3.0])
    gt = straight()
    Ds = np.array([D(gt + np.array([dl, 0.0]), gt) for dl in deltas])
    assert np.allclose(Ds, deltas, atol=1e-12), Ds
    Dn = np.array([D(gt - np.array([dl, 0.0]), gt) for dl in deltas])    # 오른쪽도 대칭
    assert np.allclose(Dn, deltas, atol=1e-12), Dn
    f = RL.lateral_factor(Ds)
    pen = 1 - f
    assert np.all(np.diff(pen) >= 0) and np.all(np.diff(pen[deltas <= 1.0]) > 0), pen
    assert pen[0] == 0 and abs(pen[deltas == 1.0][0] - 1.0) < 1e-12 and np.all(pen[deltas >= 1.0] == 1.0)
    p, n = arc()
    Da = np.array([D(p + dl * n, p) for dl in deltas])
    assert np.all(np.diff(Da) > 0), Da
    assert np.allclose(Da[deltas <= 1.0], deltas[deltas <= 1.0], atol=0.03), Da     # 꼭짓점 사이 현(chord)으로 약간 작음
    print("2 오프셋 단조: 통과 직선", Ds.round(3).tolist(), "곡선", Da.round(3).tolist())


def t3_longitudinal_free():
    gt = straight()
    slow = np.stack([np.zeros(6), np.linspace(1, 6, 6)], -1)
    fast = np.stack([np.zeros(6), np.linspace(4, 20, 6)], -1)
    back = np.stack([np.zeros(6), -np.linspace(0.5, 3, 6)], -1)
    for c in (slow, fast, back):
        assert D(c, gt) < 1e-12, (c, D(c, gt))
    p, _ = arc()
    over = p[-1] + (p[-1] - p[-2]) / np.linalg.norm(p[-1] - p[-2]) * np.arange(1, 7)[:, None]   # 끝 접선 연장
    assert D(over, p) < 1e-9
    print("3 종방향 차이 무벌점: 통과")


def t4_avoidance():
    gt = swerve()
    follow = gt + np.array([0.0, -0.5])                  # 같은 경로를 약간 뒤에서(종방향만 다름)
    keep = straight()                                     # 회피 안 하고 직진
    df, dk = D(follow, gt), D(keep, gt)
    assert df < 0.3 and dk > 1.0, (df, dk)
    print(f"4 GT 회피 기동: 통과 따라감 {df:.3f} m, 직진 {dk:.3f} m")


def t5_stationary():
    gt = np.array([[0, 0.1], [0, 0.2], [0, 0.3], [0, 0.3], [0, 0.3], [0, 0.3]], float)   # S = 0.3 m
    c = np.stack([np.full(6, 2.0), np.linspace(1, 6, 6)], -1)
    d, st = RL.lateral_dists(c, gt)
    assert st and np.all(d == 0)
    out = RL.frame_rewards_lateral(c[None], gt, *scene())
    assert out["lat_factor"][0] == 1.0
    print("5 정지 GT → 계수 1: 통과")


def _cands_scene():
    gt = straight()
    boxes, attr = scene(obj(5.0, 6.0))
    sw = np.stack([[0, 1, 3, 5, 5, 5], gt[:, 1]], -1).astype(float)
    c = np.stack([gt, gt + [0.3, 0], gt + [-0.6, 0], sw, gt + [1.2, 0], np.stack([np.zeros(6), np.linspace(1, 6, 6)], -1)])
    return c, gt, boxes, attr


def t6_combination():
    c, gt, boxes, attr = _cands_scene()
    base = RW.frame_rewards(c, gt, boxes, attr)
    out = RL.frame_rewards_lateral(c, gt, boxes, attr)
    for k in ("progress", "no_new_coll", "new_coll_step", "first_new_coll", "gt_coll"):
        assert np.array_equal(base[k], out[k]), k
    assert np.array_equal(base["r"], out["r_base"])
    assert np.allclose(out["r"], out["r_base"] * out["lat_factor"], atol=0)
    assert out["r"][3] == 0.0 and not out["no_new_coll"][3]           # 충돌은 여전히 0
    assert np.allclose(out["r"][:3], [1.0, 0.7, 0.4], atol=1e-12), out["r"]
    assert out["r"][4] == 0.0                                          # 1.2 m > D0
    assert np.isclose(out["r"][5], 0.5)                                # 느린 직진: 진행 0.5 × 횡 1
    print("6 r = r_base × f_lat: 통과", np.round(out["r"], 3).tolist())
    return c, gt, boxes, attr, out


def t7_spawn(c, gt, boxes, attr, ref):
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=2, mp_context=ctx, initializer=RL._worker_init, initargs=(str(ROOT),)) as ex:
        frames = [dict(tok="a", cands=c, gt=gt, boxes=boxes, attr=attr), dict(tok="b", cands=c[:2], gt=gt, boxes=boxes, attr=attr)]
        futs = [ex.submit(RL.score_job, dict(key=(0, k), d0=1.0, prog_sym=True, frames=[f])) for k, f in enumerate(frames)]
        res = {}
        for fu in futs:
            res.update(fu.result()["out"])
    assert np.array_equal(res["a"]["r"], ref["r"]) and np.array_equal(res["b"]["r"], ref["r"][:2])
    print("7 spawn 작업자 score_job: 통과")


def t8_advantage():
    M, G = 4, 8
    rng = np.random.default_rng(0)
    gt = straight()
    mu48 = gt[None] + np.stack([rng.normal(0, 0.4, 48), np.zeros(48)], -1)[:, None, :]
    pol = mu48[:M].repeat(G, 0) + np.stack([rng.normal(0, 0.05, (M * G, 6)), np.zeros((M * G, 6))], -1)   # 횡 잡음만(진행 1 유지)
    out = RL.frame_rewards_lateral(np.concatenate([mu48, pol]), gt, *scene())
    assert (out["r"] >= 0).all() and (out["r"] <= 1).all()
    r = AD.scene_advantage(out, M, G, mu48, gt, "Full")
    assert (r["stage"] == 1).all(), r["stage"]                         # 기존 보상이면 전부 1.0 동점(단계 ④) — 횡 항으로 신호가 생김
    assert np.isclose(r["cls_target"].sum(), 1.0) and r["cls_target"].argmax() == out["lat_mean"][:48].argmin()
    base_stage = AD.stages(np.asarray(out["r_base"][48:]).reshape(M, G))
    assert (base_stage == 4).all(), base_stage
    print("8 이점·L_cls 목표: 통과 (기존 보상 단계 ④ → 횡 항 단계 ①)")


def _old_lateral_dists(x, gt):
    """수정 전 규칙(첫·마지막 유효 선분 자체를 반직선으로 연장) — 시험 9 의 대조용 사본."""
    P = np.concatenate([np.zeros((1, 2)), np.asarray(gt, np.float64)], 0)
    seg = P[1:] - P[:-1]; ell = np.linalg.norm(seg, axis=-1)
    ok = np.flatnonzero(ell > RL.SEG_EPS)
    A, V, L2 = P[ok], seg[ok], ell[ok] ** 2
    lo = np.zeros(len(ok)); hi = np.ones(len(ok)); lo[0] = -np.inf; hi[-1] = np.inf
    rel = np.asarray(x, np.float64)[:, None, :] - A[None]
    t = np.clip((rel * V[None]).sum(-1) / L2[None], lo[None], hi[None])
    return np.linalg.norm(rel - t[..., None] * V[None], axis=-1).min(1)


def follow_scaled(gt, scale=1.3, ray_arc=1.0):
    """GT 경로를 호 길이 scale 배로 따라간 후보(끝 너머는 끝 1 m 앞 점 → 끝점 방향)."""
    P = np.concatenate([np.zeros((1, 2)), gt], 0)
    ell = np.linalg.norm(np.diff(P, axis=0), axis=-1); cs = np.concatenate([[0], np.cumsum(ell)]); S = cs[-1]
    q = RL._point_at_arc(P, ell, S - ray_arc); u = (P[-1] - q) / np.linalg.norm(P[-1] - q)
    out = []
    for s in scale * cs[1:]:
        out.append(RL._point_at_arc(P, ell, s) if s <= S else P[-1] + (s - S) * u)
    return np.array(out)


def t9_tail():
    tails = [np.array([[0.0, 3.5], [0.004, 7.0], [0.01, 10.5], [0.02, 14.0], [0.027, 17.243], [0.026, 17.22]]),   # 끝 2.3 cm 뒤로
             np.array([[0.0, 2.0], [0.05, 4.0], [0.1, 6.0], [0.12, 7.0], [0.12, 7.0], [0.121, 6.99]]),            # 정지 + 1 cm 뒤로
             np.array([[0.1, 2.0], [0.4, 4.0], [0.9, 6.0], [1.6, 8.0], [2.4, 9.8], [2.41, 9.79]])]               # 곡선 끝 꼬리
    for gt in tails:
        c = follow_scaled(gt, 1.3)
        dn, dold = D(c, gt), _old_lateral_dists(c, gt).mean()
        assert dn < 0.01, (dn, gt)
        assert dold > 0.1, dold                                              # 옛 규칙은 같은 후보를 벌했다
        p, rho = RL.progress_sym(c[-1], gt)
        assert abs(rho - 1.3) < 0.02 and abs(p - 0.7) < 0.02, (rho, p)
        print(f"  꼬리 GT: 1.3 배 따라감 D 새 {dn:.4f} m / 옛 {dold:.3f} m, ρ {rho:.3f}, p {p:.3f}")
    head = np.array([[0.0, -0.01], [0.0, 1.0], [0.0, 3.0], [0.0, 5.0], [0.0, 7.0], [0.0, 9.0]])                 # 시작이 1 cm 뒤로
    back = np.stack([np.zeros(6), -np.linspace(0.5, 3, 6)], -1)
    assert D(back, head) < 1e-9 and D(head + [0.5, 0], head) > 0.45
    print("9 정지 직전·시작 꼬리 반직선: 통과")


def t10_progress_sym():
    gt = straight()
    boxes, attr = scene()
    ys = [6.0, 12.0, 15.6, 24.0, 30.0]
    c = np.stack([np.stack([np.zeros(6), np.linspace(y / 6, y, 6)], -1) for y in ys])
    out = RL.frame_rewards_lateral(c, gt, boxes, attr)
    assert np.allclose(out["prog_ratio"], [0.5, 1.0, 1.3, 2.0, 2.5], atol=1e-12), out["prog_ratio"]
    assert np.allclose(out["progress_sym"], [0.5, 1.0, 0.7, 0.0, 0.0], atol=1e-12), out["progress_sym"]
    assert np.allclose(out["r"], out["progress_sym"], atol=1e-12)                       # 충돌·횡 없음
    assert np.allclose(out["progress"], [0.5, 1, 1, 1, 1])                                 # 기존 progress 키는 그대로(G3 감시용)
    off = RL.frame_rewards_lateral(c, gt, boxes, attr, prog_sym=False)
    assert np.allclose(off["r"], off["progress"])
    cands = np.stack([np.stack([np.zeros(6), np.linspace(1, 6, 6)], -1), np.zeros((6, 2)), gt.copy(),
                      np.stack([np.full(6, 2.0), np.linspace(1, 6, 6)], -1), np.stack([np.zeros(6), -np.linspace(0.5, 3, 6)], -1)])
    for g_ in (gt, np.array([[0, 2], [0, 4], [0, 4], [1, 5], [2, 6], [3, 7]], float), arc()[0]):
        for x in cands:
            pb, _ = RW.progress_ratio(x[-1], g_)
            ps, rho = RL.progress_sym(x[-1], g_)
            if rho <= 1.0:
                assert abs(pb - ps) < 1e-12, (pb, ps, rho)
    p, _ = arc()
    po, rho = RL.progress_sym(follow_scaled(p, 1.5)[-1], p)
    assert abs(rho - 1.5) < 1e-6 and abs(po - 0.5) < 1e-6
    print("10 대칭 진행: 통과", np.round(out["progress_sym"], 3).tolist())


def main():
    t1_gt_zero(); t2_monotone(); t3_longitudinal_free(); t4_avoidance(); t5_stationary()
    c, gt, boxes, attr, out = t6_combination()
    t7_spawn(c, gt, boxes, attr, out)
    t8_advantage()
    t9_tail()
    t10_progress_sym()
    print("test_lateral_cpu: 10/10 통과")


if __name__ == "__main__":
    main()

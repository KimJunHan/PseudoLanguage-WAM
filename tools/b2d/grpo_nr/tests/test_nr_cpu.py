# 수정(2026-12-02): B2D NAVSIM 레시피 GRPO CPU 시험 — 새 파일.
"""python tools/b2d/grpo_nr/tests/test_nr_cpu.py  (hipad_bw env, OPENBLAS_CORETYPE=SkylakeX)"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
ROOT = HERE.parents[3]
for p in (ROOT, ROOT / "tools" / "navsim" / "grpo", ROOT / "tools" / "b2d" / "grpo", HERE.parent):
    sys.path.insert(0, str(p))
os.chdir(ROOT)
import ar1  # noqa: E402
import advantage as NAD  # noqa: E402
import b2d_adv_nr as ADN  # noqa: E402
import b2d_reward as RW  # noqa: E402
import b2d_reward_nr as RWN  # noqa: E402

W = dict(ep=5.0, ttc=10.0, lk=2.0, hc=2.0, ec=5.0)


def synth(rng, n=6):
    boxes = np.zeros((n, 9))
    boxes[:, 0] = rng.uniform(-6, 6, n); boxes[:, 1] = rng.uniform(2, 30, n)
    boxes[:, 3] = 4.5; boxes[:, 4] = 1.9; boxes[:, 6] = rng.uniform(-np.pi, np.pi, n)
    attr = np.zeros((n, 34))
    attr[:, :12] = rng.normal(0, 0.5, (n, 12)); attr[:, 12:18] = 1; attr[:, 27] = 14
    return RW.remap_eval_boxes(boxes), attr.astype(np.float32)


def lanes_straight():
    segs = []
    for x0 in (-3.5, 0.0, 3.5):
        for y in np.arange(-10, 60, 2.0):
            segs.append([[x0, y], [x0, y + 2.0]])
    return np.array(segs)


def t_hits():
    rng = np.random.default_rng(0)
    pm = RW.planning_metric()
    for _ in range(20):
        boxes, attr = synth(rng)
        occ = RW.occupancy(boxes, attr, pm)
        on = occ.cpu().numpy().astype(bool)
        for _ in range(10):
            x = np.cumsum(rng.normal([0, 2.5], [0.4, 1.5], (6, 2)), 0)
            a = RW.coll_steps(x, occ, pm)
            b = np.array([RWN.hits(x[t:t + 1], on[t:t + 1], pm)[0] for t in range(6)])
            assert (a == b).all(), (a, b)
    print("t_hits ok (평가기 evaluate_single_coll 과 일치)")


def t_reward():
    rng = np.random.default_rng(1)
    pm = RW.planning_metric()
    boxes, attr = synth(rng)
    gt = np.stack([np.zeros(6), 2.5 * np.arange(1, 7)], -1)
    K = 48 + 32
    x = gt[None] + rng.normal(0, 0.6, (K, 6, 2)).cumsum(1)
    x[0] = gt
    x[1] = gt + np.array([9.0, 0])                                            # 차로 밖(중심선 거리 > 2 m)
    ego = dict(v0=5.0, a0=0.0)
    o = RWN.frame_metrics(x, gt, boxes, attr, lanes_straight(), ego, None, pm, W)
    assert o["r"].shape == (K,) and np.isfinite(o["r"]).all() and (o["r"] >= 0).all() and (o["r"] <= 1).all()
    assert o["subscores"][1, 1] == 0 and o["fail_idx"][1, 2] == 0, o["fail_idx"][1]
    assert np.isnan(o["ec"]).all()
    # 보상 = NAVSIM weighted_reward 그대로
    assert np.allclose(o["r"], NAD.weighted_reward(o["subscores"], o["ec"], W))
    assert abs(o["r_human"] - 1.0) < 1e-12
    # EC: 같은 궤적을 0.1 s 앞에서 이어 받으면 1
    prev = dict(origin=np.array([0, -0.25]), traj=gt - np.array([0, 0.25]), dt=0.1)
    ec = RWN.ec_values(gt[None], prev)
    assert ec[0] == 1.0, ec
    # 사람 필터: GT 가 차로 밖이면 dac 모두 1
    gt2 = gt + np.array([9.0, 0])
    o2 = RWN.frame_metrics(x[:4] + np.array([9.0, 0]), gt2, boxes, attr, lanes_straight(), ego, None, pm, W)
    assert o2["filtered"]["dac"] and (o2["subscores"][:, 1] == 1).all()
    print("t_reward ok", dict(r_mean=float(o["r"].mean()), sub=o["subscores"].mean(0).round(3).tolist()))


def t_axis():
    mu = np.stack([np.full(6, 0.4), 2.5 * np.arange(1, 7)], -1)[None]
    E, fr = RWN.lane_axis(mu, lanes_straight())
    assert fr == 1.0 and np.allclose(E[0, :, 0], [0, 1]) and np.allclose(E[0, :, 1], [-1, 0])
    E2, fr2 = RWN.lane_axis(mu, np.zeros((0, 2, 2)))
    assert fr2 == 0.0
    # 반대 방향 차선은 축으로 쓰지 않는다
    rev = lanes_straight()[:, ::-1]
    _, fr3 = RWN.lane_axis(mu, rev)
    assert fr3 == 0.0
    print("t_axis ok")


def _dense(P, D, segs, cos_min=0.5):
    a, b = segs[:, 0], segs[:, 1]; d = b - a; L2 = (d ** 2).sum(-1); u = d / np.sqrt(L2)[:, None]
    t = np.clip(((P[:, None] - a[None]) * d[None]).sum(-1) / L2[None], 0, 1)
    dist = np.sqrt(((P[:, None] - (a[None] + t[..., None] * d[None])) ** 2).sum(-1))
    ok = (D[:, None] * u[None]).sum(-1) >= cos_min
    return dist, ok, u


def t_near():
    """KD 후보 판(_pairs)이 전체 거리 행렬과 같은 결과(5 m 안)를 내는지 — 무작위 2 m 조각 차선."""
    rng = np.random.default_rng(3)
    for _ in range(5):
        starts = rng.uniform(-30, 30, (300, 2)); ang = rng.uniform(-np.pi, np.pi, 300)
        segs = np.stack([starts, starts + rng.uniform(0.2, 2.0, (300, 1)) * np.stack([np.cos(ang), np.sin(ang)], -1)], 1)
        mu = rng.uniform(-25, 25, (48, 6, 2))
        E, fr = RWN.lane_axis(mu, segs)
        P = mu.reshape(-1, 2); Dm = __import__("b2d_policy").ego_axis_basis_b2d(mu)[..., 0, :].reshape(-1, 2)
        dist, ok, u = _dense(P, Dm, segs)
        m = np.where(ok & (dist <= 5.0), dist, np.inf)
        has = np.isfinite(m.min(1))
        assert abs(fr - has.mean()) < 1e-12
        ref = np.where(has[:, None], u[m.argmin(1)], Dm)
        assert np.allclose(E.reshape(-1, 2, 2)[:, 0], ref)
        da, dd = RWN.seg_dist_dir(P, Dm, segs)
        rda, rdd = dist.min(1), np.where(ok, dist, np.inf).min(1)
        assert np.allclose(np.minimum(da, 5.0), np.minimum(rda, 5.0)) and np.allclose(np.minimum(dd, 5.0), np.minimum(rdd, 5.0))
    print("t_near ok (KD 후보 = 전체 행렬, 5 m 상한 안)")


def t_adv():
    rng = np.random.default_rng(2)
    M, G = 4, 8
    K = 48 + M * G
    out = dict(r=rng.uniform(0, 1, K), fail_idx=np.full((K, 7), -1), fail_wp=np.full((K, 7), -1), coll_front=np.zeros(K, bool),
               min_obj_dist_fs_m=rng.uniform(0, 10, K), lat_dev_wp_m=rng.uniform(0, 1, K))
    out["fail_idx"][50, 0] = out["fail_wp"][50, 0] = 3
    mu = rng.normal(size=(48, 6, 2))
    sc = ADN.build_scene("t", out, M, G, mu, np.zeros((6, 2)), 1.0)
    r = ADN.scene_advantage(sc, "Full", None)
    assert r["A"].shape == (M, G, 6, 2) and (r["stage"] == 1).all()
    assert np.allclose(r["w"].sum(-1), 6.0)
    assert r["ftype"][0, 2] == "collision_side" and r["src"][0, 2] == "prior/table"
    assert r["cls_target"].shape == (48,) and abs(r["cls_target"].sum() - 1) < 1e-9
    # ③: 모두 0 → 사람 안내
    out3 = dict(out, r=np.zeros(K))
    r3 = ADN.scene_advantage(ADN.build_scene("t", out3, M, G, mu, np.ones((6, 2)), 0.8), "Full", None)
    assert (r3["stage"] == 3).all() and r3["Lg"]["source"] == "human" and abs(r3["Lg"]["weight"] - 0.08) < 1e-12
    # ④: 모두 같고 > 0 → c
    out4 = dict(out, r=np.full(K, 0.7))
    r4 = ADN.scene_advantage(ADN.build_scene("t", out4, M, G, mu, np.ones((6, 2)), 1.0), "Full", None)
    assert (r4["stage"] == 4).all() and np.abs(r4["A"]).sum() > 0
    # NAVSIM 원 모듈의 T 는 그대로 8
    assert NAD.T == 8 and ADN.AD.T == 6
    print("t_adv ok")


def t_cfg():
    from mmcv import Config
    for s in (0, 1, 2):
        base = Config.fromfile(f"configs/navsim/v2_teacher/grpo_safe_20261116/full_s{s}.py").grpo
        c = Config.fromfile(f"configs/b2d/v2_teacher/grpo_nr_20261202/full_s{s}.py").grpo
        diff = sorted(k for k in set(base) | set(c) if base.get(k) != c.get(k))
        exp = ["accum", "g3_ep_drop", "g3_prog_drop"] + (["workers"] if s == 2 else [])
        assert diff == exp, diff   # NAVSIM safe full_s2 는 데이터로더 workers=6(자원 값, 학습 수식 무관) — B2D 는 12 유지
    print("t_cfg ok — NAVSIM safe 와 다른 키: accum(스트림 그룹), g3_ep_drop→g3_prog_drop(감시 지표 이름), s2 workers(자원)")


if __name__ == "__main__":
    t_hits(); t_reward(); t_axis(); t_near(); t_adv(); t_cfg()
    print("전부 통과")

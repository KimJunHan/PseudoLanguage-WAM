# 수정(2026-12-02): 통일 GRPO CPU 단위 시험 — 새 파일. 실행: OPENBLAS_CORETYPE=SkylakeX CUDA_VISIBLE_DEVICES="" python tools/grpo_unified/tests/test_unified_cpu.py [--lanes]
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / "tools" / "b2d" / "grpo"), str(ROOT / "tools" / "navsim" / "grpo"), str(ROOT)]
os.chdir(ROOT)
import unified as U  # noqa: E402

N_OK = 0


def ok(name):
    global N_OK
    N_OK += 1
    print(f"[통과] {name}", flush=True)


def t_axis():
    T = 6
    mu = np.stack([np.stack([np.zeros(T), np.arange(1, T + 1) * 2.0], -1)])          # B2D 식 +y 전진 직선
    E0 = U.ego_axis(mu, np.pi / 2)
    assert np.allclose(E0[0, :, 0], [0, 1]) and np.allclose(E0[0, :, 1], [-1, 0])
    # 지도 없음 → 자차 축과 같음
    E, f = U.pred_map_axis(mu, np.zeros((0, 20, 2)), np.zeros((0, 4)), (0, 1, 2, 3), 0.4, 3.5, np.pi / 2)
    assert f == 0.0 and np.allclose(E, E0)
    # 오른쪽 1 m 에 30° 기운 선(역방향 점열) → 접선 = 선 방향, 부호는 전진 쪽
    th = np.deg2rad(60)
    s = np.linspace(-20, 40, 20)
    line = np.stack([1 + s * np.cos(th), s * np.sin(th)], -1)[::-1]
    pts = line[None]
    E, f = U.pred_map_axis(mu, pts, np.array([[0.9, 0, 0, 0]]), (0, 1, 2, 3), 0.4, 50.0, np.pi / 2)
    assert f == 1.0 and np.allclose(E[0, :, 0], [np.cos(th), np.sin(th)]), E[0, :, 0]
    assert np.allclose((E[0, :, 0] * E[0, :, 1]).sum(-1), 0) and np.allclose(np.linalg.norm(E[0, :, 1], axis=-1), 1)
    assert np.allclose(E[0, :, 1], [-np.sin(th), np.cos(th)])                         # 왼쪽 법선(ar1 규약)
    # 점수 문턱 아래·다른 클래스·반경 밖 → 자차 축
    for sc, ids, rad in (([[0.3, 0, 0, 0]], (0, 1, 2, 3), 50.0), ([[0.9, 0, 0, 0]], (3,), 50.0), ([[0.9, 0, 0, 0]], (0,), 0.01)):
        E, f = U.pred_map_axis(mu, pts, np.array(sc), ids, 0.4, rad, np.pi / 2)
        assert f == 0.0 and np.allclose(E, E0), (sc, ids, rad)
    # NAVSIM 식 +x 전진, 정지 모드 → +x
    E = U.ego_axis(np.zeros((1, 8, 2)), 0.0)
    assert np.allclose(E[0, :, 0], [1, 0])
    ok("축: 지도 접선·부호·왼쪽 법선·자차 축 되돌림·정지 모드")


def t_reward():
    # NAVSIM 공식 EPDMS 가중과 advantage.weighted_reward(기존 구현) 일치
    import advantage as AD
    rng = np.random.default_rng(0)
    sub = rng.random((50, 8)); sub[:, :4] = rng.integers(0, 2, (50, 4)); sub[:5, 0] = 0.5
    ec = rng.integers(0, 2, 50).astype(float); ec[:10] = np.nan
    w = dict(ep=5.0, ttc=5.0, lk=2.0, hc=2.0, ec=2.0)
    soft = np.concatenate([sub[:, 4:8], ec[:, None]], 1)
    r1 = U.product_reward(sub[:, :4], soft, [5, 5, 2, 2, 2])
    r2 = AD.weighted_reward(sub, ec, w)
    assert np.allclose(r1, r2), np.abs(r1 - r2).max()
    # B2D: 관문 2 × progress
    g = np.array([[1, 1], [0, 1], [1, 0]], float)
    assert np.allclose(U.product_reward(g, np.array([[0.7], [0.7], [0.7]]), [5.0]), [0.7, 0, 0])
    assert list(U.first_fail(np.array([[-1, -1], [3, 1], [-1, 4]]))) == [-1, 1, 4]
    ok("보상 곱 형식: NAVSIM 공식 가중 = weighted_reward(50 후보, EC NaN 포함), B2D 관문×진행, j_f")


def t_adv():
    T = 8
    w = U.prior_w(3, T)
    assert abs(w.sum() - T) < 1e-9 and w.argmax() == 3 and np.allclose(w[6:], w[6]) and w[6] < w[0]
    assert np.allclose(U.prior_w(-1, T), 1)
    r = np.array([[1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]], float)
    jf = np.array([[-1, 2, -1, 5], [-1] * 4])
    mu = np.zeros((16, T, 2))
    o = U.scene_advantage(r, jf, np.linspace(0, 1, 16), mu, T)
    assert list(o["stage"]) == [1, 2]
    assert np.allclose(o["Ahat"][0], [2 / 3, -2 / 3, 2 / 3, -2 / 3]) and np.allclose(o["Ahat"][1], 0)
    assert np.allclose(o["A"][0, 1, :, 0], -2 / 3 * U.prior_w(2, T)) and np.allclose(o["A"][0, 0, :, 1], 2 / 3)
    assert o["Lg"] is None and o["cls_valid"] and abs(o["cls_target"].sum() - 1) < 1e-9 and o["cls_target"].argmax() == 15
    # ③ 모두 0 → 사람 궤적 안내, ④ 모두 같고 > 0 → A = 0
    tau = np.ones((T, 2)); mu2 = np.zeros((16, T, 2)); mu2[7] = 1.0
    o = U.scene_advantage(np.zeros((4, 8)), -np.ones((4, 8), int), np.zeros(16), mu2, T, human_traj=tau, r_human=0.9)
    assert (o["stage"] == 3).all() and o["Lg"]["q_star"] == 7 and abs(o["Lg"]["weight"] - 0.09) < 1e-12
    o = U.scene_advantage(np.full((4, 8), 0.8), -np.ones((4, 8), int), np.zeros(16), mu2, T)
    assert (o["stage"] == 4).all() and not o["A"].any()
    o = U.scene_advantage(np.zeros((4, 8)), -np.ones((4, 8), int), np.zeros(16), mu2, T, cls_invalid=True)
    assert not o["cls_valid"]
    ok("이점: 사전 커널 Σw=T·RLOO·단계 ①②③④·L_g·L_cls 목표")


def t_b2d_reward():
    import b2d_reward_u as RWU
    T = 6
    gt = np.stack([np.zeros(T), np.arange(1, T + 1) * 2.0], -1)
    yy = np.arange(-10, 41, 2.0)
    segs = np.stack([np.stack([np.zeros(len(yy) - 1), yy[:-1]], -1), np.stack([np.zeros(len(yy) - 1), yy[1:]], -1)], 1)   # 중심선 = y 축(2 m 조각)
    c = np.stack([gt, gt + [3.0, 0], gt * [1, 0.5]])                                   # 그대로 / 오른쪽 3 m(이탈) / 절반 진행
    o = RWU.frame_rewards_u(c, gt, np.zeros((0, 9)), np.zeros((0, 34)), segs)
    assert np.allclose(o["r"], [1.0, 0.0, 0.5]), o["r"]
    assert list(o["first_new_off"]) == [-1, 0, -1] and list(o["jf"]) == [-1, 0, -1]
    # GT 자신이 이탈한 경유점은 세지 않음
    gt2 = gt + [3.0, 0]
    o = RWU.frame_rewards_u(np.stack([gt2]), gt2, np.zeros((0, 9)), np.zeros((0, 34)), segs)
    assert o["no_new_off"][0] and o["r"][0] == 1.0
    o = RWU.frame_rewards_u(c, gt, np.zeros((0, 9)), np.zeros((0, 34)), np.zeros((0, 2, 2)))
    assert np.allclose(o["r"], o["r_old"])
    ok("B2D 보상: 새 이탈 관문·GT 이탈 제외·중심선 없음 = 기존 보상")


def t_lanes():
    """LaneStore 변환 = common_b2d.center_lanes(실제 지도·train 첫 프레임 몇 개): 같은 점에서 최근접 거리 일치."""
    import pickle  # 저장소 자체 info pkl
    import b2d_reward_u as RWU
    sys.path.insert(0, str(ROOT / "tools" / "b2d_teacher_rerank"))
    import common_b2d as C
    ls = RWU.LaneStore("data/infos/b2d_map_infos.pkl")
    maps = pickle.load(open("data/infos/b2d_map_infos.pkl", "rb"))
    infos = pickle.load(open("data/infos/b2d_infos_train.pkl", "rb"))
    rng = np.random.default_rng(1)
    big = [i for i, x in enumerate(infos) if x["town_name"] in ("Town12", "Town13")]
    import time
    for i in list(rng.choice(len(infos), 5, replace=False)) + list(rng.choice(big, 3, replace=False)):
        inf = infos[int(i)]
        w2l = np.asarray(inf["sensors"]["LIDAR_TOP"]["world2lidar"], np.float64)
        P = rng.uniform([-15, -5], [15, 40], (200, 2))
        t0 = time.time()
        a = ls.get(inf["town_name"], w2l, P)
        print(f"  {inf['town_name']}: 질의 {time.time() - t0:.3f}s, 선분 {len(a)}", flush=True)
        b = C.center_lanes(maps[inf["town_name"]], w2l, np.linalg.inv(w2l)[0:2, 3])
        da, _ = RWU.lane_dist(P, a)
        db, _ = C.lane_dist(P, b)
        dn, _ = RWU.lane_dist_near(P, a)
        assert ((dn > RWU.D_OFF) == (db > RWU.D_OFF)).all() and np.allclose(dn[db <= RWU.D_OFF], da[db <= RWU.D_OFF])
        t0 = time.time(); RWU.lane_dist_near(rng.uniform([-15, -5], [15, 40], (480, 2)), a); tn = time.time() - t0
        print(f"  lane_dist_near 480 점 {tn:.3f}s", flush=True)
        # 이탈 판정(> D_OFF)이 같고, D_OFF 안 거리는 값까지 같다(float32 저장 → 1 mm 허용)
        assert ((da > RWU.D_OFF) == (db > RWU.D_OFF)).all()
        near = db <= RWU.D_OFF + 0.5
        assert np.allclose(da[near], db[near], atol=1e-3), np.abs(da[near] - db[near]).max()
    ok("LaneStore 격자 질의 = common_b2d.center_lanes (8 프레임 — Town12/13 3 개 포함, 200 점: 이탈 판정 일치·근거리 거리 1 mm)")


def t_cfg():
    from mmcv import Config
    n = Config.fromfile("configs/grpo_unified/navsim_s0.py").grpo
    b = Config.fromfile("configs/grpo_unified/b2d_s0.py").grpo
    diff = {k for k in set(n) | set(b) if n.get(k) != b.get(k)}
    assert diff == {"accum", "g3_ep_drop", "g3_prog_drop", "reward_weights"}, diff
    assert n["reward_weights"] == dict(ep=5.0, ttc=5.0, lk=2.0, hc=2.0, ec=2.0) and n["accum"] == 6 and b["accum"] == 4
    for s in (1, 2):
        for d in ("navsim", "b2d"):
            x = Config.fromfile(f"configs/grpo_unified/{d}_s{s}.py").grpo
            y = dict(Config.fromfile(f"configs/grpo_unified/{d}_s0.py").grpo)
            y["seed"] = s
            assert dict(x) == y
    ok(f"config: NAVSIM·B2D 차이 = {sorted(diff)} 만, 시드 파일은 seed 만 다름")


if __name__ == "__main__":
    t_axis(); t_reward(); t_adv(); t_b2d_reward(); t_cfg()
    if "--lanes" in sys.argv:
        t_lanes()
    print(f"=== 통일 GRPO CPU 시험 {N_OK} 개 통과 ===")

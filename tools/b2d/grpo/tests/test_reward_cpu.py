# 수정(2026-11-12): B2D GRPO 보상 CPU 단위 시험(손으로 만든 장면) — 새 파일.
"""손으로 만든 장면으로 b2d_reward 를 시험한다(CPU, GPU 불필요).
  1 충돌 대 무충돌(측면 물체로 꺾어 들어가는 후보 → r 0, GT 그대로 → r 1)
  2 진행 0 / 0.5 / 1 (+ 끝 너머 1, 원점 뒤 0, 횡 이동 끝점은 사영)
  3 GT 도 충돌하는 시점은 "새 충돌" 이 아니다 / GT 가 충돌하지 않는 시점의 충돌만 새 충돌
  4 정지 GT(S < 1 m) → 진행 1, 충돌만 판정
  5 꺾인 GT 폴리라인의 호 길이 사영
  6 평가기 대조: 시점별 새 충돌 = PlanningMetric.evaluate_coll 의 obj_box_col 합(같은 점유·같은 GT)
  7 remap_eval_boxes = sparse_head.compute_planner_metric_stp3 의 remap(같은 입력 → 같은 값)
사용: PYTHONPATH=. python tools/b2d/grpo/tests/test_reward_cpu.py
"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE.parent))
import b2d_reward as R  # noqa: E402

VEH = 14   # PlanningMetric.category_index['vehicle'] 첫 값


def obj(x, y, w=2.0, l=4.0, vx=0.0, vy=0.0, cat=VEH):
    """평가기 입력 형식(remap 뒤 boxes 1 행, attr 1 행). 물체는 미래에 (vx, vy)/0.5 s 씩 움직인다(마스크 6 개 모두 1).
    boxes yaw = −π/2 → get_label 안에서 −(yaw + π/2) = 0: 길이 l 이 라이다 x 축을 따른다."""
    box = np.array([x, y, 0.0, w, l, 1.5, -np.pi / 2, 0.0, 0.0], np.float32)
    attr = np.zeros(34, np.float32)
    attr[:12] = np.tile([vx, vy], 6)        # 시점별 변위(get_label 이 누적)
    attr[12:18] = 1.0                       # 미래 마스크
    attr[27] = cat                          # 유형(lcf_feat[8])
    return box, attr


def scene(*objs):
    if not objs:
        return np.zeros((0, 9), np.float32), np.zeros((0, 34), np.float32)
    b, a = zip(*objs)
    return np.stack(b), np.stack(a)


def straight(step=2.0, n=6, x=0.0):
    return np.stack([np.full(n, x), step * np.arange(1, n + 1)], -1)


def t1_collision_vs_none():
    gt = straight()                                   # y = 2..12
    boxes, attr = scene(obj(5.0, 6.0))                # 옆 차로(횡 5 m) 정지 차량
    swerve = np.stack([[0, 1, 3, 5, 5, 5], gt[:, 1]], -1).astype(float)
    out = R.frame_rewards(np.stack([gt, swerve]), gt, boxes, attr)
    assert not out["gt_coll"].any(), out["gt_coll"]
    assert out["r"][0] == 1.0 and out["no_new_coll"][0], out
    assert not out["no_new_coll"][1] and out["r"][1] == 0.0, out
    assert out["progress"][1] == 1.0                  # 진행은 높아도 충돌이면 0(곱)
    assert out["first_new_coll"][1] >= 2 and out["first_new_coll"][0] == -1
    print("1 충돌 대 무충돌: 통과", out["new_coll_step"][1].astype(int).tolist())


def t2_progress():
    gt = straight()                                   # S = 12
    boxes, attr = scene()
    c = {"0.5": np.stack([np.zeros(6), np.linspace(1, 6, 6)], -1), "0": np.zeros((6, 2)), "1": gt.copy(),
         "over": np.stack([np.zeros(6), np.linspace(4, 20, 6)], -1), "lat": np.stack([np.full(6, 2.0), np.linspace(1, 6, 6)], -1),
         "back": np.stack([np.zeros(6), -np.linspace(0.5, 3, 6)], -1)}
    out = R.frame_rewards(np.stack(list(c.values())), gt, boxes, attr)
    exp = [0.5, 0.0, 1.0, 1.0, 0.5, 0.0]
    assert np.allclose(out["progress"], exp, atol=1e-12), out["progress"]
    assert np.allclose(out["r"], exp, atol=1e-12)
    print("2 진행 0/0.5/1(+끝 너머·횡·뒤): 통과", out["progress"].tolist())


def t3_new_collision_only():
    gt = straight()                                   # y = 2,4,...,12
    boxes, attr = scene(obj(0.0, 8.0))                # GT 경로 위 정지 차량 → GT 도 몇 시점 충돌
    same = gt.copy()
    stay = np.stack([np.zeros(6), [2, 4, 6, 8, 8, 8]], -1).astype(float)
    out = R.frame_rewards(np.stack([same, stay]), gt, boxes, attr)
    g = out["gt_coll"]
    assert g.any() and not g.all(), g                 # GT 가 일부 시점에서 충돌
    assert out["no_new_coll"][0] and out["r"][0] == 1.0, out   # GT 와 같은 궤적 → 새 충돌 없음
    cs = R.coll_steps(stay, R.occupancy(boxes, attr))
    assert np.array_equal(out["new_coll_step"][1], cs & ~g)
    assert (cs & ~g).any(), (cs, g)                   # GT 가 지나간 뒤 그 자리에 머문 시점 = 새 충돌
    assert out["r"][1] == 0.0
    print("3 GT 충돌 시점 제외(새 충돌만): 통과 GT", g.astype(int).tolist(), "후보", cs.astype(int).tolist())


def t4_stationary_gt():
    gt = np.zeros((6, 2)) + np.array([0.0, 0.1]) * np.arange(1, 7)[:, None] / 6   # 끝 0.1 m, S = 0.1 < 1
    boxes, attr = scene(obj(0.0, 12.0))
    stay = np.zeros((6, 2))
    go = straight(1.0)                                # y = 1..6 — 장애물(y 11..13 점유, 자차 앞 끝 = y + 2.54) 앞에서 멈춤 → 무충돌
    crash = straight(2.0)                             # y 끝 12 → 충돌
    out = R.frame_rewards(np.stack([stay, go, crash]), gt, boxes, attr)
    assert out["stationary"] and out["S"] < R.S_MIN
    assert np.allclose(out["progress"], 1.0)
    assert out["r"].tolist() == [1.0, 1.0, 0.0], out["r"]
    p, info = R.progress_ratio(np.array([0.0, 0.0]), np.zeros((6, 2)))
    assert p == 1.0 and info["stationary"] and info["S"] == 0.0   # 완전 정지(길이 0 선분만)
    print("4 정지 GT: 통과", out["r"].tolist())


def t5_polyline():
    gt = np.array([[0, 2], [0, 4], [0, 6], [2, 6], [4, 6], [6, 6]], float)   # S = 12
    p, info = R.progress_ratio(np.array([4.0, 6.5]), gt)
    assert abs(p - 10 / 12) < 1e-12 and info["k_star"] == 4, (p, info)
    p2, _ = R.progress_ratio(np.array([-1.0, 3.0]), gt)                      # 첫 직선 옆
    assert abs(p2 - 3 / 12) < 1e-12, p2
    gt2 = np.array([[0, 2], [0, 2], [0, 4], [0, 4], [0, 6], [0, 6]], float)  # 정지 구간(길이 0 선분) 섞임, S = 6
    p3, _ = R.progress_ratio(np.array([0.0, 3.0]), gt2)
    assert abs(p3 - 0.5) < 1e-12, p3
    print("5 꺾인·정지 구간 GT 사영: 통과", p, p2, p3)


def t6_evaluator_match():
    import torch
    rng = np.random.default_rng(0)
    pm = R.planning_metric()
    n = 0
    for it in range(40):
        objs = [obj(rng.uniform(-6, 6), rng.uniform(-2, 25), rng.uniform(1.5, 2.5), rng.uniform(3, 5), rng.normal(0, 1),
                    rng.normal(0, 1), cat=int(rng.choice([VEH, 2]))) for _ in range(rng.integers(1, 6))]
        boxes, attr = scene(*objs)
        gt = np.cumsum(np.stack([rng.normal(0, 0.3, 6), rng.uniform(0, 3, 6)], -1), 0)
        cands = gt[None] + np.cumsum(rng.normal(0, 0.6, (8, 6, 2)), 1)
        out = R.frame_rewards(cands, gt, boxes, attr, pm)
        occ = R.occupancy(boxes, attr, pm)
        for i in range(len(cands)):
            _, box_sum = pm.evaluate_coll(torch.from_numpy(cands[i:i + 1].astype(np.float32)),
                                          torch.from_numpy(gt[None].astype(np.float32)), occ[None])
            assert np.array_equal(box_sum.numpy().astype(bool), out["new_coll_step"][i]), (it, i)
            n += int(out["new_coll_step"][i].any())
    print(f"6 평가기 obj_box_col 대조: 통과(320 후보, 새 충돌 후보 {n})")
    assert n > 0


def t7_remap():
    import copy
    rng = np.random.default_rng(1)
    b = rng.normal(0, 3, (5, 9))
    gtb = __import__("torch").from_numpy(b.copy())
    temp = copy.deepcopy(gtb[:, 3]); gtb[:, 3] = gtb[:, 4]; gtb[:, 4] = temp; gtb[:, 6] = -gtb[:, 6] - np.pi / 2   # sparse_head 84–92 행
    assert np.allclose(R.remap_eval_boxes(b), gtb.numpy().astype(np.float32))
    print("7 remap = compute_planner_metric_stp3: 통과")


if __name__ == "__main__":
    os.chdir(HERE.parents[3])
    for f in (t1_collision_vs_none, t2_progress, t3_new_collision_only, t4_stationary_gt, t5_polyline, t6_evaluator_match, t7_remap):
        f()
    print("test_reward_cpu: 7/7 통과")

# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-02): 데이터셋 공통 선택 스택 — EC 라벨을 NAVSIM 공식 정의(PDM 시뮬레이터 상태 + two_frame_extended_comfort)로 계산.
"""EC 정답이 없는 데이터셋(nuScenes·B2D)도 NAVSIM 과 같은 EC 정의를 쓰도록: 후보 경유점(자차 좌표, x 전진)을 navsim PDMSimulator(LQR 추종 +
운동학 자전거 모형, 0.1 s)로 상태 배열로 바꾸고, 연속 두 프레임 쌍에 tools/navsim/ec_consistency/ec_lib.pair_ec_matrix(공식 규칙) 를 적용한다.
초기 자차 상태 = 후축 원점·자차 속도·가속도(데이터셋 ego 상태), 조향 0. 후보 길이 T·간격 dt 는 자료에서 읽는다(nuScenes 6 × 0.5 s → 30 걸음).
(경유점 유한 차분 EC 는 저크가 0.5 s 경유점 잡음에 지배돼 통과율 ≈ 0 이었다 → 원인이 '시뮬 상태 없이 미분'이므로 공식 정의 그대로 시뮬레이션해 해결.)
사용(navsim env): $NAVSIM_PY tools/selstack/adapters/ec_pdm.py --D results/rebaseline_scenereset_20261203/selstack/nusc/D_s0_val.npz [--workers 16]
산출: 같은 폴더 EC_<D 이름>.npz (EC (n,K,K) 현재 m × 직전 j, 직전 없음 NaN; ec_pass_rate)
"""
import argparse
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "ec_consistency"))
_W = {}


def _init(T, dt):
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    n = int(round(T * dt / 0.1))
    sp = TrajectorySampling(num_poses=n, interval_length=0.1)
    _W.update(T=T, dt=dt, sp=sp, ap=TrajectorySampling(num_poses=T, interval_length=dt), sim=PDMSimulator(sp), vp=get_pacifica_parameters())


def _states(args):
    """한 token: poses (K,T,3) x 전진 자차 좌표, ego (v, a) → 시뮬 상태 (K, n+1, S)."""
    poses, v, a = args
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
    ego0 = EgoState.build_from_rear_axle(StateSE2(0.0, 0.0, 0.0), StateVector2D(float(v), 0.0), StateVector2D(float(a), 0.0), 0.0,
                                         TimePoint(0), _W["vp"])
    cs = [get_trajectory_as_array(transform_trajectory(Trajectory(p.astype(np.float32), _W["ap"]), ego0), _W["sp"], ego0.time_point)
          for p in poses]
    return np.asarray(_W["sim"].simulate_proposals(np.stack(cs, 0), ego0), np.float64)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--D", required=True); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--frame_dt", type=float, default=0.5)
    a = ap.parse_args()
    import ec_lib as E
    t0 = time.time()
    z = np.load(a.D)
    P = z["poses"].astype(np.float64); prev = z["prev"]; ego = z["ego"]
    n, K, T = P.shape[:3]
    v = np.hypot(ego[:, 3], ego[:, 4]); acc = np.hypot(ego[:, 5], ego[:, 6])
    with get_context("fork").Pool(a.workers, initializer=_init, initargs=(T, 0.5)) as pool:
        S = pool.map(_states, [(P[i], v[i], acc[i]) for i in range(n)], chunksize=16)
    EC = np.full((n, K, K), np.nan)
    for i in np.where(prev >= 0)[0]:
        EC[i], _ = E.pair_ec_matrix(S[i], S[prev[i]], a.frame_dt)
    out = os.path.join(os.path.dirname(a.D), "EC_" + os.path.basename(a.D))
    np.savez(out, tokens=z["tokens"], EC=EC)
    print(f"[ec_pdm] {a.D}: n {n} K {K} T {T}, EC 통과율 {np.nanmean(EC):.3f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

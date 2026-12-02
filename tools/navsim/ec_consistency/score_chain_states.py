# 신규(2026-11-23): EC 일관성 선택 — navtrain 사슬 덤프의 16 후보 채점 + PDM 시뮬레이션 상태 저장. 기존 소스 무수정.
"""tools/navsim/headroom/score_modes.py 와 같은 채점(grpo_scorer.score_token, margins=True, guide=False, navtrain 지표 캐시, 사람 필터,
EC 가중 0)에 더해, 두 프레임 확장 승차감(EC)을 어떤 후보 쌍으로든 계산할 수 있도록 **16 후보 전부의 PDM 시뮬레이션 상태**를 저장한다.
상태 = 공식 pdm_score 와 같은 경로: get_trajectory_as_array(transform_trajectory(후보)) → PDMSimulator.simulate_proposals([PDM 참조, 후보 16])
  (score_token 안 묶음과 같은 구성). score_token(ec_req keep_idx=sel) 이 돌려준 선택 후보 상태와 비트 동일함을 token 마다 단언.
공식 EC(scene_aggregator._compute_two_frame_comfort)는 metric cache 의 timepoint.time_s 차로 겹침을 정하므로 start_time_s 도 저장한다.
산출(--out): scores.npz — tokens, sel, raw16, resc16, subscores (n,16,8), epdms (n,16; EC 제외 /14), multiplicative (n,16), fail_idx, cont,
  states16 (n,16,41,S) float64 전역 좌표, start_time_s (n,), log_name (n,), ego (n,7) = 후륜축 x, y, heading, vx, vy, ax, ay(지표 캐시
  ego_state; NAVSIM AgentInput ego_status 와 같은 출처 — 선택 규칙 입력으로는 속도·가속도·자차 자세(주행 거리계)만 쓴다), manifest.json.
실행: source scripts/navsim/navsim_env.sh && $NAVSIM_PY tools/navsim/ec_consistency/score_chain_states.py --modes <dir>/modes.npz --out <dir>/score --workers 12
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE.parent))
_S = {}


def _init(metric_cache):
    import grpo_scorer as GS
    GS._init_worker(True)
    _S.update(GS=GS, paths=GS.cache_paths(metric_cache))


def _job(job):
    tok, poses, sel = job
    GS = _S["GS"]
    W = GS._W
    mc = GS.load_cache(_S["paths"][tok])
    cands = GS._as_poses(poses)
    ego0 = mc.ego_state
    t0 = ego0.time_point
    pdm_states = GS.get_trajectory_as_array(mc.trajectory, W["sampling"], t0)
    cs = [GS.get_trajectory_as_array(GS.transform_trajectory(GS.Trajectory(v.astype(np.float32), W["agent_sampling"]), ego0),
                                     W["sampling"], t0) for v in cands]
    st = np.asarray(W["simulator"].simulate_proposals(np.stack([pdm_states] + cs, 0), ego0)[1:], np.float64)
    # 주의: 상태는 score_token **전에** 새로 읽은 지표 캐시로 계산한다. score_token 뒤에 같은 mc 로 다시 시뮬레이션하면 ~1e-15 차이가
    #   났다(11-23 실측 — score_token 이 mc 내부 객체를 건드림). 공식 pdm_score 도 새로 읽은 캐시에서 한 번 시뮬레이션하므로 이 순서가 공식과
    #   같다(스모크: 6 token × 선택 후보, 공식 pdm_score 반환 상태와 차 0.0, [참조, 후보] 2-묶음과 17-묶음 차 0.0).
    o = GS.score_token(mc, cands, True, guide=False, ec_req={"keep_idx": int(sel)})
    # 수정(2026-11-23): 비트 동일 단언 → 1e-9 허용. 같은 입력의 시뮬레이션이 풀 워커에서 드물게 ~1e-15 다르다(순차 실행 24/24 는 0.0,
    #   풀 실행에서만 매번 다른 token 1~2 개 — 배열 할당 위치에 따른 SIMD 합 순서 차이로 보이는 부동소수 비결정성, 공식 채점기도 같은 코드).
    #   EC 문턱(0.1~0.7)과 비교해 무시할 크기이며, 차이 최댓값을 token 마다 저장해 확인한다.
    dmax = float(np.abs(st[int(sel)] - o["keep_states"]).max())
    if not dmax <= 1e-9:
        raise RuntimeError(f"{tok}: 재계산한 선택 후보 상태가 score_token 과 {dmax} 다르다")
    ra = ego0.rear_axle
    ego = np.array([ra.x, ra.y, ra.heading, ego0.dynamic_car_state.rear_axle_velocity_2d.x, ego0.dynamic_car_state.rear_axle_velocity_2d.y,
                    ego0.dynamic_car_state.rear_axle_acceleration_2d.x, ego0.dynamic_car_state.rear_axle_acceleration_2d.y], np.float64)
    return tok, (np.asarray(o["subscores"]), np.asarray(o["epdms"]), np.asarray(o["multiplicative"]), np.asarray(o["fail_idx"]),
                 np.asarray(o["cont"]), st, float(o["start_time_s"]), str(mc.log_name), ego, dmax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metric-cache", default=os.path.join(os.environ.get("NAVSIM_EXP_ROOT", ""), "metric_cache_navtrain"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="스모크 전용: 앞 N token 만")
    a = ap.parse_args()
    if a.workers > 12:
        raise SystemExit("워커 상한 12(공용 CPU)")
    if "navtrain" not in a.metric_cache:
        raise SystemExit("navtrain 지표 캐시만(navtest/navhard 금지)")
    import grpo_scorer as GS
    z = np.load(a.modes)
    n = len(z["tokens"]) if a.limit <= 0 else min(a.limit, len(z["tokens"]))
    toks = [str(t) for t in z["tokens"][:n]]
    poses = z["poses16"][:n].astype(np.float64)
    sel, raw, resc = z["sel"][:n], z["raw16"][:n], z["resc16"][:n]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = {}
    with get_context("fork").Pool(a.workers, initializer=_init, initargs=(a.metric_cache,)) as pool:
        for j, r in enumerate(pool.imap_unordered(_job, list(zip(toks, poses, sel)), chunksize=4)):
            rows[r[0]] = r[1]
            if (j + 1) % 500 == 0:
                print(f"[채점] {j + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    if len(rows) != n:
        raise RuntimeError(f"채점 {len(rows)} ≠ {n}")
    st = [np.stack([rows[t][k] for t in toks]) for k in (0, 1, 2, 3, 4, 5)]
    np.savez(out / "scores.tmp.npz", tokens=np.array(toks, "U64"), sel=sel, raw16=raw, resc16=resc, subscores=st[0], epdms=st[1],
             multiplicative=st[2], fail_idx=st[3], cont=st[4], states16=st[5],
             start_time_s=np.array([rows[t][6] for t in toks]), log_name=np.array([rows[t][7] for t in toks], "U64"),
             ego=np.stack([rows[t][8] for t in toks]), state_recompute_maxdiff=np.array([rows[t][9] for t in toks]), subscore_names=np.array(GS.SUBSCORES), cont_names=np.array(GS.CONT))
    os.replace(out / "scores.tmp.npz", out / "scores.npz")
    (out / "manifest.json").write_text(json.dumps(dict(source=os.path.abspath(a.modes), n=n, limit=a.limit, metric_cache=a.metric_cache,
                                                       seconds=time.time() - t0, tool="tools/navsim/ec_consistency/score_chain_states.py",
                                                       scorer="grpo_scorer.score_token(margins=True, guide=False, ec_req keep_idx=sel) + 16 후보 상태",
                                                       epdms="NC·DAC·DDC·TLC × (5EP+5TTC+2LK+2HC)/14 (EC 미포함; EC 는 쌍 계산에서)"),
                                                  ensure_ascii=False, indent=1))
    print(f"[완료] {out} {n} 장면 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

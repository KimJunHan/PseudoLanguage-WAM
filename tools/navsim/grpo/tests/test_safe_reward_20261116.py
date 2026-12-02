# 수정(2026-11-16): 안전·승차감 가중 GRPO 보상(docs/grpo_navsim_safe_20261116.md) 시험 — 신규 파일(navsim env, CPU).
"""확인 항목(navtrain 덤프만 사용 — navtest·navhard 미사용)
  A. 기본 동작 비트 동일: 수정 전 채점기(backup/grpo_navsim_safe_pre_20261116/grpo_scorer.py)와 수정 후 채점기의 score_token
     (ec_req 없음, guide True/False)이 모든 출력 키에서 비트 동일. ec_req 를 줘도 기존 키는 비트 동일하고 새 키 3 개만 더해진다.
  B. EC 정확성: keep_states = 공식 pdm_score 단독 호출의 ego_simulated_states(비트 동일), ec = 공식
     SceneAggregator._compute_two_frame_comfort(공식 상태로 계산)와 후보마다 같음.
  C. 보상: weighted_reward(가중 5,5,2,2,0, EC NaN) = 채점기 epdms(비트 동일). 가중 5,5,2,2,2 + EC = 공식
     run_pdm_score_one_stage.compute_final_scores(공식 행으로 만든 표) 와 같음(≤ 1e-15). 새 가중(5,10,2,2,5) = 손 계산식.
  D. prev_token_map = 공식 infer_start_adjacent_mapping(지표 캐시 시각으로 만든 표) — 덤프 앞쪽 log 몇 개.
  E. 채점 서버 메시지: ec 없이 submit 하면 메시지·작업 tuple 이 종전과 같다(모의 객체).
  F. 통계(설계 근거 기록용, 판정 아님): 직전 프레임 배포 궤적 대비 EC 통과율 — ξ=0 16 모드, AR(1) 정책 표본(κ = g1.json).
사용: source scripts/navsim/navsim_env.sh && $NAVSIM_PY tools/navsim/grpo/tests/test_safe_reward_20261116.py --pairs 6
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import importlib.machinery
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/navsim"))
sys.path.insert(0, str(ROOT / "tools/navsim/grpo"))
import grpo_scorer as NEW  # noqa: E402
import advantage as AD  # noqa: E402
import ar1  # noqa: E402
import score_server as SS  # noqa: E402

BK = ROOT / "backup/grpo_navsim_safe_pre_20261116"


def _load(name, path):
    ld = importlib.machinery.SourceFileLoader(name, str(path))
    sp = importlib.util.spec_from_loader(name, ld)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


OLD = _load("grpo_scorer_old", BK / "grpo_scorer.py")
SS_OLD = _load("score_server_old", BK / "score_server.py")
GATES = ROOT / "results/grpo_navsim_vz0_b32_20261112/gates"
CACHE = "/home1/irteam/data-vol1/datasets/navsim/exp/metric_cache_navtrain"
INFOS = ROOT / "data/infos/navsim_20261019/navsim_navtrain.pkl"


def _eq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind == "f":
        return np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)


def same_out(o1, o2, keys=None):
    keys = keys or sorted(o1)
    assert set(keys) <= set(o2), set(keys) - set(o2)
    bad = [k for k in keys if not (_eq(o1[k], o2[k]) if not np.isscalar(o1[k]) else
                                   (o1[k] == o2[k] or (np.isnan(o1[k]) and np.isnan(o2[k]))))]
    return bad


def prev_map(infos, cache_toks):
    # train_loop.prev_token_map 은 torch 없는 함수지만 train_loop 모듈은 mmcv 쪽 import 를 한다 → 소스에서 함수만 떼어 실행
    src = (ROOT / "tools/navsim/grpo/train_loop.py").read_text()
    i0 = src.index("def prev_token_map(")
    i1 = src.index("\n# ----", i0)
    ns = {}
    exec(src[i0:i1], ns)
    return ns["prev_token_map"](infos, cache_toks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--stat-pairs", type=int, default=0, help="F 통계용 추가 쌍 수(0 이면 A–E 의 쌍만)")
    a = ap.parse_args()
    NEW._init_worker(True)
    OLD._init_worker(True)
    paths = NEW.cache_paths(CACHE)
    infos = pickle.load(open(INFOS, "rb"))   # 이 저장소가 만든 navtrain info(신뢰 파일)
    infos = infos["infos"] if isinstance(infos, dict) else infos
    pm = prev_map(infos, set(paths))
    z = np.load(GATES / "dump_full/dump.npz", allow_pickle=False)
    toks = [str(t) for t in z["tokens"]]
    idx = {t: i for i, t in enumerate(toks)}
    mu16, sel, top = z["mu16"], z["sel"], z["top"]
    kappa = json.load(open(GATES / "g1.json"))["kappa"]
    sig = ar1.sigma_table(kappa)
    from extract_pdm_centerlines import CenterlineStore
    store = CenterlineStore(str(ROOT / "data/navsim/grpo/pdm_centerlines_navtrain"))
    # 결정적 쌍 선택: 덤프 순서에서 직전 프레임도 덤프에 있는 현재 프레임을 일정 간격으로
    cand_cur = [t for t in toks if t in pm and pm[t] in idx]
    n_tot = a.pairs + a.stat_pairs
    step = max(1, len(cand_cur) // max(1, n_tot))
    pairs = [(pm[t], t) for t in cand_cur[::step][:n_tot]]
    print(f"[준비] 직전 프레임 쌍 후보 {len(cand_cur)} / 덤프 {len(toks)}, 사용 {len(pairs)}(시험 {a.pairs}), κ={kappa}")

    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.scene_aggregator import SceneAggregator
    from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores, infer_start_adjacent_mapping
    import pandas as pd
    W = NEW._W
    stat = dict(ec_det=[], ec_pol=[], ec_sel=[], n_def=0)
    for pi, (pt, ct) in enumerate(pairs):
        full = pi < a.pairs
        mc_p, mc_c = NEW.load_cache(paths[pt]), NEW.load_cache(paths[ct])
        ip, ic = idx[pt], idx[ct]
        cl = store.get(ct)
        m16 = mu16[ic].astype(np.float64)
        E = ar1.axis_basis(m16, cl["xyh"][:, :2].astype(np.float64), s_grid=store.s_grid, valid=cl["valid"])[0]
        pol = [ar1.sample_tau(m16[q], E[q], sig, ar1.sample_eta(0, 0, ct, int(q), 8)) for q in top[ic]]   # 학습과 같은 AR(1) 표본
        cands2 = np.concatenate([m16] + [p.reshape(-1, 8, 2) for p in pol], 0)                          # [16 ξ=0, 4×8 정책]
        cands = NEW._as_poses(cands2)                                     # (48, 8, 3)
        prev_plan = NEW._as_poses(mu16[ip][sel[ip]][None].astype(np.float64))
        # 직전 프레임: 배포 궤적 상태(새 채점기 keep_states)
        po = NEW.score_token(mc_p, NEW._as_poses(mu16[ip].astype(np.float64)), True, guide=False,
                             ec_req=dict(keep_idx=int(sel[ip]), prev_states=None, prev_time_s=None))
        assert np.isnan(po["ec"]).all()
        req = dict(keep_idx=int(sel[ic]), prev_states=po["keep_states"], prev_time_s=po["start_time_s"])
        o_new_ec = NEW.score_token(mc_c, cands, True, guide=True, ec_req=req)
        if full:
            # A. 기본 동작 비트 동일
            for guide in (False, True):
                o_old = OLD.score_token(mc_c, cands, True, guide=guide)
                o_new = NEW.score_token(mc_c, cands, True, guide=guide)
                assert set(o_old) == set(o_new), (set(o_old) ^ set(o_new))
                bad = same_out(o_old, o_new)
                assert not bad, f"A 실패 {ct} guide={guide}: {bad}"
                if guide:
                    bad = same_out(o_old, o_new_ec)
                    assert not bad, f"A(ec_req) 기존 키 불일치 {bad}"
                    assert set(o_new_ec) - set(o_old) == {"keep_states", "start_time_s", "ec"}
            # B. EC 정확성 — 공식 단독 호출 상태로 공식 집계기 함수 사용
            _, st_prev = pdm_score(mc_p, Trajectory(prev_plan[0].astype(np.float32), W["agent_sampling"]), W["sampling"],
                                   W["simulator"], W["scorer"], W["traffic"])
            assert np.array_equal(st_prev, po["keep_states"]), "B: 직전 배포 궤적 상태 ≠ 공식"
            rows, ec_off = [], []
            for k in range(len(cands)):
                r, st = pdm_score(mc_c, Trajectory(cands[k].astype(np.float32), W["agent_sampling"]), W["sampling"],
                                  W["simulator"], W["scorer"], W["traffic"])
                if k == sel[ic]:
                    assert np.array_equal(st, o_new_ec["keep_states"]), "B: keep_states ≠ 공식"
                df = pd.DataFrame({"start_time": [mc_c.timepoint.time_s, mc_p.timepoint.time_s],
                                   "ego_simulated_states": [st, st_prev]}, index=[ct, pt])
                agg = SceneAggregator(now_frame=ct, previous_frame=pt, score_df=df, proposal_sampling=W["sampling"])
                ec_off.append(float(agg._compute_two_frame_comfort(ct, pt)))
                r = r.copy()
                r["two_frame_extended_comfort"] = ec_off[-1]
                rows.append(r)
            ec_off = np.array(ec_off)
            assert np.array_equal(ec_off, o_new_ec["ec"]), f"B: ec {o_new_ec['ec']} ≠ 공식 {ec_off}"
            # C. 보상
            sub = o_new_ec["subscores"]
            r0 = AD.weighted_reward(sub, np.full(len(sub), np.nan), dict(ep=5, ttc=5, lk=2, hc=2, ec=0))
            assert np.array_equal(r0, o_new_ec["epdms"]), "C: 가중 (5,5,2,2,0) ≠ 채점기 epdms"
            r1 = AD.weighted_reward(sub, ec_off, dict(ep=5, ttc=5, lk=2, hc=2, ec=2))
            off = compute_final_scores(pd.concat(rows, ignore_index=True))["score"].to_numpy()
            assert np.max(np.abs(r1 - off)) <= 1e-15, f"C: 공식 가중 + EC ≠ 공식 compute_final_scores ({np.max(np.abs(r1 - off))})"
            w = dict(ep=5, ttc=10, lk=2, hc=2, ec=5)
            r2 = AD.weighted_reward(sub, ec_off, w)
            hand = sub[:, :4].prod(1) * (5 * sub[:, 4] + 10 * sub[:, 5] + 2 * sub[:, 6] + 2 * sub[:, 7] + 5 * ec_off) / 24.0
            assert np.max(np.abs(r2 - hand)) <= 1e-15
            r3 = AD.weighted_reward(sub, np.full(len(sub), np.nan), w)
            hand3 = sub[:, :4].prod(1) * (5 * sub[:, 4] + 10 * sub[:, 5] + 2 * sub[:, 6] + 2 * sub[:, 7]) / 19.0
            assert np.max(np.abs(r3 - hand3)) <= 1e-15
            print(f"[A·B·C 통과] {pt}→{ct}: K={len(cands)}, EC 통과 {ec_off.mean():.3f}, "
                  f"보상 평균 공식EC0 {o_new_ec['epdms'].mean():.4f} / 새 {r2.mean():.4f}")
        ec = o_new_ec["ec"]
        stat["ec_det"].append(ec[:16]); stat["ec_pol"].append(ec[16:]); stat["ec_sel"].append(ec[sel[ic]])
    # D. 직전 프레임 규칙 = 공식
    by_log = {}
    for inf in infos:
        t = inf.get("navsim_token") if inf.get("is_eval_frame") else None
        if t is not None and t in paths:
            by_log.setdefault(inf["log_name"], set()).add(t)
    for ln in sorted(by_log)[:3]:
        ts = sorted(by_log[ln])
        rows = []
        for t in ts:
            mc = NEW.load_cache(paths[t])
            rows.append(dict(token=t, log_name=mc.log_name, start_time=mc.timepoint.time_s, frame_type=mc.scene_type))
        off = infer_start_adjacent_mapping(pd.DataFrame(rows))
        mine = {c: p for c, p in pm.items() if c in by_log[ln]}
        assert off == mine, f"D 실패 {ln}: 공식 {len(off)} vs {len(mine)}"
        print(f"[D 통과] {ln}: 직전 프레임 쌍 {len(off)} 개 공식과 같음(토큰 {len(ts)})")
    # E. 서버 메시지·작업 tuple(ec 없음 = 종전)
    sent = {}

    class Fake:
        def __init__(s, mod):
            s.mod = mod
        def _rpc(s, msg):
            sent[s.mod] = msg
            return dict(ok=True)
    b = {"t1": np.zeros((3, 8, 2))}
    for nm, mod in (("old", SS_OLD), ("new", SS)):
        f = Fake(nm); f.pending, f._ready = set(), {}
        mod.ScoreClient.submit(f, (0, 1), b)
    assert sent["old"].keys() == sent["new"].keys() and sent["old"]["batch"]["t1"].tobytes() == sent["new"]["batch"]["t1"].tobytes()
    print("[E 통과] ec 없는 submit 메시지 = 종전")
    ed, ep_, es = np.concatenate(stat["ec_det"]), np.concatenate(stat["ec_pol"]), np.array(stat["ec_sel"])
    print(f"[F 통계] 쌍 {len(pairs)}: EC 통과율 — 배포 궤적 {es.mean():.3f}, ξ=0 16 모드 {ed.mean():.3f}, AR(1) 정책 표본 {ep_.mean():.3f}; "
          f"정책 표본 그룹(장면) 안 EC 분산>0 비율 {np.mean([np.std(x) > 0 for x in stat['ec_pol']]):.3f}")
    print("[전부 통과]")


if __name__ == "__main__":
    main()

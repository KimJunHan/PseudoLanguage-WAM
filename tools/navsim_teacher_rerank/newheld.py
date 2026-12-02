# 신규(2026-12-02): NAVSIM 교사 재선택 머리 이식(docs/navsim_teacher_rerank_20261202.md §2) — 새 held(held2) 자료 만들기. 기존 소스 무수정.
"""held2 = chains_all.npz(select_chains 예산 무제한, 안전 헤드 학습 순위 [5000,35000) 제외)의 held 쪽 로그 사슬 가운데
기존 chains_ext(tune 36,205 + 옛 held 9,005)에 없는 것 전부(27,834 창, 582 로그, 사슬 통째). 선택·학습에 한 번도 쓰지 않은 창이다.
명령
  chains            : chains_held2.npz(tokens, split='held2', log, ts_us, chain, prev, rank) + ego_held2.npz(infos ego2global·ego_status, ec_lib 과 같은 출처)
  assemble --seed s : 행동 머리 체인의 navtrain 남은 창 덤프(results/navsim_action_head_20261202/navtrain_dump/s{s}_r*, 4 조각 DONE 필요)
                      덩어리에서 held2 token 만 모아 held2/s{s}/modes.npz(21 키 그대로) — 채점·지도·에이전트 특징 입력.
단언: held2 ⊂ 남은 창 목록, 사슬 닫힘(직전 token 이 held2 안), 기존 chains_ext 와 token·로그 분할 겹침 없음, 덤프 token 집합 = held2.
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
W = os.path.join(ROOT, "results/navsim_teacher_rerank_20261202")
ALL = os.path.join(ROOT, "results/navsim_epdms90_20261123/chains_all.npz")
EXT = os.path.join(ROOT, "results/navsim_epdms90_20261123/chains_ext.npz")
REST = os.path.join(ROOT, "results/navsim_action_head_20261202/navtrain_dump")
INFOS = os.path.join(ROOT, "data/infos/navsim_20261019/navsim_navtrain.pkl")
KEYS21 = ["tokens", "frame_tokens", "cmd4", "cmd", "modes16", "poses16", "raw16", "resc16", "sel", "feat16", "veto16", "last_layer",
          "map_pts", "map_scores", "map_labels", "lidar2ego", "ag_boxes", "ag_scores", "ag_labels", "ag_trajs", "ag_traj_scores"]


def cmd_chains():
    A = dict(np.load(ALL)); E = np.load(EXT)
    at = A["tokens"].astype(str); es = set(E["tokens"].astype(str))
    m = (A["split"] == "held") & ~np.isin(at, list(es))
    rest = set(np.load(os.path.join(REST, "chains_rest.npz"))["tokens"].astype(str))
    if not set(at[m]) <= rest:
        raise RuntimeError("held2 token 이 남은 창 덤프 목록 밖")
    s = set(at[m])
    if any(p and p not in s for p in A["prev"][m].astype(str)):
        raise RuntimeError("held2 사슬이 닫혀 있지 않다")
    if ((A["rank"][m] >= 5000) & (A["rank"][m] < 35000)).any():
        raise RuntimeError("안전 헤드 학습 순위 창이 섞였다")
    tune_logs = set(E["log"][E["split"] == "tune"].astype(str))
    if set(A["log"][m].astype(str)) & tune_logs:
        raise RuntimeError("held2 로그가 tune 로그와 겹친다")
    out = {k: A[k][m] for k in ("tokens", "log", "ts_us", "chain", "prev", "rank")}
    out["split"] = np.array(["held2"] * int(m.sum()), "U8")
    np.savez(os.path.join(W, "chains_held2.npz"), **out)
    # 자차(infos: ego2global·ego_status) — apply_ec_split.infos_table 과 같은 식
    infos = pickle.load(open(INFOS, "rb"))["infos"]   # 체인이 만든 신뢰 출처 파일
    rec = {}
    for x in infos:
        t = x.get("navsim_token")
        if x.get("is_eval_frame") and t is not None and t in s:
            if t in rec:
                raise RuntimeError(f"infos token 중복 {t}")
            T = np.asarray(x["ego2global"], np.float64); es_ = np.asarray(x["ego_status"], np.float64).reshape(-1)
            rec[t] = (np.array([T[0, 3], T[1, 3], np.arctan2(T[1, 0], T[0, 0]), es_[0], es_[1], es_[2], es_[3]]), x["log_name"], int(x["timestamp"]))
    if set(rec) != s:
        raise RuntimeError(f"infos 에 없는 held2 token {len(s - set(rec))}")
    toks = out["tokens"].astype(str)
    np.savez(os.path.join(W, "ego_held2.npz"), tokens=toks, ego=np.stack([rec[t][0] for t in toks]),
             log=np.array([rec[t][1] for t in toks]), ts_us=np.array([rec[t][2] for t in toks], np.int64))
    if not (np.array([rec[t][1] for t in toks]) == out["log"].astype(str)).all():
        raise RuntimeError("infos 로그 ≠ chains_all 로그")
    st = dict(n=int(m.sum()), logs=len(set(out["log"].astype(str))), chains=len(set(out["chain"].tolist())),
              with_prev=int((out["prev"].astype(str) != "").sum()), src=ALL, minus=EXT, time=time.strftime("%F %T"))
    json.dump(st, open(os.path.join(W, "chains_held2.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(st, ensure_ascii=False))


def cmd_assemble(seed):
    ch = np.load(os.path.join(W, "chains_held2.npz"))
    want = set(ch["tokens"].astype(str))
    od = os.path.join(W, "held2", f"s{seed}")
    if os.path.exists(os.path.join(od, "DONE")):
        print(f"{od} 이미 있음"); return
    shards = sorted(glob.glob(os.path.join(REST, f"s{seed}_r*")))
    shards = [p for p in shards if os.path.isdir(p)]
    if len(shards) != 4 or not all(os.path.exists(os.path.join(p, "DONE")) for p in shards):
        raise SystemExit(f"s{seed}: 덤프 4 조각 DONE 아님")
    parts = {k: [] for k in KEYS21}
    for p in shards:
        for f in sorted(glob.glob(os.path.join(p, "chunk_*.npz"))):
            z = np.load(f)
            keep = np.isin(z["tokens"].astype(str), list(want))
            for k in KEYS21:
                parts[k].append(z[k][keep])
    out = {k: np.concatenate(v) for k, v in parts.items()}
    toks = out["tokens"].astype(str)
    if len(set(toks)) != len(toks) or set(toks) != want:
        raise RuntimeError(f"s{seed}: 덤프 held2 token {len(set(toks))} ≠ {len(want)}")
    os.makedirs(od, exist_ok=True)
    np.savez(os.path.join(od, "modes.npz"), **out)
    json.dump(dict(seed=seed, n=len(toks), shards=shards, ckpt=f"results/grpo_navsim_safe_20261116/runs/full_s{seed}/final_ema.pth",
                   time=time.strftime("%F %T")), open(os.path.join(od, "manifest.json"), "w"), indent=1)
    open(os.path.join(od, "DONE"), "w").write(time.strftime("%F %T") + "\n")
    print(f"[assemble s{seed}] {len(toks)} 창 → {od}/modes.npz", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    os.makedirs(W, exist_ok=True)
    {"chains": cmd_chains, "assemble": lambda: cmd_assemble(a.seed)}[a.cmd]()


if __name__ == "__main__":
    main()

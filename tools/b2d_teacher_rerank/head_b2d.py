# 신규(2026-12-02): B2D 교사 토큰 계획 모드 재선택 머리 — **nuScenes 통과본과 같은 모듈**을 B2D 자료로만 돌리는 얇은 구동기. 사전 등록 docs/b2d_teacher_rerank_20261202.md.
"""사용자 지시(12-02 16:4x): "하나의 같은 모델로 데이터셋만 바꿔서 평가해야 한다 — 어느 데이터셋에만 기능을 넣을 수 없다."
→ 머리 구조·입력 종류·라벨·손실·선택 규칙·격자·판정 식은 tools/nusc_teacher_rerank/head.py 의 함수를 **그대로 import** 해서 쓴다
  (build_model, Data, train_eval, pick, metrics, load_T, cmd_judge, LRS/EPS/MUS/COL_TOL/BATCH). 이 파일에는 B2D 전용 기능이 없다.
  B2D 와 nuScenes 의 차이는 자료뿐: 후보 수 M = 48(nuScenes 16, B2D 는 명령 묶음 없음), 교사 토큰 = B2D 캐시(같은 7 폴더·같은 601 배치),
  X0 마지막 칸 = 배포 모델 자신의 재채점 충돌 표시(nuScenes 배포 = splat P, B2D 배포 = box 재채점 — 각 데이터셋 배포 선택기의 같은 자리 신호).
이 구동기가 nuScenes cmd_select/cmd_final 대신 있는 이유 두 가지(계산 정의는 같음):
  (1) nuScenes cmd_select 는 OOF 배열 폭을 16 으로 고정했다 → M 을 자료에서 읽는다.
  (2) B2D 배포 학생은 GRPO full_s0 하나뿐 → 세 시드 = 머리 초기화 시드 0/1/2(train_eval(seed=s)). nuScenes 는 학생 시드 0/1/2·머리 시드 0.
      (행동 머리 B2D 사전 등록 docs/b2d_action_head_20261202.md §1 과 같은 편차, prep_s1/s2 = prep_s0 링크)
명령: select <s> <G|S|O> · final <s> <G|S|O> · judge (nuScenes cmd_judge 그대로, 사전 등록 해시 확인 뒤 1 회)
GPU: CUDA_VISIBLE_DEVICES = RERANK_ALLOW_GPU(기본 2 = B2D 전용). GPU1(CARLA) 금지.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
W = os.path.join(ROOT, "results/b2d_teacher_rerank_20261202")
os.environ.setdefault("RERANK_W", W)                       # nuScenes head.py 는 import 시 RERANK_W 를 읽는다
W = os.environ["RERANK_W"]
DOC = os.path.join(ROOT, "docs/b2d_teacher_rerank_20261202.md")
sys.path.insert(0, os.path.join(ROOT, "tools", "nusc_teacher_rerank"))
import head as NH  # noqa: E402  (nuScenes 통과본 — 수정 없이 import)

if os.path.abspath(NH.W) != os.path.abspath(W):
    raise SystemExit(f"nuScenes 머리 모듈 W={NH.W} ≠ B2D {W}")


def cmd_select(seed, arm):
    """nuScenes head.cmd_select 와 같은 계산(장면=경로 clip 2 겹 fold_of, 겹별 X0 표준화, 같은 격자·같은 pick 규칙). 다른 점: M 을 자료에서, 머리 시드 = seed."""
    z = NH.load(seed, "train"); T = NH.load_T() if arm != "O" else None
    ev = np.where(z["ev"])[0]
    fold = np.array([NH.fold_of(str(c)) for c in z["scene"]])
    L2e, COLe = z["L2"][ev], z["COL"][ev]
    base = NH.metrics(L2e, COLe, z["sel_dep"][ev])
    M = z["X0"].shape[1]
    oof = {(lr, ep): (np.zeros((len(ev), M)), np.zeros((len(ev), M))) for lr in NH.LRS for ep in NH.EPS}
    pos = {int(i): k for k, i in enumerate(ev)}
    t0 = time.time()
    for k in range(2):
        tr = ev[fold[ev] != k]; te = ev[fold[ev] == k]
        x0 = z["X0"].astype(np.float32)
        st = (x0[tr].reshape(-1, x0.shape[-1]).mean(0), x0[tr].reshape(-1, x0.shape[-1]).std(0) + 1e-6)
        dk = NH.Data(z, arm, T, stats=st)
        ti = np.array([pos[int(i)] for i in te])
        for lr in NH.LRS:
            out, _ = NH.train_eval(arm, dk, tr, [(dk, te)], lr, NH.EPS, seed=seed)
            for ep in NH.EPS:
                oof[(lr, ep)][0][ti] = out[ep][0][0]; oof[(lr, ep)][1][ti] = out[ep][0][1]
    best, rows, feas = NH.pick(oof, L2e, COLe, base[1])
    res = dict(seed=seed, arm=arm, head_seed=seed, M=int(M), n_train_eval=int(len(ev)), base_train=dict(L2=base[0], col=base[1]), choice=best,
               feasible=feas, rule="nuScenes head.pick 그대로: OOF col ≤ 배포 + 0.01 %p 중 L2 최소(같으면 작은 μ→lr→ep)", grid=rows, sec=time.time() - t0)
    json.dump(res, open(os.path.join(W, f"choice_s{seed}_{arm}.json"), "w"), indent=1)
    print(f"[select s{seed} {arm}] 배포 train L2 {base[0]:.4f} col {100 * base[1]:.4f}% → 선택 {best} (가능 {feas}) {time.time() - t0:.0f}s", flush=True)


def cmd_final(seed, arm):
    """nuScenes head.cmd_final 과 같은 계산·같은 산출 형식. 다른 점: 머리 시드 = seed, X0 표준화 통계 저장(에이전트용)."""
    import torch
    ch = json.load(open(os.path.join(W, f"choice_s{seed}_{arm}.json")))["choice"]
    out_p = os.path.join(W, f"final_s{seed}_{arm}.npz")
    if os.path.exists(out_p):
        raise SystemExit(f"{out_p} 이미 있음 — 다시 만들지 않음")
    zt = NH.load(seed, "train"); zv = NH.load(seed, "val")
    T = NH.load_T() if arm != "O" else None
    dt = NH.Data(zt, arm, T); dv = NH.Data(zv, arm, T, stats=dt.stats)
    out, m = NH.train_eval(arm, dt, np.where(zt["ev"])[0], [(dv, np.arange(len(zv["tokens"])))], ch["lr"], [ch["ep"]], seed=seed)
    lh, pc = out[ch["ep"]][0]
    hp = os.path.join(W, f"head_s{seed}_{arm}.pth"); torch.save(m.state_dict(), hp)
    np.savez(os.path.join(W, f"x0stats_s{seed}_{arm}.npz"), mu=dt.stats[0], sd=dt.stats[1])
    h = hashlib.md5(open(hp, "rb").read()).hexdigest()
    g = float(torch.tanh(m.gate)) if m.use_t else None
    np.savez(out_p, l2hat=lh, pcol=pc, mu=ch["mu"], lr=ch["lr"], ep=ch["ep"], head_md5=h, gate=np.nan if g is None else g, tokens=zv["tokens"])
    print(f"[final s{seed} {arm}] 저장 {out_p} (머리 md5 {h}, tanh(g) {g}) — 지표는 judge 에서 1 회", flush=True)


def cmd_judge():
    want = open(os.path.join(W, "prereg.sha256")).read().split()[0]
    if hashlib.sha256(open(DOC, "rb").read()).hexdigest() != want:
        raise SystemExit("사전 등록 문서 해시 불일치 — 판정 거부")
    NH.cmd_judge()          # nuScenes 판정 식 그대로(문턱·부트스트랩·1 회 가드). 장면 = B2D 경로 clip.
    diag_report()


def diag_report():
    """판정 뒤 보고 전용(관문 아님, 같은 선택): 차로 밖 비율·stop-when-free 비율(진단 라벨이 prep 에 있을 때). 세 데이터셋 공통 정의는 사전 등록 §6."""
    sys.path.insert(0, HERE)
    import common_b2d as C
    zv = NH.load(0, "val")
    if "OFF" not in zv:
        return
    ev = np.where(zv["ev"])[0]; dep = zv["sel_dep"][ev]; R = {}
    has_stop = "STOP" in zv and "GO" in zv
    for s in range(3):
        for arm in "GSO":
            f = np.load(os.path.join(W, f"final_s{s}_{arm}.npz"))
            sel = (f["l2hat"] + float(f["mu"]) * f["pcol"]).argmin(1)[ev]
            r = dict(off=float(zv["OFF"][ev][np.arange(len(ev)), sel].mean()))
            if has_stop:
                r["swf"] = C.rates(zv["OFF"][ev], zv["STOP"][ev], zv["GO"][ev], sel)[1]
            R[f"s{s}_{arm}"] = r
    R["B"] = dict(off=float(zv["OFF"][ev][np.arange(len(ev)), dep].mean()))
    if has_stop:
        R["B"]["swf"] = C.rates(zv["OFF"][ev], zv["STOP"][ev], zv["GO"][ev], dep)[1]
    json.dump(R, open(os.path.join(W, "diag_report.json"), "w"), indent=1)
    print("[진단 보고] " + json.dumps(R), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("seed", nargs="?", type=int); ap.add_argument("arm", nargs="?")
    a = ap.parse_args()
    allow = os.environ.get("RERANK_ALLOW_GPU", "2")
    if allow == "1":
        raise SystemExit("GPU1 금지(B2D CARLA)")
    if a.cmd != "judge" and os.environ.get("CUDA_VISIBLE_DEVICES") != allow:
        raise SystemExit(f"GPU{allow} 만(CUDA_VISIBLE_DEVICES={allow})")
    if a.arm is not None and a.arm not in ("G", "S", "O"):
        raise SystemExit("arm 은 G/S/O")
    {"select": lambda: cmd_select(a.seed, a.arm), "final": lambda: cmd_final(a.seed, a.arm), "judge": cmd_judge}[a.cmd]()


if __name__ == "__main__":
    main()

# 신규(2026-12-02): B2D 교사 재선택 머리 — 표본·후보·라벨 조립(CPU). nuScenes prep(tools/nusc_teacher_rerank/prep.py)과 같은 스키마. 사전 등록 docs/b2d_teacher_rerank_20261202.md §3.
"""사용자 지시(12-02 16:4x) "같은 모델, 데이터셋만 바꿔서": 머리 입력·라벨은 nuScenes 와 같은 종류만 만든다.
  X0 (n, 48, 33) = 행동 머리 prep(act_s0) 의 앞 33 열 = nuScenes X0 와 같은 배치(궤적 12·모드 평균 뺀 12·cls·순위·top1 거리 6·배포 재채점 충돌 표시)
  feat16 (n, 48, 256) = 마지막 plan_refine 층 plan_cls_branch 입력(nuScenes feat16 과 같은 자리; 이름만 nuScenes 스키마)
  L2 (n, 48, 6) = temp_2hz 모드 vs GT 2 Hz 누적 시점별 거리(평가기 L2 와 같은 궤적·GT)  ·  COL (n, 48, 6) = ST-P3 obj_box_col(GT 에이전트, 정답도 충돌하는 시점 제외)
  sel_dep = 배포 선택(anchor_refer spat_2m cls argmax), cls, tokens, scene(경로 clip), ev(미래 6 점 완비), trow(교사 토큰 행)
진단 전용(머리 입력·라벨·선택에 쓰지 않음, 판정 뒤 보고만 — 사전 등록 §6):
  OFF (n, 48) GT 지도 중심선 기준 spat_2m 경로 차로 밖 · WW 반대 차로 · DMIN 거리 · GO (GT 3 s ≥ 3 m)
  [--speed_dump 있을 때] ALLCOL·STOP·DRV = 그 모드를 고르면 배포 rescore_speed 가 정지시키는가/PID 종방향 입력(tools/b2d_teacher_rerank/dump_rerank_b2d.py)
  TX = 교사 답 명시 토큰(min TTC 등급·<free>·Intent) — GT 충돌·GO 에 대한 AUROC 진단
산출 results/b2d_teacher_rerank_20261202/prep_s0_{split}.npz (+ prep_s1/s2 링크 = 같은 학생; 세 시드는 머리 초기화 시드) · prep_s0_{split}.diag.json
단언: 교사 토큰 행 전부 존재, info token 정합, (speed_dump) 행동 머리 기록과 비트 동일·배포 모드 rescore_speed 재현.
사용: python tools/b2d_teacher_rerank/prep_rerank_b2d.py --split train|val [--workers 16] [--speed_dump] [--limit N --out D (시험)]
"""
import argparse
import glob
import json
import os
import pickle  # 신뢰 자료: 저장소 자체 info·지도 pkl
import re
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools", "nusc_action_head"))
import common_b2d as C  # noqa: E402

A_DIR = os.path.join(ROOT, "results/b2d_action_head_20261202")
W = os.path.join(ROOT, "results/b2d_teacher_rerank_20261202")
IDX = os.path.join(ROOT, "data/bench2drive/laq_cache/_index")
_G = {}


def info_token(info):
    return f"{os.path.basename(info['folder'].rstrip('/'))}/{int(info['frame_idx']):05d}"


def parse_teacher_text(g):
    """교사 생성 답 → [min TTC 등급(0 safe·1 4_6·2 2_4·3 lt2), <free> 거리 m(없으면 nan), Intent 속도 번호(stop 0..accelerate 3)]"""
    lv = dict(ttc_safe=0, ttc_4_6=1, ttc_2_4=2, ttc_lt2=3)
    t = [lv[x] for x in re.findall(r"<(ttc_[a-z0-9_]+)>", g) if x in lv]
    f = re.search(r"<free>([0-9.]+)", g); m = re.search(r"Intent: <([a-z_]+)>", g)
    sp = dict(stop=0, decelerate=1, keep_speed=2, accelerate=3)
    return [max(t) if t else 0, float(f.group(1)) if f else np.nan, sp.get(m.group(1), -1) if m else -1]


def _label_job(i):
    import torch
    from prep_b2d import stp3_col          # 행동 머리 prep 의 ST-P3 충돌(평가기와 비트 대조된 함수) 그대로
    torch.set_num_threads(1)
    g = _G
    reg, gt, ev = g["reg"][i], g["gt"][i], g["ev"][i]
    M = reg.shape[1]
    col = stp3_col(reg[2], gt, g["boxes"][g["off"][i]:g["off"][i + 1]], g["attr"][g["off"][i]:g["off"][i + 1]]) if ev else np.zeros((M, 6), np.float32)
    info = g["info"][g["tokens"][i]]
    w2l = np.asarray(info["sensors"]["LIDAR_TOP"]["world2lidar"], np.float64)
    segs = C.center_lanes(g["maps"][info["town_name"]], w2l, np.linalg.inv(w2l)[0:2, 3])
    off, dm, _ = C.offroad_label(reg[1].astype(np.float64), gt, segs)
    if not ev:
        off = np.zeros(M, bool)
    ww = C.wrongway_diag(reg[1].astype(np.float64), segs)
    ac = drv = None
    if g.get("E") is not None:
        e = g["E"][g["tokens"][i]]
        ac, drv = C.rescore_speed_offline(g["pd"], e["reg_all"][g["sp5"]], e["cls_all"][g["sp5"]], e["det"], e["conf"], e["mcls"], e["mreg"])
        if bool(ac[e["sel"]]) != bool(e["allcol_dep"]) or not np.array_equal(drv[e["sel"]], e["plan_speed_5hz"]):
            raise RuntimeError(f"{g['tokens'][i]}: 배포 모드 rescore_speed 재현 불일치")
    return col.astype(np.float32), off, ww, dm.astype(np.float32), ac, drv


def load_speed_dump(e_dir, split, allow_smoke):
    import torch
    dds = sorted(glob.glob(os.path.join(e_dir, f"dump_{split}_k*"))) or [os.path.join(e_dir, f"dump_{split}")]
    E, pdm = {}, None
    for dd in dds:
        meta = json.load(open(os.path.join(dd, "meta.json")))
        if not os.path.exists(os.path.join(dd, "DONE")) or (meta["smoke"] and not allow_smoke):
            raise SystemExit(f"{dd}: 미완성·스모크")
        pdm = meta["pd"]
        for f in sorted(glob.glob(os.path.join(dd, "part_*.pt"))):
            for s in torch.load(f, map_location="cpu", weights_only=False):   # 신뢰 자료: 이 도구의 기록
                E[s["token"]] = s
    return E, pdm


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--a_dir", default=A_DIR); ap.add_argument("--out", default=W); ap.add_argument("--speed_dump", action="store_true")
    ap.add_argument("--allow_smoke", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    out = os.path.join(a.out, f"prep_s0_{a.split}.npz")
    if os.path.exists(out):
        raise SystemExit(f"{out} 이미 있음 — 덮어쓰지 않음")
    z = np.load(os.path.join(a.a_dir, f"act_s0_{a.split}.npz"))
    A = {k: z[k] for k in z.files}
    n = len(A["tokens"]) if not a.limit else a.limit
    toks = [str(t) for t in A["tokens"][:n]]
    reg = A["reg"][:n]; cls = A["cls"][:n]; sel = A["sel_dep"][:n]
    E = pdm = None
    if a.speed_dump:
        E, pdm = load_speed_dump(a.out, a.split, a.allow_smoke)
        at = [tuple(x) for x in pdm["anchor_types"]]
        bad = sum(int(not (np.array_equal(E[t]["reg_all"][at.index(("temp", "2hz"))], reg[k, 2])
                           and np.array_equal(E[t]["cls_all"][at.index(("spat", "2m"))], cls[k]) and E[t]["sel"] == int(sel[k]))) for k, t in enumerate(toks))
        if bad:
            raise RuntimeError(f"행동 머리 기록과 속도 기록이 {bad} 표본에서 비트 동일하지 않다(상태 재현 실패)")
    tm = np.load(os.path.join(a.out, "teacher", "meta.npz"))
    trow_of = {t: i for i, t in enumerate(tm["tokens"])}
    if any(t not in trow_of for t in toks):
        raise RuntimeError("교사 토큰 행 없음")
    infos = pickle.load(open(os.path.join(ROOT, f"data/infos/b2d_infos_{a.split}.pkl"), "rb"))
    info = {info_token(x): x for x in infos}
    if any(t not in info for t in toks):
        raise RuntimeError("info 에 없는 token")
    maps = pickle.load(open(os.path.join(ROOT, "data/infos/b2d_map_infos.pkl"), "rb"))
    _G.update(reg=reg, gt=A["gt"][:n].astype(np.float64), ev=A["ev"][:n], boxes=A["boxes"], attr=A["attr"], off=A["box_off"],
              info=info, maps=maps, E=E, tokens=toks, pd=pdm, sp5=None if pdm is None else pdm["speed5_idx"])
    with get_context("fork").Pool(a.workers) as pool:
        R = pool.map(_label_job, range(n), chunksize=32)
    COL = np.stack([r[0] for r in R]); OFF = np.stack([r[1] for r in R]); WW = np.stack([r[2] for r in R]); DM = np.stack([r[3] for r in R])
    gt = _G["gt"]; ev = _G["ev"]
    L2 = np.linalg.norm(reg[:, 2] - gt[:, None], axis=-1).astype(np.float32)
    GO = np.linalg.norm(gt[:, -1], axis=-1) >= C.GO_DIST
    gen = {}
    for f in sorted(glob.glob(os.path.join(IDX, "teacher_*.jsonl"))):
        for ln in open(f):
            d = json.loads(ln); gen[d["token"]] = parse_teacher_text(d["gen_text"])
    TX = np.array([gen[t] for t in toks], np.float32)
    extra = {}
    if E is not None:
        ALLC = np.stack([r[4] for r in R]); DRV = np.stack([r[5] for r in R])
        extra = dict(ALLCOL=ALLC, DRV=DRV, STOP=C.stopped(DRV, ALLC))
    np.savez(out, tokens=np.array(toks), scene=A["scene"][:n], ev=ev, X0=A["X0"][:n, :, :33].astype(np.float32), feat16=A["feat"][:n],
             L2=L2, COL=COL, sel_dep=sel, cls=cls, trow=np.array([trow_of[t] for t in toks]),
             OFF=OFF, WW=WW, DMIN=DM, GO=GO, TX=TX, reg=reg, gt=gt.astype(np.float32), **extra)
    for s in (1, 2):                       # 같은 학생(GRPO full_s0 하나) — 세 시드 = 머리 초기화 시드
        lk = os.path.join(a.out, f"prep_s{s}_{a.split}.npz")
        if not os.path.exists(lk):
            os.symlink(os.path.basename(out), lk)
    e_ = np.where(ev)[0]
    l2, col = C.metrics(L2[e_], COL[e_], sel[e_])
    from sklearn.metrics import roc_auc_score
    cdep = COL[e_, sel[e_]].max(-1) > 0
    au = lambda s_, y: float(roc_auc_score(y, s_)) if 0 < y.mean() < 1 else float("nan")
    diag = dict(n=int(n), n_ev=int(len(e_)), base_L2=l2, base_col=col, oracle48_L2=C.metrics(L2[e_], COL[e_], L2[e_].mean(-1).argmin(1))[0],
                base_off=float(OFF[e_, sel[e_]].mean()), go_rate=float(GO[e_].mean()), ww_dep=float(WW[e_, sel[e_]].mean()),
                gt_near_center_med=float(np.median(DM[e_].min(1))),
                auroc_teacher_ttc_vs_dep_col=au(TX[e_, 0], cdep), auroc_teacher_intent_vs_go=au(TX[e_, 2], GO[e_]), sec=time.time() - t0)
    if E is not None:
        diag.update(allcol_dep=float(extra["ALLCOL"][e_, sel[e_]].mean()), allcol_all_modes=float(extra["ALLCOL"][e_].all(1).mean()),
                    swf_dep=C.rates(OFF[e_], extra["STOP"][e_], GO[e_], sel[e_])[1])
    json.dump(diag, open(os.path.join(a.out, f"prep_s0_{a.split}.diag.json"), "w"), indent=1)
    print(f"[prep {a.split}] {json.dumps(diag, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()

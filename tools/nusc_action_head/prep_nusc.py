# 신규(2026-12-02): 행동 머리 nuScenes 어댑터 — 재순위 머리 전수 기록(prep_s*.npz, 같은 배포 모델·시드)을 공통 스키마로 변환(CPU).
"""산출 (W = results/nusc_action_head_20261202)
  teacher_act.npz : 교사 캐시 action 폴더 8 토큰(Intent 2 + Action 6)의 PCA-256 사영 — results/nusc_teacher_rerank_20261201/teacher/tok_pca256.f16
                    의 action 구간(seg[6]:seg[7]) 그대로(폴더별 PCA 는 train 2,000 표본으로만 적합, 라벨 없음). + 교사가 스스로 낸 Action 줄 토큰(emitted).
  act_s{s}_{split}.npz : common.py 스키마. 학생 특징 = 배포 모델 정답 명령 그룹 16 모드 계획 질의(feat16)·X0(33-d), plan_dep = 배포 선택 궤적.
단언(어긋나면 멈춤): 코드북 = 교사 문법 코드북(K 2041, tools/vla_teacher/common.ActionCodebook 과 토큰 동일), GT 궤적으로 다시 계산한
  배포 선택 L2 = prep 의 L2(≤ 1e-4), 교사 emitted 토큰 범위 0..K-1, 미래 완비 표본만 gt_tok.
사용: python tools/nusc_action_head/prep_nusc.py [--seeds 0 1 2] [--max_n N --out_dir D (시험 전용)]
"""
import argparse
import json
import os
import pickle  # 신뢰 자료: 저장소 자체 생성 nuScenes infos
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from common import SPECS, Codebook  # noqa: E402

RR = os.path.join(ROOT, "results/nusc_teacher_rerank_20261201")
W = os.path.join(ROOT, "results/nusc_action_head_20261202")
IDX = os.path.join(ROOT, "data/nuscenes/laq_cache/_index")
_ACT = re.compile(r"Action: ((?:<action_\d+>){6})")


def teacher_file(out, cb):
    p = os.path.join(out, "teacher_act.npz")
    if os.path.exists(p):
        return p
    meta = np.load(os.path.join(RR, "teacher", "meta.npz"))
    if not os.path.exists(os.path.join(RR, "teacher", "DONE")):
        raise SystemExit("교사 토큰 memmap 미완성")
    seg, fold = meta["seg"], list(meta["folders"])
    if fold[-1] != "action" or seg[-1] - seg[-2] != SPECS["nusc"]["n_teacher"]:
        raise RuntimeError(f"action 구간 아님 {fold} {seg}")
    n = len(meta["tokens"])
    mm = np.memmap(os.path.join(RR, "teacher", "tok_pca256.f16"), np.float16, "r", shape=(n, 601, 256))
    T = np.empty((n, seg[-1] - seg[-2], 256), np.float16)
    for b in range(0, n, 4000):
        T[b:b + 4000] = mm[b:b + 4000, seg[-2]:seg[-1]]
    if not np.isfinite(T.astype(np.float32)).all():
        raise RuntimeError("비유한 교사 토큰")
    em = {}
    for f in ("teacher_A.jsonl", "teacher_B.jsonl"):
        for ln in open(os.path.join(IDX, f)):
            d = json.loads(ln)
            m = _ACT.search(d["gen_text"])
            em[d["token"]] = [int(k) for k in re.findall(r"<action_(\d+)>", m.group(1))] if m else [-1] * 6
    E = np.array([em[t] for t in meta["tokens"]], np.int64)        # 없는 token → KeyError(멈춤)
    if E.max() >= cb.K:
        raise RuntimeError("교사 emitted 토큰이 코드북 범위 밖")
    np.savez(p, tokens=meta["tokens"], T=T, emitted=E, split=meta["split"])
    print(f"[교사] {n} 표본 action 8 토큰 PCA256, emitted 있음 {(E[:, 0] >= 0).mean():.3f}", flush=True)
    return p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max_n", type=int, default=0); ap.add_argument("--out_dir", default=W)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    spec = SPECS["nusc"]; cb = Codebook(spec["codebook"], spec["K"])
    t0 = time.time()
    tp = teacher_file(a.out_dir, cb)
    trow_all = {t: i for i, t in enumerate(np.load(tp)["tokens"])}
    for split in ("train", "val"):
        infos = {x["token"]: x for x in pickle.load(open(os.path.join(ROOT, f"data/infos/nuscenes_infos_{split}.pkl"), "rb"))["infos"]}
        gt_cache = None
        for s in a.seeds:
            out = os.path.join(a.out_dir, f"act_s{s}_{split}.npz")
            if os.path.exists(out):
                print(f"{out} 이미 있음 → 재사용", flush=True); continue
            z = np.load(os.path.join(RR, f"prep_s{s}_{split}.npz"))
            n = len(z["tokens"]) if not a.max_n else min(a.max_n, len(z["tokens"]))
            toks = z["tokens"][:n]; ev = z["ev"][:n]
            if gt_cache is None or not np.array_equal(gt_cache[0], toks):
                gt = np.zeros((n, 6, 2), np.float32); gtok = np.full((n, 6), -1, np.int64)
                for i, t in enumerate(toks):
                    info = infos[t]
                    gt[i] = np.asarray(info["gt_ego_fut_trajs"], np.float64).cumsum(0)[:6, :2]
                    full = bool((np.asarray(info["gt_ego_fut_masks"]) == 1).all())
                    if full != bool(ev[i]):
                        raise RuntimeError(f"{t}: 미래 완비 표시 불일치")
                    if full:
                        gtok[i] = cb.tokenize(gt[i].astype(np.float64))
                gt_cache = (toks, gt, gtok)
            _, gt, gtok = gt_cache
            reg = z["reg"][:n]; sel = z["sel_dep"][:n]; ar = np.arange(n)
            plan = reg[ar, sel]
            l2 = np.sqrt(((plan[ev] - gt[ev]) ** 2).sum(-1))
            d = np.abs(l2 - z["L2"][:n][ev, sel[ev]]).max()
            if d > 1e-4:
                raise RuntimeError(f"s{s} {split}: GT 재계산 L2 가 prep 과 다름 {d}")
            np.savez(out, tokens=toks, scene=z["scene"][:n], ev=ev, feat=z["feat16"][:n], X0=z["X0"][:n], gt=gt, gt_tok=gtok,
                     plan_dep=plan.astype(np.float32), trow=np.array([trow_all[t] for t in toks]), sel_dep=sel)
            print(f"[prep] s{s} {split}: n {n}, 평가 {int(ev.sum())}, GT L2 재현 최대 차 {d:.2e}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

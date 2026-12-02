# 수정(2026-11-25): 사용자 지시 "언어 모델 앙상블 교사의 상한을 추론만으로 측정" — 새 파일.
"""언어 1단계 모델 여러 개의 추론 결과(results.pkl, 같은 표본 순서)를 하나의 앙상블 예측으로 합친다(CPU, 학습·추론 코드 불변).

융합 규칙(평가 전에 고정, val·train 값을 보고 바꾸지 않음 — 3D 검출 앙상블에서 흔히 쓰는 가중 상자 융합 WBF 그대로)
  검출(프레임마다, 클래스마다)
    - 모든 모델의 상자를 점수(scores_3d) 내림차순으로 놓고 탐욕적으로 묶는다. 상자는 같은 클래스이고 BEV 중심 거리가
      클래스 문턱(보행자·원뿔·방호벽·자전거·이륜차 0.5 m, 승용차 1.0 m, 트럭·버스·트레일러·공사차량 2.0 m) 안인
      첫 묶음(대표 = 묶음의 최고 점수 상자)에 들어가며, 한 묶음에는 모델마다 상자 하나만 들어간다.
    - 융합 상자: 점수 = 구성 점수 합 / 모델 수(빠진 모델은 0 으로 셈), 위치·크기·속도·나머지 성분 = 점수 가중 평균,
      방위 = 대표 방위와 90° 넘게 어긋난 구성은 180° 뒤집어 맞춘 뒤 점수 가중 원형 평균.
    - 추적 ID: 묶음에 기준 모델(첫 번째 입력) 상자가 있으면 그 ID, 없으면 대표 상자의 ID + 1,000,000 × 모델 번호(겹치지 않게).
    - 점수 상위 300 개(입력과 같은 개수)만 남긴다.
  지도(프레임마다, 클래스마다)
    - 모든 모델의 선(20 점)을 점수 내림차순으로 탐욕적으로 묶는다. 거리 = 점별 평균 거리(정방향·역방향 중 작은 쪽), 문턱 1.0 m,
      모델마다 하나. 융합 선 = 방향을 대표에 맞춘 점별 점수 가중 평균, 점수 = 합 / 모델 수. 상위 100 개.
  그 밖의 키(계획 등)는 기준 모델 것을 그대로 둔다.
사용
  python tools/lang_distill_study/ensemble_fuse.py --inputs a/results.pkl b/results.pkl c/results.pkl --out <dir>/results.pkl
"""
import argparse
import io
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import torch

DET_CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle",
               "pedestrian", "traffic_cone"]
DIST_THR = {"car": 1.0, "truck": 2.0, "construction_vehicle": 2.0, "bus": 2.0, "trailer": 2.0, "barrier": 0.5,
            "motorcycle": 0.5, "bicycle": 0.5, "pedestrian": 0.5, "traffic_cone": 0.5}
MAP_THR = 1.0
ID_OFFSET = 1_000_000


class _CPU(pickle.Unpickler):
    def find_class(self, m, n):
        if m == "torch.storage" and n == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu")
        return super().find_class(m, n)


def load(p):
    with open(p, "rb") as f:
        return _CPU(f).load()


def _np(x):
    return x.cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def fuse_det(preds, keep):
    M = len(preds)
    B = [_np(p["boxes_3d"]).astype(np.float64) for p in preds]
    S = [_np(p["scores_3d"]).astype(np.float64) for p in preds]
    L = [_np(p["labels_3d"]) for p in preds]
    I = [_np(p["instance_ids"]) for p in preds]
    mid = np.concatenate([np.full(len(s), m) for m, s in enumerate(S)])
    b, s, l, ids = np.concatenate(B), np.concatenate(S), np.concatenate(L), np.concatenate(I)
    out_b, out_s, out_l, out_i = [], [], [], []
    for c in np.unique(l):
        sel = np.where(l == c)[0]
        sel = sel[np.argsort(-s[sel], kind="stable")]
        thr = DIST_THR[DET_CLASSES[int(c)]]
        xy = b[sel, :2]
        used = np.zeros(len(sel), bool)
        for a in range(len(sel)):
            if used[a]:
                continue
            used[a] = True
            members = [a]
            have = {mid[sel[a]]}
            d = np.linalg.norm(xy - xy[a], axis=1)
            for j in np.where((~used) & (d < thr))[0]:
                if mid[sel[j]] in have:
                    continue
                have.add(mid[sel[j]]); members.append(j); used[j] = True
            g = sel[members]
            w = s[g]
            box = (b[g] * w[:, None]).sum(0) / w.sum()
            yaw0 = b[g[0], 6]
            yaws = b[g, 6].copy()
            flip = np.cos(yaws - yaw0) < 0
            yaws[flip] += np.pi
            box[6] = np.arctan2((w * np.sin(yaws)).sum(), (w * np.cos(yaws)).sum())
            out_b.append(box); out_s.append(w.sum() / M); out_l.append(c)
            m_of = mid[g]
            if 0 in m_of:
                out_i.append(int(ids[g[list(m_of).index(0)]]))
            else:
                out_i.append(int(ids[g[0]]) + ID_OFFSET * int(m_of[0]))
    o = np.argsort(-np.asarray(out_s), kind="stable")[:keep]
    return (torch.tensor(np.asarray(out_b)[o], dtype=torch.float32), torch.tensor(np.asarray(out_s)[o], dtype=torch.float32),
            torch.tensor(np.asarray(out_l)[o], dtype=torch.int64), torch.tensor(np.asarray(out_i)[o], dtype=torch.int64))


def fuse_map(preds, keep):
    M = len(preds)
    V = np.concatenate([np.stack([np.asarray(v, np.float64) for v in p["vectors"]]) for p in preds])   # (N,20,2)
    S = np.concatenate([np.asarray(p["scores"], np.float64) for p in preds])
    L = np.concatenate([np.asarray(p["labels"]) for p in preds])
    mid = np.concatenate([np.full(len(p["scores"]), m) for m, p in enumerate(preds)])
    ov, os_, ol = [], [], []
    for c in np.unique(L):
        sel = np.where(L == c)[0]
        sel = sel[np.argsort(-S[sel], kind="stable")]
        v = V[sel]
        used = np.zeros(len(sel), bool)
        for a in range(len(sel)):
            if used[a]:
                continue
            used[a] = True
            df = np.linalg.norm(v - v[a], axis=2).mean(1)
            dr = np.linalg.norm(v[:, ::-1] - v[a], axis=2).mean(1)
            d = np.minimum(df, dr)
            members, have = [a], {mid[sel[a]]}
            for j in np.where((~used) & (d < MAP_THR))[0]:
                if mid[sel[j]] in have:
                    continue
                have.add(mid[sel[j]]); members.append(j); used[j] = True
            pts = np.stack([v[j] if df[j] <= dr[j] else v[j, ::-1] for j in members])
            w = S[sel[members]]
            ov.append((pts * w[:, None, None]).sum(0) / w.sum()); os_.append(w.sum() / M); ol.append(c)
    o = np.argsort(-np.asarray(os_), kind="stable")[:keep]
    return [ov[k].astype(np.float32) for k in o], np.asarray(os_, np.float32)[o], np.asarray(ol, np.int64)[o]


def fuse_one(preds):
    base = dict(preds[0])
    keep_det = len(_np(preds[0]["scores_3d"]))
    bx, sc, lb, ii = fuse_det(preds, keep_det)
    base.update(boxes_3d=bx, scores_3d=sc, labels_3d=lb, instance_ids=ii)
    base.pop("cls_scores", None)
    vec, vs, vl = fuse_map(preds, len(preds[0]["scores"]))
    base.update(vectors=vec, scores=vs, labels=vl)
    return dict(img_bbox=base)


def _work(args):
    return fuse_one(args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()
    R = [load(p) for p in a.inputs]
    n = len(R[0])
    if any(len(r) != n for r in R):
        raise SystemExit(f"표본 수 불일치 {[len(r) for r in R]}")
    jobs = [[r[i]["img_bbox"] for r in R] for i in range(n)]
    with Pool(a.procs) as pool:
        out = pool.map(_work, jobs, chunksize=16)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(out, f)
    print(f"[fuse] {len(a.inputs)} 모델 → {a.out} ({n} 표본)")


if __name__ == "__main__":
    main()

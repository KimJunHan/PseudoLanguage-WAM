# 수정(2026-11-25): 사용자 지시 "VLM 교사 답 수치를 보조 정답으로 쓸 수 있는가 — 같은 물체에서 교사 오차 < 학생 1단계 오차인 부분집단 측정" — 새 파일.
"""같은 GT 물체에 대해 VLM 교사 답(data/nuscenes/laq_cache/geom/teacher_geom.npz, fold 밖 생성 텍스트를 엄격 파싱한 8 칸)과
학생(언어 1단계 EMA 추론 results.pkl) 의 오차를 짝지어 비교한다(CPU, GT 는 채점에만 씀).

짝짓기(사전 고정)
  - GT: info pkl 의 gt_boxes(라이다 좌표 x 오른쪽·y 앞, l,w,h, yaw), gt_velocity, valid_flag 참, BEV 거리 ≤ 50 m.
  - 교사: 표본의 유효 칸 (x, y) 와 GT 중심 거리 ≤ 2 m 인 것 중 가까운 순 탐욕 1:1.
  - 학생: scores_3d ≥ 0.3 이고 GT 와 같은 클래스, 중심 거리 ≤ 2 m, 가까운 순 탐욕 1:1.
  - 비교는 교사·학생이 **둘 다** 짝지어진 물체에서만(짝 오차 = 교사 오차 − 학생 오차; 음수면 교사가 낫다).
오차
  center = BEV 중심 거리(m) / size = |l−l*|+|w−w*| (m)
  heading = |wrap(교사 방위 − GT yaw)| (교사 방위 = 8 구간 중심; 원뿔(cos=sin=0) 제외), 학생 = |wrap(yaw − yaw*)| (rad)
  speed = |‖v‖ − ‖v*‖| (교사 = 답의 속력, 정지 표기는 0), velocity 벡터는 교사에 방향이 구간뿐이라 속력만 비교
  disp_t (t=1,2,3 s) = 누적 변위 오차 ‖d − d*‖, d* = gt_agent_fut_trajs 앞 2t 단계 합(마스크 전부 참인 물체만),
      학생 = 등속 외삽 v·t(1단계 학생은 모션 출력이 없음).
부분집단: GT 클래스 × {정지 ‖v*‖<0.5, 이동 ≥ 0.5} × 거리 {0–15, 15–30, 30–50 m}. 장면 단위 붓스트랩(1,000 회) 95 % 구간.
교사 방위 축 확인: 이동 물체의 (교사 방위 − GT yaw) 를 45° 구간으로 세어 최빈 구간을 출력한다(0 구간이어야 함).
사용
  python tools/lang_distill_study/teacher_vs_student_obj.py --pred <results.pkl> --infos <info pkl> --out <json>
"""
import argparse
import io
import json
import pickle
from collections import defaultdict

import numpy as np
import torch

CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle",
           "pedestrian", "traffic_cone"]
METRICS = ["center", "size", "heading", "speed", "disp1", "disp2", "disp3"]


class _CPU(pickle.Unpickler):
    def find_class(self, m, n):
        if m == "torch.storage" and n == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu")
        return super().find_class(m, n)


def wrap(a):
    return np.abs((a + np.pi) % (2 * np.pi) - np.pi)


def greedy(d, thr):
    pairs = []
    if d.size == 0:
        return pairs
    flat = np.argsort(d, axis=None)
    ui, uj = set(), set()
    for f in flat:
        i, j = np.unravel_index(f, d.shape)
        if d[i, j] > thr:
            break
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); pairs.append((i, j))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--infos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--geom", default="data/nuscenes/laq_cache/geom/teacher_geom.npz")
    a = ap.parse_args()
    infos = pickle.load(open(a.infos, "rb"))["infos"]
    res = _CPU(open(a.pred, "rb")).load()
    assert len(res) == len(infos), (len(res), len(infos))
    G = np.load(a.geom)
    tix = {t: i for i, t in enumerate(G["tokens"])}
    rows = []   # (scene, cls, moving, dbin, metric errs teacher..., student...)
    n_gt = n_t = n_s = n_both = 0
    hdiff = []
    for info, r in zip(infos, res):
        gi = tix[info["token"]]
        ov = G["obj_valid"][gi]
        T = G["obj"][gi][ov]
        gb = info["gt_boxes"]; gv = info["gt_velocity"]; gn = info["gt_names"]
        keep = info["valid_flag"] & np.isin(gn, CLASSES) & (np.linalg.norm(gb[:, :2], axis=1) <= 50)
        idx = np.where(keep)[0]
        n_gt += len(idx)
        if not len(idx):
            continue
        p = r["img_bbox"]
        pb = p["boxes_3d"].numpy(); ps = p["scores_3d"].numpy(); pl = p["labels_3d"].numpy()
        m = ps >= 0.3
        pb, pl = pb[m], pl[m]
        # 교사 짝
        tm = {}
        if len(T):
            d = np.linalg.norm(gb[idx, None, :2] - T[None, :, :2], axis=2)
            tm = {idx[i]: j for i, j in greedy(d, 2.0)}
        # 학생 짝(클래스별)
        sm = {}
        for c in np.unique(gn[idx]):
            gi_c = idx[gn[idx] == c]
            pj = np.where(pl == CLASSES.index(c))[0]
            if not len(pj):
                continue
            d = np.linalg.norm(gb[gi_c, None, :2] - pb[None, pj, :2], axis=2)
            for i, j in greedy(d, 2.0):
                sm[gi_c[i]] = pj[j]
        n_t += len(tm); n_s += len(sm)
        fut = info["gt_agent_fut_trajs"]; fm = info["gt_agent_fut_masks"]
        for k in set(tm) & set(sm):
            n_both += 1
            t = T[tm[k]]; s = pb[sm[k]]; g = gb[k]; v = gv[k]
            vs = np.linalg.norm(v)
            e_t = {}; e_s = {}
            e_t["center"] = np.linalg.norm(t[:2] - g[:2]); e_s["center"] = np.linalg.norm(s[:2] - g[:2])
            e_t["size"] = abs(t[2] - g[3]) + abs(t[3] - g[4]); e_s["size"] = abs(s[3] - g[3]) + abs(s[4] - g[4])
            if abs(t[4]) + abs(t[5]) > 0:
                th = np.arctan2(t[5], t[4])
                e_t["heading"] = wrap(th - g[6]); e_s["heading"] = wrap(s[6] - g[6])
                if vs >= 0.5:
                    hdiff.append(((th - g[6] + np.pi) % (2 * np.pi)) - np.pi)
            if np.isfinite(vs):   # GT 속도가 NaN(앞뒤 주석 없는 물체 — nuScenes 원본)인 물체는 속력 비교에서만 뺀다(devkit 도 같은 처리)
                e_t["speed"] = abs(t[6] - vs); e_s["speed"] = abs(np.linalg.norm(s[7:9]) - vs)
            if fm[k][:6].all():
                cum = np.cumsum(fut[k][:6], 0)
                for q in (1, 2, 3):
                    dstar = cum[2 * q - 1]
                    e_t[f"disp{q}"] = np.linalg.norm(t[7 + 2 * (q - 1): 9 + 2 * (q - 1)] - dstar)
                    e_s[f"disp{q}"] = np.linalg.norm(s[7:9] * q - dstar)
            dist = np.linalg.norm(g[:2])
            rows.append(dict(scene=info["scene_token"], cls=gn[k], moving=bool(vs >= 0.5),
                             dbin=0 if dist < 15 else (1 if dist < 30 else 2), et=e_t, es=e_s))
    # 축 확인
    h = np.asarray(hdiff)
    hist = np.histogram(h, bins=8, range=(-np.pi - np.pi / 8, np.pi - np.pi / 8))[0].tolist() if len(h) else []
    scenes = sorted({r["scene"] for r in rows})
    sid = {s: i for i, s in enumerate(scenes)}
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(scenes), len(scenes)) for _ in range(1000)]

    def summarize(sel):
        out = {}
        for mt in METRICS:
            rr = [r for r in sel if mt in r["et"]]
            if len(rr) < 30:
                continue
            dt = np.array([r["et"][mt] - r["es"][mt] for r in rr])
            sc = np.array([sid[r["scene"]] for r in rr])
            S = np.bincount(sc, weights=dt, minlength=len(scenes)); N = np.bincount(sc, minlength=len(scenes))
            bm = [S[b].sum() / max(N[b].sum(), 1) for b in boots]
            out[mt] = dict(n=len(rr), teacher=float(np.mean([r["et"][mt] for r in rr])),
                           student=float(np.mean([r["es"][mt] for r in rr])), diff=float(dt.mean()),
                           ci95=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                           teacher_better_frac=float((dt < 0).mean()))
        return out

    groups = {"all": rows}
    for c in CLASSES:
        for mv in (False, True):
            for db in (0, 1, 2):
                groups[f"{c}|{'move' if mv else 'static'}|{['0-15', '15-30', '30-50'][db]}"] = [
                    r for r in rows if r["cls"] == c and r["moving"] == mv and r["dbin"] == db]
        groups[f"{c}|all"] = [r for r in rows if r["cls"] == c]
    for mv in (False, True):
        groups[f"all|{'move' if mv else 'static'}"] = [r for r in rows if r["moving"] == mv]
    summ = {k: summarize(v) for k, v in groups.items() if len(v) >= 30}
    better = []
    for k, v in summ.items():
        for mt, s in v.items():
            if s["ci95"][1] < 0:
                better.append(dict(group=k, metric=mt, **s))
    out = dict(pred=a.pred, infos=a.infos, n_gt=n_gt, n_teacher_matched=n_t, n_student_matched=n_s, n_both=n_both,
               teacher_recall=n_t / max(n_gt, 1), student_recall=n_s / max(n_gt, 1),
               heading_axis_hist_45deg_bins_centered_at_minus180_to_135=hist, groups=summ,
               teacher_better_significant=better)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ["n_gt", "n_teacher_matched", "n_student_matched", "n_both", "teacher_recall",
                                          "student_recall", "heading_axis_hist_45deg_bins_centered_at_minus180_to_135"]}))
    print("all:", json.dumps(summ["all"], indent=0))
    print("교사가 유의하게 나은 (부분집단, 지표):", len(better))
    for b in better:
        print(b)


if __name__ == "__main__":
    main()

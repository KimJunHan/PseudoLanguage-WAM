# 수정(2026-11-25): 사용자 지시 "언어 모델 기하를 학생이 더 잘 배우게 — 교사 기하 한계 진단(교사 쪽 사전 시험)" — 새 파일.
"""현 nuScenes VLM 교사(Qwen2-VL-2B, 8 칸 고정 답) 기하를 무엇이 막는지 CPU 로 진단한다(기존 산출물만 읽음, GT 는 채점에만).

입력(모두 기존 파일)
  - train 부분집합 infos (장면 4 번째마다, 7,034 표본): results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl
  - 교사 생성 답(fold 밖): data/nuscenes/laq_cache/_index/teacher_{A,B}.jsonl (gen_text)
  - 교사 SFT 정답(선택된 8 칸): data/vla_teacher/v2/teacher_gt_train.jsonl (targets.objects)
  - 학생(nuImages 과업별 1단계 EMA) 추론: results/lang_distill_study_20261125/trainsub_s1_e3nuim/results.pkl
진단
  A 칸 상한: 표본당 GT 수, 8 칸이 완벽할 때 재현율 상한, 정답 선택 규칙이 덮는 비율, 교사 재현율(선택된 GT / 안 된 GT)
  B 칸별 정확도: 교사 칸 ↔ 정답 칸(같은 표본 선택 8 개) 탐욕 짝(문턱 max(3 m, 0.3·거리)) → 방위각 오차(°)·거리 오차(m, %),
    거리 구간·클래스별. 정밀도@2 m(모든 GT 대비), 칸 순서 일치(칸 k ↔ 정답 칸 k 같은 물체 비율).
  C 숫자 토큰: 소수 첫째 자리 분포(교사 vs 정답), 정수(.0) 비율, 종 오차의 ±10 m 언저리 질량(십의 자리 오류 흔적).
  D 학생 놓침 특성: 거리·LiDAR 점 수·클래스·카메라 영상 속 높이(px, 원본 1600×900 과 교사 입력 504×280 기준).
     교사 재현율을 교사 입력 영상 높이(px) 구간별로.
출력: JSON (--out)
"""
import argparse
import io
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/vla_teacher"))
import common_v2 as C  # noqa: E402

CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle",
           "pedestrian", "traffic_cone"]
CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]
TEACHER_SCALE = 504.0 / 1600.0     # 교사 입력: 156,800 화소 → 280×504 (sft_common.PIXELS)


class _CPU(pickle.Unpickler):
    def find_class(self, m, n):
        if m == "torch.storage" and n == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu")
        return super().find_class(m, n)


def greedy(d, thr):
    pairs = []
    if d.size == 0:
        return pairs
    ui, uj = set(), set()
    for f in np.argsort(d, axis=None):
        i, j = np.unravel_index(f, d.shape)
        if d[i, j] > (thr[i, j] if isinstance(thr, np.ndarray) else thr):
            if not isinstance(thr, np.ndarray):
                break
            continue
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); pairs.append((int(i), int(j)))
    return pairs


def proj_height(info, box):
    """GT 상자 중심이 보이는 카메라 중 영상 높이(px, 원본)가 가장 큰 값. 안 보이면 0."""
    best = 0.0
    c = np.asarray(box[:3], np.float64)
    for cam in CAMS:
        ci = info["cams"][cam]
        R = np.asarray(ci["sensor2lidar_rotation"]); t = np.asarray(ci["sensor2lidar_translation"])
        pc = R.T @ (c - t)
        if pc[2] < 0.5:
            continue
        K = np.asarray(ci["cam_intrinsic"])
        u = K[0, 0] * pc[0] / pc[2] + K[0, 2]; v = K[1, 1] * pc[1] / pc[2] + K[1, 2]
        if not (0 <= u < 1600 and 0 <= v < 900):
            continue
        best = max(best, K[1, 1] * float(box[5]) / pc[2])
    return best


def stat(a):
    a = np.asarray(a, np.float64)
    if not len(a):
        return dict(n=0)
    return dict(n=int(len(a)), mean=float(a.mean()), median=float(np.median(a)), p25=float(np.percentile(a, 25)),
                p75=float(np.percentile(a, 75)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infos", default="results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl")
    ap.add_argument("--pred", default="results/lang_distill_study_20261125/trainsub_s1_e3nuim/results.pkl")
    ap.add_argument("--gt_answers", default="data/vla_teacher/v2/teacher_gt_train.jsonl")
    ap.add_argument("--teacher_idx", default="data/nuscenes/laq_cache/_index")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    infos = pickle.load(open(ROOT / a.infos, "rb"))["infos"]
    toks = {i["token"] for i in infos}
    res = _CPU(open(ROOT / a.pred, "rb")).load()
    assert len(res) == len(infos)
    teach = {}
    for f in ("teacher_A.jsonl", "teacher_B.jsonl"):
        for line in open(ROOT / a.teacher_idx / f):
            r = json.loads(line)
            if r["token"] in toks:
                teach[r["token"]] = (r["teacher"], C.parse_answer(r["gen_text"])["objects"])
    gta = {}
    for line in open(ROOT / a.gt_answers):
        if '"token"' not in line[:60]:
            pass
        r = json.loads(line)
        if r["token"] in toks:
            gta[r["token"]] = r["targets"]["objects"]
    assert len(teach) == len(toks) and len(gta) == len(toks), (len(teach), len(gta), len(toks))

    ngt_list = []; sel_cov = [0, 0]                       # 정답 선택이 덮는 GT 수, 전체
    t_rec = dict(sel=[0, 0], unsel=[0, 0])
    prec = [0, 0]
    slot_same = [0, 0]
    pol = defaultdict(list)    # key → list of (bearing_err_deg, range_err_m, range)
    tenths_t = Counter(); tenths_g = Counter()
    lon_err = []
    miss_rows = []; hit_rows = []
    trec_by_px = defaultdict(lambda: [0, 0])
    trec_by_px_sel = defaultdict(lambda: [0, 0])   # 수정(2026-11-25, 검토 반영): 정답 선택된 GT 만(칸 선택 교란 제거)
    srec_by_px = defaultdict(lambda: [0, 0])
    px_bins = [0, 8, 16, 32, 64, 1e9]
    n_teacher_only = 0; n_student_miss = 0
    for info, r in zip(infos, res):
        tk = info["token"]
        gb = info["gt_boxes"]; gn = info["gt_names"]
        keep = info["valid_flag"] & np.isin(gn, CLASSES) & (np.linalg.norm(gb[:, :2], axis=1) <= 50)
        idx = np.where(keep)[0]
        ngt_list.append(len(idx))
        sel = gta[tk]
        sel_idx = {o["box_index"] for o in sel}
        sel_cov[0] += sum(1 for j in idx if j in sel_idx); sel_cov[1] += len(idx)
        T = teach[tk][1]
        Txy = np.array([[o["lat"], o["lon"]] for o in T], np.float64).reshape(-1, 2)
        # 교사 ↔ GT(2 m, 모든 클래스) — §4 와 같은 짝
        tm = {}
        if len(idx) and len(T):
            d = np.linalg.norm(gb[idx, None, :2] - Txy[None], axis=2)
            tm = {int(idx[i]): j for i, j in greedy(d, 2.0)}
        for j in idx:
            key = "sel" if j in sel_idx else "unsel"
            t_rec[key][1] += 1; t_rec[key][0] += int(j in tm)
        # 정밀도@2 m(모든 GT, valid 무관 ≤55 m, LiDAR 점 ≥1)
        allg = np.where(np.isin(gn, CLASSES) & (info["num_lidar_pts"] > 0))[0]
        if len(T):
            if len(allg):
                d = np.linalg.norm(Txy[:, None] - gb[None, allg, :2], axis=2)
                prec[0] += int((d.min(1) <= 2.0).sum())
            prec[1] += len(T)
        # 교사 칸 ↔ 정답 칸(같은 표본 선택 8 개), 극좌표 오차
        Gxy = np.array([[o["x"], o["y"]] for o in sel], np.float64).reshape(-1, 2)
        if len(T) and len(sel):
            rng_g = np.linalg.norm(Gxy, axis=1)
            d = np.linalg.norm(Gxy[:, None] - Txy[None], axis=2)
            thr = np.maximum(3.0, 0.3 * rng_g)[:, None] * np.ones_like(d)
            for i, j in greedy(d, thr):
                g = Gxy[i]; t = Txy[j]
                bg = np.degrees(np.arctan2(g[0], g[1])); bt = np.degrees(np.arctan2(t[0], t[1]))
                be = abs((bt - bg + 180) % 360 - 180)
                re = np.linalg.norm(t) - np.linalg.norm(g)
                rg = float(np.linalg.norm(g))
                db = "0-10" if rg < 10 else ("10-20" if rg < 20 else ("20-30" if rg < 30 else "30-55"))
                for key in ("all", f"d{db}", f"c{sel[i]['name']}"):
                    pol[key].append((be, re, rg))
                lon_err.append(t[1] - g[1])
            for k in range(min(len(T), len(sel))):
                slot_same[1] += 1
                slot_same[0] += int(np.linalg.norm(Txy[k] - Gxy[k]) <= max(3.0, 0.3 * np.linalg.norm(Gxy[k])))
        for o in T:
            for v in (o["lat"], o["lon"]):
                tenths_t[int(round(abs(v) * 10)) % 10] += 1
        for o in sel:
            for v in (o["lat"], o["lon"]):
                tenths_g[int(round(abs(v) * 10)) % 10] += 1
        # 학생 짝(§4 와 같음) → 놓침 특성
        p = r["img_bbox"]
        pb = p["boxes_3d"].numpy(); ps = p["scores_3d"].numpy(); pl = p["labels_3d"].numpy()
        m = ps >= 0.3
        pb, pl = pb[m], pl[m]
        sm = set()
        for c in np.unique(gn[idx]):
            gi_c = idx[gn[idx] == c]
            pj = np.where(pl == CLASSES.index(c))[0]
            if not len(pj):
                continue
            d = np.linalg.norm(gb[gi_c, None, :2] - pb[None, pj, :2], axis=2)
            for i, j in greedy(d, 2.0):
                sm.add(int(gi_c[i]))
        for j in idx:
            hpx = proj_height(info, gb[j])
            tpx = hpx * TEACHER_SCALE
            b = int(np.searchsorted(px_bins, tpx, side="right") - 1)
            trec_by_px[b][1] += 1; trec_by_px[b][0] += int(j in tm)
            if j in sel_idx:
                trec_by_px_sel[b][1] += 1; trec_by_px_sel[b][0] += int(j in tm)
            srec_by_px[b][1] += 1; srec_by_px[b][0] += int(j in sm)
            row = dict(cls=str(gn[j]), dist=float(np.linalg.norm(gb[j, :2])), npts=int(info["num_lidar_pts"][j]),
                       hpx=hpx, teacher_hit=j in tm)
            if j in sm:
                hit_rows.append(row)
            else:
                miss_rows.append(row); n_student_miss += 1; n_teacher_only += int(j in tm)

    ngt = np.array(ngt_list)
    out = {}
    out["A_slot_cap"] = dict(
        n_samples=len(ngt), gt_per_sample=stat(ngt), frac_samples_gt_gt8=float((ngt > 8).mean()),
        oracle_8slot_recall=float(np.minimum(ngt, 8).sum() / ngt.sum()),
        oracle_16slot_recall=float(np.minimum(ngt, 16).sum() / ngt.sum()),
        oracle_32slot_recall=float(np.minimum(ngt, 32).sum() / ngt.sum()),
        gt_answer_selection_coverage=sel_cov[0] / sel_cov[1],
        teacher_recall_on_selected=t_rec["sel"][0] / max(t_rec["sel"][1], 1),
        teacher_recall_on_unselected=t_rec["unsel"][0] / max(t_rec["unsel"][1], 1),
        teacher_recall_all=(t_rec["sel"][0] + t_rec["unsel"][0]) / max(t_rec["sel"][1] + t_rec["unsel"][1], 1))
    B = dict(precision_at2m=prec[0] / max(prec[1], 1), slot_order_same_object=slot_same[0] / max(slot_same[1], 1))
    for k, v in sorted(pol.items()):
        v = np.array(v)
        B[k] = dict(n=len(v), bearing_err_deg=stat(v[:, 0]), range_err_abs_m=stat(np.abs(v[:, 1])),
                    range_err_signed_m=stat(v[:, 1]), range_err_rel=stat(np.abs(v[:, 1]) / np.maximum(v[:, 2], 1.0)),
                    lateral_equiv_of_bearing_m=stat(np.radians(v[:, 0]) * v[:, 2]))
    out["B_per_slot_polar"] = B
    le = np.array(lon_err)
    out["C_numeric"] = dict(
        teacher_tenths_hist={str(k): tenths_t[k] / sum(tenths_t.values()) for k in range(10)},
        gt_tenths_hist={str(k): tenths_g[k] / sum(tenths_g.values()) for k in range(10)},
        lon_err_frac_abs_in_8_12=float(((np.abs(le) > 8) & (np.abs(le) < 12)).mean()),
        lon_err_frac_abs_in_4_8=float(((np.abs(le) > 4) & (np.abs(le) < 8)).mean()),
        lon_err_hist_1m=np.histogram(le, bins=np.arange(-16.5, 17.5, 1.0))[0].tolist())

    def prof(rows):
        rows_d = np.array([x["dist"] for x in rows]); rows_n = np.array([x["npts"] for x in rows])
        rows_h = np.array([x["hpx"] for x in rows])
        return dict(n=len(rows), dist=stat(rows_d), npts=stat(rows_n), hpx_orig=stat(rows_h),
                    frac_dist_gt30=float((rows_d > 30).mean()), frac_npts_le5=float((rows_n <= 5).mean()),
                    frac_not_visible_center=float((rows_h == 0).mean()),
                    frac_teacher_px_lt16=float((rows_h * TEACHER_SCALE < 16).mean()),
                    cls=dict(Counter(x["cls"] for x in rows).most_common()))
    out["D_student_miss_profile"] = dict(
        misses=prof(miss_rows), hits=prof(hit_rows), n_student_miss=n_student_miss, n_teacher_only=n_teacher_only,
        teacher_only_frac=n_teacher_only / max(n_student_miss, 1),
        teacher_recall_by_teacher_px={f"{px_bins[b]}-{px_bins[b + 1]}": dict(n=v[1], recall=v[0] / max(v[1], 1))
                                      for b, v in sorted(trec_by_px.items())},
        teacher_recall_by_teacher_px_selected_only={f"{px_bins[b]}-{px_bins[b + 1]}": dict(n=v[1], recall=v[0] / max(v[1], 1))
                                                    for b, v in sorted(trec_by_px_sel.items())},
        student_recall_by_teacher_px={f"{px_bins[b]}-{px_bins[b + 1]}": dict(n=v[1], recall=v[0] / max(v[1], 1))
                                      for b, v in sorted(srec_by_px.items())})
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / a.out, "w"), indent=1)
    print(json.dumps(out["A_slot_cap"], indent=1))
    print(json.dumps({k: B[k] for k in ("precision_at2m", "slot_order_same_object")}))
    for k in ("all", "d0-10", "d10-20", "d20-30", "d30-55"):
        if k in B:
            print(k, B[k]["n"], "bear med", round(B[k]["bearing_err_deg"]["median"], 2), "lat-eq med",
                  round(B[k]["lateral_equiv_of_bearing_m"]["median"], 2), "range abs med",
                  round(B[k]["range_err_abs_m"]["median"], 2), "rel med", round(B[k]["range_err_rel"]["median"], 3),
                  "signed med", round(B[k]["range_err_signed_m"]["median"], 2))
    print(json.dumps(out["C_numeric"]))
    print(json.dumps(out["D_student_miss_profile"], indent=1))


if __name__ == "__main__":
    main()

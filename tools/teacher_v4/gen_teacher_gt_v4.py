# 수정(2026-12-03): 교사 v4 정답(nuScenes) — 새 파일, CPU 전용. v2 정답·코드·캐시는 읽기만, 출력은 새 폴더 data/vla_teacher/v4/.
"""v4 정답 = v2 정답 4 줄(문자 단위 그대로 — 캐시 폴더 위치·의미 보존) + 새 3 줄:
  More:  v2 중요도 순위 9..K 위 물체(거리순) 칸 26 토큰(common_v3.fmt_far_object: CLS SEC x y 길이 폭 HEAD MOTION), 빈 칸 <none><_>x25
  Range: Objects 8 칸 + More 칸 순서로 '가장 가까운 면 거리'(라이다 원점 → 상자 BEV 바닥 사각형 최소 거리) UN 4 토큰, 빈 칸 <none><_>x3
  Track: 같은 순서로 과거 dt 초 동안 BEV 변위(현재 중심 − dt 초 전 같은 instance 중심, 현재 라이다 좌표) SN SN 10 토큰;
         dt 초 전 키프레임 없음/instance 없음 = <na><_>x9(손실 제외), 빈 칸 = <none><_>x9
입력 영상 = 6 캠 × 프레임 오프셋(--offsets, 예 '1.0' 또는 '1.5,1.0,0.5'), 시간 오름차순 뒤 현재 6 캠. 과거 프레임 없음 = v2 규칙(가장 이른 실재 프레임 반복).
사용: python tools/teacher_v4/gen_teacher_gt_v4.py --split train --K 24 --offsets 1.0 [--limit N]"""
import argparse
import hashlib
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher")); sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher_v3"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_v2 as V  # noqa: E402
import common_v3 as C3  # noqa: E402
import geom_v4 as GV  # noqa: E402
from measure_gt_v4 import v0_of  # noqa: E402

OUT_DIR = os.path.join(ROOT, "data/vla_teacher/v4")
FORBID = ("data/vla_teacher/v2", "data/vla_teacher/v3", "laq_cache")
MORE_SLOT, RANGE_SLOT, TRACK_SLOT = 26, 4, 10
ANSWER_FORMAT = "v4-sensor"
IMG_H, IMG_W = 448, 896       # 교사 입력만(학생 무변경). BEVCar 시험 시 기하(직접 resize, 자르기 없음) + bicubic — docs/teacher_v4_design_20261203.md §3


def more_line(objs, n):
    return "More: " + "".join(C3.fmt_far_object(r) for r in objs) + V._fill("<none>", MORE_SLOT) * (n - len(objs))


EMPTY = "EMPTY"   # 칸 위치 고정: Range/Track i(0..7) ↔ Objects 칸 i, i(8..K-1) ↔ More 칸 i-8. 빈 칸 = EMPTY


def positional(v2_vals, more_vals, K):
    return list(v2_vals) + [EMPTY] * (8 - len(v2_vals)) + list(more_vals) + [EMPTY] * (K - 8 - len(more_vals))


def range_line(rs):
    return "Range: " + "".join(V._fill("<none>", RANGE_SLOT) if r == EMPTY else V._un(V._r1c(r, 0.0, 99.9, "range")) for r in rs)


def track_line(ds):
    s = ""
    for d in ds:
        if d == EMPTY:
            s += V._fill("<none>", TRACK_SLOT)
        elif d is None:
            s += V._fill("<na>", TRACK_SLOT)
        else:
            s += V._sn(V._r1c(d[0], -99.9, 99.9, "dx")) + V._sn(V._r1c(d[1], -99.9, 99.9, "dy"))
    return "Track: <_>" + s   # 줄 시작 표식 <_>: 'Ġ+'·'Ġ-' 병합 때문에 첫 칸 부호/특수토큰에 따라 토큰 수가 달라지는 것을 막는다(고정 길이)


def instruction_v4(K, dt):
    n = K - 8
    return (f"\nAfter the Action line write three more lines. More: up to {n} further objects ranked after the first 8 by the same "
            "importance, nearest first, each as class, sector, signed x, signed y, length, width, heading, motion "
            "(<static> or direction sector) and speed; empty = <none> and 25 <_>. "
            f"Range: for every object of the Objects line and then of the More line, the distance DD.D in metres from the ego "
            "lidar origin to the nearest point of the object's ground footprint; empty = <none><_><_><_>. "
            f"Track: <_> then, for the same objects, the signed x, y displacement in metres of the object centre over the last {dt:.1f} s "
            "(current minus earlier position); unknown = <na> and 9 <_>; empty = <none> and 9 <_>.")


def frames_line(offsets):
    return ("Inputs: " + str(6 * (len(offsets) + 1)) + " camera images: the 6 surround-view cameras at " +
            ", ".join(f"{o:.1f} s" for o in offsets) + " before the current frame, then the 6 of the current frame, "
            "each in order front, front-left, front-right, back-left, back, back-right (a missing earlier frame is replaced by the "
            "earliest available one);")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--K", type=int, default=24)
    ap.add_argument("--offsets", default="1.0", help="과거 프레임 오프셋(초), 쉼표")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", default=OUT_DIR)
    a = ap.parse_args()
    if any(f in os.path.abspath(a.out_dir) for f in FORBID):
        raise SystemExit("기존 v2/v3/캐시 폴더에는 쓰지 않는다")
    offs = sorted({round(float(x), 1) for x in a.offsets.split(",")}, reverse=True)
    if any(abs(o / 0.5 - round(o / 0.5)) > 1e-6 for o in offs):
        raise SystemExit("오프셋은 0.5 s 배수(nuScenes 키프레임 2 Hz)")
    dt = max(offs); kback = int(round(dt / 0.5))
    os.makedirs(a.out_dir, exist_ok=True)
    infos = pickle.load(open(os.path.join(ROOT, f"data/infos/nuscenes_infos_{a.split}.pkl"), "rb"))["infos"]  # 프로젝트 내부 생성 pkl(신뢰)
    by = {i["token"]: i for i in infos}
    past = GV.past_index(infos, n_back=max(3, kback))
    n_more = a.K - 8
    out = open(os.path.join(a.out_dir, f"teacher_gt_{a.split}.jsonl"), "w")
    st = dict(n=0, more_filled=[], track_na=0, track_slots=0, prev_missing={str(o): 0 for o in offs}, mismatch_v2_set=0)
    with open(os.path.join(ROOT, f"data/vla_teacher/v2/teacher_gt_{a.split}.jsonl")) as f:
        for k, line in enumerate(f):
            if a.limit and k >= a.limit:
                break
            r = json.loads(line); info = by[r["token"]]; pst = past[r["token"]]
            rows, _ = C3.ranked_candidates(info, v0_of(info, pst))
            v2idx = [o["box_index"] for o in r["targets"]["objects"]]
            if set(v2idx) != {x["box_index"] for x in rows[:8]}:
                # v0 출처 차이(과거 포즈 근사)로 회랑 순위가 달라질 수 있다 → v2 선택을 기준으로 고정하고 9 위부터 v2 밖에서 채운다
                st["mismatch_v2_set"] += 1
            rest = [x for x in rows if x["box_index"] not in set(v2idx)][:n_more]
            more = C3.enrich_far(info, C3._clean(sorted(rest, key=lambda x: x["_d"])))
            order = v2idx + [x["box_index"] for x in more]
            boxes = np.asarray(info["gt_boxes"], np.float64)
            pinfo = pst[kback - 1] if kback - 1 < len(pst) else None
            rg = lambda idx: [GV.surface_range(boxes[j]) for j in idx]  # noqa: E731
            tk = lambda idx: [GV.track_disp(info, pinfo, j) for j in idx]  # noqa: E731
            mi = [x["box_index"] for x in more]
            ranges = positional(rg(v2idx), rg(mi), a.K); tracks = positional(tk(v2idx), tk(mi), a.K)
            st["track_na"] += sum(t is None for t in tracks); st["track_slots"] += sum(t != EMPTY for t in tracks)
            answer = r["answer"] + "\n" + more_line(more, n_more) + "\n" + range_line(ranges) + "\n" + track_line(tracks)
            # 영상: 오프셋별 과거 프레임(없으면 가장 이른 실재 프레임, 그것도 없으면 현재)
            cams_past = []
            for o in offs:
                m = int(round(o / 0.5)); p = pst[m - 1] if m - 1 < len(pst) else None
                if p is None:
                    st["prev_missing"][str(o)] += 1
                    p = next((q for q in reversed(pst[:m - 1]) if q is not None), None) or info
                cams_past.append([p["cams"][c]["data_path"] for c in ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
                                                                      "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")])
            # v2 레코드 전체를 이어받고(SFT 로더의 명령·자차 dropout·줄 역할·감독 제외 구간이 그대로 동작) v4 필드만 덮어쓴다.
            #   앞 4 줄이 문자 단위로 같으므로 v2 의 문자 오프셋(answer_spans·loss_mask_spans)은 그대로 유효하다.
            base_len = len(r["answer"]) + 1
            extra_mask = []
            more_s = base_len; rng_s = more_s + len(L4 := more_line(more, n_more)) + 1
            trk_s = rng_s + len(range_line(ranges)) + 1 + len("Track: <_>")
            # 미상(과거 프레임·instance 없음) Track 칸 = 감독 제외(v2 의 <na> 규칙과 같음)
            pos = trk_s
            for t in tracks:
                seg = V._fill("<none>", TRACK_SLOT) if t == EMPTY else (V._fill("<na>", TRACK_SLOT) if t is None else
                      V._sn(V._r1c(t[0], -99.9, 99.9, "dx")) + V._sn(V._r1c(t[1], -99.9, 99.9, "dy")))
                if t is None:
                    extra_mask.append([pos, pos + len(seg)])
                pos += len(seg)
            if pos != len(answer):
                raise RuntimeError("Track 구간 위치 계산 불일치")
            # More 칸의 <na> 운동(GT 속도 NaN) 구간도 제외
            pos = more_s + len("More: ")
            for m2 in more:
                seg = C3.fmt_far_object(m2)
                if m2["motion"] == "na":
                    extra_mask.append([pos + len(seg) - len(V._fill("<na>", 5)), pos + len(seg)])
                pos += len(seg)
            off_m = {o: (int(round(o / 0.5)) - 1 < len(pst) and pst[int(round(o / 0.5)) - 1] is not None) for o in offs}
            rec = dict(r)
            for k3 in ("loss_mask_token_spans", "copy_baseline"):
                rec.pop(k3, None)
            pp = dict(r["prompt_parts"])
            if not pp["instruction"].startswith("Inputs: 12 camera images:"):
                raise RuntimeError("v2 지시문 형식 아님")
            pp["instruction"] = frames_line(offs) + pp["instruction"].split(";", 1)[1] + instruction_v4(a.K, dt)
            sys4 = r["prompt"]["system"].replace("of the current frame and of the previous frame (0.5 s earlier)",
                                                 "of the current frame and of earlier frames")
            if sys4 == r["prompt"]["system"]:
                raise RuntimeError("v2 system 문장 형식 아님")
            pp["system"] = sys4
            rec.update(cams_past=cams_past, past_offsets=offs, past_available={str(o): bool(v) for o, v in off_m.items()},
                       prompt_parts=pp, answer=answer, answer_v2=r["answer"],
                       loss_mask_spans=sorted([list(x) for x in r["loss_mask_spans"]] + extra_mask),
                       targets_v4=dict(order_box_index=order, n_v2=len(v2idx),
                                       more=[{k2: m2[k2] for k2 in ("name", "lat", "lon", "length", "width", "heading", "motion", "speed", "vel_sector", "box_index")} for m2 in more],
                                       range_surface=[x if x == EMPTY else round(x, 3) for x in ranges], track=tracks, track_dt=dt),
                       modes=dict(r["modes"], answer_format=ANSWER_FORMAT, K=a.K, img_hw=[IMG_H, IMG_W], resize="direct_bicubic_no_crop"))
            rec["prompt"] = dict(system=sys4, user="\n".join(x for x in [pp["instruction"], pp.get("command"), pp.get("ego")] if x))
            out.write(json.dumps(rec) + "\n")
            st["n"] += 1; st["more_filled"].append(len(more))
    out.close()
    mf = np.array(st.pop("more_filled"))
    st.update(more_filled_mean=float(mf.mean()), more_full_frac=float((mf == n_more).mean()), K=a.K, offsets=offs,
              track_na_frac=st["track_na"] / max(st["track_slots"], 1))
    json.dump(st, open(os.path.join(a.out_dir, f"gen_stats_{a.split}.json"), "w"), indent=1)
    print(json.dumps(st))


if __name__ == "__main__":
    main()

# 수정(2026-12-03): 교사 v4H B2D 판 정답·머리 정답 생성 — 새 파일, CPU 전용. v2 B2D 교사 자료·코드(gen_teacher_gt_b2d.py·common_b2d.py)는
#   import·읽기만(무수정). nuScenes v4(gen_teacher_gt_v4.py)·v4H(build_head_gt_v4h.py)와 같은 규칙을 Bench2Drive 에 옮긴다.
"""입력: v2 B2D 교사 정답(data/vla_teacher/b2d/gt_v2_sensor_b2d/teacher_gt_b2d_{train,val}.jsonl, 2 Hz 키프레임) — 같은 행·같은 순서.
라벨 출처 = v2 와 같은 Bench2DriveDataset.get_data_info(num_points > 0 상자, 라이다 좌표 +x 오른쪽·+y 전방; gen_teacher_gt_b2d._one 재사용).
텍스트(v4): v2 B2D 4 줄 그대로 + More 16 칸(v2 중요도 순위 9–24 위, 거리순, 26 토큰) + Range 24 + Track 24(지난 1.0 s 변위).
영상: v2 B2D 교사와 같은 6 캠(front, front-left, front-right, back-left, back, back-right) × [t−1.0 s, t] = 12 장.
  t−1.0 s = 같은 clip 의 frame − 10(10 Hz). 없으면 가장 이른 실재 과거 프레임(frame−9..−1 중 가장 이른 것), 그것도 없으면 현재(v2 규칙의 일반화).
  Track 은 frame − 10 이 있을 때만(없으면 <na>, 감독 제외).
머리 정답(v4H): 후보 = B2D 9 검출 클래스 ∧ 중심 ≤ 50 m(데이터셋이 이미 LiDAR 점 > 0 상자만 준다 = nuScenes 'LiDAR 점 ≥ 1' 과 같은 뜻, 6 캠 360°).
  열 = nuScenes 와 같음(cls box vel r_c r_near disp disp_m calib scene) + box_index. calib = 카메라 → (sensor2lidar R, t, K), 원본 1600×900.
사용(cwd = 저장소 루트): python tools/teacher_v4h_b2d/gen_teacher_gt_v4h_b2d.py --split train|val [--limit N] [--workers 32]"""
import argparse
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/vla_teacher", "tools/teacher_v4"):
    sys.path.insert(0, os.path.join(ROOT, p))
import common_b2d as B  # noqa: E402
import gen_teacher_gt_b2d as G2  # noqa: E402  (make_dataset·_one·clip_of 재사용)
import gen_teacher_gt_v4 as G4  # noqa: E402  (줄 함수·지시문)
import geom_v4 as GV  # noqa: E402

V2_DIR = os.path.join(ROOT, "data/vla_teacher/b2d/gt_v2_sensor_b2d")
OUT_DIR = os.path.join(ROOT, "data/vla_teacher/v4h_b2d")
K = 24
N_MORE = K - 8
ANSWER_FORMAT = "v4-sensor-b2d"
HEAD_R_MAX = 50.0
FUT_IDX = (1, 3, 5)
OLD_INPUTS = ("Inputs: 12 camera images: the 6 surround-view cameras of the previous frame (0.5 s earlier), then the 6 of the "
              "current frame, each in order front, front-left, front-right, back-left, back, back-right (if the previous frame is "
              "missing the current frame is repeated);")
OLD_SYS = "of the current frame and of the previous frame (0.5 s earlier)"
NEW_SYS = "of the current frame and of earlier frames"
_G = {}


def ranked_candidates(s, v0):
    """common_b2d.select_objects 와 같은 필터·중요도 키로 모든 후보(절단 없음)."""
    boxes = np.asarray(s["boxes"], np.float64); names = list(s["names"])
    path, _ = B.corridor_path(s, v0)
    vego = np.array([0.0, v0])
    rows = []
    for j in range(len(boxes)):
        name = str(names[j]); x, y = float(boxes[j, 0]), float(boxes[j, 1])
        if not B._obj_ok(name, x, y):
            continue
        dist = (x * x + y * y) ** 0.5
        vx, vy = float(boxes[j, 7]), float(boxes[j, 8])
        fin = bool(np.isfinite(vx) and np.isfinite(vy))
        if not fin:
            vx = vy = 0.0
        spd = (vx * vx + vy * vy) ** 0.5
        moving = spd >= B.MOVING_TH
        p = np.array([x, y])
        cd = B._seg_dist(p, path)
        rr = float((p @ (np.array([vx, vy]) - vego)) / max(dist, 1e-6))
        ttc = dist / -rr if (moving and rr <= -B.CLOSING_MIN) else None
        if cd <= B.CORRIDOR_HALF:
            tier, key = 1, dist
        elif ttc is not None and ttc <= B.TTC_MAX:
            tier, key = 2, ttc
        elif name in B.VRU and dist <= B.VRU_RANGE:
            tier, key = 3, dist
        else:
            tier, key = 4, dist
        rows.append(dict(name=name, sector=B.sector(B.bearing_xy(x, y)), lat=B._r1(x), lon=B._r1(y), dist=round(dist, 1),
                         vel_sector=B.sector(B.bearing_xy(vx, vy)) if moving else None, speed=B._r1(spd) if moving else None,
                         vel_finite=fin, box_index=j, _k=(tier, key, dist), _d=dist))
    rows.sort(key=lambda r: r["_k"])
    return rows


def enrich_far(s, objs):
    boxes = np.asarray(s["boxes"], np.float64)
    out = []
    for r in objs:
        r = {k: v for k, v in r.items() if k not in ("_k", "_d")}
        b = boxes[r["box_index"]]
        r["lat"] = B._r1c(b[0], -99.9, 99.9, "lat"); r["lon"] = B._r1c(b[1], -99.9, 99.9, "lon")
        r["length"] = B._r1c(b[3], 0.0, 99.9, "length"); r["width"] = B._r1c(b[4], 0.0, 99.9, "width")
        r["heading"] = None if r["name"] in B.NO_HEADING else B.sector(B.bearing_xy(np.cos(b[6]), np.sin(b[6])))
        if r["vel_finite"]:
            spd = float(np.hypot(b[7], b[8]))
            r["motion"] = "moving" if spd >= B.MOVING_TH else "static"
            r["speed"] = B._r1c(spd, 0.0, 99.9, "speed")
        else:
            r["motion"], r["speed"], r["vel_sector"] = "na", None, None
        out.append(r)
    return out


def fmt_far_object(r):
    s = B.CLS_TOK[r["name"]] + B.SEC_TOK[r["sector"]] + B._sn(r["lat"]) + B._sn(r["lon"]) + B._un(r["length"]) + B._un(r["width"])
    s += "<na>" if r["heading"] is None else B.HEAD_TOK[r["heading"]]
    if r["motion"] == "na":
        s += B._fill("<na>", 5)
    else:
        s += ("<static>" if r["motion"] == "static" else B.SEC_TOK[r["vel_sector"]]) + B._un(r["speed"])
    return s


def sample(i):
    """데이터셋 색인 → 필요한 것만(v2 _one 재사용 + world2lidar + 카메라 보정)."""
    s = G2._one(i)
    info = G2._DS.data_infos[i]
    s["world2lidar"] = np.asarray(info["sensors"]["LIDAR_TOP"]["world2lidar"], np.float64)
    l2e = np.asarray(info["sensors"]["LIDAR_TOP"]["lidar2ego"], np.float64)
    calib = {}
    for c in G2.CAM_ORDER:
        ci = info["sensors"][c]
        c2l = np.linalg.inv(l2e) @ np.asarray(ci["cam2ego"], np.float64)
        calib[c] = (c2l[:3, :3].astype(np.float32), c2l[:3, 3].astype(np.float32), np.asarray(ci["intrinsic"], np.float32)[:3, :3])
        # 검사: K · inv(cam2lidar) == 데이터셋 lidar2img(학생과 같은 투영)
        Kp = np.eye(4); Kp[:3, :3] = np.asarray(ci["intrinsic"], np.float64)[:3, :3]
        M = Kp @ np.linalg.inv(c2l)
        M2 = s["lidar2img"][s["camera_names"].index(c)]
        if not np.allclose(M, M2, atol=1e-3 * max(1.0, np.abs(M2).max())):
            raise RuntimeError(f"{s['clip']}/{s['frame']}: {c} 보정 불일치")
    s["calib"] = calib
    for k in ("map", "tc", "tc_kind", "lidar2img"):
        s.pop(k, None)
    return s


def track_disp(cur, past, j):
    if past is None:
        return None
    k = np.nonzero(np.asarray(past["ids"]) == int(cur["ids"][j]))[0]
    if len(k) == 0:
        return None
    pb = np.asarray(past["boxes"], np.float64)[k[0]]
    p = cur["world2lidar"] @ np.linalg.inv(past["world2lidar"]) @ np.array([pb[0], pb[1], pb[2], 1.0])
    cb = np.asarray(cur["boxes"], np.float64)[j]
    return float(cb[0] - p[0]), float(cb[1] - p[1])


def head_gt(s):
    boxes = np.asarray(s["boxes"], np.float64)
    names = np.asarray(s["names"])
    r = np.hypot(boxes[:, 0], boxes[:, 1]) if len(boxes) else np.zeros(0)
    cand = np.where(np.isin(names, B.DET_CLASSES) & (r <= HEAD_R_MAX))[0]
    F = np.asarray(s["agent_fut"], np.float64)[cand] if len(cand) else np.zeros((0, 6, 2))
    M = np.asarray(s["agent_mask"])[cand] if len(cand) else np.zeros((0, 6))
    cum = np.cumsum(F, axis=1)
    disp = np.stack([cum[:, i] for i in FUT_IDX], 1) if len(cand) else np.zeros((0, 3, 2))
    disp_m = np.stack([(M[:, :i + 1] == 1).all(1) for i in FUT_IDX], 1) if len(cand) else np.zeros((0, 3), bool)
    return dict(cls=np.array([B.DET_CLASSES.index(n) for n in names[cand]], np.int64), box=boxes[cand, :7].astype(np.float32),
                vel=boxes[cand, 7:9].astype(np.float32), r_c=r[cand].astype(np.float32),
                r_near=np.array([GV.surface_range(b) for b in boxes[cand]], np.float32),
                disp=disp.astype(np.float32), disp_m=disp_m.astype(bool), calib=s["calib"], scene=s["clip"],
                box_index=cand.astype(np.int32))


def build(r):
    frames = _G["frames"]
    clip, frame = r["scene_token"], int(r["frame_idx"])
    i = frames[(clip, frame)]
    s = sample(i)
    if s["cams"] != r["cams"]:
        raise RuntimeError(f"{r['token']}: 현재 영상이 v2 행과 다르다")
    p10 = sample(frames[(clip, frame - 10)]) if (clip, frame - 10) in frames else None
    if p10 is not None:
        pimg_cams, src = p10["cams"], "dt1.0"
    else:
        ear = next((frame - d for d in range(9, 0, -1) if (clip, frame - d) in frames), None)
        if ear is not None:
            inf = G2._DS.data_infos[frames[(clip, ear)]]
            pimg_cams, src = [os.path.join("data/bench2drive", inf["sensors"][c]["data_path"]) for c in G2.CAM_ORDER], "earliest"
        else:
            pimg_cams, src = s["cams"], "current"
    v0 = max(float(r["ego_status"]["raw"]["ego_vel"][0]), 0.0)   # v2 ego_inputs_b2d 와 같은 값
    rows = ranked_candidates(s, v0)
    v2idx = [o["box_index"] for o in r["targets"]["objects"]]
    mism = set(v2idx) != {x["box_index"] for x in rows[:8]}
    rest = [x for x in rows if x["box_index"] not in set(v2idx)][:N_MORE]
    more = enrich_far(s, sorted(rest, key=lambda x: x["_d"]))
    boxes = np.asarray(s["boxes"], np.float64)
    mi = [x["box_index"] for x in more]
    ranges = G4.positional([GV.surface_range(boxes[j]) for j in v2idx], [GV.surface_range(boxes[j]) for j in mi], K)
    tracks = G4.positional([track_disp(s, p10, j) for j in v2idx], [track_disp(s, p10, j) for j in mi], K)
    ml = "More: " + "".join(fmt_far_object(m) for m in more) + B._fill("<none>", G4.MORE_SLOT) * (N_MORE - len(more))
    rl = G4.range_line(ranges); tl = G4.track_line(tracks)
    answer = r["answer"] + "\n" + ml + "\n" + rl + "\n" + tl
    extra = []
    base = len(r["answer"]) + 1
    pos = base + len(ml) + 1 + len(rl) + 1 + len("Track: <_>")
    for t in tracks:
        seg = B._fill("<none>", G4.TRACK_SLOT) if t == G4.EMPTY else (B._fill("<na>", G4.TRACK_SLOT) if t is None else
              B._sn(B._r1c(t[0], -99.9, 99.9, "dx")) + B._sn(B._r1c(t[1], -99.9, 99.9, "dy")))
        if t is None:
            extra.append([pos, pos + len(seg)])
        pos += len(seg)
    if pos != len(answer):
        raise RuntimeError(f"{r['token']}: Track 구간 위치 계산 불일치")
    pos = base + len("More: ")
    for m in more:
        seg = fmt_far_object(m)
        if m["motion"] == "na":
            extra.append([pos + len(seg) - len(B._fill("<na>", 5)), pos + len(seg)])
        pos += len(seg)
    rec = dict(r)
    for k in ("loss_mask_token_spans", "copy_baseline"):
        rec.pop(k, None)
    pp = dict(r["prompt_parts"])
    if not pp["instruction"].startswith(OLD_INPUTS):
        raise RuntimeError(f"{r['token']}: v2 B2D 지시문 형식 아님")
    pp["instruction"] = G4.frames_line([1.0]) + pp["instruction"][len(OLD_INPUTS):] + G4.instruction_v4(K, 1.0)
    sys4 = r["prompt"]["system"].replace(OLD_SYS, NEW_SYS)
    if sys4 == r["prompt"]["system"]:
        raise RuntimeError(f"{r['token']}: v2 system 문장 형식 아님")
    pp["system"] = sys4
    rec.update(cams_past=[pimg_cams], past_offsets=[1.0], past_available={"1.0": p10 is not None}, past_source=src,
               prompt_parts=pp, answer=answer, answer_v2=r["answer"],
               loss_mask_spans=sorted([list(x) for x in r["loss_mask_spans"]] + extra),
               targets_v4=dict(order_box_index=v2idx + mi, n_v2=len(v2idx),
                               more=[{k2: m[k2] for k2 in ("name", "lat", "lon", "length", "width", "heading", "motion", "speed",
                                                           "vel_sector", "box_index")} for m in more],
                               range_surface=[x if x == G4.EMPTY else round(x, 3) for x in ranges], track=tracks, track_dt=1.0),
               modes=dict(r["modes"], answer_format=ANSWER_FORMAT, K=K, img_hw=[G4.IMG_H, G4.IMG_W], resize="direct_bicubic_no_crop"))
    rec["prompt"] = dict(system=sys4, user="\n".join(x for x in [pp["instruction"], pp.get("command"), pp.get("target"), pp.get("ego")] if x))
    hg = head_gt(s)
    cov = len(set(v2idx + mi) & set(hg["box_index"].tolist())); cov8 = len(set(v2idx) & set(hg["box_index"].tolist()))
    st = dict(mism=mism, more_n=len(more), track_na=sum(t is None for t in tracks), track_slots=sum(t != G4.EMPTY for t in tracks),
              src=src, cand=len(rows), n_head=len(hg["cls"]), cov=cov, cov8=cov8)
    return rec, hg, st


def work(chunk):
    return [build(r) for r in chunk]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out_dir", default=OUT_DIR)
    a = ap.parse_args()
    if os.path.abspath(a.out_dir).startswith(os.path.abspath(V2_DIR)):
        raise SystemExit("v2 자료 폴더에는 쓰지 않는다")
    os.chdir(ROOT)
    t0 = time.time()
    G2._DS = G2.make_dataset(a.split)
    frames = {}
    for i in range(len(G2._DS)):
        inf = G2._DS.data_infos[i]
        frames[(G2.clip_of(inf["folder"]), int(inf["frame_idx"]))] = i
    _G["frames"] = frames
    print(f"[v4h-b2d] {a.split}: 데이터셋 {len(G2._DS)} 프레임, 적재 {time.time() - t0:.0f}s", flush=True)
    rows = [json.loads(l) for l in open(os.path.join(V2_DIR, f"teacher_gt_b2d_{a.split}.jsonl"))]
    if a.limit:
        rows = rows[:a.limit]
    chunks = [rows[k:k + 200] for k in range(0, len(rows), 200)]
    res = []
    with mp.get_context("fork").Pool(a.workers) as pool:
        for k, out in enumerate(pool.imap(work, chunks)):
            res += out
            if (k + 1) % 20 == 0:
                print(f"  {len(res)}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    dst = os.path.join(a.out_dir, f"teacher_gt_b2d_{a.split}.jsonl")
    with open(dst + ".tmp", "w") as fo:
        for (rec, _, _), r in zip(res, rows):
            if rec["token"] != r["token"]:
                raise RuntimeError("순서 불일치")
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(dst + ".tmp", dst)
    hp = os.path.join(a.out_dir, f"head_gt_{a.split}.pkl")
    pickle.dump({rec["token"]: hg for rec, hg, _ in res}, open(hp + ".tmp", "wb"), protocol=4)
    os.replace(hp + ".tmp", hp)
    for f in ("special_tokens.txt",):
        import shutil
        shutil.copy(os.path.join(V2_DIR, f), os.path.join(a.out_dir, f))
    S = [s for _, _, s in res]
    nh = np.array([s["n_head"] for s in S]); mf = np.array([s["more_n"] for s in S])
    st = dict(split=a.split, n=len(S), limit=a.limit, K=K, mismatch_v2_set=int(sum(s["mism"] for s in S)),
              more_filled_mean=float(mf.mean()), more_full_frac=float((mf == N_MORE).mean()),
              past_source={k: sum(s["src"] == k for s in S) for k in ("dt1.0", "earliest", "current")},
              track_na_frac=sum(s["track_na"] for s in S) / max(sum(s["track_slots"] for s in S), 1),
              candidates_mean=float(np.mean([s["cand"] for s in S])),
              head_gt=dict(total=int(nh.sum()), mean=float(nh.mean()), max=int(nh.max())),
              text_recall_ub_K24_vs_head_gt=sum(s["cov"] for s in S) / max(int(nh.sum()), 1),
              text_recall_ub_K8_vs_head_gt=sum(s["cov8"] for s in S) / max(int(nh.sum()), 1),
              seconds=round(time.time() - t0, 1))
    if nh.max() > 300:
        raise SystemExit(f"머리 GT 최대 {nh.max()} > 쿼리 300")
    json.dump(st, open(os.path.join(a.out_dir, f"gen_stats_{a.split}.json"), "w"), indent=1)
    print(json.dumps(st), flush=True)


if __name__ == "__main__":
    main()

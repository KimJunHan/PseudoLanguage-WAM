# 수정(2026-12-03): 교사 v4H NAVSIM 판 정답 생성 — 새 파일, CPU 전용. v2 NAVSIM SFT 자료(navsim_sft_scene_20261019)·코드는 읽기만.
"""v4 NAVSIM 정답 = v2 NAVSIM 정답 4 줄(문자 단위 그대로) + nuScenes v4 와 같은 새 3 줄(More 16 칸 · Range 24 · Track 24).
표본·분할 = v2 NAVSIM SFT 자료의 fold{A,B}_{train,holdout}.jsonl 와 같은 행·같은 순서(token 단위 대조) → 교사 A/B 교차 적합 그대로.
영상 = 전방 3 캠(CAM_L0·F0·R0, v2 와 같은 집합·순서) × [t−1.0 s, t] = 6 장, 교사 입력 때 448×896 직접 bicubic(sft 쪽).
  t−1.0 s = 같은 로그에서 시각이 가장 가까운 프레임(OpenScene 2 Hz → 2 프레임 앞; common_v4_navsim.past_frames).
사용: python -I tools/teacher_v4h_navsim/gen_teacher_gt_v4_navsim.py [--limit N] [--workers 32]"""
import argparse
import hashlib
import json
import os
import pickle
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common_v4_navsim as CN  # noqa: E402
import navsim_teacher_common as N  # noqa: E402
import navsim_sft_common as NS  # noqa: E402
import common_v2 as V  # noqa: E402
import gen_teacher_gt_v4 as G4  # noqa: E402  (nuScenes v4 의 줄 함수·지시문 재사용 — import 만)

K = 24
N_MORE = K - 8
PARTS = ("foldA_train", "foldA_holdout", "foldB_train", "foldB_holdout")
ANSWER_FORMAT = "v4-sensor-navsim"
OLD_INPUTS = ("Inputs: 6 camera images: the 3 front cameras of the previous frame (0.5 s earlier), then the 3 of the "
              "current frame, each in order front-left, front, front-right (if the previous frame is missing the "
              "current frame is repeated);")
NEW_INPUTS = ("Inputs: 6 camera images: the 3 front cameras at 1.0 s before the current frame, then the 3 of the current frame, "
              "each in order front-left, front, front-right (a missing earlier frame is replaced by the earliest available one);")
OLD_SYS = "of the current frame and of the previous frame (0.5 s earlier)"
NEW_SYS = "of the current frame and of earlier frames"

_G = {}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def cam_paths(info):
    return [info["cams"][c]["data_path"] for c in CN.CAMS]


def build(r):
    by, idx = _G["by"], _G["idx"]
    info = by[r["token"]]
    v = N.teacher_view(info, {})
    v0 = CN.v0_of(info)
    rows = CN.ranked_candidates(v, v0)
    v2idx = [o["box_index"] for o in r["targets"]["objects"]]
    mism = set(v2idx) != {x["box_index"] for x in rows[:8]}
    rest = [x for x in rows if x["box_index"] not in set(v2idx)][:N_MORE]
    more = CN.enrich_far(v, sorted(rest, key=lambda x: x["_d"]))
    order = v2idx + [x["box_index"] for x in more]
    boxes = np.asarray(v["gt_boxes"], np.float64)
    p10, pimg, src, dt_img = CN.past_frames(idx, r["token"])
    mi = [x["box_index"] for x in more]
    rg = lambda ii: [GV_surface(boxes[j]) for j in ii]  # noqa: E731
    tk = lambda ii: [CN.track_disp(info, p10, j) for j in ii]  # noqa: E731
    ranges = G4.positional(rg(v2idx), rg(mi), K); tracks = G4.positional(tk(v2idx), tk(mi), K)
    ml = "More: " + "".join(CN.fmt_far_object(m) for m in more) + V._fill("<none>", G4.MORE_SLOT) * (N_MORE - len(more))
    rl = G4.range_line(ranges); tl = G4.track_line(tracks)
    answer = r["answer"] + "\n" + ml + "\n" + rl + "\n" + tl
    # 감독 제외: Track <na> 칸 + More 칸 운동 <na>(GT 속도 비유한) — nuScenes v4 와 같은 규칙
    extra = []
    base_len = len(r["answer"]) + 1
    pos = base_len + len(ml) + 1 + len(rl) + 1 + len("Track: <_>")
    for t in tracks:
        seg = V._fill("<none>", G4.TRACK_SLOT) if t == G4.EMPTY else (V._fill("<na>", G4.TRACK_SLOT) if t is None else
              V._sn(V._r1c(t[0], -99.9, 99.9, "dx")) + V._sn(V._r1c(t[1], -99.9, 99.9, "dy")))
        if t is None:
            extra.append([pos, pos + len(seg)])
        pos += len(seg)
    if pos != len(answer):
        raise RuntimeError(f"{r['token']}: Track 구간 위치 계산 불일치")
    pos = base_len + len("More: ")
    for m in more:
        seg = CN.fmt_far_object(m)
        if m["motion"] == "na":
            extra.append([pos + len(seg) - len(V._fill("<na>", 5)), pos + len(seg)])
        pos += len(seg)
    rec = dict(r)
    for k in ("loss_mask_token_spans", "copy_baseline"):
        rec.pop(k, None)
    pp = dict(r["prompt_parts"])
    if not pp["instruction"].startswith(OLD_INPUTS):
        raise RuntimeError(f"{r['token']}: v2 NAVSIM 지시문 형식 아님")
    pp["instruction"] = NEW_INPUTS + pp["instruction"][len(OLD_INPUTS):] + G4.instruction_v4(K, CN.DT_TARGET)
    sys4 = r["prompt"]["system"].replace(OLD_SYS, NEW_SYS)
    if sys4 == r["prompt"]["system"]:
        raise RuntimeError(f"{r['token']}: v2 system 문장 형식 아님")
    pp["system"] = sys4
    # 영상 경로: infos 의 절대 경로(nas_mirror) — v2 행의 cams(/mnt/nas2/...)와 같은 파일인지 이름 대조
    cur = cam_paths(info)
    if [os.path.basename(p) for p in cur] != [os.path.basename(p) for p in r["cams"]]:
        raise RuntimeError(f"{r['token']}: 현재 프레임 영상이 v2 행과 다르다")
    rec.update(cams=cur, cams_past=[cam_paths(pimg)], past_offsets=[CN.DT_TARGET],
               past_available={"1.0": p10 is not None}, past_source=src, past_dt_s=round(dt_img, 4),
               past_token=pimg["token"], prompt_parts=pp, answer=answer, answer_v2=r["answer"],
               loss_mask_spans=sorted([list(x) for x in r["loss_mask_spans"]] + extra),
               targets_v4=dict(order_box_index=order, n_v2=len(v2idx),
                               more=[{k2: m[k2] for k2 in ("name", "lat", "lon", "length", "width", "heading", "motion", "speed",
                                                           "vel_sector", "box_index")} for m in more],
                               range_surface=[x if x == G4.EMPTY else round(x, 3) for x in ranges], track=tracks,
                               track_dt=CN.DT_TARGET),
               modes=dict(r["modes"], answer_format=ANSWER_FORMAT, K=K, img_hw=[G4.IMG_H, G4.IMG_W], resize="direct_bicubic_no_crop"))
    rec["prompt"] = dict(system=sys4, user="\n".join(x for x in [pp["instruction"], pp.get("command"), pp.get("ego")] if x))
    st = dict(mism=mism, more_n=len(more), track_na=sum(t is None for t in tracks), track_slots=sum(t != G4.EMPTY for t in tracks),
              src=src, dt=dt_img, cand=len(rows))
    return rec, st


def GV_surface(b):
    return CN.GV.surface_range(b)


def work(chunk):
    out = []
    for r in chunk:
        out.append(build(r))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft_dir", default=NS.NAVSIM_SFT_DIR)
    ap.add_argument("--infos", default=CN.NAVTRAIN_PKL)
    ap.add_argument("--out_dir", default=os.path.join(CN.OUT_DIR, "sft"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    if os.path.abspath(a.out_dir).startswith(os.path.abspath(a.sft_dir)):
        raise SystemExit("v2 자료 폴더에는 쓰지 않는다")
    t0 = time.time()
    man, _ = NS.load_manifest(a.sft_dir)
    infos = pickle.load(open(a.infos, "rb"))["infos"]   # 프로젝트 자체 생성 infos(v2 NAVSIM 교사와 같은 파일, 신뢰 경로)
    by = {}
    for i in infos:
        by.setdefault(i["token"], i)
    _G.update(by=by, idx=CN.log_index(list(by.values())))
    os.makedirs(a.out_dir, exist_ok=True)
    stats = dict(parts={}, K=K, offsets=[CN.DT_TARGET])
    files = {}
    for part in PARTS:
        src = os.path.join(a.sft_dir, f"{part}.jsonl")
        sha = sha256(src)
        if sha != man["files"][part]:
            raise SystemExit(f"{src}: sha256 != manifest")
        rows = NS.read_jsonl(src)
        if a.limit:
            rows = rows[:a.limit]
        chunks = [rows[k:k + 500] for k in range(0, len(rows), 500)]
        res = []
        with Pool(a.workers) as pool:
            for out in pool.imap(work, chunks):
                res += out
        dst = os.path.join(a.out_dir, f"{part}.jsonl")
        with open(dst + ".tmp", "w") as fo:
            for (rec, _), r in zip(res, rows):
                if rec["token"] != r["token"]:
                    raise RuntimeError("순서 불일치")
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(dst + ".tmp", dst)
        S = [s for _, s in res]
        mf = np.array([s["more_n"] for s in S]); dts = np.array([s["dt"] for s in S if s["src"] == "dt1.0"])
        srcs = {k: sum(s["src"] == k for s in S) for k in ("dt1.0", "earliest", "current")}
        stats["parts"][part] = dict(n=len(S), mismatch_v2_set=int(sum(s["mism"] for s in S)), more_filled_mean=float(mf.mean()),
                                    more_full_frac=float((mf == N_MORE).mean()), past_source=srcs,
                                    dt_s=dict(min=float(dts.min()), max=float(dts.max()), mean=float(dts.mean())) if len(dts) else None,
                                    track_na_frac=sum(s["track_na"] for s in S) / max(sum(s["track_slots"] for s in S), 1),
                                    candidates_mean=float(np.mean([s["cand"] for s in S])),
                                    text_slot_recall_ub_K24=float(np.sum([min(s["cand"], K) for s in S]) / max(np.sum([s["cand"] for s in S]), 1)),
                                    text_slot_recall_ub_K8=float(np.sum([min(s["cand"], 8) for s in S]) / max(np.sum([s["cand"] for s in S]), 1)))
        files[part] = sha256(dst)
        print(part, json.dumps(stats["parts"][part]), f"{time.time() - t0:.0f}s", flush=True)
    shutil.copy(os.path.join(a.sft_dir, "special_tokens.txt"), os.path.join(a.out_dir, "special_tokens.txt"))
    m4 = dict(created="2026-12-03", kind="v4h_navsim_sft", answer_format=ANSWER_FORMAT, K=K,
              source_sft_dir=a.sft_dir, source_manifest_sha256=sha256(os.path.join(a.sft_dir, "manifest.json")),
              source_files=man["files"], infos=a.infos, files=files, limit=a.limit,
              counts={p: stats["parts"][p]["n"] for p in PARTS},
              rule="행·순서 = v2 NAVSIM SFT 자료와 같음(token 대조), 앞 4 줄 = v2 정답, 영상 = 전방 3 캠 × [t−1.0 s, t]")
    json.dump(m4, open(os.path.join(a.out_dir, "manifest.json"), "w"), indent=1, ensure_ascii=False)
    json.dump(stats, open(os.path.join(a.out_dir, "gen_stats.json"), "w"), indent=1)
    print(f"끝 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

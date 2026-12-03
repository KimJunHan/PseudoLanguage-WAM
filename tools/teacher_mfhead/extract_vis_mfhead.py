# 수정(2026-12-03): 교사 mfhead — 새 파일(CPU). 기존 v2 교사 캐시 context 폴더에서 현재 프레임 6 캠 영상 토큰 1,080 개만 떼어
#   한 개의 memmap 으로 모은다(값 변환 없음: bf16 비트를 uint16 으로 그대로 저장 → 정밀도 손실·fp16 넘침 없음).
"""입력  data/nuscenes/laq_cache/context/<token>.pt = {'hidden': (1832, 1536) bf16, 'attn_mask': (1832,)}
       (context/_meta.json: 앞 1,080 = 현재 프레임 6 캠 영상 토큰, 캠 순서 = 레코드 cams 순서, 캠당 10 × 18 행 우선, 그 뒤 user 텍스트 752)
출력  data/nuscenes/teacher_mfhead_vis/vis_bf16.u16   uint16 memmap (N, 1080, 1536)
      data/nuscenes/teacher_mfhead_vis/index.json      {"tokens": [...], "shape": [...], "source": ...}  행 순서 = train infos 다음 val infos
사용  python tools/teacher_mfhead/extract_vis_mfhead.py --jobs 32"""
import argparse
import json
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "data/nuscenes/laq_cache/context")
OUT = os.path.join(ROOT, "data/nuscenes/teacher_mfhead_vis")
N_VIS, D = 1080, 1536
G = {}


def work(args):
    import torch
    lo, hi = args
    mm = np.memmap(G["path"], dtype=np.uint16, mode="r+", shape=G["shape"])
    for r in range(lo, hi):
        tk = G["tokens"][r]
        d = torch.load(os.path.join(SRC, tk + ".pt"), map_location="cpu", weights_only=True)  # 텐서 dict 만
        h, am = d["hidden"], d["attn_mask"]
        if h.shape != (1832, D) or h.dtype != torch.bfloat16:
            raise RuntimeError(f"{tk}: hidden {tuple(h.shape)} {h.dtype}")
        if int(am[:N_VIS].sum()) != N_VIS:
            raise RuntimeError(f"{tk}: 영상 구간 attn_mask 합 {int(am[:N_VIS].sum())} != {N_VIS}")
        x = h[:N_VIS].contiguous().view(torch.int16).numpy().view(np.uint16)
        if not torch.isfinite(h[:N_VIS].float()).all():
            raise RuntimeError(f"{tk}: 비유한 은닉 상태")
        mm[r] = x
    mm.flush()
    return hi - lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args()
    toks = []
    for sp in ("train", "val"):
        infos = pickle.load(open(os.path.join(ROOT, f"data/infos/nuscenes_infos_{sp}.pkl"), "rb"))["infos"]  # 프로젝트 생성 pkl
        toks += [i["token"] for i in infos]
    miss = [t for t in toks if not os.path.exists(os.path.join(SRC, t + ".pt"))]
    if miss:
        raise SystemExit(f"캐시 없는 표본 {len(miss)}: {miss[:3]}")
    os.makedirs(OUT, exist_ok=True)
    shape = (len(toks), N_VIS, D)
    path = os.path.join(OUT, "vis_bf16.u16")
    np.memmap(path, dtype=np.uint16, mode="w+", shape=shape).flush()
    G.update(tokens=toks, path=path, shape=shape)
    chunks = [(i, min(i + 64, len(toks))) for i in range(0, len(toks), 64)]
    t0, done = time.time(), 0
    with Pool(a.jobs) as p:
        for n in p.imap_unordered(work, chunks):
            done += n
            if done % 3200 < 64:
                print(f"{done}/{len(toks)} {time.time() - t0:.0f}s", flush=True)
    json.dump(dict(tokens=toks, shape=list(shape), dtype="bfloat16 bits as uint16", source="laq_cache/context[:1080] (layer 18, v2 교사 2-fold 캐시 그대로)",
                   grid=[6, 10, 18], cam_order="record cams order (CAM_FRONT, FRONT_LEFT, FRONT_RIGHT, BACK_LEFT, BACK, BACK_RIGHT)"),
              open(os.path.join(OUT, "index.json"), "w"))
    print(f"끝 {len(toks)} 표본 {time.time() - t0:.0f}s, {os.path.getsize(path) / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()

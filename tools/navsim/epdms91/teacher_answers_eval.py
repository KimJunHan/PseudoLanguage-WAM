# 신규(2026-12-01): NAVSIM EPDMS ≥ 91 navtest·navhard 적용(docs/navsim_epdms91_20261130.md §5) — teacher_answers.py 사본.
#   수정: token 목록 = 덤프 modes.npz(--tokens-from), 색인 폴더 지정(navtest = laq_cache, navhard = laq_cache_navhard), token 길이 가변(navhard 17 자) 파싱,
#   교차 적합 단언은 val 분할(교사 A ↔ val.B). 부호화·파서는 원본 함수 그대로(import). 아래는 사본 원본의 머리말.
# 신규(2026-11-30): NAVSIM EPDMS ≥ 92 언어 경로 — 교사(Qwen2-VL-2B) 캐시 색인의 생성 답(gen_text)을 엄격 파서로 읽어 token 별 구조 배열로 저장.
"""docs/navsim_epdms92_lang_20261130.md §0.2. 기존 소스 무수정(navsim_teacher_common.parse_answer 를 import 해 그대로 씀).
입력: data/navsim/laq_cache/_index/teacher_{A,B}.s{0,1}of2.jsonl (교차 적합 — token 마다 자기를 학습하지 않은 교사의 답 하나).
출력 npz(ego 좌표: x 전방, y 왼쪽; 교사 프레임 x_t 오른쪽·y_t 전방 → x_e = y_t, y_e = −x_t):
  tokens (n,), teacher (n,) 'A'/'B', part (n,)
  obj (n,8,F_OBJ): valid, cls(0..6), x, y, length, width, heading_e(rad, nan=na), motion(0 정지·1 이동·2 미상), speed,
                   fut1x, fut1y, fut2x, fut2y, fut3x, fut3y (누적 변위 ego, nan=na), ttc(0 lt2·1 2_4·2 4_6·3 safe·4 na)
  mp (n,F_MAP): valid, pc_dist(없음 30, 위 0), n_div, n_bnd, [단면 0/10/20 × (div_l, div_r, bnd_l, bnd_r)](nan=없음), free
  lon (n,) 0..3(−1 na), lat (n,) 0..4(−1 na), act (n,8,2) ego(nan=na)
파싱 실패는 건너뛰지 않고 예외로 멈춘다(원인 확인용 token 출력).
사용: $NAVSIM_PY tools/navsim/epdms92_lang/teacher_answers.py --split tune held --out results/navsim_epdms92_lang_20261130/teacher_ans_tuneheld.npz
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "vla_teacher"))
import navsim_teacher_common as NT  # noqa: E402
import common_v2 as C  # noqa: E402

CB_DIR = "/home1/irteam/data-vol1/nas_mirror/nuscenes_original_junhan/phd_thesis/navsim/teacher/navsim_codebook_20261019"
CHAINS = os.path.join(ROOT, "results/navsim_epdms90_20261123/chains_ext.npz")
SECTORS = ["front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left"]   # 시계방향 45° (teacher_metrics.SECTORS)
CLS = ["car", "pedestrian", "bicycle", "traffic_cone", "barrier", "czone_sign", "generic_object"]
LON = ["accelerate", "keep speed", "decelerate", "stop"]
LAT = ["go straight", "turn left", "turn right", "lane change left", "lane change right"]
TTC = ["lt2", "2_4", "4_6", "safe"]
F_OBJ = 16
F_MAP = 17


def t2e(xt, yt):
    return yt, -xt


def encode(parsed, cb):
    obj = np.zeros((8, F_OBJ)); obj[:, 6] = np.nan; obj[:, 9:15] = np.nan; obj[:, 15] = 4
    for k, o in enumerate(parsed["objects"]):
        x, y = t2e(o["lat"], o["lon"])
        hd = np.nan if o["heading"] is None else -np.deg2rad(45.0 * SECTORS.index(o["heading"]))   # 시계방향 방위 → ego 반시계 yaw
        mot = {"static": 0, "moving": 1, "na": 2}[o["motion"]]
        row = [1, CLS.index(o["name"]), x, y, o["length"], o["width"], hd, mot, o["speed"] if o["speed"] is not None else np.nan]
        for f in o["fut"]:
            row += [np.nan, np.nan] if f is None else list(t2e(f[0], f[1]))
        row += [4 if o["ttc"] is None else TTC.index(o["ttc"])]
        obj[k] = row
    mp = np.full(F_MAP, np.nan); mp[0] = 0
    m = parsed["map"]
    if m is not None:
        pc = m["ped_crossing"]
        mp[0] = 1
        mp[1] = 30.0 if pc is None else (0.0 if pc["sector"] == "here" else pc["dist"])
        mp[2], mp[3] = m["n_divider"], m["n_boundary"]
        j = 4
        for y in C.LANE_Y:
            for key in ("div_l", "div_r", "bnd_l", "bnd_r"):
                v = m["lanes"][str(y)][key]
                mp[j] = np.nan if v is None else v; j += 1
        mp[16] = m["free_dist"]
    it = parsed["intent"]
    lon = -1 if it is None else LON.index(it["longitudinal"])
    lat = -1 if it is None else LAT.index(it["lateral"])
    if parsed["action"] is None:
        act = np.full((8, 2), np.nan)
    else:
        rec = cb.decode(parsed["action"])          # 교사 프레임
        act = np.stack([rec[:, 1], -rec[:, 0]], -1)
    return obj, mp, lon, lat, act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens-from", required=True)   # 수정(2026-12-01): 덤프 modes.npz
    ap.add_argument("--index", default=os.path.join(ROOT, "data/navsim/laq_cache/_index"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    cb = NT.configure(os.path.join(CB_DIR, "navsim_action_codebook.npz"), os.path.join(CB_DIR, "navsim_intent_thresholds.json"))
    assert cb.K == 2045 and NT.ACTION_K == 2045
    want = set(np.load(a.tokens_from)["tokens"].astype(str))   # 수정(2026-12-01)
    recs = {}
    for f in sorted(glob.glob(os.path.join(a.index, "teacher_*.jsonl"))):
        for line in open(f):
            # gen_ids 가 커서 token 만 먼저 확인
            i = line.find('"token": "') + 10   # 수정(2026-12-01): 가변 길이 token
            tok = line[i:line.find('"', i)]
            if tok not in want:
                continue
            d = json.loads(line)
            assert d["token"] == tok
            if tok in recs:
                raise RuntimeError(f"token {tok} 이 색인에 두 번")
            recs[tok] = (d["teacher"], d["part"], d["gen_text"], bool(d["grammar_ok"]), bool(d["parse_ok"]))
        print(f"{os.path.basename(f)} 누적 {len(recs)} ({time.time() - t0:.0f}s)", flush=True)
    miss = want - set(recs)
    if miss:
        raise RuntimeError(f"교사 답 없는 token {len(miss)} 개, 예 {sorted(miss)[:5]}")
    toks = np.array(sorted(want))
    n = len(toks)
    OBJ = np.zeros((n, 8, F_OBJ)); MP = np.zeros((n, F_MAP)); LO = np.zeros(n, int); LA = np.zeros(n, int); ACT = np.zeros((n, 8, 2))
    TE = np.empty(n, "<U1"); PA = np.empty(n, "<U8")
    nbad_flag = 0
    for i, t in enumerate(toks):
        te, pa, txt, gok, pok = recs[t]
        nbad_flag += int(not (gok and pok))
        try:
            parsed, _ = NT.parse_answer(txt)
        except Exception as e:
            raise RuntimeError(f"파싱 실패 token {t}: {e}\n{txt[:300]}")
        OBJ[i], MP[i], LO[i], LA[i], ACT[i] = encode(parsed, cb)
        TE[i], PA[i] = te, pa
    # 교차 적합 확인(평가 분할): 교사 A ↔ val.B, 교사 B ↔ val.A   # 수정(2026-12-01)
    assert all(pa.startswith("val.") and ((te == "A") == pa.endswith(".B")) for te, pa in zip(TE, PA))
    np.savez_compressed(a.out, tokens=toks, teacher=TE, part=PA, obj=OBJ, mp=MP, lon=LO, lat=LA, act=ACT,
                        meta=json.dumps(dict(tokens_from=os.path.abspath(a.tokens_from), index=os.path.abspath(a.index), n=n, index_flag_bad=nbad_flag, codebook=CB_DIR, F_OBJ=F_OBJ, F_MAP=F_MAP)))
    st = dict(n=n, index_flag_bad=nbad_flag, n_obj_mean=float(OBJ[..., 0].sum(1).mean()), map_valid=float(MP[:, 0].mean()),
              intent_na=float((LO < 0).mean()), act_na=float(np.isnan(ACT[:, 0, 0]).mean()),
              teacher=dict(zip(*[x.tolist() for x in np.unique(TE, return_counts=True)])), seconds=time.time() - t0)
    print(json.dumps(st, ensure_ascii=False), flush=True)
    json.dump(st, open(a.out.replace(".npz", "_stats.json"), "w"), indent=1, ensure_ascii=False)
    print("TEACHER_ANS_DONE", flush=True)


if __name__ == "__main__":
    main()

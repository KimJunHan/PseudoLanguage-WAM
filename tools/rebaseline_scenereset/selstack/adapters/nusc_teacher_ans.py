# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-02 18:3x): 데이터셋 공통 선택 스택 — nuScenes 교사(Qwen2-VL-2B) 생성 답 파싱(사용자 18:2x 승인: lang 묶음을 NAVSIM 과 같게).
"""NAVSIM tools/navsim/epdms92_lang/teacher_answers.py 의 nuScenes 판(원본 무수정, encode 를 그대로 import).
입력: data/nuscenes/laq_cache/_index/teacher_{A,B}.jsonl — 표본마다 교차 적합 교사 하나의 답(train.A → 교사 B, train.B → 교사 A, val 도 같음).
파서: nuScenes 정답 문법 그대로 common_v2.parse_answer(엄격·왕복). 행동 줄 = nuScenes 코드북(재생성판, 아래 CB) 6 토큰 → 0.5 s × 6.
좌표: 교사 프레임 = nuScenes 라이다(x 오른쪽, y 전방) → 스택 좌표(x 전방, y 왼쪽): x = y_t, y = −x_t (NAVSIM t2e 와 같은 식, adapters/nusc.ROT 와 같음).
클래스: NAVSIM 7 클래스 번호로 옮김(langfeat 은 cls ∈ {1,2} 를 VRU 로만 씀) — pedestrian→1, bicycle·motorcycle→2(common_v2.VRU 와 같은 집합),
        traffic_cone→3, barrier→4, 차량류(car·truck·bus·trailer·construction_vehicle)→0.
출력 results/rebaseline_scenereset_20261203/selstack/nusc_lang/teacher_ans_{split}.npz: tokens, teacher, part, obj (n,8,16), mp (n,17), lon, lat, act (n,6,2).
파싱 실패는 예외로 멈춘다(건너뛰지 않음).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "vla_teacher"))
sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "epdms92_lang"))
import common_v2 as C2  # noqa: E402
import teacher_answers as TA  # noqa: E402  (encode 재사용)

OUT = os.path.join(ROOT, "results/rebaseline_scenereset_20261203/selstack/nusc_lang")
# 수정(2026-12-02): 원본 data/qwen3d/nusc_action_codebook_k2048.npz 는 서버에 없다 → 같은 스크립트·시드 재생성판(val 정답 복호 ADE 0.0183 = 교사 check_report 0.01826,
#   docs/nusc_action_head_20261202.md 와 같은 파일)
CB = os.path.join(ROOT, "results/diag_teacher_cache_score_20261110/nusc_action_codebook_k2048_regen.npz")
NAME = {"pedestrian": "pedestrian", "bicycle": "bicycle", "motorcycle": "bicycle", "traffic_cone": "traffic_cone", "barrier": "barrier",
        "car": "car", "truck": "car", "bus": "car", "trailer": "car", "construction_vehicle": "car"}


class _CB:
    """encode 가 부르는 cb.decode(행동) → (T,2) 교사 프레임. nuScenes 코드북."""
    def __init__(self):
        self.cb = C2.ActionCodebook(CB)

    def decode(self, toks):
        return self.cb.decode(toks)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", choices=["train", "val"], required=True)
    a = ap.parse_args()
    t0 = time.time()
    cb = _CB()
    recs = {}
    for T in ("A", "B"):
        for line in open(os.path.join(ROOT, f"data/nuscenes/laq_cache/_index/teacher_{T}.jsonl")):
            d = json.loads(line)
            if not d["part"].startswith(a.split + "."):
                continue
            if d["token"] in recs:
                raise RuntimeError(f"token {d['token']} 두 번")
            if not (d["grammar_ok"] and d["parse_ok"]):
                raise RuntimeError(f"색인 문법/파싱 실패 표시 token {d['token']}")
            if (d["teacher"] == "A") != d["part"].endswith(".B"):
                raise RuntimeError("교차 적합 위반")
            recs[d["token"]] = (d["teacher"], d["part"], d["gen_text"])
    toks = np.array(sorted(recs)); n = len(toks)
    OBJ = np.zeros((n, 8, TA.F_OBJ)); MP = np.zeros((n, TA.F_MAP)); LO = np.zeros(n, int); LA = np.zeros(n, int); ACT = np.zeros((n, 6, 2))
    TE = np.empty(n, "<U1"); PA = np.empty(n, "<U8")
    for i, t in enumerate(toks):
        te, pa, txt = recs[t]
        try:
            parsed = C2.parse_answer(txt)
        except Exception as e:
            raise RuntimeError(f"파싱 실패 token {t}: {e}\n{txt[:300]}")
        if C2.format_parsed(parsed) != txt:
            raise RuntimeError(f"왕복 불일치 token {t}")
        for o in parsed["objects"]:
            o["name"] = NAME[o["name"]]
        if parsed["action"] is None:
            raise RuntimeError(f"행동 미상 token {t}")
        OBJ[i], MP[i], LO[i], LA[i], ACT[i] = TA.encode(parsed, cb)
        TE[i], PA[i] = te, pa
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"teacher_ans_{a.split}.npz")
    np.savez_compressed(out, tokens=toks, teacher=TE, part=PA, obj=OBJ, mp=MP, lon=LO, lat=LA, act=ACT)
    st = dict(split=a.split, n=n, n_obj_mean=float(OBJ[..., 0].sum(1).mean()), map_valid=float(MP[:, 0].mean()),
              intent_na=float((LO < 0).mean()), act_na=float(np.isnan(ACT[:, 0, 0]).mean()),
              teacher=dict(zip(*[x.tolist() for x in np.unique(TE, return_counts=True)])), seconds=time.time() - t0)
    json.dump(st, open(out.replace(".npz", "_stats.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(st, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

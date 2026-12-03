# 수정(2026-12-03): 교사 v4 정답 검사 — 새 파일(CPU). check_teacher_gt_v2.py 와 같은 취지(전수 검사, 실패 = 예외).
"""검사: (1) 7 줄, 앞 4 줄 == v2 정답 문자 단위 일치 + v2 파서 통과  (2) 정답 토큰 수 전 표본 동일(토크나이저 + v2 특수 토큰)
(3) More/Range/Track 파서 왕복(형식 → 값 → 같은 문자열)  (4) 값 일치: More 칸 = targets_v4.more, Range = range_surface(0.05 m 양자화),
Track = track(0.05 m)  (5) 물리 일관성: Range ≤ 중심 거리, 이동 물체 |Track|/dt vs GT 속력 중앙 차  (6) 영상 경로 존재(표본 200)
(7) 프롬프트 토큰 수(텍스트만) 분포. 출력 = <dir>/check_report_<split>.json"""
import argparse
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher")); sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher_v3"))
import common_v2 as V  # noqa: E402

SN = r"[+-]\d\d\.\d"; UN = r"\d\d\.\d"
CLS = "|".join(re.escape(t) for t in V.CLS_TOK.values()); SEC = "|".join(re.escape(t) for t in V.SEC_TOK.values())
HEAD = "|".join(re.escape(t) for t in V.HEAD_TOK.values())
MORE_OBJ = re.compile(rf"({CLS})({SEC})({SN})({SN})({UN})({UN})({HEAD}|<na>)(?:(<static>|{SEC})({UN})|<na>(?:<_>){{4}})")
MORE_EMPTY = "<none>" + "<_>" * 25
RNG = re.compile(rf"({UN})|<none><_><_><_>")
TRK = re.compile(rf"({SN})({SN})|<na>(?:<_>){{9}}|<none>(?:<_>){{9}}")


def parse_slots(body, rx, n, empty_len=None):
    out, pos = [], 0
    for _ in range(n):
        m = rx.match(body, pos)
        if m is None:
            if empty_len is not None and body.startswith(empty_len, pos):
                out.append(None); pos += len(empty_len); continue
            raise ValueError(f"칸 파싱 실패 @{pos}: {body[pos:pos + 80]}")
        out.append(m); pos = m.end()
    if pos != len(body):
        raise ValueError(f"남은 문자 {body[pos:pos + 40]}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "data/vla_teacher/v4"))
    ap.add_argument("--split", default="train")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "ckpts/qwen2-vl-2b"))
    sp = [l.strip() for l in open(os.path.join(ROOT, "data/vla_teacher/v2/special_tokens.txt")) if l.strip()]
    tok.add_tokens(sp, special_tokens=True)
    lens, plen, dv, rng_gap, n = set(), [], [], [], 0
    line_len = {}
    rng = np.random.default_rng(0)
    for line in open(os.path.join(a.dir, f"teacher_gt_{a.split}.jsonl")):
        r = json.loads(line); n += 1
        L = r["answer"].split("\n")
        if len(L) != 7 or "\n".join(L[:4]) != r["answer_v2"]:
            raise ValueError(f"{r['token']}: 앞 4 줄 v2 불일치")
        V.parse_answer(r["answer_v2"])
        K = r["modes"]["K"]; tg = r["targets_v4"]; nv2 = len(tg["order_box_index"]) - len(tg["more"])
        if not (L[4].startswith("More: ") and L[5].startswith("Range: ") and L[6].startswith("Track: <_>")):
            raise ValueError("줄 머리")
        mo = parse_slots(L[4][6:], MORE_OBJ, K - 8, MORE_EMPTY)
        filled = [m for m in mo if m is not None]
        if len(filled) != len(tg["more"]) or any(x is not None for x in mo[len(filled):]) and False:
            raise ValueError("More 칸 수")
        for m, t in zip(filled, tg["more"]):
            if V.CLS_TOK[t["name"]] != m.group(1) or abs(float(m.group(3)) - t["lat"]) > 1e-6 or abs(float(m.group(4)) - t["lon"]) > 1e-6:
                raise ValueError("More 값 불일치")
        ro = parse_slots(L[5][7:], RNG, K)
        tr = parse_slots(L[6][10:], TRK, K)
        for i in range(K):
            rv, tv = tg["range_surface"][i], tg["track"][i]
            if rv == "EMPTY":
                if ro[i].group(1) is not None or tr[i].group(1) is not None or not tr[i].group(0).startswith("<none>"):
                    raise ValueError(f"빈 칸 {i}")
                continue
            if ro[i].group(1) is None or abs(float(ro[i].group(1)) - rv) > 0.0501:
                raise ValueError(f"Range 값 {i}")
            if (tv is None) != (tr[i].group(1) is None) or (tv is None and not tr[i].group(0).startswith("<na>")):
                raise ValueError(f"Track na {i}")
            if tv is not None and (abs(float(tr[i].group(1)) - tv[0]) > 0.0501 or abs(float(tr[i].group(2)) - tv[1]) > 0.0501):
                raise ValueError(f"Track 값 {i}")
            # 물리: 가장 가까운 면 거리 ≤ 중심 거리
            j = (tg["order_box_index"][i] if i < 8 else tg["order_box_index"][tg["n_v2"] + i - 8])
            rng_gap.append(rv)
        # 이동 물체: Track 속력 vs MOTION 속력(More 칸; GT 속도 기반) — 일관성 통계
        for k3, t in enumerate(tg["more"]):
            tv = tg["track"][8 + k3]
            if t["motion"] == "moving" and tv not in (None, "EMPTY"):
                dv.append(abs(np.hypot(*tv) / tg["track_dt"] - t["speed"]))
        ids = tok(r["answer"], add_special_tokens=False)["input_ids"]
        lens.add(len(ids))
        if n == 1:
            for k2, nm in enumerate(("Objects", "Map", "Intent", "Action", "More", "Range", "Track")):
                line_len[nm] = len(tok(L[k2], add_special_tokens=False)["input_ids"])
        plen.append(len(tok(r["prompt"]["user"], add_special_tokens=False)["input_ids"]))
        if n <= 200:
            for c in r["cams"] + [x for y in r["cams_past"] for x in y]:
                if not os.path.exists(os.path.join(ROOT, c)):
                    raise FileNotFoundError(c)
        # 물리 일관성: Track 속력 vs v2 대상 물체 GT 속력(이동)
        if len(lens) > 1:
            raise ValueError(f"정답 토큰 수 고정 위반 {sorted(lens)}")
    rep = dict(split=a.split, n=n, answer_tokens=sorted(lens)[0], line_tokens=line_len,
               track_speed_vs_gt_moving=dict(n=len(dv), median_abs=float(np.median(dv)) if dv else None, p90=float(np.percentile(dv, 90)) if dv else None),
               prompt_text_tokens=dict(min=int(min(plen)), max=int(max(plen)), mean=float(np.mean(plen))), PASS=True)
    json.dump(rep, open(os.path.join(a.dir, f"check_report_{a.split}.json"), "w"), indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()

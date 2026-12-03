# 수정(2026-12-03): 교사 v4H B2D 판 정답 검사 — 새 파일(CPU). NAVSIM 판 check_teacher_gt_v4_navsim.py 와 같은 항목을 B2D 사전·6 캠으로(전수, 실패 = 예외).
"""검사(train·val 전수): (1) 7 줄, 앞 4 줄 == v2 NAVSIM 정답 문자 단위 + v2 NAVSIM 엄격 파서(왕복) 통과
(2) 정답 토큰 수 전 표본 동일(Qwen 토크나이저 + NAVSIM 특수 토큰)  (3) More/Range/Track 칸 파싱 → 값 일치(More = targets_v4.more,
Range·Track 0.05 m 양자화 안), 빈 칸 규칙  (4) 행·순서 = v2 SFT 자료(token 대조)  (5) 영상 6 장(과거 3 + 현재 3, 카메라 순서 L0·F0·R0)
경로 존재(파일마다 앞 200 표본) + 과거 프레임 = past_token 의 영상  (6) 프롬프트 = v2 조립 규칙(prompt.user == instruction/command/ego 줄 결합),
system 1 개 치환  (7) 감독 제외 구간이 정답 안·겹침 없음  (8) 이동 물체 |Track|/1.0 s vs More GT 속력 일관성 통계.
출력 <dir>/check_report.json"""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'tools/vla_teacher'))
import common_b2d as N  # noqa: E402
import common_v2 as V  # noqa: E402
CAMS = ['rgb_front', 'rgb_front_left', 'rgb_front_right', 'rgb_back_left', 'rgb_back', 'rgb_back_right']
V2_DIR = os.path.join(ROOT, 'data/vla_teacher/b2d/gt_v2_sensor_b2d')

SN = r"[+-]\d\d\.\d"; UN = r"\d\d\.\d"
CLS = "|".join(re.escape(t) for t in N.CLS_TOK.values()); SEC = "|".join(re.escape(t) for t in V.SEC_TOK.values())
HEAD = "|".join(re.escape(t) for t in V.HEAD_TOK.values())
MORE_OBJ = re.compile(rf"({CLS})({SEC})({SN})({SN})({UN})({UN})({HEAD}|<na>)(?:(<static>|{SEC})({UN})|<na>(?:<_>){{4}})")
MORE_EMPTY = "<none>" + "<_>" * 25
RNG = re.compile(rf"({UN})|<none><_><_><_>")
TRK = re.compile(rf"({SN})({SN})|<na>(?:<_>){{9}}|<none>(?:<_>){{9}}")
PARTS = ("train", "val")


def parse_slots(body, rx, n, empty=None):
    out, pos = [], 0
    for _ in range(n):
        m = rx.match(body, pos)
        if m is None:
            if empty is not None and body.startswith(empty, pos):
                out.append(None); pos += len(empty); continue
            raise ValueError(f"칸 파싱 실패 @{pos}: {body[pos:pos + 80]}")
        out.append(m); pos = m.end()
    if pos != len(body):
        raise ValueError(f"남은 문자 {body[pos:pos + 40]}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "data/vla_teacher/v4h_b2d"))
    ap.add_argument("--sft_dir", default=V2_DIR)
    ap.add_argument("--parts", default="train,val")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    B_K = len(np.load(os.path.join(V2_DIR, "b2d_action_codebook.npz"))["codebook"])
    N.set_action_k(B_K)   # v2 B2D 생성기와 같은 코드북 크기(행동 토큰 범위 검사)
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "ckpts/qwen2-vl-2b"))
    sp = [l.strip() for l in open(os.path.join(a.dir, "special_tokens.txt")) if l.strip()]
    if sp != [l.strip() for l in open(os.path.join(V2_DIR, "special_tokens.txt")) if l.strip()]:
        raise ValueError("special_tokens.txt != v2 B2D")
    tok.add_tokens(sp, special_tokens=True)
    lens, plen, dv, line_len, n_all = set(), [], [], {}, 0
    per = {}
    for part in a.parts.split(","):
        st = json.load(open(os.path.join(a.dir, f"gen_stats_{part}.json")))
        v2 = [json.loads(l)["token"] for l in open(os.path.join(a.sft_dir, f"teacher_gt_b2d_{part}.jsonl"))]
        if st["limit"]:
            v2 = v2[:st["limit"]]
        toks = []
        for n, line in enumerate(open(os.path.join(a.dir, f"teacher_gt_b2d_{part}.jsonl"))):
            r = json.loads(line); toks.append(r["token"]); n_all += 1
            L = r["answer"].split("\n")
            if len(L) != 7 or "\n".join(L[:4]) != r["answer_v2"]:
                raise ValueError(f"{r['token']}: 앞 4 줄 v2 불일치")
            N.parse_answer(r["answer_v2"])
            K = r["modes"]["K"]; tg = r["targets_v4"]
            if not (L[4].startswith("More: ") and L[5].startswith("Range: ") and L[6].startswith("Track: <_>")):
                raise ValueError("줄 머리")
            mo = parse_slots(L[4][6:], MORE_OBJ, K - 8, MORE_EMPTY)
            filled = [m for m in mo if m is not None]
            if len(filled) != len(tg["more"]) or any(x is not None for x in mo[len(filled):]):
                raise ValueError(f"{r['token']}: More 칸 수·빈 칸 위치")
            for m, t in zip(filled, tg["more"]):
                if N.CLS_TOK[t["name"]] != m.group(1) or abs(float(m.group(3)) - t["lat"]) > 1e-6 or abs(float(m.group(4)) - t["lon"]) > 1e-6:
                    raise ValueError("More 값 불일치")
            ro = parse_slots(L[5][7:], RNG, K); tr = parse_slots(L[6][10:], TRK, K)
            nv2 = tg["n_v2"]
            for i in range(K):
                rv, tv = tg["range_surface"][i], tg["track"][i]
                should_empty = (i < 8 and i >= nv2) or (i >= 8 and i - 8 >= len(tg["more"]))
                if (rv == "EMPTY") != should_empty:
                    raise ValueError(f"{r['token']}: 칸 {i} 빈 칸 위치 규칙")
                if rv == "EMPTY":
                    if ro[i].group(1) is not None or not tr[i].group(0).startswith("<none>"):
                        raise ValueError(f"빈 칸 {i}")
                    continue
                if ro[i].group(1) is None or abs(float(ro[i].group(1)) - rv) > 0.0501:
                    raise ValueError(f"Range 값 {i}")
                if (tv is None) != (tr[i].group(1) is None) or (tv is None and not tr[i].group(0).startswith("<na>")):
                    raise ValueError(f"Track na {i}")
                if tv is not None and (abs(float(tr[i].group(1)) - tv[0]) > 0.0501 or abs(float(tr[i].group(2)) - tv[1]) > 0.0501):
                    raise ValueError(f"Track 값 {i}")
            for k3, t in enumerate(tg["more"]):
                tv = tg["track"][8 + k3]
                if t["motion"] == "moving" and tv not in (None, "EMPTY"):
                    dv.append(abs(np.hypot(*tv) / tg["track_dt"] - t["speed"]))
            spans = sorted(r["loss_mask_spans"])
            if any(s < 0 or e > len(r["answer"]) or s >= e for s, e in spans) or any(spans[k][1] > spans[k + 1][0] for k in range(len(spans) - 1)):
                raise ValueError(f"{r['token']}: 감독 제외 구간")
            pp = r["prompt_parts"]
            if r["prompt"]["user"] != "\n".join(x for x in [pp["instruction"], pp.get("command"), pp.get("target"), pp.get("ego")] if x) \
                    or pp["system"] != r["prompt"]["system"] or "earlier frames" not in r["prompt"]["system"]:
                raise ValueError(f"{r['token']}: 프롬프트 조립")
            if len(r["cams"]) != 6 or len(r["cams_past"]) != 1 or len(r["cams_past"][0]) != 6:
                raise ValueError("영상 수")
            for frame in [r["cams_past"][0], r["cams"]]:
                if [p.split("/")[-2] for p in frame] != CAMS:
                    raise ValueError("카메라 순서")
            ids = tok(r["answer"], add_special_tokens=False)["input_ids"]
            lens.add(len(ids))
            if len(lens) > 1:
                raise ValueError(f"정답 토큰 수 고정 위반 {sorted(lens)} ({r['token']})")
            if n_all == 1:
                for k2, nm in enumerate(("Objects", "Map", "Intent", "Action", "More", "Range", "Track")):
                    line_len[nm] = len(tok(L[k2], add_special_tokens=False)["input_ids"])
            if n < 200:
                plen.append(len(tok(r["prompt"]["user"], add_special_tokens=False)["input_ids"]))
                for c in r["cams"] + r["cams_past"][0]:
                    if not os.path.exists(os.path.join(ROOT, c)):
                        raise FileNotFoundError(c)
        if toks != v2:
            raise ValueError(f"{part}: 행·순서가 v2 SFT 자료와 다르다")
        per[part] = len(toks)
    rep = dict(n=n_all, parts=per, answer_tokens=sorted(lens)[0], line_tokens=line_len,
               track_speed_vs_gt_moving=dict(n=len(dv), median_abs=float(np.median(dv)) if dv else None,
                                             p90=float(np.percentile(dv, 90)) if dv else None),
               prompt_text_tokens=dict(min=int(min(plen)), max=int(max(plen)), mean=float(np.mean(plen))), PASS=True)
    json.dump(rep, open(os.path.join(a.dir, f"check_report_{a.parts.replace(',', '_')}.json"), "w"), indent=1)
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    main()

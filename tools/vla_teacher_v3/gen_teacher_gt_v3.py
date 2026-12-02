# 수정(2026-12-01): 교사 재생성 v3 — 정답·프롬프트 생성(CPU). 설계 docs/teacher_regen_v3_20261201.md.
"""nuScenes infos + v2 정답 레코드 → v3 레코드 두 종류.

  <out>/teacher_gt_<split>.jsonl  : Q1(main) — 표본당 1 행. v2 레코드 사본 + 'More:' 줄(정답·지시문·구간 갱신).
                                    표본·장면 수가 v2 와 같아 fold_split.json(v2) 해시 검사를 그대로 통과한다.
  <out>/teacher_far_<split>.jsonl : Q2(far)  — 표본당 1 행. 먼 거리 띠 조각(보정값 기반 고정 규칙) + 'Far:' 줄.
v2 레코드의 Map/Intent/Action 줄·명령·자차 상태 줄은 문자 단위로 그대로 쓴다(라벨 의미 불변). 'Objects:' 줄은 v3 순위 함수로
다시 만들고 v2 와 문자 단위로 같은지 표본마다 단언한다(다르면 즉시 실패).
기존 파일은 덮어쓰지 않는다(--force 는 <out> 안만). 기본 출력 data/vla_teacher/v3 — v2 폴더에는 쓰지 않는다(경로 검사).

  export CUDA_VISIBLE_DEVICES="" OPENBLAS_CORETYPE=SkylakeX PYTHONPATH=.
  python tools/vla_teacher_v3/gen_teacher_gt_v3.py --split train --every 1406 --out_dir data/vla_teacher/v3_sample20   # 20 표본
  python tools/vla_teacher_v3/gen_teacher_gt_v3.py --split train && ... --split val                                    # 전수(GPU 단계 전, CPU)
"""
import argparse
import collections
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "vla_teacher"))
import common_v3 as C3  # noqa: E402
import crop_v3 as CR  # noqa: E402
import common_v2 as V  # noqa: E402
from gen_teacher_gt import load_infos, pose_speeds  # noqa: E402

V2_DIR = "data/vla_teacher/v2"
TOKENIZER = "ckpts/qwen2-vl-2b"


def make_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    n = tok.add_tokens(C3.SPECIAL_TOKENS, special_tokens=True)
    assert n == len(C3.SPECIAL_TOKENS)
    return tok


def token_spans(tok, text, char_spans):
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    offs = enc["offset_mapping"]
    tsp = [[min(k for k, (s0, e0) in enumerate(offs) if e0 > a0), max(k for k, (s0, e0) in enumerate(offs) if s0 < b0) + 1]
           for a0, b0 in char_spans]
    return len(enc["input_ids"]), tsp


def load_v2(split, tokens=None):
    out = {}
    with open(f"{V2_DIR}/teacher_gt_{split}.jsonl") as f:
        for line in f:
            if tokens is not None:
                # 빠른 거르기: token 필드는 첫 키
                t = line[11:43]
                if t not in tokens:
                    continue
            r = json.loads(line)
            if tokens is None or r["token"] in tokens:
                out[r["token"]] = r
    return out


def build_records(info, v2r, prev_info, v0, k_total, m_far, n_tiles, far_min):
    tkn = info["token"]
    if v2r["modes"]["answer_format"] != V.ANSWER_FORMAT or v2r["modes"]["object_speed"] != "numeric":
        raise ValueError(f"{tkn}: v2 레코드 형식 {v2r['modes']}")
    # ---- Q1
    a8, more, n_cand = C3.select_main(info, v0, k_total)
    V.enrich_objects(info, a8); V.enrich_objects(info, more)
    obj_line = "Objects: " + "".join(V.fmt_object(r) for r in a8) + V._fill("<none>", C3.SLOT) * (C3.N_V2_SLOTS - len(a8))
    v2_obj_line = v2r["answer"].split("\n")[0]
    if obj_line != v2_obj_line:
        raise AssertionError(f"{tkn}: v3 의 Objects 줄이 v2 와 다르다(순위 함수 불일치)")
    ans1 = C3.build_main_answer(v2r["answer"], more, k_total)
    _, sp1 = C3.parse_main(ans1, k_total)
    complete = bool(v2r["targets"]["future_complete"]); prev_ok = bool(v2r["prev_available"])
    lm1 = C3.loss_mask_main(sp1, complete, prev_ok)
    parts1 = dict(v2r["prompt_parts"]); parts1["instruction"] = C3.main_instruction(k_total)
    user1 = V.join_prompt(parts1)
    q1 = dict(v2r)
    q1.update(qtype="main", answer=ans1, answer_spans=dict(lines=sp1["lines"], object_speed=sp1["speed"], speed=sp1["speed"],
                                                           na=sp1["na"]),
              loss_mask_spans=lm1, prompt=dict(system=v2r["prompt"]["system"], user=user1), prompt_parts=parts1,
              modes=dict(v2r["modes"], answer_format=C3.ANSWER_FORMAT, k_total=k_total))
    q1["targets"] = dict(v2r["targets"], more_objects=more, n_candidates=n_cand)
    # ---- Q2
    far, n_far = C3.select_far(info, v0, m_far, far_min)
    C3.enrich_far(info, far)
    ans2 = C3.build_far_answer(far, m_far)
    _, sp2 = C3.parse_far(ans2, m_far)
    lm2 = C3.loss_mask_far(sp2, prev_ok)
    bands_cur = CR.sample_bands(info, far_min)
    bands_prev = CR.sample_bands(prev_info if prev_info is not None else info, far_min)
    parts2 = dict(instruction=C3.far_instruction(m_far, far_min), rows=C3.crop_rows_line(bands_cur),
                  ego=v2r["prompt_parts"]["ego"], ego_dropped=v2r["prompt_parts"]["ego_dropped"])
    user2 = "\n".join([parts2["instruction"], parts2["rows"], parts2["ego"]])
    q2 = dict(token=tkn, scene_token=v2r["scene_token"], timestamp=v2r["timestamp"], qtype="far",
              cams=v2r["cams"], cams_prev=v2r["cams_prev"], prev_available=prev_ok, prev_token=v2r["prev_token"],
              crops=dict(rule="crop_v3.band_rows", n_tiles=n_tiles, far_min=far_min, bands_cur=bands_cur, bands_prev=bands_prev,
                         boxes_cur=CR.crop_boxes(bands_cur, n_tiles), boxes_prev=CR.crop_boxes(bands_prev, n_tiles),
                         order="prev_first, cam-major, tile-minor"),
              ego_status=v2r["ego_status"], ego_drop_ok=False, command_drop_ok=False,
              prompt=dict(system=C3.FAR_SYSTEM, user=user2), prompt_parts=parts2,
              answer=ans2, answer_spans=dict(lines=dict(far=[0, len(ans2)]), object_speed=sp2["speed"], speed=sp2["speed"],
                                             na=sp2["na"]),
              loss_mask_spans=lm2, modes=dict(answer_format=C3.ANSWER_FORMAT, qtype="far", m_far=m_far),
              # future_complete 는 sft_common.tokenize_answer 의 '의도·행동 줄·종료 토큰 마스크' 스위치다. Q2 에는 의도·행동 줄이
              #   없으므로 True(종료 토큰 감독). 자차 미래 완전 여부는 ego_future_complete 에 따로 둔다.
              targets=dict(far_objects=far, n_far_candidates=n_far, future_complete=True, ego_future_complete=complete))
    return q1, q2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--every", type=int, default=1, help="표본 간격(검사용 부분집합). 1 = 전수")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--k_total", type=int, default=C3.K_TOTAL_DEFAULT)
    ap.add_argument("--m_far", type=int, default=C3.M_FAR_DEFAULT)
    ap.add_argument("--n_tiles", type=int, default=2)
    ap.add_argument("--far_min", type=float, default=C3.FAR_MIN)
    ap.add_argument("--out_dir", default="data/vla_teacher/v3")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if os.path.abspath(a.out_dir).rstrip("/").endswith("/v2") or os.path.abspath(a.out_dir) == os.path.abspath(V2_DIR):
        raise SystemExit("v2 폴더에는 쓰지 않는다")
    os.makedirs(a.out_dir, exist_ok=True)
    outs = [f"{a.out_dir}/teacher_gt_{a.split}.jsonl", f"{a.out_dir}/teacher_far_{a.split}.jsonl"]
    if any(os.path.exists(p) for p in outs) and not a.force:
        raise SystemExit(f"[중단] 기존 산출물 있음: {outs}")
    t0 = time.time()
    tok = make_tokenizer()
    infos = load_infos(a.split)
    by_tok = {i["token"]: i for i in infos}
    pspd = pose_speeds(infos)
    sel = infos[::a.every]
    if a.limit:
        sel = sel[:a.limit]
    v2 = load_v2(a.split, None if a.every == 1 and not a.limit else {i["token"] for i in sel})
    if len(v2) < len(sel):
        raise SystemExit(f"v2 레코드 누락 {len(sel) - len(v2)}")
    S = collections.Counter(); L1, L2, P1, P2 = set(), set(), set(), set()
    nmore, nfar = [], []
    with open(outs[0] + ".tmp", "w") as f1, open(outs[1] + ".tmp", "w") as f2:
        for info in sel:
            v2r = v2[info["token"]]
            es = np.asarray(info["ego_status"], np.float64)
            v0 = V.ego_speed_from_status(es) if V.can_available(es) else pspd[info["token"]][0]   # v2 와 같은 라벨용 v0
            prev = by_tok.get(v2r["prev_token"]) if v2r["prev_token"] else None
            q1, q2 = build_records(info, v2r, prev, v0, a.k_total, a.m_far, a.n_tiles, a.far_min)
            n1, t1 = token_spans(tok, q1["answer"], q1["loss_mask_spans"]); q1["loss_mask_token_spans"] = t1
            n2, t2 = token_spans(tok, q2["answer"], q2["loss_mask_spans"]); q2["loss_mask_token_spans"] = t2
            L1.add(n1); L2.add(n2)
            P1.add(len(tok(q1["prompt"]["user"], add_special_tokens=False)["input_ids"]))
            P2.add(len(tok(q2["prompt"]["user"], add_special_tokens=False)["input_ids"]))
            if len(L1) > 1 or len(L2) > 1:
                raise ValueError(f"{info['token']}: 정답 토큰 수 고정 위반 {L1} {L2}")
            nmore.append(len(q1["targets"]["more_objects"])); nfar.append(len(q2["targets"]["far_objects"]))
            S["prev_available"] += int(q2["prev_available"]); S["future_complete"] += int(q1["targets"]["future_complete"])
            f1.write(json.dumps(q1, ensure_ascii=False) + "\n"); f2.write(json.dumps(q2, ensure_ascii=False) + "\n")
    for p in outs:
        os.replace(p + ".tmp", p)
    sha = {os.path.basename(p): hashlib.sha256(open(p, "rb").read()).hexdigest() for p in outs}
    st = dict(created="2026-12-01", split=a.split, n=len(sel), every=a.every, limit=a.limit, k_total=a.k_total, m_far=a.m_far,
              n_tiles=a.n_tiles, far_min=a.far_min, answer_tokens_main=sorted(L1), answer_tokens_far=sorted(L2),
              user_prompt_tokens_main=sorted(P1), user_prompt_tokens_far=sorted(P2),
              more_filled=dict(mean=float(np.mean(nmore)), zero=int(np.sum(np.asarray(nmore) == 0))),
              far_filled=dict(mean=float(np.mean(nfar)), zero=int(np.sum(np.asarray(nfar) == 0))),
              counts=dict(S), sha256=sha, wall_s=round(time.time() - t0, 1))
    json.dump(st, open(f"{a.out_dir}/stats_{a.split}.json", "w"), indent=1, ensure_ascii=False)
    with open(f"{a.out_dir}/special_tokens.txt", "w") as f:
        f.write("\n".join(C3.SPECIAL_TOKENS) + "\n")
    print(json.dumps(st, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

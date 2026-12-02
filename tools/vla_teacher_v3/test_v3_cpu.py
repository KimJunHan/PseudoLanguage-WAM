# 수정(2026-12-01): 교사 재생성 v3 — CPU 단위 시험(GPU 미사용). 결과 results/teacher_regen_v3_20261201/test_v3_cpu.json
"""시험 목록(설계 문서 §6):
 T1 v2 호환: 재생성한 Objects 줄 == v2 정답 Objects 줄, Q1 에서 More 줄을 빼면 v2 정답과 문자 단위 같음
 T2 파서 왕복: Q1(v2 부분 format_parsed + More 재조립) · Q2(format_far) == 원문
 T3 고정 길이: 실제 토크나이저로 Q1·Q2 정답 토큰 수가 모든 표본·합성 극단값(전부 빈 칸, 전부 <na>, 최대 폭 숫자)에서 같음
 T4 문법 제약: GT 정답 100 % 수용(문법 전체 base · 20 표본 base), 무작위 보행 각 300 개 → 파서 통과 · 위치별 폴더 토큰 = 문법 단위
 T5 캐시 위치: v2 폴더(6 개)의 Q1 위치 토큰 == 같은 표본 v2 정답의 v2 템플릿 위치 토큰(값·순서), 폴더 길이
 T6 입력 누설 없음: GT 필드(박스·속도·미래·이름)를 바꿔도 Q2 띠·잘라내기 상자·프롬프트가 그대로
 T7 smart_resize == transformers 구현
 T8 실제 영상: 20 표본 × (이전 12 + 현재 12) 조각 열기·자르기, Qwen 처리기 영상 토큰 수, 띠 그림(먼 GT 투영 표시) 저장
 T9 손실 마스크 토큰: 가린 토큰이 '<na>'/'<_>'/숫자/'.' 만인지, 이전 프레임 없는 표본은 속력 숫자가 가려졌는지
 T10 SFT 데이터 경로: sft_v3 데이터셋으로 Q1·Q2 각 2 행 __getitem__(처리기만, 모델 없음) → 영상 수·라벨 수·종료 토큰 감독
"""
import copy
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
import grammar_v3 as G3  # noqa: E402
import layout_v3 as LY3  # noqa: E402
import common_v2 as V  # noqa: E402
import laq_cache_layout as LY  # noqa: E402
import gen_teacher_gt_v3 as GEN  # noqa: E402

RES = {}
DATA = "data/vla_teacher/v3_sample20"
OUT = "results/teacher_regen_v3_20261201"


def ok(name, cond, info=""):
    RES[name] = dict(ok=bool(cond), info=info if isinstance(info, (dict, list, int, float)) else str(info))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{str(info)[:300]}]" if info != "" else ""), flush=True)
    return cond


def load(p):
    return [json.loads(l) for l in open(p)]


def synth_main(k_total):
    """합성 극단값 Q1 정답(문법 범위 끝값)."""
    full = dict(name="construction_vehicle", sector="back-left", lat=-99.9, lon=99.9, length=99.9, width=0.0,
                heading="back-left", motion="moving", vel_sector="front-left", speed=99.9,
                fut=[[-99.9, 99.9], None, [0.0, -0.1]], ttc="lt2")
    na = dict(full, heading=None, motion="na", speed=None, vel_sector=None, fut=[None, None, None], ttc=None)
    mp = dict(ped_crossing=None, n_divider=99, n_boundary=0, lanes={str(y): dict(div_l=None, div_r=99.9, bnd_l=0.0, bnd_r=None)
                                                                   for y in V.LANE_Y}, free_dist=30.0)
    outs = []
    for objs, more, m, it, act in (([], [], None, None, None),
                                   ([full] * 8, [na] * (k_total - 8), mp, dict(longitudinal="stop", lateral="lane change right"),
                                    [2040, 0, 1, 10, 100, 1000]),
                                   ([na] * 8, [full] * 3, mp, None, None)):
        v2a = V.build_answer(objs, m, it, act)
        outs.append(C3.build_main_answer(v2a, more, k_total))
    return outs


def synth_far(m):
    full = dict(name="pedestrian", sector="front", lat=99.9, lon=-99.9, length=0.0, width=99.9, heading="front",
                motion="static", vel_sector=None, speed=0.0)
    na = dict(full, heading=None, motion="na", speed=None)
    return [C3.build_far_answer(x, m) for x in ([], [full] * m, [na] * m, [full, na])]


def main():
    t0 = time.time()
    tok = GEN.make_tokenizer()
    st = json.load(open(f"{DATA}/stats_train.json"))
    K, M = st["k_total"], st["m_far"]
    q1 = load(f"{DATA}/teacher_gt_train.jsonl"); q2 = load(f"{DATA}/teacher_far_train.jsonl")
    v2 = GEN.load_v2("train", {r["token"] for r in q1})
    ok("n_samples", len(q1) == len(q2) == 20, (len(q1), len(q2)))
    # T1
    bad = [r["token"] for r in q1 if C3.split_main(r["answer"])[0] != v2[r["token"]]["answer"]]
    ok("T1_v2_compat_main_minus_more_equals_v2", not bad, bad[:3])
    # T2
    b2 = []
    for r in q1:
        p, _ = C3.parse_main(r["answer"], K)
        re_ = C3.build_main_answer(V.format_parsed(p["v2"]), p["more"], K)
        b2.append(re_ == r["answer"])
    b3 = [C3.format_far(C3.parse_far(r["answer"], M)[0], M) == r["answer"] for r in q2]
    ok("T2_roundtrip_main", all(b2)); ok("T2_roundtrip_far", all(b3))
    # T3
    lm = {len(tok(a, add_special_tokens=False)["input_ids"]) for a in [r["answer"] for r in q1] + synth_main(K)}
    lf = {len(tok(a, add_special_tokens=False)["input_ids"]) for a in [r["answer"] for r in q2] + synth_far(M)}
    ok("T3_fixed_len_main", len(lm) == 1, sorted(lm)); ok("T3_fixed_len_far", len(lf) == 1, sorted(lf))
    for a in synth_main(K):
        C3.parse_main(a, K)
    for a in synth_far(M):
        C3.parse_far(a, M)
    # T4 + T5
    Tm, Tf = G3.grammar_table(tok, "main", K), G3.grammar_table(tok, "far", m_far=M)
    ok("T4_table_len", Tm["n_answer"] == list(lm)[0] and Tf["n_answer"] == list(lf)[0], (Tm["n_answer"], Tf["n_answer"]))
    for qt, T, recs, syn in (("main", Tm, q1, synth_main(K)), ("far", Tf, q2, synth_far(M))):
        answers = [r["answer"] for r in recs]
        for bname, base in (("grammar", G3.build_base(tok, T, None)), ("train20", G3.build_base(tok, T, answers + syn))):
            g = G3.GrammarV3(T, base)
            acc = [g.accepts(tok(a, add_special_tokens=False)["input_ids"] + [T["ids"]["end"]])[0] for a in answers + syn]
            ok(f"T4_accept_{qt}_{bname}", all(acc), sum(acc))
        g = G3.GrammarV3(T, G3.build_base(tok, T, None))
        walks = g.random_walk(300, seed=1)
        n_ok, n_unit = 0, 0
        for ids in walks:
            text = tok.decode(ids[:T["n_answer"]], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            try:
                (C3.parse_main(text, K) if qt == "main" else C3.parse_far(text, M)); n_ok += 1
            except ValueError:
                pass
            # 위치 = 문법 단위: 다시 토큰화하면 같은 id 열(정준 토큰화)
            n_unit += int(tok(text, add_special_tokens=False)["input_ids"] == ids[:T["n_answer"]])
        ok(f"T4_random_walk_parse_{qt}", n_ok == 300, n_ok); ok(f"T4_random_walk_canonical_{qt}", n_unit == 300, n_unit)
    pos = LY3.positions(Tm)
    ok("T5_folder_counts", {k: len(v) for k, v in pos.items() if k in LY3.V2_COUNTS} == LY3.V2_COUNTS and
       len(pos["more"]) == (K - 8) * C3.SLOT and len(LY3.positions(Tf)["far"]) == M * C3.FAR_SLOT,
       {k: len(v) for k, v in pos.items()})
    tpl2 = LY.answer_template(tok)
    eq = LY3.v2_equivalent_positions(Tm, {k: tpl2[k] for k in LY.ANSWER_FOLDERS})
    bad5 = 0
    for r in q1:
        ids3 = tok(r["answer"], add_special_tokens=False)["input_ids"]
        ids2 = tok(v2[r["token"]]["answer"], add_special_tokens=False)["input_ids"]
        for k in LY.ANSWER_FOLDERS:
            bad5 += int([ids3[p] for p in pos[k]] != [ids2[p] for p in tpl2[k]] or pos[k] != eq[k])
    ok("T5_v2_folders_same_tokens_and_positions", bad5 == 0, bad5)
    hdr_more = [tok.convert_ids_to_tokens(tok(r["answer"], add_special_tokens=False)["input_ids"])[p] for r in q1[:1] for p in
                range(*Tm["groups"]["hdr_more"])]
    RES["more_header_tokens"] = hdr_more
    # T6
    import pickle  # noqa: F401
    from gen_teacher_gt import load_infos, pose_speeds
    infos = load_infos("train"); by = {i["token"]: i for i in infos}; ps = pose_speeds(infos)
    bad6 = 0
    for r1, r2 in zip(q1[:10], q2[:10]):
        info = by[r1["token"]]; prev = by.get(r1["prev_token"]) if r1["prev_token"] else None
        es = np.asarray(info["ego_status"], np.float64)
        v0 = V.ego_speed_from_status(es) if V.can_available(es) else ps[info["token"]][0]
        a1, a2 = GEN.build_records(info, v2[r1["token"]], prev, v0, K, M, r2["crops"]["n_tiles"], r2["crops"]["far_min"])
        pert = copy.deepcopy(info)
        rng = np.random.RandomState(0)
        pert["gt_boxes"] = np.asarray(pert["gt_boxes"]) + rng.normal(0, 3, np.asarray(pert["gt_boxes"]).shape) * [1, 1, 0, 0, 0, 0, 0]
        pert["gt_velocity"] = np.asarray(pert["gt_velocity"]) * 2.0
        bands_p = CR.sample_bands(pert, r2["crops"]["far_min"])
        L = lambda x: json.loads(json.dumps(x))  # noqa: E731  (튜플 → 목록: jsonl 저장값과 같은 형)
        same = (L(bands_p) == r2["crops"]["bands_cur"] and L(CR.crop_boxes(bands_p, r2["crops"]["n_tiles"])) == r2["crops"]["boxes_cur"]
                and L(a2["prompt"]) == r2["prompt"] and L(a1["prompt"]) == r1["prompt"] and L(a2["crops"]) == r2["crops"])
        bad6 += int(not same)
    ok("T6_inputs_independent_of_GT", bad6 == 0, bad6)
    # T7
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize as sr_hf
    cases = [(374, 832), (900, 1600), (304, 1600), (370, 576), (282, 1600), (1080, 1920)]
    ok("T7_smart_resize_matches_hf", all(CR.smart_resize(h, w) == sr_hf(h, w, 28, CR.PIXELS, CR.PIXELS) for h, w in cases))
    # T10 + T8 (영상)
    import sft_v3 as SV
    import sft_common as S
    proc = S.make_processor(S.BASE_QWEN)
    S.add_special_tokens(proc.tokenizer, C3.SPECIAL_TOKENS)
    ntok, sizes, nimg = set(), set(), []
    for r in q2:
        ims = SV.load_images_v3(r)
        nimg.append(len(ims)); sizes |= {im.size for im in ims}
        enc = proc.image_processor(images=ims, return_tensors="pt")
        ntok |= {int(t * h * w) // 4 for t, h, w in enc["image_grid_thw"].tolist()}
    ok("T8_far_crops_open_and_count", set(nimg) == {24}, dict(n_images=sorted(set(nimg)), crop_sizes=sorted(sizes)[:6],
                                                              tokens_per_crop=sorted(ntok)))
    SV.contact_sheet(q2[:4], by, f"{OUT}/far_crops_check.png")
    ok("T8_contact_sheet", os.path.exists(f"{OUT}/far_crops_check.png"), f"{OUT}/far_crops_check.png")
    # T9
    bad9, sp_chk = 0, 0
    for r in q1 + q2:
        ids = tok(r["answer"], add_special_tokens=False)["input_ids"]
        toks = tok.convert_ids_to_tokens(ids)
        free = r["qtype"] == "main" and not r["targets"]["future_complete"]   # 의도·행동 줄 전체가 가려지는 표본
        for a, b in r["loss_mask_token_spans"]:
            for t in toks[a:b]:
                if not (free or t in ("<na>", "<_>", ".") or t.isdigit()):
                    bad9 += 1
        if not r["prev_available"]:
            sp_chk += int(all(any(a <= s0 and e0 <= b for a, b in r["loss_mask_spans"]) for s0, e0 in r["answer_spans"]["speed"]))
    ok("T9_mask_tokens_are_values_or_fillers", bad9 == 0, bad9)
    ok("T9_speed_masked_without_prev", sp_chk == sum(not r["prev_available"] for r in q1 + q2), sp_chk)
    ds = SV.V3Dataset(q1[:2] + q2[:2], proc, "qwen_default", 0.0, 0.0, 0, max_answer_tokens=1100, use_prev=True)
    info10 = []
    for i in range(4):
        it = ds[i]
        n_img_tok = int((it["input_ids"] == proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum())
        sup = int((it["labels"] != -100).sum())
        info10.append(dict(qtype=ds.recs[i]["qtype"], L=int(len(it["input_ids"])), n_prompt=it["n_prompt"], image_tokens=n_img_tok,
                           images=int(it["image_grid_thw"].shape[0]), supervised=sup, end_supervised=bool(it["labels"][-1] != -100)))
    ok("T10_sft_items", [x["images"] for x in info10] == [12, 12, 24, 24] and all(x["end_supervised"] or not
                                                                                   ds.recs[i]["targets"]["future_complete"]
                                                                                   for i, x in enumerate(info10)), info10)
    RES["_meta"] = dict(created="2026-12-01", wall_s=round(time.time() - t0, 1), data=DATA, k_total=K, m_far=M,
                        answer_tokens_main=sorted(lm), answer_tokens_far=sorted(lf))
    os.makedirs(OUT, exist_ok=True)
    json.dump(RES, open(f"{OUT}/test_v3_cpu.json", "w"), indent=1, ensure_ascii=False)
    n_fail = sum(1 for k, v in RES.items() if not k.startswith("_") and isinstance(v, dict) and "ok" in v and not v["ok"])
    print(f"{'ALL PASS' if n_fail == 0 else f'{n_fail} FAIL'} ({time.time() - t0:.0f}s)")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

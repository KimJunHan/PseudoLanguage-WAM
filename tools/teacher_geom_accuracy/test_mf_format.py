# 수정(2026-12-01): 사용자 지시 "새 문법·파서·GT 생성기 단위 시험" — 새 파일(CPU). 실패 시 종료 코드 1.
"""검사(train 표본만, val 미사용):
 T1 투영 GT 왕복: GT 3D 중심 → (u,v,d) 양자화 → lift → GT 중심과의 BEV 오차(중앙·p99·최대). 기준: 최대 < 0.25 m.
 T2 파서 왕복: format(GT) → parse → 같은 값(문자열 재생성 일치), 형식 오류 0.
 T3 보정 역산 x,y 복원: 답의 c,d 로 복원한 x,y 와 GT x,y(=T1 과 같은 경로지만 파서를 거침) 오차 — 기준 최대 < 0.25 m.
 T4 궤적 기반 속도(오라클): GT hk 로 만든 v_geo 와 gt_velocity 차(이동 ≥ 0.5 m/s 물체 중앙값 보고 — 후진 차분 vs 중앙 차분의 바닥값).
 T5 장면 시작부: 영상 4 장 고정, 없는 자리 = 가장 이른 실재 프레임, 유효성 표시와 hk(na) 일치.
 T6 instance 일관성: 같은 instance 의 연속 키프레임 전역 위치 변화 / dt 와 gt_velocity 의 차(중앙값) — instance_inds 가 장면 안 같은 물체임을 확인.
 T7 정답 토큰 길이(Qwen2-VL 토크나이저): 평균·p99·최대 → 생성 상한.
"""
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tga_common as G  # noqa: E402
import mf_format as M  # noqa: E402


def main():
    infos = G.load_infos()
    chain = G.prev_chain(infos)
    sets = G.load_sets()
    rng = random.Random(0)
    toks = rng.sample(sets["train"], 300) + rng.sample(sets["E"], 100)
    fails = []
    e1, e3, vgeo_err, vgeo_err_st, nobj, n_h = [], [], [], [], 0, np.zeros(4, int)
    texts = []
    for t in toks:
        ch = chain[t]; info = ch[0]
        for cam in M.CAMS:
            objs = M.gt_objects(ch, cam)
            nobj += len(objs)
            # T1
            for o in objs:
                p = M.lift_uvd(o["c"][0], o["c"][1], o["d"], info, cam)
                g = np.asarray(info["gt_boxes"])[o["box_index"], :2]
                e1.append(float(np.hypot(*(p[:2] - g))))
                n_h[sum(h is not None for h in o["h"])] += 1
            # T2
            txt = M.format_answer(objs); texts.append(txt)
            po, bad, nd = M.parse_answer(txt)
            if bad or nd != len(objs) or len(po) != len(objs):
                fails.append(f"T2 {t} {cam} bad={bad} nd={nd}")
                continue
            if M.format_answer([dict(o, h=q["h"], v=q["v"]) for o, q in zip(objs, po)]) != txt or \
                    any(q["c"] != o["c"] or q["d"] != o["d"] or q["b"] != o["b"] or q["cls"] != o["cls"] for o, q in zip(objs, po)):
                fails.append(f"T2 값 불일치 {t} {cam}")
            # T3 + T4
            lifted = M.lift_objects(po, ch, cam)
            for o, L in zip(objs, lifted):
                g = np.asarray(info["gt_boxes"])[o["box_index"], :2]
                e3.append(float(np.hypot(L["x"] - g[0], L["y"] - g[1])))
                gv = np.asarray(info["gt_velocity"], float)[o["box_index"]]
                if L["v_geo"] is not None and np.isfinite(gv).all():
                    err = float(np.hypot(L["v_geo"][0] - gv[0], L["v_geo"][1] - gv[1]))
                    (vgeo_err if np.hypot(*gv) >= 0.5 else vgeo_err_st).append(err)
        # T5
        for cam in M.CAMS[:1]:
            imgs, avail = M.frame_images(ch, cam)
            if len(imgs) != 4 or avail[-1] is not True:
                fails.append(f"T5 {t}")
            exp = [ch[3] is not None, ch[2] is not None, ch[1] is not None, True]
            if avail != exp:
                fails.append(f"T5 avail {t}")
            first = next(k for k, a in enumerate(avail) if a)
            if any(imgs[k] != imgs[first] for k in range(first)):
                fails.append(f"T5 repeat {t}")
            for o in M.gt_objects(ch, cam):
                for k in (1, 2, 3):
                    if ch[k] is None and o["h"][k - 1] is not None:
                        fails.append(f"T5 h{k} {t}")
    # 장면 시작부 표본으로 T5 를 반드시 한 번 이상 시험
    starts = [t for t in sets["E"] if chain[t][1] is None][:5] + [t for t in sets["E"] if chain[t][1] is not None and chain[t][3] is None][:5]
    for t in starts:
        ch = chain[t]
        imgs, avail = M.frame_images(ch, "CAM_FRONT")
        p = M.build_prompt("CAM_FRONT", ch[0], avail)
        if "unavailable" not in p or avail.count(True) != 1 + sum(ch[k] is not None for k in (1, 2, 3)):
            fails.append(f"T5 start {t}")
        for o in M.gt_objects(ch, "CAM_FRONT"):
            if any(ch[k] is None and o["h"][k - 1] is not None for k in (1, 2, 3)):
                fails.append(f"T5 start h {t}")
    # T6
    t6 = []
    for t in toks[:150]:
        ch = chain[t]; c0, c1 = ch[0], ch[1]
        if c1 is None:
            continue
        R0, t0 = M.lidar2global(c0); R1, t1 = M.lidar2global(c1)
        dt = (c0["timestamp"] - c1["timestamp"]) / 1e6
        i1 = {int(i): k for k, i in enumerate(c1["instance_inds"])}
        gv = np.asarray(c0["gt_velocity"], float); gb0 = np.asarray(c0["gt_boxes"]); gb1 = np.asarray(c1["gt_boxes"])
        for j, iid in enumerate(c0["instance_inds"]):
            if int(iid) in i1 and np.isfinite(gv[j]).all():
                pg0 = R0 @ gb0[j, :3] + t0; pg1 = R1 @ gb1[i1[int(iid)], :3] + t1
                vg = (pg0 - pg1)[:2] / dt
                vl = vg @ R0[:2, :2]   # 전역 → 현재 라이다(회전만, 2D 근사: 롤·피치 작음)
                t6.append(float(np.hypot(*(vl - gv[j]))))
    t6 = np.array(t6)
    if np.median(t6) > 0.3:
        fails.append(f"T6 instance 일관성 중앙 {np.median(t6):.3f} m/s > 0.3")
    e1 = np.array(e1); e3 = np.array(e3)
    if e1.max() >= 0.25:
        fails.append(f"T1 최대 {e1.max():.3f}")
    if e3.max() >= 0.25:
        fails.append(f"T3 최대 {e3.max():.3f}")
    # T7
    from transformers import AutoTokenizer
    sys.path.insert(0, os.path.join(G.ROOT, "tools/vla_teacher"))
    from sft_common import BASE_QWEN
    tok = AutoTokenizer.from_pretrained(BASE_QWEN)
    L = np.array([len(tok(x + "<|im_end|>", add_special_tokens=False)["input_ids"]) for x in texts])
    pr = M.build_prompt("CAM_FRONT", infos[0], [True] * 4)
    res = dict(n_rows=len(texts), n_objects=nobj,
               T1_roundtrip_bev_m=dict(median=float(np.median(e1)), p99=float(np.percentile(e1, 99)), max=float(e1.max())),
               T3_parsed_lift_bev_m=dict(median=float(np.median(e3)), p99=float(np.percentile(e3, 99)), max=float(e3.max())),
               T4_vgeo_oracle_err_moving=dict(n=len(vgeo_err), median=float(np.median(vgeo_err)), mean=float(np.mean(vgeo_err))),
               T4_vgeo_oracle_err_static=dict(n=len(vgeo_err_st), median=float(np.median(vgeo_err_st)), mean=float(np.mean(vgeo_err_st))),
               track_points_hist=n_h.tolist(),
               T6_instance_backdiff_vs_gtvel=dict(n=len(t6), median=float(np.median(t6)), p90=float(np.percentile(t6, 90))),
               T7_answer_tokens=dict(mean=float(L.mean()), p99=float(np.percentile(L, 99)), max=int(L.max())),
               prompt_tokens_4F=len(tok(pr)["input_ids"]),
               fails=fails, PASS=not fails)
    json.dump(res, open(os.path.join(G.OUT, "test_mf_format.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()

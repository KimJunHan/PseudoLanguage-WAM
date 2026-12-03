# 수정(2026-12-03): 새 파일 — ablation 교사 2-fold 실험 1 채점(docs/ablation_teacher_2fold_20261203.md §2, CPU 전용).
"""in-fold(재생성) / OOF(재생성) / OOF(캐시) 교사 답 vs 정답 토큰(teacher_gt_train answer), 같은 파서 common_v2.parse_answer.
출력 results/ablation_teacher_2fold_20261203/exp1_summary.json (+ exp1_frames.jsonl 프레임별 분자·분모)."""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/vla_teacher"))
sys.path.insert(0, str(ROOT / "tools/teacher_geometry_sensors"))
import common_v2 as C2  # noqa: E402
import laq_cache_layout as LY  # noqa: E402
import sft_common as S  # noqa: E402

OUT = ROOT / "results/ablation_teacher_2fold_20261203"
SEED = 20261203


def greedy(tp, tn, gp, gn, gate):
    pairs = {}
    if len(tp) == 0 or len(gp) == 0:
        return pairs
    D = np.linalg.norm(tp[:, None, :] - gp[None, :, :], axis=2)
    D = np.where(np.asarray(tn)[:, None] == np.asarray(gn)[None, :], D, np.inf)
    ui, uj = set(), set()
    for f in np.argsort(D, axis=None):
        i, j = np.unravel_index(f, D.shape)
        if D[i, j] > gate:
            break
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); pairs[int(i)] = int(j)
    return pairs


def add(st, k, num, den=1.0):
    c = st.setdefault(k, [0.0, 0.0]); c[0] += float(num); c[1] += float(den)


def pc_state(pc):
    if pc is None:
        return "none"
    return pc["sector"]


def score_frame(pred_text, pred_ids, rec, gt_ids, labels, pos_folder):
    st = {}
    # 토큰 일치(감독 위치만)
    for q, lab in enumerate(labels[:LY.ANSWER_TOKENS]):
        if lab == -100:
            continue
        ok = int(pred_ids[q] == gt_ids[q])
        add(st, "tok_all", ok); add(st, f"tok_{pos_folder.get(q, 'other')}", ok)
    P = C2.parse_answer(pred_text)
    G = C2.parse_answer(rec["answer"])
    prev = bool(rec.get("prev_available"))
    T, Go = P["objects"], G["objects"]
    tp = np.array([[o["lat"], o["lon"]] for o in T], float).reshape(-1, 2)
    gp = np.array([[o["lat"], o["lon"]] for o in Go], float).reshape(-1, 2)
    tn, gn = [o["name"] for o in T], [o["name"] for o in Go]
    for g in (1.0, 2.0):
        m = greedy(tp, tn, gp, gn, g)
        add(st, f"prec_{g:.0f}m", len(m), len(T)); add(st, f"rec_{g:.0f}m", len(m), len(Go))
    m = greedy(tp, tn, gp, gn, 2.0)
    for i, j in m.items():
        t, o = T[i], Go[j]
        add(st, "pos_err", np.hypot(t["lat"] - o["lat"], t["lon"] - o["lon"]))
        add(st, "len_err", abs(t["length"] - o["length"])); add(st, "wid_err", abs(t["width"] - o["width"]))
        if o["heading"] is not None:
            add(st, "head_acc", int(t["heading"] == o["heading"]))
        if o["motion"] != "na":
            add(st, "motion_acc", int(t["motion"] == o["motion"]))
            if prev:
                ts = 0.0 if t["motion"] != "moving" else (t["speed"] or 0.0)
                gs = 0.0 if o["motion"] != "moving" else (o["speed"] or 0.0)
                add(st, "speed_err", abs(ts - gs))
        for k in range(3):
            if o["fut"][k] is not None and t["fut"][k] is not None:
                add(st, f"fut{k + 1}s_err", np.hypot(t["fut"][k][0] - o["fut"][k][0], t["fut"][k][1] - o["fut"][k][1]))
        if o["ttc"] is not None:
            add(st, "ttc_acc", int(t["ttc"] == o["ttc"]))
    # 지도
    gm, pm = G["map"], P["map"]
    if gm is not None and pm is not None:
        add(st, "map_pc_state", int(pc_state(pm["ped_crossing"]) == pc_state(gm["ped_crossing"])))
        if gm["ped_crossing"] and pm["ped_crossing"] and gm["ped_crossing"]["sector"] != "here" and pm["ped_crossing"]["sector"] != "here":
            add(st, "map_pc_dist_err", abs(pm["ped_crossing"]["dist"] - gm["ped_crossing"]["dist"]))
        add(st, "map_ndiv_acc", int(pm["n_divider"] == gm["n_divider"])); add(st, "map_nbnd_acc", int(pm["n_boundary"] == gm["n_boundary"]))
        for y in ("0", "10", "20"):
            for k in ("div_l", "div_r", "bnd_l", "bnd_r"):
                a, b = pm["lanes"][y][k], gm["lanes"][y][k]
                add(st, "lane_presence_acc", int((a is None) == (b is None)))
                if a is not None and b is not None:
                    e = abs(a - b)
                    add(st, "lane_off_err", e); add(st, f"lane_off_err_{y}m", e); add(st, "lane_off_lt1m", int(e < 1.0))
        add(st, "free_dist_err", abs(pm["free_dist"] - gm["free_dist"]))
    if G["intent"] is not None and S.future_complete(rec):
        pi = P["intent"] or {}
        add(st, "intent_lon_acc", int(pi.get("longitudinal") == G["intent"]["longitudinal"]))
        add(st, "intent_lat_acc", int(pi.get("lateral") == G["intent"]["lateral"]))
    if G["action"] is not None and S.future_complete(rec):
        pa = P["action"] or [None] * 6
        for k in range(6):
            add(st, "action_tok_acc", int(pa[k] == G["action"][k]))
        add(st, "action_all6", int(pa == G["action"]))
    return st


def ratio_ci(rows, key, scenes, rng_idx):
    """rows: list of st dict (프레임), scenes: 프레임 장면 배열. 반환 (값, lo, hi, n_den)."""
    num = np.array([r.get(key, [0, 0])[0] for r in rows]); den = np.array([r.get(key, [0, 0])[1] for r in rows])
    if den.sum() == 0:
        return None
    us, inv = np.unique(scenes, return_inverse=True)
    sn = np.bincount(inv, num, len(us)); sd = np.bincount(inv, den, len(us))
    bs = sn[rng_idx].sum(1) / np.maximum(sd[rng_idx].sum(1), 1e-9)
    return [float(num.sum() / den.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(den.sum())]


def delta_ci(ra, rb, key, scenes, rng_idx):
    out = []
    for rows in (ra, rb):
        num = np.array([r.get(key, [0, 0])[0] for r in rows]); den = np.array([r.get(key, [0, 0])[1] for r in rows])
        us, inv = np.unique(scenes, return_inverse=True)
        out.append((num.sum() / max(den.sum(), 1e-9), np.bincount(inv, num, len(us)), np.bincount(inv, den, len(us))))
    if out[0][2].sum() == 0 or out[1][2].sum() == 0:
        return None
    bs = out[0][1][rng_idx].sum(1) / np.maximum(out[0][2][rng_idx].sum(1), 1e-9) - \
        out[1][1][rng_idx].sum(1) / np.maximum(out[1][2][rng_idx].sum(1), 1e-9)
    return [float(out[0][0] - out[1][0]), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    fr = json.load(open(OUT / "frames.json"))["frames"]
    toks = {f["token"]: f for f in fr}
    recs = {}
    for line in open(ROOT / "data/vla_teacher/v2/teacher_gt_train.jsonl"):
        r = json.loads(line)
        if r["token"] in toks:
            recs[r["token"]] = r
    regen = {}
    for p in glob.glob(str(OUT / "gen/teacher_*_shard*.jsonl")):
        for line in open(p):
            e = json.loads(line)
            regen[(e["token"], e["role"])] = e
    cache = {}
    for T in "AB":
        for line in open(ROOT / f"data/nuscenes/laq_cache/_index/teacher_{T}.jsonl"):
            if line[11:43] in toks:
                e = json.loads(line)
                cache[e["token"]] = e
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/home1/irteam/data-vol1/src/HiP-AD/results/vla_teacher/merged_foldA_qa")
    template = LY.answer_template(tok)
    pos_folder = {q: k for k in LY.ANSWER_FOLDERS for q in template[k]}
    have = [f for f in fr if (f["token"], "infold") in regen and (f["token"], "oof") in regen]
    print(f"프레임 {len(fr)}, 두 재생성 모두 있음 {len(have)}", flush=True)
    rows = {"infold": [], "oof_regen": [], "oof_cache": []}
    frame_rows, cache_match = [], []
    for f in have:
        r = recs[f["token"]]
        a_ids, a_lab, _ = S.tokenize_answer(tok, r)
        gt_ids = a_ids[:LY.ANSWER_TOKENS]
        if len(a_ids) != LY.ANSWER_TOKENS + 1:
            raise RuntimeError(f"{f['token']}: 정답 토큰 {len(a_ids)} != 548")
        ce = cache[f["token"]]
        if ce["teacher"] != f["oof_teacher"]:
            raise RuntimeError("캐시 교사 불일치")
        src = {"infold": regen[(f["token"], "infold")], "oof_regen": regen[(f["token"], "oof")], "oof_cache": ce}
        fr_out = dict(token=f["token"], scene=f["scene"], fold=f["fold"])
        for k, e in src.items():
            st = score_frame(e["gen_text"], e["gen_ids"], r, gt_ids, a_lab, pos_folder)
            if k != "oof_cache" and "tf" in e:
                for kk, v in e["tf"].items():
                    st[f"tf_{kk}"] = v
            rows[k].append(st); fr_out[k] = st
        g1, g2 = src["oof_regen"]["gen_ids"], ce["gen_ids"]
        mm = [i for i, (x, y) in enumerate(zip(g1, g2)) if x != y]
        cache_match.append(dict(equal=not mm, n_mismatch=len(mm), first=mm[0] if mm else -1))
        frame_rows.append(fr_out)
    with open(OUT / "exp1_frames.jsonl", "w") as fo:
        for x in frame_rows:
            fo.write(json.dumps(x) + "\n")
    keys = sorted({k for s in rows["infold"] for k in s})
    summ = dict(n_frames=len(have), n_scenes=len({f["scene"] for f in have}),
                regen_oof_vs_cache=dict(n_equal=sum(c["equal"] for c in cache_match), n=len(cache_match),
                                        median_mismatch=float(np.median([c["n_mismatch"] for c in cache_match])) if cache_match else None,
                                        median_first=float(np.median([c["first"] for c in cache_match if c["first"] >= 0])) if any(not c["equal"] for c in cache_match) else None),
                groups={})
    for gname, sel in (("all", lambda f: True), ("foldA_scenes", lambda f: f["fold"] == "A"), ("foldB_scenes", lambda f: f["fold"] == "B")):
        ix = [i for i, f in enumerate(have) if sel(f)]
        scenes = np.array([have[i]["scene"] for i in ix])
        nsc = len(np.unique(scenes))
        rng_idx = np.random.default_rng(SEED).integers(0, nsc, size=(1000, nsc))
        sub = {k: [rows[k][i] for i in ix] for k in rows}
        G = {}
        for key in keys:
            G[key] = dict(infold=ratio_ci(sub["infold"], key, scenes, rng_idx), oof_regen=ratio_ci(sub["oof_regen"], key, scenes, rng_idx),
                          oof_cache=ratio_ci(sub["oof_cache"], key, scenes, rng_idx),
                          delta_infold_minus_oof=delta_ci(sub["infold"], sub["oof_regen"], key, scenes, rng_idx),
                          delta_oofregen_minus_cache=delta_ci(sub["oof_regen"], sub["oof_cache"], key, scenes, rng_idx))
        summ["groups"][gname] = dict(n_frames=len(ix), n_scenes=nsc, metrics=G)
    json.dump(summ, open(OUT / "exp1_summary.json", "w"), indent=1)
    print(json.dumps(summ["regen_oof_vs_cache"]))
    g = summ["groups"]["all"]["metrics"]
    for key in keys:
        v = g[key]
        f = lambda x: "-" if x is None else f"{x[0]:.3f} [{x[1]:.3f},{x[2]:.3f}]"  # noqa: E731
        print(f"{key:22s} in {f(v['infold'])}  oofR {f(v['oof_regen'])}  oofC {f(v['oof_cache'])}  Δ {f(v['delta_infold_minus_oof'])}")


if __name__ == "__main__":
    main()

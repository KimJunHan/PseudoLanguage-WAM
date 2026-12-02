# 수정(2026-11-26): 사용자 지시 "2B 세계 모델 SFT 사전 시험" — 새 파일. 채점(CPU). 판정 규칙 = docs/diffusion_world_model_2b_plan_20261126.md §5.4(측정 전 등록).
"""입력: 평가 목록(data/eval_*.jsonl) + 생성(gen_*.jsonl). 짝짓기 = (표본, 캠) 행 안에서 교사 물체(PCG 3D 복원) ↔ 그 캠 GT 물체,
클래스 무관 BEV 2 m 탐욕(eval_pcg.greedy). 운동 지표는 짝지어진 물체 중 GT 속도·3 s 미래가 있는 것만.
  rollout   : 교사 (v, a, w) CTRA            ownCV : 교사 v, a = w = 0       lin1s : 교사 rollout 1 s 변위 × t
  still     : 교사 현재 위치 고정            oracleCV : GT v(현재 위치는 교사) — 보고용      label : 정답 CTRA(표현 하한, GT 위치)
FDE(t) = ‖예측 위치(t) − GT 위치(t)‖, t = 1/2/3 s. 장면 붓스트랩 1,000 회(같은 추출을 모든 비교에 공유).
"""
import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/teacher_world_model/wm_pilot"))
sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot"))
sys.path.insert(0, str(ROOT / "tools/vla_teacher"))
import wm_common as W  # noqa: E402
import pcg_common as P  # noqa: E402

DATA = ROOT / "results/teacher_world_model_20261126/wm_pilot/data"
N_BOOT = 1000
MOV_GT = 1.0          # m/s, '이동' 모집단(GT 속력)
MOV_T = 0.5           # m/s, σ 표의 이동/정지 구분(교사 자기 속력 — 11-25 σ_T 표가 교사 운동 칸 기준인 것과 맞춤)
TIDX = {1: 1, 2: 3, 3: 5}   # T_EVAL 색인


def greedy(d, thr):
    pairs = []
    if d.size == 0:
        return pairs
    ui, uj = set(), set()
    for f in np.argsort(d, axis=None, kind="stable"):
        i, j = np.unravel_index(f, d.shape)
        if d[i, j] > thr:
            break
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); pairs.append((int(i), int(j)))
    return pairs


def load_gen(path, key_probe=False):
    g = {}
    for l in open(path):
        r = json.loads(l)
        k = (r["token"], r["cam"], r.get("probe")) if key_probe else (r["token"], r["cam"])
        if k in g:
            raise RuntimeError(f"생성 중복 {k}")
        g[k] = r
    return g


def match_rows(rows, gen, infos_by_tok, parser, key_probe=False):
    """반환: 물체 기록 list(dict), 행 통계."""
    st = dict(rows=0, hit_max=0, bad_lines=0, lines=0, t_objs=0, gt_objs=0, matched=0)
    recs = []
    for r in rows:
        k = (r["token"], r["cam"], r.get("probe")) if key_probe else (r["token"], r["cam"])
        g = gen.get(k)
        if g is None:
            raise RuntimeError(f"생성 없음 {k} — 생성이 끝나지 않았다")
        info = infos_by_tok[r["token"]]
        objs, bad = parser(g["gen_text"])
        st["rows"] += 1; st["hit_max"] += int(bool(g.get("hit_max"))); st["bad_lines"] += bad
        st["lines"] += bad + len(objs); st["t_objs"] += len(objs); st["gt_objs"] += len(r["box_index"])
        cam = dict(cam_intrinsic=r["K"], sensor2lidar_rotation=r["s2l_R"], sensor2lidar_translation=r["s2l_t"])
        txyz = P.lift(objs, cam)
        gb = np.asarray(info["gt_boxes"])[r["box_index"]] if r["box_index"] else np.zeros((0, 7))
        d = np.linalg.norm(txyz[:, None, :2] - gb[None, :, :2], axis=-1) if len(objs) and len(gb) else np.zeros((len(objs), len(gb)))
        for i, j in greedy(d, 2.0):
            st["matched"] += 1
            recs.append(dict(token=r["token"], scene=r["scene"], cam=r["cam"], probe=r.get("probe"), box=int(r["box_index"][j]), has_prev=r["has_prev"],
                             cls=objs[i]["cls"], t_xy=txyz[i, :2], v=objs[i].get("v"), a=objs[i].get("a"), w=objs[i].get("w")))
    st["recall"] = st["matched"] / max(1, st["gt_objs"]); st["precision"] = st["matched"] / max(1, st["t_objs"])
    st["hit_max_rate"] = st["hit_max"] / max(1, st["rows"]); st["bad_line_rate"] = st["bad_lines"] / max(1, st["lines"])
    st["obj_ratio"] = st["t_objs"] / max(1, st["gt_objs"])
    return recs, st


def pcg_parser(text):
    return P.parse_answer(text)


def motion_table(recs, infos_by_tok, labels):
    """짝 기록 → 배열. GT 속도·3 s 미래 없는 물체는 운동 지표 모집단에서 빠진다(개수 보고)."""
    keep = []; n_no_gt = 0; n_vna = 0; n_awna = 0
    for r in recs:
        info = infos_by_tok[r["token"]]
        vq, fut = W.gt_motion(info, r["box"])
        if vq is None or fut is None:
            n_no_gt += 1; continue
        if r["v"] is None:
            n_vna += 1
        elif r["a"] is None:
            n_awna += 1
        gxy = np.asarray(info["gt_boxes"])[r["box"], :2]
        vgt = np.asarray(info["gt_velocity"], float)[r["box"]]
        keep.append((r, gxy, vgt, fut, labels[(r["token"], r["box"])]))
    n = len(keep)
    tv = np.array([k[0]["v"] if k[0]["v"] is not None else np.zeros(2) for k in keep]).reshape(n, 2)
    ta = np.array([k[0]["a"] if k[0]["a"] is not None else 0.0 for k in keep])
    tw = np.array([k[0]["w"] if k[0]["w"] is not None else 0.0 for k in keep])
    txy = np.array([k[0]["t_xy"] for k in keep]).reshape(n, 2)
    gxy = np.array([k[1] for k in keep]).reshape(n, 2); vgt = np.array([k[2] for k in keep]).reshape(n, 2)
    gfut = np.array([k[3] for k in keep]).reshape(n, 6, 2)
    lab = np.array([k[4] for k in keep]).reshape(n, 3)          # (vq·a·w 중 a, w, 맞춤 잔차)
    gt_pos = gxy[:, None] + gfut
    roll = txy[:, None] + W.rollout(tv, ta, tw)
    own = txy[:, None] + W.rollout(tv, np.zeros(n), np.zeros(n))
    one = W.rollout(tv, ta, tw)[:, 1]
    lin = txy[:, None] + one[:, None] * W.T_EVAL[None, :, None]
    still = np.repeat(txy[:, None], 6, 1)
    ocv = txy[:, None] + W.rollout(np.round(vgt, 1), np.zeros(n), np.zeros(n))
    labr = gxy[:, None] + W.rollout(np.round(vgt, 1), lab[:, 0], lab[:, 1])
    fde = {k: np.linalg.norm(p - gt_pos, axis=-1) for k, p in
           (("rollout", roll), ("ownCV", own), ("lin1s", lin), ("still", still), ("oracleCV", ocv), ("label", labr))}
    e_now = txy - gxy
    err_t = {0: e_now}
    for t, ix in TIDX.items():
        err_t[t] = roll[:, ix] - gt_pos[:, ix]
    return dict(n=n, n_no_gt=n_no_gt, n_vna=n_vna, n_awna=n_awna, keys=[(k[0]["token"], k[0]["cam"], k[0]["box"]) for k in keep],
                scenes=np.array([k[0]["scene"] for k in keep]), cls=np.array([k[0]["cls"] for k in keep]),
                has_prev=np.array([k[0]["has_prev"] for k in keep], bool), n_unique_boxes=len({(k[0]["token"], k[0]["box"]) for k in keep}),
                gspd=np.hypot(vgt[:, 0], vgt[:, 1]), tspd=np.hypot(tv[:, 0], tv[:, 1]), verr=np.linalg.norm(tv - vgt, axis=-1),
                fde=fde, err_t=err_t, roll=roll)


def boot_idx(scenes, n_boot, seed=0):
    if len(scenes) == 0:          # 검토 A: 짝지어진 이동 물체가 없으면 붓스트랩 없음 → paired 가 nan(판정 거짓)
        return []
    us, inv = np.unique(scenes, return_inverse=True)
    mem = [np.where(inv == u)[0] for u in range(len(us))]
    rng = np.random.default_rng(seed)
    return [np.concatenate([mem[u] for u in rng.integers(0, len(us), len(us))]) for _ in range(n_boot)]


def paired(diff, boots):
    if len(diff) == 0 or not boots:
        return dict(mean=float("nan"), ci95=[float("nan"), float("nan")], n=int(len(diff)))
    b = np.array([diff[ix].mean() for ix in boots])
    return dict(mean=float(diff.mean()), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], n=int(len(diff)))


def sigma_axis(err_t, mask):
    return {f"t{t}": float(np.sqrt((err_t[t][mask] ** 2).sum(-1).mean() / 2)) if mask.any() else None for t in range(4)}


def ctra_labels(rows, infos_by_tok):
    need = {}
    for r in rows:
        info = infos_by_tok[r["token"]]
        for j in r["box_index"]:
            if (r["token"], j) not in need:
                vq, fut = W.gt_motion(info, j)
                if vq is not None and fut is not None:
                    need[(r["token"], j)] = (vq, fut)
    ks = list(need)
    a, w, res = W.fit_ctra(np.array([need[k][0] for k in ks]), np.array([need[k][1] for k in ks]))
    return {k: (a[n], w[n], res[n]) for n, k in enumerate(ks)}


def gap_min3(info, j, cache):
    import common_v2 as C2
    if info["token"] not in cache:
        cache[info["token"]] = C2.ego_track(info)
    ego = cache[info["token"]]
    if ego is None:
        return None
    return float(C2.agent_gap_series(info, j, ego)[:7].min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_W", default="results/teacher_world_model_20261126/wm_pilot/W")
    ap.add_argument("--run_WA", default="results/teacher_world_model_20261126/wm_pilot/WA")
    ap.add_argument("--q2b_gen", default="results/teacher_geom_pilot_20261125/q2b/gen_eval.jsonl")
    ap.add_argument("--sweep_verdict", default="results/teacher_world_model_20261126/gate_sweep_guidance/verdict.json")
    ap.add_argument("--stats", default="results/teacher_world_model_20261125/teacher_error_stats_trainrest.json")
    ap.add_argument("--out", default="results/teacher_world_model_20261126/wm_pilot/eval.json")
    ap.add_argument("--only_W", action="store_true", help="WA 생성 전 W 갈래만 채점(판정 W 부분)")
    ap.add_argument("--limit_rows", type=int, default=0, help="스모크 전용")
    a = ap.parse_args()
    # 로컬 산출물(이 저장소의 info pkl) — 외부 입력 아님
    import hashlib
    sha = json.load(open(DATA / "stats.json"))["src_sha256"]   # 검토 A: 공유 모듈이 자료 생성 뒤 바뀌면 멈춤
    for n_, p_ in (("pcg_common", "tools/teacher_geom_pilot/pcg_common.py"), ("wm_common", "tools/teacher_world_model/wm_pilot/wm_common.py")):
        if hashlib.sha256(open(ROOT / p_, "rb").read()).hexdigest() != sha[n_]:
            raise RuntimeError(f"{p_} 가 자료 생성 뒤 바뀌었다")
    infos = pickle.load(open(ROOT / "data/infos/nuscenes_infos_train.pkl", "rb"))["infos"]
    ibt = {i["token"]: i for i in infos}
    rows_W = [json.loads(l) for l in open(DATA / "eval_W.jsonl")]
    if a.limit_rows:
        rows_W = rows_W[:a.limit_rows]
    labels = ctra_labels(rows_W, ibt)
    out = dict(meta=dict(split="train 부분집합 ∩ train.B (fold A 교사 미학습, val 미사용)", smoke=bool(a.limit_rows)))
    genW = load_gen(ROOT / a.run_W / "gen_eval_W.jsonl")
    recW, stW = match_rows(rows_W, genW, ibt, W.parse_answer)
    q2 = load_gen(ROOT / a.q2b_gen)
    rows_q = [dict(r, box_index=r["box_index"]) for r in rows_W]
    _, stQ = match_rows(rows_q, q2, ibt, pcg_parser)
    out["format_W"] = stW; out["format_q2b_same_rows"] = stQ
    mt = motion_table(recW, ibt, labels)
    mov = mt["gspd"] >= MOV_GT
    boots = boot_idx(mt["scenes"][mov], N_BOOT)
    F = {k: v[mov] for k, v in mt["fde"].items()}
    res = dict(n_matched_motion=mt["n"], n_moving=int(mov.sum()), n_no_gt_motion=mt["n_no_gt"], n_v_na=mt["n_vna"], n_aw_na=mt["n_awna"])
    res["fde_moving"] = {k: {f"{t}s": float(v[:, TIDX[t]].mean()) for t in (1, 2, 3)} for k, v in F.items()}
    for b in ("ownCV", "lin1s", "still", "oracleCV"):
        res[f"rollout_minus_{b}"] = {f"{t}s": paired(F["rollout"][:, TIDX[t]] - F[b][:, TIDX[t]], boots) for t in (1, 2, 3)}
    # 수정(2026-11-26): 검토 B — 보고용 견고성(중앙값, 클래스별, 이전 영상 없는 부분집단, 고유 상자 수)
    d3 = F["rollout"][:, 5] - F["ownCV"][:, 5]
    res["robust_report_only"] = dict(n_unique_boxes_all=mt["n_unique_boxes"], median_rollout_minus_ownCV_3s=float(np.median(d3)),
                                     per_class={c: dict(n=int((mt["cls"][mov] == c).sum()), mean=float(d3[mt["cls"][mov] == c].mean()))
                                                for c in ("car", "pedestrian", "truck", "bicycle", "motorcycle", "bus") if (mt["cls"][mov] == c).any()},
                                     no_prev=dict(n=int((~mt["has_prev"][mov]).sum()),
                                                  mean=float(d3[~mt["has_prev"][mov]].mean()) if (~mt["has_prev"][mov]).any() else None))
    res["v_err_moving"] = dict(median=float(np.median(mt["verr"][mov])), mean=float(mt["verr"][mov].mean()),
                               gt_speed_median=float(np.median(mt["gspd"][mov])))
    res["v_err_static"] = dict(median=float(np.median(mt["verr"][~mov])) if (~mov).any() else None)
    tm = mt["tspd"] >= MOV_T
    res["sigma_axis"] = dict(mov=sigma_axis(mt["err_t"], tm), sta=sigma_axis(mt["err_t"], ~tm), n_mov=int(tm.sum()), n_sta=int((~tm).sum()))
    res["ade_note"] = "FDE 평균(m). label = 정답 CTRA 표현 하한(GT 현재 위치), oracleCV = 교사 현재 위치 + GT 속도 등속"
    out["W_motion"] = res
    # 판정 W(§5.4)
    w1 = res["rollout_minus_ownCV"]["3s"]; w2 = res["rollout_minus_lin1s"]["3s"]; w3 = res["rollout_minus_still"]["3s"]
    g = out["format_W"]; gq = out["format_q2b_same_rows"]
    guards = dict(hit_max=g["hit_max_rate"] <= 0.15, bad_lines=g["bad_line_rate"] <= 0.05, recall=g["recall"] >= 0.9 * gq["recall"])
    out["verdict_W"] = dict(W1=w1["ci95"][1] < 0 and w1["mean"] <= -0.25, W2=w2["ci95"][1] < 0, W3=w3["ci95"][1] < 0, guards=guards)
    # V1(검토 B, 사전 등록 추가): 두 프레임 − 한 프레임(같은 W 모델·같은 행) 속도 오차, 둘 다 짝지어진 같은 (표본, 캠, 상자)·GT 이동 물체
    p1f = ROOT / a.run_W / "gen_eval_W1F.jsonl"
    if p1f.exists():
        rows_1f = [json.loads(l) for l in open(DATA / "eval_W1F.jsonl")]
        if a.limit_rows:
            rows_1f = rows_1f[:a.limit_rows]
        rec1, st1 = match_rows(rows_1f, load_gen(p1f), ibt, W.parse_answer)
        m1 = motion_table(rec1, ibt, labels)
        i1 = {k: n for n, k in enumerate(m1["keys"])}; i2 = {k: n for n, k in enumerate(mt["keys"])}
        both = [k for k in i2 if k in i1 and mt["gspd"][i2[k]] >= MOV_GT]
        dv = np.array([mt["verr"][i2[k]] - m1["verr"][i1[k]] for k in both])
        df = np.array([mt["fde"]["rollout"][i2[k], 5] - m1["fde"]["rollout"][i1[k], 5] for k in both])
        bb = boot_idx(np.array([mt["scenes"][i2[k]] for k in both]), N_BOOT)
        out["V1_two_vs_one_frame"] = dict(format_1F=st1, n_both=len(both), d_verr=paired(dv, bb), d_fde3=paired(df, bb),
                                          verr_median_2F=float(np.median([mt["verr"][i2[k]] for k in both])),
                                          verr_median_1F=float(np.median([m1["verr"][i1[k]] for k in both])))
        out["verdict_W"]["V1"] = out["V1_two_vs_one_frame"]["d_verr"]["ci95"][1] < 0
    else:
        out["verdict_W"]["V1"] = None
    out["verdict_W"]["PASS"] = bool(out["verdict_W"]["W1"] and out["verdict_W"]["W2"] and out["verdict_W"]["W3"] and all(guards.values()))
    # 결합 준비(C): σ(t) ≤ s*(p=0.5) σ_T(t), t = 1/2/3 s (이동)
    st = json.load(open(ROOT / a.stats))
    sig_T = [float(st["pos_error"][f"mov_t{k}"]["sigma_axis"]) for k in range(4)]
    C = dict(sigma_T_mov=sig_T, sigma_new_mov=res["sigma_axis"]["mov"], precision=g["precision"])
    if (ROOT / a.sweep_verdict).exists():
        sv = json.load(open(ROOT / a.sweep_verdict))["sweep"]
        for pk in ("p0.5", "p1.0"):
            s_star = sv[pk]["s_star"]
            C[f"s_star_{pk}"] = s_star
            C[f"ready_{pk}"] = (s_star is not None and s_star > 0 and
                                all(res["sigma_axis"]["mov"][f"t{t}"] is not None and res["sigma_axis"]["mov"][f"t{t}"] <= s_star * sig_T[t]
                                    for t in (1, 2, 3)))
    else:
        C["note"] = "문턱 쓸기 판정(verdict.json) 없음"
    out["coupling_ready"] = C
    if not a.only_W:
        out.update(eval_WA(a, ibt, labels, rows_W, mt))
    json.dump(out, open(ROOT / a.out if not a.limit_rows else str(ROOT / a.out) + ".smoke.json", "w"), indent=1, ensure_ascii=False,
              default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    print(json.dumps({k: out[k] for k in out if k.startswith("verdict") or k == "coupling_ready"}, ensure_ascii=False, indent=1,
                     default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))


def eval_WA(a, ibt, labels, rows_W, mtW):
    out = {}
    lim = a.limit_rows
    rows_g = [json.loads(l) for l in open(DATA / "eval_WA_gt.jsonl")]; rows_d = [json.loads(l) for l in open(DATA / "eval_WA_drop.jsonl")]
    if lim:
        rows_g, rows_d = rows_g[:lim], rows_d[:lim]
    recG, stG = match_rows(rows_g, load_gen(ROOT / a.run_WA / "gen_eval_WA_gt.jsonl"), ibt, W.parse_answer)
    recD, stD = match_rows(rows_d, load_gen(ROOT / a.run_WA / "gen_eval_WA_drop.jsonl"), ibt, W.parse_answer)
    out["format_WA_gt"] = stG; out["format_WA_drop"] = stD
    # 검토 A M2 진단(보고): 3 s 완전 GT 물체에서 a(na) 를 쓴 비율 — 갈래별
    out["aw_na_rate_report_only"] = {nm: m_["n_awna"] / max(1, m_["n"]) for nm, m_ in (("W", mtW),) }
    mG = motion_table(recG, ibt, labels); mD = motion_table(recD, ibt, labels)
    out["aw_na_rate_report_only"].update(WA_gt=mG["n_awna"] / max(1, mG["n"]), WA_drop=mD["n_awna"] / max(1, mD["n"]))
    iG = {k: n for n, k in enumerate(mG["keys"])}; iD = {k: n for n, k in enumerate(mD["keys"])}; iW = {k: n for n, k in enumerate(mtW["keys"])}
    both = [k for k in iG if k in iD]
    cache = {}
    gap = np.array([gap_min3(ibt[k[0]], k[2], cache) if True else None for k in both], dtype=object)
    cls = np.array([mG["cls"][iG[k]] for k in both])
    ok = np.array([g is not None for g in gap])
    gapf = np.array([g if g is not None else np.inf for g in gap], float)
    inter = ok & (gapf <= 3.0) & ~np.isin(cls, ["barrier", "traffic_cone"])
    far = ok & (gapf > 10.0)
    gain = np.array([mD["fde"]["rollout"][iD[k], 5] - mG["fde"]["rollout"][iG[k], 5] for k in both])
    sc = np.array([mG["scenes"][iG[k]] for k in both])
    A = {}
    gsp = np.array([mG["gspd"][iG[k]] for k in both])
    A["n_both_matched"] = len(both); A["n_matched_gt"] = mG["n"]; A["n_matched_drop"] = mD["n"]
    for nm, m in (("interacting", inter), ("interacting_moving", inter & (gsp >= MOV_GT)), ("far", far), ("all", np.ones(len(both), bool))):
        A[f"gain3s_{nm}"] = paired(gain[m], boot_idx(sc[m], N_BOOT)) if m.any() else None
    # A3: 조건 없음(WA_drop) vs W — 같은 (표본, 캠, 상자)가 둘 다 짝지어진 이동 물체
    bw = [k for k in iD if k in iW and mD["gspd"][iD[k]] >= MOV_GT]
    d3 = np.array([mD["fde"]["rollout"][iD[k], 5] - mtW["fde"]["rollout"][iW[k], 5] for k in bw])
    A["drop_minus_W_3s_moving"] = paired(d3, boot_idx(np.array([mD["scenes"][iD[k]] for k in bw]), N_BOOT)) if len(bw) else None
    out["WA_motion"] = A
    ga, gf, dw = A["gain3s_interacting"], A["gain3s_far"], A["drop_minus_W_3s_moving"]
    out["verdict_WA"] = dict(A1=bool(ga and ga["ci95"][0] > 0), A2=bool(gf and -0.2 <= gf["ci95"][0] and gf["ci95"][1] <= 0.2),   # 검토 B: 동등성 구간(검정력 없으면 통과하지 않게)
                             A3=bool(dw and dw["mean"] <= 0.10))
    out["verdict_WA"]["PASS"] = all(out["verdict_WA"].values())
    # 탐침(정확도 아님, 보고만)
    rows_p = [json.loads(l) for l in open(DATA / "eval_WA_probe.jsonl")]
    pth = ROOT / a.run_WA / "gen_eval_WA_probe.jsonl"
    if pth.exists() and not lim:
        recP, stP = match_rows(rows_p, load_gen(pth, key_probe=True), ibt, W.parse_answer, key_probe=True)
        pr = defaultdict(dict)
        for r in recP:
            if r["v"] is None:
                continue
            aa = r["a"] if r["a"] is not None else 0.0; ww = r["w"] if r["w"] is not None else 0.0
            p3 = r["t_xy"] + W.rollout(r["v"][None], np.array([aa]), np.array([ww]))[0, 5]
            pr[(r["token"], r["cam"], r["box"])][r["probe"]] = p3
        full = {k: v for k, v in pr.items() if len(v) == 3}
        inv, fol, fol_n, lead = [], 0, 0, []
        for (tk, cam, j), v in full.items():
            info = ibt[tk]; b = np.asarray(info["gt_boxes"])[j]; vg = np.asarray(info["gt_velocity"], float)[j]
            gp = gap_min3(info, j, cache)
            dd = float(np.linalg.norm(v["stop"] - v["accelerate"]))
            if gp is not None and gp > 10:
                inv.append(dd)
            if -15 <= b[1] < 0 and abs(b[0]) < 2 and np.isfinite(vg).all() and vg[1] > 0.5:
                fol_n += 1; fol += int(v["stop"][1] < v["keep"][1])
            if 0 < b[1] <= 30 and abs(b[0]) < 2:
                lead.append(dd)
        out["WA_probe_report_only"] = dict(format=stP, n_objs_all3=len(full), far_median_disp_stop_vs_acc=float(np.median(inv)) if inv else None,
                                            followers_n=fol_n, followers_frac_stop_lt_keep=fol / fol_n if fol_n else None,
                                            leaders_median_disp_stop_vs_acc=float(np.median(lead)) if lead else None)
    return out


if __name__ == "__main__":
    main()

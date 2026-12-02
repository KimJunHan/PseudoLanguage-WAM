# 수정(2026-11-26): tools/teacher2b_geom/confirm_rescore.py 의 사본 — v2 시험판 교사 생성·v2 파서 + 기제 점검(mech) 단계. 판정 규칙은 원본(§2.4)과 같음.
# 수정(2026-11-26): 사용자 지시 "기존 2B 교사로 3D 기하 개선 방안 모색" — 새 파일. 관문 C: 2B PCG 확인 신호로 저점수 학생 상자 재점수화(CPU, 공식 devkit 평가, train 부분집합).
"""docs/teacher2b_geometry_options_20261126.md §2 관문 C (사전 등록 규칙 그대로).
단계  select : H1(E 의 짝수 번째 장면)에서 기준 + 후보 6 개 평가 → 규칙으로 1 개 선택
      confirm: H2(홀수 번째 장면)에서 기준·선택 후보·선택 후보의 대조 교사 평가 → 판정
사용  CUDA_VISIBLE_DEVICES="" python tools/teacher2b_geom/confirm_rescore.py {select|confirm} --out results/teacher2b_geom_20261126/gateC
"""
import argparse
import copy
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]  # 수정: 사본 위치가 한 단계 깊음
os.chdir(ROOT)
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot")); sys.path.insert(0, str(ROOT / "tools/vla_teacher"))
import pcg_common as P  # noqa: E402
sys.path.insert(0, str(ROOT / "tools/teacher2b_geom/pcgv2"))
from eval_pcg_v2 import control_maps, load_rows, teacher_from_pcg  # noqa: E402  # 수정(2026-11-26): v2 형식 파서

RUN = "results/nusc_trainsub/calib_s2_base"
GEN = os.environ.get("PCGV2_GEN", "results/teacher2b_geom_20261126/pcgv2/q2b_v2/gen_eval.jsonl")   # 수정: v2 시험판 생성(환경 변수는 도구 시험 전용)
EROWS = "results/teacher2b_geom_20261126/pcgv2/data/eval_trainsubB.jsonl"   # 수정: v2 평가 행(K·외부행렬은 v1 과 같음 — 점검 완료)
ALPHAS = (0.1, 0.2, 0.4)
MODES = ("same", "any")
S_LO, S_HI, R_CONF = 0.05, 0.3, 2.0
N_SEEDS = 10   # 수정(2026-11-26, 검토 C2): 층화 무작위 대조 시드 수(경험적 영분포)
_G = {}


def _cands(r, info):
    """후보 = 점수 ∈ [0.05, 0.3) ∧ 같은 클래스 점수 ≥ 0.3 상자가 2 m 안에 없음. 반환 list of dict(j, c, s, rng, tp).
    tp(보고·오라클용) = 같은 클래스 valid GT(50 m 안)가 2 m 안에 있고 그 GT 가 점수 ≥ 0.3 같은 클래스 상자와 2 m 탐욕 짝이 아님(관문 B1 정답과 같음)."""
    from eval_pcg import greedy
    p = r["img_bbox"]
    s = p["scores_3d"].numpy().astype(np.float64); lab = p["labels_3d"].numpy(); b = p["boxes_3d"].numpy().astype(np.float64)
    gb = info["gt_boxes"]; gn = info["gt_names"]
    gi = np.where(info["valid_flag"] & np.isin(gn, P.CLASSES) & (np.linalg.norm(gb[:, :2], axis=1) <= 50))[0]
    hi = np.where(s >= S_HI)[0]
    matched = set()
    for c in (np.unique(gn[gi]) if len(gi) else []):
        g = gi[gn[gi] == c]; q = hi[lab[hi] == P.CLASSES.index(c)]
        if len(q):
            d = np.linalg.norm(gb[g, None, :2] - b[None, q, :2], axis=2)
            matched |= {int(g[x]) for x, _ in greedy(d, 2.0)}
    out = []
    for j in np.where((s >= S_LO) & (s < S_HI))[0]:
        c = int(lab[j])
        if not (0 <= c < 10):
            continue
        sh = hi[lab[hi] == c]
        if len(sh) and (np.linalg.norm(b[sh, :2] - b[j, :2], axis=1) <= R_CONF).any():
            continue
        free = [k for k in gi if gn[k] == P.CLASSES[c] and int(k) not in matched]
        tp = bool(len(free) and (np.linalg.norm(gb[free, :2] - b[j, :2], axis=1) <= R_CONF).any())
        out.append(dict(j=int(j), c=c, s=float(s[j]), rng=float(np.hypot(b[j, 0], b[j, 1])), tp=tp))
    return out


def _stratum(x):
    sb = 0 if x["s"] < 0.1 else (1 if x["s"] < 0.2 else 2)
    rb = 0 if x["rng"] < 20 else (1 if x["rng"] < 35 else 2)
    return (x["c"], sb, rb)


def rescore(res_items, infos_items, teacher, alpha, mode, tok_map=None, strata_counts=None, seed=0):
    """사전 등록 규칙. mode: 'same'/'any'(교사 확인), 'oracle'(tp 인 후보, 보고만), 'all'(후보 전부, 보고만),
    'strat_random'(strata_counts[token][(클래스, 점수 구간, 거리 구간)] 개수만큼 같은 칸 후보에서 무작위, 모자라면 같은 클래스·거리의 이웃 점수 구간에서 채움).
    tok_map: 대조(ㄱ) — 교사 답을 가져올 다른 장면 표본. 반환 (새 결과, 통계, 표본별 올린 상자 칸 개수)."""
    rng = np.random.default_rng(seed)
    out, n_up, n_cand, n_tp_up, short, n_dup = [], 0, 0, 0, 0, 0
    counts = {}
    for r, info in zip(res_items, infos_items):
        p = r["img_bbox"]
        s = p["scores_3d"].numpy().astype(np.float64); new = s.copy(); b = p["boxes_3d"].numpy()
        C = _cands(r, info); n_cand += len(C)
        up = []
        if mode in ("same", "any"):
            tcls, txyz = teacher[tok_map[info["token"]] if tok_map else info["token"]]
            for x in C:
                if not len(tcls):
                    break
                ok = np.ones(len(tcls), bool) if mode == "any" else (tcls == P.CLASSES[x["c"]])
                if ok.any() and (np.linalg.norm(txyz[ok, :2] - b[x["j"], :2], axis=1) <= R_CONF).any():
                    up.append(x)
        elif mode == "oracle":
            up = [x for x in C if x["tp"]]
        elif mode == "all":
            up = list(C)
        elif mode == "strat_random":
            want = dict(strata_counts.get(info["token"], {}))
            pool = {}
            for x in C:
                pool.setdefault(_stratum(x), []).append(x)
            for k in pool:
                rng.shuffle(pool[k])
            for k, n in sorted(want.items()):
                c, sb, rb = k
                for kk in [k] + [(c, t, rb) for t in sorted({0, 1, 2} - {sb}, key=lambda t: abs(t - sb))]:
                    while n and pool.get(kk):
                        up.append(pool[kk].pop()); n -= 1
                        if kk != k:
                            short += 1
                short += n * 1000 if n else 0     # 아예 못 채운 것(1000 배로 표시해 따로 셈)
        else:
            raise ValueError(mode)
        # 수정(검토 A6): 올린 상자끼리 같은 클래스·2 m 안(중복 오탐 후보) 수 보고
        for u_ in range(len(up)):
            for v_ in range(u_):
                if up[u_]["c"] == up[v_]["c"] and np.linalg.norm(b[up[u_]["j"], :2] - b[up[v_]["j"], :2]) <= R_CONF:
                    n_dup += 1; break
        cc = {}
        for x in up:
            new[x["j"]] = x["s"] + alpha * (1 - x["s"]); n_up += 1; n_tp_up += int(x["tp"])
            cc[_stratum(x)] = cc.get(_stratum(x), 0) + 1
        counts[info["token"]] = cc
        q = dict(p); q["scores_3d"] = torch.from_numpy(new.astype(np.float32))
        out.append(dict(r, img_bbox=q))
    st = dict(n_candidates=n_cand, n_raised=n_up, raised_tp_rate=n_tp_up / max(n_up, 1),
              cand_tp_rate=None, raised_dup_within2m=n_dup, strat_filled_from_neighbor=short % 1000, strat_unfilled=short // 1000)
    return out, st, counts


def evaluate(ds_full, res_items, idx, scene_names, out_dir):
    """검출(mAP·NDS) + 추적(AMOTA, 문턱 0.2·재연결 기본) — 데이터셋 평가와 같은 함수, 분할 'train' = 반쪽 장면."""
    import collections
    import collections.abc
    for _n in ("Iterable", "Mapping", "Sequence", "Callable"):
        if not hasattr(collections, _n):
            setattr(collections, _n, getattr(collections.abc, _n))
    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.evaluate import DetectionEval
    from tools.nusc_trainsub_eval import train_subset_split
    from tools.select_track_postproc import _cache_nuscenes
    from projects.mmdet3d_plugin.models.loader.nuscenes.track_relink import relink_track_ids  # 수정: 플러그인과 같은 모듈 경로(이중 등록 방지)
    _cache_nuscenes()
    os.makedirs(out_dir, exist_ok=True)
    ds = copy.copy(ds_full); ds.data_infos = [ds_full.data_infos[i] for i in idx]
    t0 = time.time()
    with train_subset_split(scene_names):
        rp = os.path.join(out_dir, "det.json"); ds._to_nusc_submission(res_items, rp)
        ms = DetectionEval(_G["nusc"], config=config_factory("detection_cvpr_2019"), result_path=rp, eval_set="train",
                           output_dir=out_dir, verbose=False).main(render_curves=False, plot_examples=0)
        tp = os.path.join(out_dir, "track.json"); ds.format_tracking_results(res_items, tp, thresh=0.2)
        sub = json.load(open(tp)); stat = relink_track_ids(sub["results"], ds.data_infos); json.dump(sub, open(tp, "w"))
        tr = ds._evaluate_single_tracking(tp, os.path.join(out_dir, "trk"))
    for f in (rp, tp):
        os.remove(f)
    te = ms["tp_errors"]
    return dict(mAP=float(ms["mean_ap"]), NDS=float(ms["nd_score"]), AMOTA=float(tr["tracking/amota"]), AMOTP=float(tr["tracking/amotp"]),
                IDS=float(tr.get("tracking/ids", np.nan)), recall=float(tr.get("tracking/recall", np.nan)),
                mATE=float(te["trans_err"]), mAVE=float(te["vel_err"]), mAOE=float(te["orient_err"]),
                relink=stat, seconds=round(time.time() - t0, 1))


def job(args):
    name, half, alpha, mode, control, seed = args
    idx, names = _G["halves"][half]
    res = [_G["res"][i] for i in idx]; inf = [_G["ds"].data_infos[i] for i in idx]
    st = {}
    if alpha is not None:
        if control == "strat_random":     # 수정(2026-11-26, 검토 C1): 같은 표본·같은 (클래스, 점수, 거리) 칸 개수만큼 무작위
            _, _, cnt = rescore(res, inf, _G["teacher"], alpha, mode)
            res, st, _ = rescore(res, inf, _G["teacher"], alpha, "strat_random", strata_counts=cnt, seed=seed)
        else:
            res, st, _ = rescore(res, inf, _G["teacher"], alpha, mode, _G["ctrl"] if control == "other_scene" else None)
    m = evaluate(_G["ds"], res, idx, names, os.path.join(_G["out"], "work", f"{half}_{name}"))
    m.update(st, name=name, half=half, alpha=alpha, mode=mode, control=control, seed=seed)
    print("[결과]", json.dumps(m, ensure_ascii=False), flush=True)
    return m


def setup(out):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from tools.nusc_trainsub_eval import load_run
    from nuscenes.nuscenes import NuScenes
    m, cfg, ds, res, names = load_run(RUN)
    assert ds.eval_split == "train"
    em = cfg.evaluation.eval_mode     # 수정(검토 A7): 평가 설정이 코드의 고정값(문턱 0.2·재연결 켬)과 같은지
    if not (float(em.get("tracking_threshold", 0.2)) == 0.2 and em.get("tracking_relink") is True):
        raise RuntimeError(f"평가 설정 불일치 {em}")
    tm = json.load(open(ROOT / os.environ.get("PCGV2_META", "results/teacher2b_geom_20261126/pcgv2/q2b_v2/train_meta.json")))   # 수정: 환경 변수는 도구 시험 전용
    print("[교사 학습 정보]", {k: tm[k] for k in list(tm)[:12]})
    rows_e = load_rows(ROOT / EROWS)
    etoks = list(dict.fromkeys(r["token"] for r in rows_e))
    pos = {inf["token"]: k for k, inf in enumerate(ds.data_infos)}
    eidx = [pos[t] for t in etoks]
    if eidx != sorted(eidx):
        raise RuntimeError("E 순서가 부분집합 순서와 다르다")
    teacher, st = teacher_from_pcg(rows_e, load_rows(ROOT / GEN))
    infos_e = [ds.data_infos[i] for i in eidx]
    ctrl = control_maps(infos_e)[0]
    scenes = list(dict.fromkeys(ds.data_infos[i]["scene_token"] for i in eidx))
    if len(scenes) != 95:
        raise RuntimeError(f"E 장면 {len(scenes)} != 95")
    import json as _j
    sc_name = {s["token"]: s["name"] for s in _j.load(open(os.path.join("data/nuscenes", ds.metadata["version"], "scene.json")))}
    halves = {}
    for h, par in (("H1", 0), ("H2", 1)):
        hs = set(scenes[par::2])
        idx = [i for i in eidx if ds.data_infos[i]["scene_token"] in hs]
        halves[h] = (idx, [sc_name[s] for s in scenes[par::2]])
    nusc = NuScenes(version=ds.metadata["version"], dataroot=ds.data_root, verbose=False)
    # 수정(검토 A8): fork 전에 TrackingEval 의 NuScenes 를 같은 객체로 캐시(워커마다 다시 읽지 않음)
    import collections
    import collections.abc
    for _n in ("Iterable", "Mapping", "Sequence", "Callable"):   # dataset._evaluate_single_tracking 과 같은 이름 복원(motmetrics 1.1.3)
        if not hasattr(collections, _n):
            setattr(collections, _n, getattr(collections.abc, _n))
    import nuscenes.eval.tracking.evaluate as TE
    TE._hipad_cached = True
    TE.NuScenes = lambda version, verbose=False, dataroot=None, _n=nusc: _n
    # 수정(검토 A7): E 장면 ⊂ train.B, 교사 학습 장면(train.A) 과 겹침 0 단언
    from sft_common import load_fold_split
    fd, _ = load_fold_split()
    trB = set(fd["train"]["B"]["scenes"]); trA = set(fd["train"]["A"]["scenes"])
    if not set(scenes) <= trB or set(scenes) & trA:
        raise RuntimeError("E 장면이 train.B 밖이거나 train.A 와 겹침")
    trn = {json.loads(l)["token"] for l in open(ROOT / "results/teacher2b_geom_20261126/pcgv2/data/train_foldA.jsonl")}
    if trn & set(etoks):
        raise RuntimeError("교사 학습 표본과 E 겹침")
    _G.update(ds=ds, res=res, teacher=teacher, ctrl=ctrl, halves=halves, nusc=nusc, out=out)
    return dict(checkpoint=m["checkpoint"], teacher_gen=GEN, teacher_stats=st,
                halves={h: dict(n_samples=len(v[0]), n_scenes=len(v[1])) for h, v in halves.items()})


def run(jobs, workers):
    with mp.get_context("fork").Pool(min(workers, len(jobs))) as pool:
        return pool.map(job, jobs, chunksize=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "confirm", "smoke", "mech"])
    ap.add_argument("--out", default="results/teacher2b_geom_20261126/pcgv2/gateC_v2")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    info = setup(a.out)
    MECH_MIN = 0.60   # 수정(2026-11-26): 기제 점검 — 올린 상자 참 비율(관문 C v1 에서 mAP 중립에 필요한 어림값, 측정 전 고정)
    if a.cmd == "mech":
        idx, _ = _G["halves"]["H1"]
        R = [_G["res"][i] for i in idx]; I = [_G["ds"].data_infos[i] for i in idx]
        MECH_NMIN = 1000   # 수정(검토 D): 올린 상자가 이보다 적으면 그 방식은 판단 불가(불통과로 취급)
        m = {}
        for md in MODES:
            _, st, cnt = rescore(R, I, _G["teacher"], 0.2, md)
            rnd = [rescore(R, I, _G["teacher"], 0.2, "strat_random", strata_counts=cnt, seed=s)[1]["raised_tp_rate"] for s in range(N_SEEDS)]
            m[md] = dict(st, strat_random_tp_mean=float(np.mean(rnd)), strat_random_tp_max=float(np.max(rnd)),
                         tp_minus_random=st["raised_tp_rate"] - float(np.mean(rnd)), enough=st["n_raised"] >= MECH_NMIN)
        m["modes_pass"] = [md for md in MODES if m[md]["enough"] and m[md]["raised_tp_rate"] >= MECH_MIN]
        m["PASS"] = bool(m["modes_pass"])
        m["rule"] = f"H1 에서 올린 상자 ≥ {MECH_NMIN} 개이고 참 비율 ≥ {MECH_MIN} 인 방식이 하나 이상(층화 무작위 {N_SEEDS} 시드 값은 보고)"
        json.dump(dict(info, **m), open(os.path.join(a.out, "mech_H1.json"), "w"), indent=1, ensure_ascii=False)
        print(json.dumps(m, ensure_ascii=False)); return
    if a.cmd == "smoke":   # 도구 시험: 재점수 통계만(평가 없음)
        idx, _ = _G["halves"]["H1"]
        R = [_G["res"][i] for i in idx]; I = [_G["ds"].data_infos[i] for i in idx]
        for md in MODES + ("oracle", "all"):
            print(md, rescore(R, I, _G["teacher"], 0.2, md)[1])
        print("other_scene", rescore(R, I, _G["teacher"], 0.2, "same", _G["ctrl"])[1])
        _, _, cnt = rescore(R, I, _G["teacher"], 0.2, "same")
        print("strat_random", rescore(R, I, _G["teacher"], 0.2, "strat_random", strata_counts=cnt, seed=0)[1], info)
        return
    TOL = -0.002   # 수정(2026-11-26, 검토): train 검출 지표 포화(.81) — '해치지 않음' 허용 오차
    if a.cmd == "select":
        jobs = [("base", "H1", None, None, None, 0)] + [(f"a{al}_{md}", "H1", al, md, None, 0) for al in ALPHAS for md in MODES]
        jobs += [("oracle_a0.2", "H1", 0.2, "oracle", None, 0), ("all_a0.2", "H1", 0.2, "all", None, 0)]   # 보고만(천장·전부 올림)
        T = run(jobs, a.workers)
        b = [t for t in T if t["name"] == "base"][0]
        for t in T:
            t["dAMOTA"], t["dmAP"], t["dNDS"] = t["AMOTA"] - b["AMOTA"], t["mAP"] - b["mAP"], t["NDS"] - b["NDS"]
        orc = [t for t in T if t["name"] == "oracle_a0.2"][0]
        mech = json.load(open(os.path.join(a.out, "mech_H1.json")))   # 수정: 기제 점검을 통과한 방식만 선택 후보
        ok = [t for t in T if t["mode"] in mech["modes_pass"] and t["dmAP"] >= TOL and t["dNDS"] >= TOL]
        ok.sort(key=lambda t: (-round(t["dAMOTA"], 3), t["alpha"], 0 if t["mode"] == "same" else 1))
        sel = dict(info, table=T, chosen=(ok[0]["name"] if ok else None), oracle_dAMOTA=orc["dAMOTA"],
                   informative=bool(orc["dAMOTA"] >= 0.01),
                   rule="H1: ΔmAP≥−0.002 ∧ ΔNDS≥−0.002 인 후보 중 ΔAMOTA 최대(0.001 단위 동률이면 작은 α, 같은 클래스); 없으면 불통과. 오라클 ΔAMOTA < 0.01 이면 관문 판별력 없음")
        json.dump(sel, open(os.path.join(a.out, "select_H1.json"), "w"), indent=1, ensure_ascii=False)
        print("선택:", sel["chosen"], "오라클 ΔAMOTA", orc["dAMOTA"])
    else:
        sel = json.load(open(os.path.join(a.out, "select_H1.json")))
        if sel["chosen"] is None:
            raise SystemExit("H1 에서 고른 후보가 없다 — 관문 불통과(확인 단계 없음)")
        c = [t for t in sel["table"] if t["name"] == sel["chosen"]][0]
        jobs = [("base", "H2", None, None, None, 0), ("base_rep", "H2", None, None, None, 0),
                (c["name"], "H2", c["alpha"], c["mode"], None, 0),
                (c["name"] + "_ctrl_other_scene", "H2", c["alpha"], c["mode"], "other_scene", 0),
                ("oracle_a" + str(c["alpha"]), "H2", c["alpha"], "oracle", None, 0)]
        jobs += [(c["name"] + f"_ctrl_strat_s{k}", "H2", c["alpha"], c["mode"], "strat_random", k) for k in range(N_SEEDS)]
        T = run(jobs, a.workers)
        by = {t["name"]: t for t in T}
        b, r = by["base"], by[c["name"]]
        if by["base_rep"]["AMOTA"] != b["AMOTA"] or by["base_rep"]["mAP"] != b["mAP"]:
            raise RuntimeError("기준 평가 두 번이 다르다 — 평가 비결정성")
        nulls = [by[c["name"] + f"_ctrl_strat_s{k}"]["AMOTA"] - b["AMOTA"] for k in range(N_SEEDS)]
        d = dict(dAMOTA=r["AMOTA"] - b["AMOTA"], dmAP=r["mAP"] - b["mAP"], dNDS=r["NDS"] - b["NDS"],
                 dAMOTA_ctrl_other_scene=by[c["name"] + "_ctrl_other_scene"]["AMOTA"] - b["AMOTA"],
                 dAMOTA_ctrl_strat_seeds=nulls, dAMOTA_ctrl_strat_mean=float(np.mean(nulls)), dAMOTA_ctrl_strat_max=float(np.max(nulls)),
                 dAMOTA_oracle=by["oracle_a" + str(c["alpha"])]["AMOTA"] - b["AMOTA"], H1_dAMOTA=c["dAMOTA"])
        d["PASS"] = bool(d["dAMOTA"] >= 0.005 and d["dmAP"] >= TOL and d["dNDS"] >= TOL
                         and d["dAMOTA"] > d["dAMOTA_ctrl_strat_max"]
                         and d["dAMOTA"] - max(d["dAMOTA_ctrl_strat_mean"], d["dAMOTA_ctrl_other_scene"]) >= 0.005)
        json.dump(dict(info, chosen=c["name"], table=T, **d), open(os.path.join(a.out, "confirm_H2.json"), "w"), indent=1, ensure_ascii=False)
        print(json.dumps(d, ensure_ascii=False))


if __name__ == "__main__":
    main()

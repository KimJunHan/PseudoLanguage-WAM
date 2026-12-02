# 수정(2026-11-24): B2D 개방루프 횡·종 지표 + 횡 항 GRPO 사전 고정 합격 판정 — 새 파일. 설계 docs/b2d_grpo_lateral_20261124.md §5.
#   수정(2026-11-24): 검토 B — 판정에 끝점 비(지나침)·정지율·모델 무관 GT 경로 횡 지표(temp-2hz·spat-2m)를 더하고,
#     중심선 지표는 색인 교집합 판도 보고. GT 는 검토자와 같은 재구성(데이터셋 get_ego_temporal_trajs, split_group 순서 — val 유효 10,806 일치).
"""하위 명령 셋.

gt --config <test_cfg> --out <npz>
  test config 의 data.test(ann_file = data/infos/b2d_infos_val.pkl)를 Bench2DriveDataset 과 같은 순서(split_group 재배열)로 읽어
  get_ego_temporal_trajs(idx, 6, 5)(2 Hz, 6 시점)의 누적 GT (N,6,2)·완비 마스크 VAL (N,) 를 만든다(데이터셋 메서드를 그대로 호출).
metric <results.pkl> --gt <npz> --out <json>
  검사(실패 = 중단): len(results) = N, VAL = metric_results.fut_valid_flag 전 표본, 유효 표본마다 mean_t ‖plan_temp_2hz − GT‖ = plan_L2_3s(오차 < 1e-4).
  (a) 중심선 지표(11-24 분석식과 같음): random.seed(3) 4000 표본, 예측 지도 Center(라벨 3, 점수 > 0.3) 중 −3 < y < 3 m 의 |x| 최솟값이 가장 작은 선,
      그 값 ≤ 0.5 m, ‖plan_speed_5hz 끝‖ ≥ 3 m 인 표본에서 plan_spat_2m 색인 2(6 m)·5(12 m) 점과 그 선(선분당 10 점) 거리. 표본 색인·값도 저장.
  (b) GT 경로 횡 지표(모델 무관 기준): 유효 ∧ GT 호 길이 ≥ 1 m 인 전 표본, D = 경로 점들의 GT 경로(견고 반직선, b2d_reward_lateral.lateral_dists)
      까지 평균 거리 — plan_temp_2hz(평가 궤적)·plan_spat_2m(제어기 조향 경로) 각각 평균.
  (c) 끝점 비: 유효 ∧ ‖GT 끝‖ > 5 m, ‖plan_temp_2hz 끝‖ / ‖GT 끝‖ 의 중앙값·> 1.1 비율.
  (d) 정지율: 유효 ∧ GT 호 길이 > 5 m 인 표본 중 ‖plan_temp_2hz 끝‖ < 2 m 비율.
decide --new --sft --grpo <metric json> --new-plan --grpo-plan <plan_b2d.json> --out <json>
  사전 고정 합격(전부 만족 = pass):
    lat6_mean ≤ SFT, lat12_mean ≤ SFT                                (중심선)
    gtD_temp_mean ≤ SFT, gtD_spat_mean ≤ SFT                          (GT 경로)
    endratio_median ≤ SFT, endratio_gt1_1 ≤ SFT, stop_rate ≤ SFT + 0.01 (종방향)
    plan_L2_avg ≤ 현 GRPO, plan_obj_box_col_avg_pct ≤ 현 GRPO          (기존 개방루프 지표)
  보고만: 중심선 지표의 세 모델 색인 교집합 평균.
"""
import argparse
import gc
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N_SAMPLE, SEED = 4000, 3
SCORE_TH, CENTER_LABEL = 0.3, 3
Y_WIN, CENTER_TOL, MOVE_MIN = 3.0, 0.5, 3.0
IDX6, IDX12 = 2, 5
S_MOVE = 1.0            # GT 경로 횡 지표: 이동 프레임 문턱(보상의 정지 문턱과 같음)
END_MIN = 5.0           # 끝점 비: ‖GT 끝‖ > 5 m
STOP_GT, STOP_END = 5.0, 2.0   # 정지율: GT 호 길이 > 5 m 인데 계획 끝 변위 < 2 m (학습 G3 감시와 같은 정의)
STOP_TOL = 0.01         # 정지율 허용 + 1 %p
L2_TOL = 1e-4


def lat_to_line(p, line):
    t = np.linspace(0, 1, 10)[:, None]
    dense = np.concatenate([line[j] + (line[j + 1] - line[j]) * t for j in range(len(line) - 1)])
    return float(np.linalg.norm(dense - p, axis=1).min())


def frame_dists(b):
    """한 표본의 img_bbox → (d6, d12) 또는 None(제외)."""
    sc = np.asarray(b["scores"]); lb = np.asarray(b["labels"])
    C = [np.asarray(b["vectors"][k])[:, :2] for k in range(len(sc)) if sc[k] > SCORE_TH and lb[k] == CENTER_LABEL]
    if not C:
        return None
    best, bd = None, 9
    for c in C:
        m = (c[:, 1] > -Y_WIN) & (c[:, 1] < Y_WIN)
        if m.any():
            dd = np.abs(c[m, 0]).min()
            if dd < bd:
                bd, best = dd, c
    if best is None or bd > CENTER_TOL:
        return None
    sp = np.asarray(b["plan_spat_2m"]); tp = np.asarray(b["plan_speed_5hz"])
    if np.linalg.norm(tp[-1]) < MOVE_MIN:
        return None
    return lat_to_line(sp[IDX6], best), lat_to_line(sp[IDX12], best)


def metric_from_results(res):
    """(a) 중심선 지표. 포함 표본의 색인 목록과 값도 돌려준다."""
    random.seed(SEED)
    idx = random.sample(range(len(res)), N_SAMPLE)
    keep, rows = [], []
    for i in idx:
        d = frame_dists(res[i]["img_bbox"])
        if d is not None:
            keep.append(int(i)); rows.append(d)
    if not rows:
        raise SystemExit("포함 표본 0")
    a = np.asarray(rows)
    out = dict(n=len(a), n_total=len(res), n_sampled=N_SAMPLE, seed=SEED, idx=keep, d6=a[:, 0].tolist(), d12=a[:, 1].tolist())
    for j, nm in ((0, "lat6"), (1, "lat12")):
        out[f"{nm}_mean"] = float(a[:, j].mean())
        out[f"{nm}_p90"] = float(np.percentile(a[:, j], 90))
        out[f"{nm}_frac_gt_1m"] = float((a[:, j] > 1).mean())
    return out


def _arc(g):
    return float(np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], g]), axis=0), axis=1).sum())


def check_gt(res, GT, VAL):
    if len(res) != len(GT):
        raise SystemExit(f"results {len(res)} ≠ GT {len(GT)}")
    err = 0.0
    for i in range(len(res)):
        m = res[i]["metric_results"]
        if bool(m["fut_valid_flag"]) != bool(VAL[i]):
            raise SystemExit(f"표본 {i}: fut_valid_flag {m['fut_valid_flag']} ≠ GT 재구성 VAL {VAL[i]}")
        if VAL[i]:
            p = np.asarray(res[i]["img_bbox"]["plan_temp_2hz"], np.float64)
            e = abs(float(np.linalg.norm(p - GT[i], axis=1).mean()) - float(m["plan_L2_3s"]))
            err = max(err, e)
    if err > L2_TOL:
        raise SystemExit(f"GT 재구성 L2 재현 오차 {err} > {L2_TOL}")
    return err


def gt_metrics(res, GT, VAL):
    """(b)(c)(d)."""
    sys.path.insert(0, str(HERE / "grpo_lateral"))
    import b2d_reward_lateral as RL
    dt, ds, er, stop_n, stop_d = [], [], [], 0, 0
    for i in np.flatnonzero(VAL):
        b = res[i]["img_bbox"]; g = GT[i]
        pt = np.asarray(b["plan_temp_2hz"], np.float64)
        S = _arc(g)
        if S >= S_MOVE:
            dt.append(RL.lateral_dists(pt, g)[0].mean())
            ds.append(RL.lateral_dists(np.asarray(b["plan_spat_2m"], np.float64), g)[0].mean())
        ge = float(np.linalg.norm(g[-1]))
        if ge > END_MIN:
            er.append(float(np.linalg.norm(pt[-1])) / ge)
        if S > STOP_GT:
            stop_d += 1
            stop_n += int(float(np.linalg.norm(pt[-1])) < STOP_END)
    dt, ds, er = np.asarray(dt), np.asarray(ds), np.asarray(er)
    return dict(gtD_n=len(dt), gtD_temp_mean=float(dt.mean()), gtD_temp_p90=float(np.percentile(dt, 90)),
                gtD_spat_mean=float(ds.mean()), gtD_spat_p90=float(np.percentile(ds, 90)),
                endratio_n=len(er), endratio_median=float(np.median(er)), endratio_mean=float(er.mean()),
                endratio_gt1_1=float((er > 1.1).mean()), endratio_lt0_9=float((er < 0.9).mean()),
                stop_n=stop_d, stop_rate=float(stop_n / max(1, stop_d)))


def cmd_gt(a):
    import inspect
    import pickle
    from mmcv import Config
    import mmdet3d_plugin  # noqa: F401  (등록·경로)
    from mmdet3d_plugin.models.loader.bench2drive.dataset import Bench2DriveDataset as DS
    c = Config.fromfile(a.config)
    t = c.data.test
    sg = t.get("split_group", None)
    if sg is None:
        sg = inspect.signature(DS.__init__).parameters["split_group"].default
    with open(t.ann_file, "rb") as f:
        infos = pickle.load(f)          # 저장소 자체 info(외부 입력 아님)
    import types
    o = types.SimpleNamespace(data_infos=list(infos), split_group=int(sg))
    if o.split_group > 0:
        DS._split_data_infos(o)
    GT, VAL = [], []
    for i in range(len(o.data_infos)):
        tr, m = DS.get_ego_temporal_trajs(o, i, 6, 5)
        GT.append(np.asarray(tr, np.float64).cumsum(0)); VAL.append(bool((np.asarray(m) == 1).all()))
    GT, VAL = np.asarray(GT), np.asarray(VAL)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(a.out) + ".tmp.npz"
    np.savez(tmp, GT=GT, VAL=VAL, ann_file=str(t.ann_file), split_group=int(sg))
    Path(tmp).replace(a.out)
    print(f"GT {GT.shape}, 유효 {int(VAL.sum())}, ann {t.ann_file}, split_group {sg}")


def cmd_metric(a):
    sys.path.insert(0, str(HERE))
    from summarize_openloop_plan import load
    z = np.load(a.gt)
    GT, VAL = z["GT"], z["VAL"]
    res = load(a.results)
    err = check_gt(res, GT, VAL)
    out = metric_from_results(res)
    out.update(gt_metrics(res, GT, VAL))
    out["gt_l2_repro_max_err"] = err
    out["results"] = str(Path(a.results).resolve())
    del res; gc.collect()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(a.out) + ".tmp"); tmp.write_text(json.dumps(out, indent=1)); tmp.replace(a.out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("idx", "d6", "d12")}, ensure_ascii=False))


def _chk(new, ref, ref_name, tol=0.0):
    return dict(new=new, ref=ref, ref_name=ref_name, tol=tol, ok=bool(new <= ref + tol))


def cmd_decide(a):
    L = {k: json.loads(Path(p).read_text()) for k, p in (("new", a.new), ("sft", a.sft), ("grpo", a.grpo))}
    P = {k: json.loads(Path(p).read_text()) for k, p in (("new", a.new_plan), ("grpo", a.grpo_plan))}
    n, s = L["new"], L["sft"]
    checks = dict(
        lat6=_chk(n["lat6_mean"], s["lat6_mean"], "SFT"),
        lat12=_chk(n["lat12_mean"], s["lat12_mean"], "SFT"),
        gtD_temp=_chk(n["gtD_temp_mean"], s["gtD_temp_mean"], "SFT"),
        gtD_spat=_chk(n["gtD_spat_mean"], s["gtD_spat_mean"], "SFT"),
        endratio_median=_chk(n["endratio_median"], s["endratio_median"], "SFT"),
        endratio_gt1_1=_chk(n["endratio_gt1_1"], s["endratio_gt1_1"], "SFT"),
        stop_rate=_chk(n["stop_rate"], s["stop_rate"], "SFT", STOP_TOL),
        plan_L2_avg=_chk(P["new"]["plan_L2_avg"], P["grpo"]["plan_L2_avg"], "GRPO"),
        box_col_avg_pct=_chk(P["new"]["plan_obj_box_col_avg_pct"], P["grpo"]["plan_obj_box_col_avg_pct"], "GRPO"),
    )
    verdict = "pass" if all(c["ok"] for c in checks.values()) else "fail"
    inter = None
    if all("idx" in L[k] for k in L):
        maps = {k: dict(zip(L[k]["idx"], zip(L[k]["d6"], L[k]["d12"]))) for k in L}
        common = sorted(set.intersection(*[set(m) for m in maps.values()]))
        inter = dict(n=len(common), **{f"{k}_{nm}": float(np.mean([maps[k][i][j] for i in common])) if common else None
                                       for k in maps for j, nm in ((0, "lat6"), (1, "lat12"))})
    slim = {k: {kk: vv for kk, vv in v.items() if kk not in ("idx", "d6", "d12")} for k, v in L.items()}
    out = dict(verdict=verdict, checks=checks, centerline_intersection_report_only=inter, metrics=slim, plan=P,
               rule="사전 고정(B2D val — 이전 B2D 모델 결정에 쓴 같은 분할): 중심선 6·12 m 평균 ≤ SFT, GT 경로 D(temp·spat) ≤ SFT, "
                    "끝점 비 중앙값·>1.1 비율 ≤ SFT, 정지율 ≤ SFT + 1 %p, plan_L2_avg·plan_obj_box_col_avg_pct ≤ 현 GRPO")
    tmp = Path(str(a.out) + ".tmp"); tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1)); tmp.replace(a.out)
    for k, c in checks.items():
        print(f"{k}: 새 {c['new']:.4f} vs {c['ref_name']} {c['ref']:.4f}{' + %.2f' % c['tol'] if c['tol'] else ''} → {'통과' if c['ok'] else '미달'}")
    if inter:
        print(f"(보고) 중심선 교집합 n {inter['n']}: " + ", ".join(f"{k} {v:.4f}" for k, v in inter.items() if k != "n"))
    print(f"판정: {verdict}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gt"); g.add_argument("--config", required=True); g.add_argument("--out", required=True)
    m = sp.add_parser("metric"); m.add_argument("results"); m.add_argument("--gt", required=True); m.add_argument("--out", required=True)
    d = sp.add_parser("decide")
    for k in ("--new", "--sft", "--grpo", "--new-plan", "--grpo-plan", "--out"):
        d.add_argument(k, required=True)
    a = ap.parse_args()
    {"gt": cmd_gt, "metric": cmd_metric, "decide": cmd_decide}[a.cmd](a)


if __name__ == "__main__":
    main()

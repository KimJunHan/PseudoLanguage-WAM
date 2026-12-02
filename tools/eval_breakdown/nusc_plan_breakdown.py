# 수정(2026-12-01): 새 파일 — nuScenes 개방 루프 계획(L2·obj_box_col)을 날씨별·충돌 상대(동적/정적)별로 나눈다.
#   계산식은 tools/eval_nusc_planning.py(SparseDrive 공개 평가기 사본)와 같다: 표본별 6 시점 L2, 자차 박스(4.084×1.85, 0.5 m 전방 오프셋,
#   궤적 접선 yaw)와 미래 GT 박스 교차 = 충돌, GT 궤적도 충돌하는 시점 제외(obj_box_col), 미래 GT 불완전 표본 제외, 1s/2s/3s 누적 평균.
#   추가: 충돌 시점마다 교차한 GT 박스들의 속력(그 미래 프레임 info 의 gt_velocity, 같은 유효 마스크)으로
#     dynamic(교차 상자 중 하나라도 ≥ 0.5 m/s) / static(모두 < 0.5) / unknown(속도 NaN 만) 로 사건을 나눈다(사전 고정).
#     세 분할 충돌률의 합 = 전체 obj_box_col(같은 분모) — 합이 planning_nusc.json 과 같은지 확인(다르면 중단).
#   단계:
#     extract <모델> [...]   : results.pkl → plan_temp_2hz (N,6,2) npz (읽기 전용)
#     gt                       : 미래 박스 + 속력 + 클래스 캐시 (val 계획 표본 5,119)
#     run <모델> [...]        : 표본별 L2·충돌(상대 분류) → plan.json
import argparse, json, os, pickle, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT_ROOT, SPEED_TH, NUSC_WEATHERS, NUSC_MODELS, NUSC_TEST_CONFIG

TOK_F = os.path.join(OUT_ROOT, "nusc", "val_sample_weather.json")
GT_F = os.path.join(OUT_ROOT, "nusc", "plan_gt_cache.pkl")   # 이 도구가 만든 캐시(외부 입력 아님)
BOOT_PRED = {  # 11-17 부트스트랩 도구가 같은 results.pkl 에서 이미 꺼낸 것(src 일치 확인 후 재사용)
    "lang_final_s0": "results/nusc_bootstrap_20261117/preds/final_m0_sel.npz",
    "lang_final_s1": "results/nusc_bootstrap_20261117/preds/final_m1_sel.npz",
    "lang_final_s2": "results/nusc_bootstrap_20261117/preds/final_m2_sel.npz",
}


def pred_path(name):
    return os.path.join(OUT_ROOT, "nusc", name, "plan_pred.npz")


def cmd_extract(a):
    import functools, torch
    torch.set_num_threads(1)
    for name in a.models:
        ed = NUSC_MODELS[name]
        out = pred_path(name); os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out):
            print("[있음]", out); continue
        if name in BOOT_PRED:
            d = np.load(BOOT_PRED[name], allow_pickle=False)
            src = str(d["src"])
            if os.path.normpath(src) == os.path.normpath(os.path.join(ed, "results.pkl")):
                np.savez(out, pred=d["pred"], src=src, via=BOOT_PRED[name]); print("[재사용]", name, src); continue
            print(f"[불일치] {name}: {src} != {ed}/results.pkl → 다시 꺼냄")
        t0 = time.time()
        tl = torch.load
        torch.load = functools.partial(tl, map_location="cpu", weights_only=False)
        try:
            res = pickle.load(open(os.path.join(ed, "results.pkl"), "rb"))  # 저장소 자체 평가 산출물
        finally:
            torch.load = tl
        P = np.stack([np.asarray(torch.as_tensor(x.get("img_bbox", x)["plan_temp_2hz"], dtype=torch.float32)[:6, :2])
                      for x in res]).astype(np.float32)
        np.savez(out, pred=P, src=os.path.join(ed, "results.pkl"))
        del res
        print(f"[OK] {name} {P.shape} {time.time()-t0:.0f}s", flush=True)


def cmd_gt(a):
    import torch, importlib
    torch.set_num_threads(1)
    sys.path.insert(0, ROOT)
    importlib.import_module("mmdet3d_plugin")
    from mmcv import Config
    from mmdet.datasets import build_dataset
    from tools.eval_nusc_planning import single_coll
    cfg = Config.fromfile(NUSC_TEST_CONFIG)
    ds = build_dataset(cfg.data.test)
    old = pickle.load(open("results/nusc_bootstrap_20261117/gt_cache.pkl", "rb"))  # 11-17 도구 캐시(대조용)
    idx, gts, futs, spd, names, scenes, toks, gcs = [], [], [], [], [], [], [], []
    n_nan = 0
    for i, info in enumerate(ds.data_infos):
        m = np.asarray(info["gt_ego_fut_masks"], np.float32)
        if not (m == 1).all():
            continue
        gt = torch.as_tensor(np.asarray(info["gt_ego_fut_trajs"], np.float32)).cumsum(0)[:6, :2].clone()
        fut = ds._get_fut_boxes(i, info)
        assert len(fut) == 6
        # 같은 미래 프레임·같은 마스크로 속력·클래스
        sp_t, nm_t = [], []
        for k in range(1, 7):
            fi = ds.data_infos[i + k]
            assert fi["scene_token"] == info["scene_token"]
            mk = ds._gt_valid_mask(fi, len(fi["gt_boxes"]))
            v = np.asarray(fi["gt_velocity"], np.float64)[mk]
            s = np.hypot(v[:, 0], v[:, 1]) if len(v) else np.zeros(0)
            n_nan += int(np.isnan(s).sum())
            sp_t.append(s); nm_t.append(np.asarray(fi["gt_names"])[mk])
            assert len(s) == len(fut[k - 1])
        gc = single_coll(gt.clone(), fut).numpy()
        idx.append(i); gts.append(gt.numpy()); futs.append(fut); spd.append(sp_t); names.append(nm_t)
        scenes.append(info["scene_token"]); toks.append(info["token"]); gcs.append(gc)
    assert np.array_equal(np.array(idx), old["idx"]) and np.array_equal(np.stack(gcs), old["gcol"])
    for a_, b_ in zip(futs, old["fut"]):
        for x, y in zip(a_, b_):
            assert np.array_equal(x, y)
    G = dict(idx=np.array(idx), gt=np.stack(gts), fut=futs, speed=spd, names=names, scene=np.array(scenes),
             token=np.array(toks), gcol=np.stack(gcs), n_all=len(ds.data_infos), n_nan_speed=n_nan)
    pickle.dump(G, open(GT_F, "wb"))
    print(f"표본 {len(idx)}, 속력 NaN 상자 {n_nan} (11-17 캐시와 미래 박스·GT 충돌 동일)")


def coll_idx(traj, fut_boxes):
    """시점별 교차 GT 박스 인덱스 목록(eval_nusc_planning.check_collision 과 같은 기하)."""
    import torch
    from shapely.geometry import Polygon
    from tools.eval_nusc_planning import box3d_to_corners, get_yaw
    n = traj.shape[0]
    ego = traj.new_zeros((n, 7)); ego[:, :2] = traj
    ego[:, 3:6] = ego.new_tensor([4.084, 1.85, 1.56]); ego[:, 6] = get_yaw(traj)
    out = []
    for t in range(n):
        b = torch.as_tensor(fut_boxes[t], dtype=torch.float32)
        if b.shape[0] == 0:
            out.append([]); continue
        e = ego[t].clone()
        e[0] += 0.5 * torch.cos(e[6]); e[1] += 0.5 * torch.sin(e[6])
        ec = box3d_to_corners(e.unsqueeze(0))[0, [0, 3, 7, 4], :2]
        cs = box3d_to_corners(b)[:, [0, 3, 7, 4], :2]
        ep = Polygon([(p[0], p[1]) for p in ec])
        out.append([j for j, c in enumerate(cs) if ep.intersects(Polygon([(p[0], p[1]) for p in c]))])
    return out


def cum(v):
    c = [float(v[:, :j + 1].mean()) for j in range(6)]
    return {"1s": c[1], "2s": c[3], "3s": c[5], "avg": (c[1] + c[3] + c[5]) / 3}


def cmd_run(a):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, ROOT)
    G = pickle.load(open(GT_F, "rb"))
    W = json.load(open(TOK_F))
    wz = np.array([W[t]["weather"] for t in G["token"]])
    for name in a.models:
        outf = os.path.join(OUT_ROOT, "nusc", name, "plan.json")
        if os.path.exists(outf):
            print("[있음]", outf); continue
        t0 = time.time()
        P = np.load(pred_path(name))["pred"]
        assert P.shape[0] == G["n_all"]
        N = len(G["idx"])
        L = np.zeros((N, 6)); C = {k: np.zeros((N, 6)) for k in ("all", "dynamic", "static", "unknown")}
        cls_count = {"dynamic": {}, "static": {}, "unknown": {}}
        events = []
        for k, i in enumerate(G["idx"]):
            pred = torch.as_tensor(P[i]); gt = torch.as_tensor(G["gt"][k])
            L[k] = torch.sqrt(((pred - gt) ** 2).sum(-1)).numpy()
            ci = coll_idx(pred.clone(), G["fut"][k])
            for t in range(6):
                if not ci[t] or G["gcol"][k][t]:
                    continue
                s = G["speed"][k][t][ci[t]]
                grp = "dynamic" if np.nanmax(np.where(np.isnan(s), -1, s)) >= SPEED_TH else (
                    "unknown" if np.all(np.isnan(s)) else "static")
                C["all"][k, t] = 1; C[grp][k, t] = 1
                for nm in G["names"][k][t][ci[t]]:
                    cls_count[grp][str(nm)] = cls_count[grp].get(str(nm), 0) + 1
                events.append({"k": int(k), "t": int(t), "scene": str(G["scene"][k]), "group": grp,
                               "speeds": [None if np.isnan(x) else float(x) for x in s],
                               "names": [str(x) for x in G["names"][k][t][ci[t]]]})
        ed = NUSC_MODELS[name]
        ref = json.load(open(os.path.join(ed, "planning_nusc.json")))
        res = {"model": name, "src": str(np.load(pred_path(name))["src"]), "n_eval": N, "L2": cum(L),
               "obj_box_col_pct": {k: {h: 100 * v for h, v in cum(C[k]).items()} for k in C},
               "colliding_class_counts": cls_count, "events": events,
               "n_collision_samples": int((C["all"].sum(1) > 0).sum()),
               "n_collision_scenes": len({e["scene"] for e in events})}
        rl, rc = ref["L2"]["avg"], 100 * ref["obj_box_col"]["avg"]
        res["repro"] = {"L2_avg": res["L2"]["avg"], "ref_L2_avg": rl, "col_avg_pct": res["obj_box_col_pct"]["all"]["avg"], "ref_col_avg_pct": rc}
        if abs(res["L2"]["avg"] - rl) > 1e-4 or abs(res["obj_box_col_pct"]["all"]["avg"] - rc) > 1e-4:
            json.dump(res, open(outf + ".repro_fail.json", "w"), indent=1)
            raise SystemExit(f"[재현 실패] {name} {res['repro']}")
        s = sum(res["obj_box_col_pct"][g]["avg"] for g in ("dynamic", "static", "unknown"))
        assert abs(s - res["obj_box_col_pct"]["all"]["avg"]) < 1e-9
        res["weather"] = {}
        for w in NUSC_WEATHERS:
            m = wz == w
            res["weather"][w] = {"n_samples": int(m.sum()), "n_scenes": len(set(G["scene"][m])), "L2": cum(L[m]),
                                 "obj_box_col_pct": {k: {h: 100 * v for h, v in cum(C[k][m]).items()} for k in C},
                                 "n_collision_samples": int((C["all"][m].sum(1) > 0).sum())}
        json.dump(res, open(outf, "w"), indent=1)
        print(f"[OK] {name} L2 {res['L2']['avg']:.4f} (ref {rl:.4f}) col {res['obj_box_col_pct']['all']['avg']:.4f}% "
              f"(ref {rc:.4f}) dyn {res['obj_box_col_pct']['dynamic']['avg']:.4f} static {res['obj_box_col_pct']['static']['avg']:.4f} "
              f"unk {res['obj_box_col_pct']['unknown']['avg']:.4f} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract"); e.add_argument("models", nargs="+")
    sp.add_parser("gt")
    r = sp.add_parser("run"); r.add_argument("models", nargs="+")
    a = ap.parse_args()
    os.chdir(ROOT)
    {"extract": cmd_extract, "gt": cmd_gt, "run": cmd_run}[a.cmd](a)

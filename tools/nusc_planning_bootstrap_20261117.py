"""새 파일(2026-11-17): nuScenes val 계획 지표의 장면 단위 짝지은 부트스트랩.

계산식은 tools/eval_nusc_planning.py 와 같다(SparseDrive 공개 평가기 사본):
  표본별 시점 L2(6점, 0.5 s 간격), 표본별 시점 충돌(obj_box_col: 예측 충돌 & GT 비충돌), 미래 GT 불완전 표본 제외.
  집계 = 표본 평균 후 1s/2s/3s 누적 평균, avg = 세 값의 평균 → 표본별 점수 s_i = (mean(l[:2])+mean(l[:4])+mean(l[:6]))/3
  의 표본 평균과 정확히 같다(선형). 그래서 장면을 복원 추출해 표본 평균을 다시 내면 된다.
단계:
  extract <이름> <results.pkl> <out_dir>   : results.pkl 에서 plan_temp_2hz(N,6,2) 만 꺼내 npz 저장(읽기 전용)
  persample <config> <out_dir>               : GT·미래 박스로 모든 preds/*.npz 의 표본별 L2·충돌 계산 → persample/*.npz
  boot <out_dir> <spec.json>                 : 짝지은 장면 부트스트랩(시드 평균 표본 점수), 결과 json
기존 결과는 읽기만 한다.
"""
import argparse, glob, json, os, pickle, sys
import numpy as np


def cmd_extract(a):
    import functools, torch
    torch.set_num_threads(1)
    _tl = torch.load
    torch.load = functools.partial(_tl, map_location="cpu", weights_only=False)
    try:
        res = pickle.load(open(a.results, "rb"))
    finally:
        torch.load = _tl
    r0 = res[0].get("img_bbox", res[0])
    if "plan_temp_2hz" not in r0:
        print(f"[없음] {a.name}: plan_temp_2hz 없음, 키 {sorted(r0.keys())[:30]}")
        json.dump({"name": a.name, "missing": True, "keys": sorted(map(str, r0.keys()))},
                  open(os.path.join(a.out_dir, "preds", a.name + ".missing.json"), "w"))
        return
    P = np.stack([np.asarray(torch.as_tensor(x.get("img_bbox", x)["plan_temp_2hz"], dtype=torch.float32)[:6, :2])
                  for x in res]).astype(np.float32)
    os.makedirs(os.path.join(a.out_dir, "preds"), exist_ok=True)
    np.savez(os.path.join(a.out_dir, "preds", a.name + ".npz"), pred=P, src=a.results)
    print(f"[OK] {a.name} {P.shape}")


def cmd_persample(a):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, ".")
    from mmcv import Config
    import importlib; importlib.import_module("mmdet3d_plugin")
    from mmdet.datasets import build_dataset
    from tools.eval_nusc_planning import single_coll
    cfg = Config.fromfile(a.config)
    ds = build_dataset(cfg.data.test)
    gt_cache = os.path.join(a.out_dir, "gt_cache.pkl")
    if os.path.exists(gt_cache):
        G = pickle.load(open(gt_cache, "rb"))
    else:
        idx, gts, futs, scenes, gcs = [], [], [], [], []
        for i, info in enumerate(ds.data_infos):
            m = np.asarray(info["gt_ego_fut_masks"], np.float32)
            if not (m == 1).all():
                continue
            gt = torch.as_tensor(np.asarray(info["gt_ego_fut_trajs"], np.float32)).cumsum(0)[:6, :2].clone()
            fut = ds._get_fut_boxes(i, info)
            assert len(fut) == 6
            g2 = gt.clone()  # 평가기: x 반전 후 재반전 → 원래 좌표
            gc = single_coll(g2, fut).numpy()
            idx.append(i); gts.append(gt.numpy()); futs.append(fut); scenes.append(info["scene_token"]); gcs.append(gc)
        G = dict(idx=np.array(idx), gt=np.stack(gts), fut=futs, scene=np.array(scenes), gcol=np.stack(gcs), n_all=len(ds.data_infos))
        pickle.dump(G, open(gt_cache, "wb"))
    print(f"표본 {len(G['idx'])} / 전체 {G['n_all']}, 장면 {len(set(G['scene']))}")
    os.makedirs(os.path.join(a.out_dir, "persample"), exist_ok=True)
    for f in sorted(glob.glob(os.path.join(a.out_dir, "preds", "*.npz"))):
        name = os.path.basename(f)[:-4]
        outf = os.path.join(a.out_dir, "persample", name + ".npz")
        if os.path.exists(outf):
            continue
        P = np.load(f)["pred"]
        assert P.shape[0] == G["n_all"], (name, P.shape)
        L = np.zeros((len(G["idx"]), 6), np.float32); C = np.zeros((len(G["idx"]), 6), bool)
        for k, i in enumerate(G["idx"]):
            pred = torch.as_tensor(P[i]); gt = torch.as_tensor(G["gt"][k])
            L[k] = torch.sqrt(((pred - gt) ** 2).sum(-1)).numpy()   # x 부호 반전은 거리 불변
            pc = single_coll(pred.clone(), G["fut"][k]).numpy()
            C[k] = pc & ~G["gcol"][k]
        np.savez(outf, l2=L, col=C, scene=G["scene"])
        cum = lambda v: [float(v[:, :j + 1].mean()) for j in range(6)]
        cl, cc = cum(L), cum(C.astype(np.float64))
        print(f"[OK] {name}: L2 avg {(cl[1]+cl[3]+cl[5])/3:.4f} col avg {100*(cc[1]+cc[3]+cc[5])/3:.4f}%", flush=True)


def score(arr):
    """표본별 (N,6) → 표본별 1s/2s/3s/avg 누적 점수 (N,4)."""
    a = arr.astype(np.float64)
    s1, s2, s3 = a[:, :2].mean(1), a[:, :4].mean(1), a[:, :6].mean(1)
    return np.stack([s1, s2, s3, (s1 + s2 + s3) / 3], 1)


def load_group(out_dir, names):
    L, C, sc = [], [], None
    for n in names:
        d = np.load(os.path.join(out_dir, "persample", n + ".npz"))
        L.append(score(d["l2"])); C.append(score(d["col"]))
        sc = d["scene"] if sc is None else sc
        assert (sc == d["scene"]).all()
    return np.mean(L, 0), np.mean(C, 0), sc, [score_mean(x) for x in L], [score_mean(x) for x in C]


def score_mean(x):
    return [float(v) for v in x.mean(0)]


def cmd_boot(a):
    spec = json.load(open(a.spec))
    B = spec.get("B", 10000); rng0 = spec.get("seed", 20261117)
    out_all = {}
    for comp in spec["comparisons"]:
        LA, CA, sc, la_seeds, ca_seeds = load_group(a.out_dir, comp["A"])
        LB, CB, scb, lb_seeds, cb_seeds = load_group(a.out_dir, comp["B"])
        assert (sc == scb).all()
        uniq, inv = np.unique(sc, return_inverse=True)
        S = len(uniq)
        cnt = np.bincount(inv, minlength=S).astype(np.float64)
        dL = LA - LB; dC = CA - CB  # (N,4), A − B (음수 = A 가 더 낮음 = 좋음)
        sumL = np.stack([np.bincount(inv, weights=dL[:, j], minlength=S) for j in range(4)], 1)
        sumC = np.stack([np.bincount(inv, weights=dC[:, j], minlength=S) for j in range(4)], 1)
        rng = np.random.default_rng(rng0)
        W = rng.multinomial(S, np.full(S, 1.0 / S), size=B).astype(np.float64)  # (B,S) 장면별 뽑힌 횟수
        n_b = W @ cnt
        bootL = (W @ sumL) / n_b[:, None]; bootC = (W @ sumC) / n_b[:, None]
        r = {"A": comp["A"], "B": comp["B"], "desc": comp.get("desc", ""), "n_samples": int(len(sc)), "n_scenes": int(S), "B_boot": B,
             "unit": "장면(scene_token) 복원 추출, 표본 점수는 시드 평균", "diff": "A − B (음수 = A 가 낮음 = 좋음)"}
        for key, M_A, M_B, D, boot, sa, sb in (("L2_m", LA, LB, dL, bootL, la_seeds, lb_seeds), ("col_pct", CA, CB, dC, bootC, ca_seeds, cb_seeds)):
            mul = 100.0 if key == "col_pct" else 1.0
            r[key] = {}
            for j, h in enumerate(["1s", "2s", "3s", "avg"]):
                obs = float(D[:, j].mean()) * mul
                bj = boot[:, j] * mul
                lo, hi = np.percentile(bj, [2.5, 97.5])
                p_le0 = float((bj >= 0).mean())  # A 가 좋지 않을(차 ≥ 0) 비율
                p_ge0 = float((bj <= 0).mean())
                r[key][h] = {"A": float(M_A[:, j].mean()) * mul, "B": float(M_B[:, j].mean()) * mul, "diff": obs,
                             "ci95": [float(lo), float(hi)], "p_boot_two_sided": float(min(1.0, 2 * min(p_le0, p_ge0))),
                             "frac_boot_diff_ge0": p_le0}
            r[key]["A_seed_avg"] = [s[3] * mul for s in sa]; r[key]["B_seed_avg"] = [s[3] * mul for s in sb]
        out_all[comp["id"]] = r
        with open(os.path.join(a.out_dir, f"boot_{comp['id']}.json"), "w") as f:
            json.dump(r, f, indent=1, ensure_ascii=False)
        x, y = r["L2_m"]["avg"], r["col_pct"]["avg"]
        print(f"{comp['id']}: L2 avg {x['A']:.4f} vs {x['B']:.4f} 차 {x['diff']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] p {x['p_boot_two_sided']:.4f} | "
              f"충돌 avg {y['A']:.4f}% vs {y['B']:.4f}% 차 {y['diff']:+.4f} [{y['ci95'][0]:+.4f}, {y['ci95'][1]:+.4f}] p {y['p_boot_two_sided']:.4f}")
    json.dump(out_all, open(os.path.join(a.out_dir, "bootstrap_all.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract"); e.add_argument("name"); e.add_argument("results"); e.add_argument("out_dir")
    p = sp.add_parser("persample"); p.add_argument("config"); p.add_argument("out_dir")
    b = sp.add_parser("boot"); b.add_argument("out_dir"); b.add_argument("spec")
    a = ap.parse_args()
    {"extract": cmd_extract, "persample": cmd_persample, "boot": cmd_boot}[a.cmd](a)

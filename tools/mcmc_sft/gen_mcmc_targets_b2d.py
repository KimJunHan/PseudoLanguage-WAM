# 수정(2026-11-12): B2D MCMC SFT 준비(기동 전) — 새 파일. tools/mcmc_sft/gen_mcmc_targets.py(nuScenes v2.3, 무수정)의 B2D 판.
"""B2D MCMC SFT 정답 생성(CPU 전용) — B2D 2단계 train 덤프(tools/mcmc_sft/dump_plan_modes_b2d.py) 위의 명시적 밀도 + 정확한 MH.

nuScenes v2.3 설계(docs/mcmc_sft_plan_design.md)와 같은 규칙, 바뀐 것은 B2D 모델·평가기에서 오는 부분뿐:
  p(x | 장면) = Σ_j π_j N(x; μ_j, Σ_b)    μ_j = 덤프 modes(("temp","2hz") 묶음 48 모드 누적 궤적 = 평가가 고르는 후보),
                                          π = softmax(덤프 raw_logits = 모드 선택 기준 묶음(spat 2m) 분류 점수 — B2D 모델이 실제로 고르는 점수)
  Σ_b (대각, 시점·축별)                   train 덤프 완비 표본, 현재 속도 구간 b 안에서 r = GT − 최근접 모드(6 시점 평균 L2 최소)의 분산(ddof 0).
                                          속도 = 덤프 ego_status[0](B2D 모델 입력 자차 속도 = info ego_vel[0], 현재 값 — 미래 GT 아님).
                                          구간 경계 0.5, 3, 6, 9 m/s(nuScenes 와 같은 고정값, 잔차를 보기 전 결정).
  C = {x : 6 시점 평균 L2(x, GT) ≤ ε  그리고  B2D 평가기 충돌 규칙상 (x 충돌 & ~GT 충돌) 이 어느 시점에도 없음  그리고  GT 에 없는 5 cm 넘는 후진 없음}
      충돌 판정 = models/loader/evaluation/planning/metric_stp3.py PlanningMetric 의 함수 그대로(get_label 로 미래 물체 점유를 칠하고
      evaluate_single_coll 로 시점별 자차 박스 겹침; 평가기 obj_box_col 은 GT 가 충돌한 시점을 뺀다 = 같은 규칙).
      덤프에 저장된 평가기 입력(remap 뒤 박스·attr)으로 표본마다 점유를 한 번 만들고 모든 후보에 쓴다.
      후진: B2D 계획 좌표 = lidar(+y 전방; configs/b2d/v2_teacher/stage2/train.py 주석, 덤프 gt_traj 와 같은 좌표).
  초기 상태 = GT(GT ∈ C 매 표본 단언). 제안 = 부드러운 상관 가우시안(ℓ = 1 s, 0.5 s 간격 6 시점), m ~ U{0..5}, 대칭 → 정확한 MH.
  N = 10 단계, 표본당 체인 1 개, 최종 상태 x* = 정답. 군 randc = 같은 제안·단계, 수용 = 1[x' ∈ C] 만.
  미래 GT 불완전 표본(마스크 미완; 평가기도 제외) = GT 그대로.
학습 키: disp = 덤프 gt_disp(평가 경로 GT 변위) + diff(Δ), 바뀌지 않은 표본은 gt_disp 와 비트 동일.
  정답 파일에 gt_disp_2hz(원 GT 변위)를 함께 저장 → 학습 데이터셋(tools/b2d_mcmc_sft_register.py)이 표본마다 자기 GT 와 대조.
난수: np.random.default_rng([seed, arm_id, idx]) — 작업자 수·순서 무관 재현.
출력(--out): sigma.json, targets_<군>.npz(token, idx, valid, gt_ego_plan_sft_2hz, gt_disp_2hz, traj, n_accept, logp_gt, logp_star,
  l2_star, smoke), targets_gt.npz(정답 = GT, 형식 확인용), stats.json, meta.json
사용: PYTHONPATH=. OPENBLAS_CORETYPE=SkylakeX python tools/mcmc_sft/gen_mcmc_targets_b2d.py --dump <덤프> --out <폴더> [--workers 16]
      스모크: --limit N (출력 smoke 표시 → 학습 데이터셋이 거부), --allow_smoke_dump(스모크 덤프 입력 허용, 검증 전용)
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
sys.path.insert(0, _ROOT)
from dump_plan_modes_b2d import load_dump  # noqa: E402

ARMS = {"mcmc": 0, "randc": 1}
T = 6


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--n_steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--corr_len_s", type=float, default=1.0)
    ap.add_argument("--speed_bins", default="0.5,3,6,9")
    ap.add_argument("--no_reverse_m", type=float, default=0.05)
    ap.add_argument("--min_bin", type=int, default=100, help="속도 구간당 최소 완비 표본 수(미만이면 정지)")
    ap.add_argument("--limit", type=int, default=0, help=">0 이면 처음 N 표본만 체인(스모크; 출력 smoke 표시)")
    ap.add_argument("--allow_smoke_dump", action="store_true", help="검증 전용: 스모크 덤프·val 덤프 입력 허용(출력은 smoke 표시)")
    return ap.parse_args()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mean_l2(x, gt):
    return np.linalg.norm(np.asarray(x, np.float64) - np.asarray(gt, np.float64), axis=-1).mean(-1)


def log_density(x, mu, log_pi, inv_var, log_norm):
    d = np.asarray(x, np.float64)[None] - mu
    lj = log_pi - 0.5 * (d * d * inv_var[None]).sum((1, 2)) + log_norm
    mx = lj.max()
    return float(mx + np.log(np.exp(lj - mx).sum()))


def fwd_step(x):
    y = np.asarray(x, np.float64)[..., 1]
    return np.diff(y, axis=-1, prepend=0.0)


def reverse_ok(x, gt, thr):
    if thr < 0:
        return np.ones(np.asarray(x).shape[:-2], bool) if np.asarray(x).ndim > 2 else True
    bad = (fwd_step(x) < -thr) & (fwd_step(gt) >= -thr)
    return ~bad.any(-1) if bad.ndim > 1 else not bool(bad.any())


def proposal_chol(sigma, corr_len_s):
    t = 0.5 * np.arange(1, T + 1)
    out = []
    for m in range(T):
        row = []
        for a_ in range(2):
            s_ = sigma[m:, a_]
            d = t[m:, None] - t[None, m:]
            row.append(np.linalg.cholesky(np.outer(s_, s_) * np.exp(-d ** 2 / (2 * corr_len_s ** 2))))
        out.append(row)
    return out


# ------------------------------------------------------------------------------------------------ 평가기 충돌
_G = {}


def _init(g):
    import torch
    torch.set_num_threads(1)
    from projects.mmdet3d_plugin.models.loader.evaluation.planning.metric_stp3 import PlanningMetric
    _G.update(g)
    _G["PM"] = PlanningMetric()


def occupancy(boxes, attr):
    """sparse_head.compute_planner_metric_stp3 와 같은 점유: get_label → logical_or(차량, 보행자). (6,200,200)"""
    import torch
    seg, ped = _G["PM"].get_label(torch.from_numpy(np.array(boxes, np.float32)), torch.from_numpy(np.array(attr, np.float32))[None])
    return torch.logical_or(seg, ped)[0]


def coll_steps(x, occ):
    """평가기 evaluate_single_coll 그대로 — 시점별 자차 박스 충돌 (6,) bool."""
    import torch
    return _G["PM"].evaluate_single_coll(torch.from_numpy(np.asarray(x, np.float32)), occ, input_gt=False).cpu().numpy().astype(bool)


def in_C(x, gt, occ, gt_col, eps, rev_thr):
    l2_ok = bool(mean_l2(x, gt) <= eps)
    col_ok = not bool((coll_steps(x, occ) & ~gt_col).any()) if l2_ok else False   # L2 밖이면 충돌 판정 생략(C 판정 결과 같음)
    rev_ok = bool(reverse_ok(x, gt, rev_thr))
    return l2_ok and col_ok and rev_ok, l2_ok, col_ok, rev_ok


def run_chain(arm, i, gt, occ, gt_col, mu, log_pi, inv_var, log_norm, eps, n_steps, seed, chol, rev_thr):
    rng = np.random.default_rng([seed, ARMS[arm], int(i)])
    x = gt.astype(np.float32).copy()
    lp = log_density(x, mu, log_pi, inv_var, log_norm)
    c = dict(prop=0, acc=0, prop_in_C=0, prop_l2_ok=0, prop_col_ok=0, prop_rev_ok=0, dens_pass=0)
    for _ in range(n_steps):
        m = int(rng.integers(0, T))
        delta = np.zeros((T, 2), np.float64)
        z = rng.standard_normal((T - m, 2))
        for a_ in range(2):
            delta[m:, a_] = chol[m][a_] @ z[:, a_]
        xn = (x.astype(np.float64) + delta).astype(np.float32)
        u = rng.random()
        lpn = log_density(xn, mu, log_pi, inv_var, log_norm)
        ok, l2_ok, col_ok, rev_ok = in_C(xn, gt, occ, gt_col, eps, rev_thr)
        c["prop"] += 1; c["prop_in_C"] += ok; c["prop_l2_ok"] += l2_ok; c["prop_col_ok"] += col_ok; c["prop_rev_ok"] += rev_ok
        log_ratio = (lpn - lp) if arm == "mcmc" else 0.0
        dens = np.log(u) < log_ratio if u > 0 else True
        c["dens_pass"] += bool(dens)
        if dens and ok:
            x, lp = xn, lpn
            c["acc"] += 1
    return x, lp, c


def _work(i):
    g = _G
    gt = g["gt"][i]
    occ = occupancy(g["boxes"][i], g["attr"][i])
    gt_col = coll_steps(gt, occ)
    if not in_C(gt, gt, occ, gt_col, g["eps"], g["rev_thr"])[0]:
        raise AssertionError(f"색인 {i}: GT 가 C 밖(설계상 불가능)")
    modes = g["modes"][i]
    mode_l2 = mean_l2(modes, gt)
    mode_col = np.stack([coll_steps(mm, occ) & ~gt_col for mm in modes]).any(1)
    mode_in_C = (mode_l2 <= g["eps"]) & ~mode_col & reverse_ok(modes, gt, g["rev_thr"])
    bi = int(g["bin"][i])
    inv_var, log_norm, chol = g["inv_var"][bi], g["log_norm"][bi], g["chol"][bi]
    mu = modes.astype(np.float64)
    lp_gt = log_density(gt, mu, g["log_pi"][i], inv_var, log_norm)
    sel_col = bool(mode_col[int(np.argmax(g["log_pi"][i]))])
    out = dict(i=i, mode_in_C=mode_in_C, mode_col=mode_col, mode_l2=mode_l2, lp_gt=lp_gt, sel_col=sel_col,
               gt_min_mode_l2=float(mode_l2.min()), arms={})
    for arm in ARMS:
        x, lp, c = run_chain(arm, i, gt, occ, gt_col, mu, g["log_pi"][i], inv_var, log_norm, g["eps"], g["n_steps"], g["seed"],
                             chol, g["rev_thr"])
        if not in_C(x, gt, occ, gt_col, g["eps"], g["rev_thr"])[0]:
            raise AssertionError(f"색인 {i} {arm}: 최종 상태가 C 밖")
        out["arms"][arm] = dict(x=x, lp=lp, c=c, l2=float(mean_l2(x, gt)), min_mode_l2=float(mean_l2(modes, x).min()))
    return out


def main():
    a = parse()
    t0 = time.time()
    dump = load_dump(a.dump)
    man = dump["manifest"]
    smoke = bool(a.limit > 0)
    if man.get("split") != "train" or man.get("smoke") or man.get("random_init"):
        if not a.allow_smoke_dump:
            raise SystemExit(f"덤프 분할 {man.get('split')} smoke={man.get('smoke')} random_init={man.get('random_init')} — "
                             "train 전체 덤프만 쓴다(val 금지)")
        smoke = True
    N = len(dump["idx"])
    if len(set(dump["token"].tolist())) != N:
        raise SystemExit("덤프 token 중복")
    gt_disp = dump["gt_disp"].astype(np.float32)
    if not np.allclose(gt_disp.astype(np.float64).cumsum(1), dump["gt_traj"], atol=1e-4):
        raise SystemExit("덤프 gt_traj != cumsum(gt_disp)")
    valid = dump["valid"].astype(bool)
    if not np.array_equal(valid, (dump["gt_mask"] == 1).all(1)):
        raise SystemExit("덤프 valid 와 마스크가 다르다")

    edges = [float(e) for e in a.speed_bins.split(",") if e.strip()]
    if edges != sorted(edges) or any(e <= 0 for e in edges):
        raise SystemExit(f"--speed_bins {a.speed_bins}")
    speed = np.abs(dump["ego_status"][:, 0].astype(np.float64))
    if not np.isfinite(speed).all():
        raise SystemExit("ego_status 속도에 비유한 값")
    sbin = np.digitize(speed, edges)
    B = len(edges) + 1
    gt_all = dump["gt_traj"].astype(np.float64)
    md_all = dump["modes"].astype(np.float64)
    sigma, inv_var, log_norm, bins_info = [], [], [], []
    os.makedirs(a.out, exist_ok=True)
    for b in range(B):
        sel = valid & (sbin == b)
        if sel.sum() < a.min_bin:
            raise SystemExit(f"속도 구간 {b} 완비 표본 {int(sel.sum())} < {a.min_bin}")
        gtv = gt_all[sel]; mv = md_all[sel]
        j = np.linalg.norm(mv - gtv[:, None], axis=-1).mean(-1).argmin(1)
        r = gtv - mv[np.arange(len(mv)), j]
        var = r.var(0)
        if not (var > 0).all():
            raise SystemExit(f"속도 구간 {b}: 분산 0")
        sigma.append(np.sqrt(var)); inv_var.append(1.0 / var); log_norm.append(float(-0.5 * np.log(2 * np.pi * var).sum()))
        lo = 0.0 if b == 0 else edges[b - 1]; hi = edges[b] if b < len(edges) else float("inf")
        bins_info.append({"bin": b, "speed_mps": [lo, hi], "n_valid": int(sel.sum()), "n_total": int((sbin == b).sum()),
                          "std_x": sigma[-1][:, 0].tolist(), "std_y": sigma[-1][:, 1].tolist(), "var": var.tolist()})
        print(f"[Σ 구간 {b} {lo}-{hi} m/s, n={int(sel.sum())}] std x {np.round(sigma[-1][:, 0], 3)} y {np.round(sigma[-1][:, 1], 3)}", flush=True)
    json.dump({"rule": "var(GT - nearest temp2hz mode by mean 6-pt L2) within current-speed bin, train dump, ddof=0",
               "speed": "|ego_status[0]| (B2D ego_vel[0], model input)", "edges_mps": edges, "bins": bins_info},
              open(os.path.join(a.out, "sigma.json"), "w"), indent=1)

    raw = dump["raw_logits"].astype(np.float64)
    log_pi = raw - raw.max(1, keepdims=True)
    log_pi = log_pi - np.log(np.exp(log_pi).sum(1, keepdims=True))
    run_idx = np.nonzero(valid)[0]
    if a.limit > 0:
        run_idx = run_idx[run_idx < a.limit]
    g = dict(gt=dump["gt_traj"].astype(np.float32), modes=dump["modes"].astype(np.float32), boxes=dump["boxes"], attr=dump["attr"],
             log_pi=log_pi, inv_var=inv_var, log_norm=log_norm, eps=a.eps, n_steps=a.n_steps, seed=a.seed,
             chol=[proposal_chol(sg, a.corr_len_s) for sg in sigma], bin=sbin, rev_thr=a.no_reverse_m)
    res = {}
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.workers, initializer=_init, initargs=(g,)) as pool:
            for k, o in enumerate(pool.imap_unordered(_work, run_idx.tolist(), chunksize=32)):
                res[o["i"]] = o
                if (k + 1) % 5000 == 0:
                    print(f"  {k + 1}/{len(run_idx)} {time.time() - t0:.0f}s", flush=True)
    else:
        _init(g)
        for i in run_idx.tolist():
            res[i] = _work(i)
    print(f"[체인] {len(res)} 표본 {time.time() - t0:.0f}s", flush=True)

    stats = {"eps": a.eps, "n_steps": a.n_steps, "seed": a.seed, "n_total": int(N), "n_valid": int(valid.sum()),
             "n_run": int(len(run_idx)), "n_incomplete_keep_gt": int((~valid).sum()), "smoke": smoke}
    ri = np.array(sorted(res))
    mic = np.stack([res[i]["mode_in_C"] for i in ri])
    stats["C_modes"] = {"frac_modes_in_C": float(mic.mean()), "frac_samples_no_mode_in_C": float((~mic.any(1)).mean()),
                        "mean_modes_in_C_per_sample": float(mic.sum(1).mean()),
                        "frac_modes_coll": float(np.stack([res[i]["mode_col"] for i in ri]).mean()),
                        "frac_selected_mode_coll": float(np.mean([res[i]["sel_col"] for i in ri]))}
    gt_min_mode = np.array([res[i]["gt_min_mode_l2"] for i in ri])
    stats["gt"] = {"logp_mean": float(np.mean([res[i]["lp_gt"] for i in ri])), "min_mode_l2_mean": float(gt_min_mode.mean())}
    common = dict(token=dump["token"], idx=dump["idx"], valid=valid, gt_disp_2hz=gt_disp, smoke=np.array(smoke))
    np.savez(os.path.join(a.out, "targets_gt.npz"), gt_ego_plan_sft_2hz=gt_disp, traj=dump["gt_traj"].astype(np.float32), **common)
    for arm in ARMS:
        disp = gt_disp.copy()
        traj = dump["gt_traj"].astype(np.float32).copy()
        n_acc = np.zeros(N, np.int64); lp_star = np.full(N, np.nan); lp_g = np.full(N, np.nan); l2s = np.zeros(N)
        cs = {k: 0 for k in ("prop", "acc", "prop_in_C", "prop_l2_ok", "prop_col_ok", "prop_rev_ok", "dens_pass")}
        for i in ri:
            o = res[i]["arms"][arm]
            if o["c"]["acc"] > 0:
                delta = o["x"].astype(np.float64) - dump["gt_traj"][i].astype(np.float64)
                dd = np.diff(np.concatenate([np.zeros((1, 2)), delta], 0), axis=0).astype(np.float32)
                disp[i] = gt_disp[i] + dd
                traj[i] = o["x"]
            n_acc[i] = o["c"]["acc"]; lp_star[i] = o["lp"]; lp_g[i] = res[i]["lp_gt"]; l2s[i] = o["l2"]
            for k in cs:
                cs[k] += o["c"][k]
        err = float(np.abs(disp.astype(np.float64).cumsum(1)[ri] - traj[ri]).max()) if len(ri) else 0.0
        if err > 1e-3:
            raise AssertionError(f"{arm}: cumsum(disp) 와 x* 차 {err}")
        unchanged = n_acc == 0
        if not np.array_equal(disp[unchanged], gt_disp[unchanged]):
            raise AssertionError(f"{arm}: 바뀌지 않은 표본이 GT 와 비트 동일하지 않다")
        dlp = lp_star[ri] - lp_g[ri]; l2r = l2s[ri]
        gt_r = dump["gt_traj"][ri].astype(np.float64); xs_r = traj[ri].astype(np.float64)
        stats[arm] = {
            "accept_rate": cs["acc"] / max(cs["prop"], 1), "proposals": cs["prop"], "accepted": cs["acc"],
            "frac_prop_in_C": cs["prop_in_C"] / max(cs["prop"], 1), "frac_prop_l2_ok": cs["prop_l2_ok"] / max(cs["prop"], 1),
            "frac_prop_col_ok_given_l2": cs["prop_col_ok"] / max(cs["prop_l2_ok"], 1),
            "frac_prop_rev_ok": cs["prop_rev_ok"] / max(cs["prop"], 1), "frac_density_pass": cs["dens_pass"] / max(cs["prop"], 1),
            "frac_chains_unchanged": float(unchanged[ri].mean()), "mean_accepts_per_chain": float(n_acc[ri].mean()),
            "logp_star_minus_logp_gt": {"mean": float(dlp.mean()), "median": float(np.median(dlp)), "frac_gt0": float((dlp > 0).mean())},
            "l2_star_gt_6pt": {"mean": float(l2r.mean()), "p90": float(np.quantile(l2r, 0.9)), "max": float(l2r.max())},
            "evaluator_style_L2_123s": [float(np.linalg.norm(xs_r[:, :2 * k] - gt_r[:, :2 * k], axis=-1).mean()) for k in (1, 2, 3)],
            "min_mode_l2_star_mean": float(np.mean([res[i]["arms"][arm]["min_mode_l2"] for i in ri])),
            "min_mode_l2_gt_mean": float(gt_min_mode.mean()), "recon_max_err": err,
            "second_diff_mean_star": float(np.linalg.norm(np.diff(xs_r, 2, axis=1), axis=-1).mean()),
            "second_diff_mean_gt": float(np.linalg.norm(np.diff(gt_r, 2, axis=1), axis=-1).mean()),
            "new_reverse_vs_gt": float((~reverse_ok(xs_r, gt_r, 0.05)).mean()),
            "per_speed_bin": [{"bin": b, "n": int((sbin[ri] == b).sum()),
                               "l2_star_mean": float(l2r[sbin[ri] == b].mean()) if (sbin[ri] == b).any() else None}
                              for b in range(B)],
        }
        np.savez(os.path.join(a.out, f"targets_{arm}.npz"), gt_ego_plan_sft_2hz=disp, traj=traj, n_accept=n_acc, logp_gt=lp_g,
                 logp_star=lp_star, l2_star=l2s, **common)
    stats["seconds"] = time.time() - t0
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    meta = {"args": vars(a), "dump_manifest": man, "script_sha256": sha256(__file__),
            "rng": "np.random.default_rng([seed, arm_id, idx]); arm_id mcmc=0 randc=1; per step m, z, u",
            "design": "docs/mcmc_sft_plan_design.md v2.3 rules; B2D evaluator = metric_stp3 PlanningMetric; docs/b2d_post_s1_prep_20261112.md"}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(stats, indent=1), flush=True)


if __name__ == "__main__":
    main()

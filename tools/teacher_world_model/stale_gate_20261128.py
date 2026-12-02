# 수정(2026-11-28): 사용자 승인 과제 "늦게 도착한 교사 Gaussian 지연 관문"(CPU 전용) — 새 파일.
"""판정 규칙 = docs/teacher_stale_gaussian_gate_20261128.md §0(측정 전 등록). 기록·기준·지표·붓스트랩은 gate_future_rescore.py 와 같다.

교사 칸이 k 프레임 늦게(같은 장면의 k 개 앞 키프레임) 도착할 때: (1) 라이다(t−k) → 라이다(t) 자차 보정, (2) 미래 시간 색인 τ → τ + Δt
(3 s 넘으면 마지막 구간 등속 외삽), (3) σ² + (σ_v Δt)² 부풀림. σ_v 는 장면 절반 교차 맞춤(train 안).
갈래: teacher / oracle / oracle_noise(11-26 문턱 s = 0.1) × {fut, static} + 점검용 oracle_naive(보정 없음).
사용: PYTHONPATH=. python tools/teacher_world_model/stale_gate_20261128.py --part run --seed 0 --out results/teacher_stale_gaussian_20261128
      PYTHONPATH=. python tools/teacher_world_model/stale_gate_20261128.py --part verdict --out results/teacher_stale_gaussian_20261128
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_world_model"))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))
import gate_future_rescore as G  # noqa: E402
import gate_sweep_guidance as SW  # noqa: E402

K_GRID = [0, 1, 2, 4, 8]
SV_GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
NOISE_S = 0.1
H_EXT = 12.0            # 외삽 마디 시각(s) — 질의 최대 3 + 8·0.6 < 12
SRC = ["teacher", "oracle", "oracle_noise"]
ARMS = [f"{s}_{m}" for s in SRC for m in ("fut", "static")]
GATE_REF = "results/teacher_world_model_20261125/gate/gate.json"
SWEEP_REF = "results/teacher_world_model_20261126/gate_sweep_guidance/sweep_seed{}.json"


def quat_R(q):
    from pyquaternion import Quaternion
    return Quaternion(q).rotation_matrix


def lidar2global(info):   # physics_consistency.lidar2global 과 같은 규약
    Re = quat_R(info["ego2global_rotation"])
    R = Re @ quat_R(info["lidar2ego_rotation"])
    t = Re @ np.asarray(info["lidar2ego_translation"]) + np.asarray(info["ego2global_translation"])
    return R, t


def rel_tf(info_src, info_dst):
    """라이다(src) 점 → 라이다(dst) 점: p_dst = R p_src + t (3D, xy 부분만 씀)."""
    Rs, ts = lidar2global(info_src)
    Rd, td = lidar2global(info_dst)
    return Rd.T @ Rs, Rd.T @ (ts - td)


def stale_gaussians(xy, fut, length, width, head_cs, moving, tt, dt, sigma_tab):
    """늦은 칸(이미 현재 프레임으로 보정됨) → 계획 시점 tt 의 Gaussian. 질의 시각 = tt + dt, 3 s 넘으면 2→3 s 구간 등속(분산은 선형) 외삽.
    xy (1,A,2), fut (1,A,3,2) — teacher_future_splat.teacher_agent_gaussians 와 같은 형식. 반환 mu, cov, sig (1,A,T…)."""
    import torch
    from projects.mmdet3d_plugin.models.common import teacher_future_splat as TF
    from projects.mmdet3d_plugin.models.common.gaussian_splat import box_cov, traj_yaw
    knots_t = (0.0, 1.0, 2.0, 3.0, H_EXT)
    k4 = torch.cat([xy[..., None, :], xy[..., None, :] + fut], -2)                       # (1,A,4,2)
    kH = k4[..., 3:4, :] + (k4[..., 3:4, :] - k4[..., 2:3, :]) * (H_EXT - 3.0)
    knots = torch.cat([k4, kH], -2)
    q = tt + dt
    mu = TF._interp_knots(knots_t, knots, q)                                               # (1,A,T,2)
    p0 = TF._interp_knots(knots_t, knots, torch.tensor([dt], dtype=tt.dtype))              # (1,A,1,2) — 계획 τ=0 에 해당
    yaw0 = torch.atan2(head_cs[..., 1], head_cs[..., 0])
    yaw0 = torch.where((head_cs.abs().sum(-1) > 0), yaw0, torch.zeros_like(yaw0))
    yaw = traj_yaw(torch.cat([p0, mu], -2), yaw0, 0.5)[..., 1:]
    cov = box_cov(length[..., None], width[..., None], yaw)
    var = {}
    for mv in ("mov", "sta"):
        v = [s * s for s in sigma_tab[mv]]
        v.append(v[3] + (v[3] - v[2]) * (H_EXT - 3.0))
        var[mv] = TF._interp_knots(knots_t, torch.tensor(v, dtype=tt.dtype)[:, None], q)[..., 0]
    vv = torch.where(moving[..., None], var["mov"], var["sta"])
    return mu, cov, vv.clamp_min(0.0).sqrt()


def run(a):
    import torch
    torch.set_num_threads(int(os.environ.get("SELECT_THREADS", "2")))
    from projects.mmdet3d_plugin.models.common import teacher_future_splat as TF
    t0 = time.time()
    stats = json.load(open(os.path.join(ROOT, a.stats)))
    sig_tab = TF.sigma_table_from_stats(stats)
    presence = {c: v["precision_2m"] for c, v in stats["presence"].items()}
    noise_tab = {k: [float(np.sqrt((NOISE_S * v) ** 2 + G.ORACLE_SIGMA ** 2)) for v in sig_tab[k]] for k in ("mov", "sta")}
    orc_tab = {"mov": [G.ORACLE_SIGMA] * 4, "sta": [G.ORACLE_SIGMA] * 4}
    pd = SW.setup(a)
    dpath = a.dumps[a.seed]
    dump, sel, sv, lam, S = SW.load_seed(dpath, stats, a.max_samples)
    infos = pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"), "rb"))["infos"]
    if any(infos[s["idx"]]["token"] != s["token"] for s in S):
        raise RuntimeError("dump 색인 ↔ info 토큰 불일치")
    # 늦은 원천 프레임(같은 장면 k 개 앞)
    src_idx = {}
    for s in S:
        i = s["idx"]
        for k in K_GRID:
            j = i - k
            src_idx[(i, k)] = j if (j >= 0 and infos[j]["scene_token"] == infos[i]["scene_token"]) else None
    need = sorted({infos[j]["token"] for j in src_idx.values() if j is not None})
    T_sl, L_sl = G.load_slots(need)
    print(f"[seed{a.seed}] 칸 적재 {len(need)} 토큰 ({time.time() - t0:.0f}s)", flush=True)
    scenes = np.array([infos[s["idx"]]["scene_token"] for s in S])
    N = len(S); B = len(SV_GRID)
    tt = torch.arange(1, 7, dtype=torch.float32) * 0.5
    sv_t = torch.tensor(SV_GRID, dtype=torch.float32)
    PT = {(arm, k): torch.zeros(N, B, 16) for arm in ARMS for k in K_GRID}
    PN = {k: torch.zeros(N, 16) for k in K_GRID}   # oracle_naive
    no_info = {k: 0 for k in K_GRID}; dts = {k: [] for k in K_GRID}; nafut = {(src, k): 0 for src in SRC for k in K_GRID}
    logp, PS, COL, L2, RS = [], [], [], [], []
    max_eq = 0.0
    with torch.no_grad():
        for n, s in enumerate(S):
            cls, reg, gt, gc, col, l2, ps, rs = SW.per_sample_base(pd, s, sv, lam)
            logp.append(torch.nn.functional.logsigmoid(cls[0])); PS.append(ps); COL.append(col); L2.append(l2); RS.append(rs)
            exy, ecov = SW.ego_boxes(pd, reg)
            M = reg.shape[1]
            exyB, ecovB = exy.expand(B, -1, -1, -1), ecov.expand(B, -1, -1, -1, -1)
            i = s["idx"]
            for k in K_GRID:
                j = src_idx[(i, k)]
                if j is None:
                    no_info[k] += 1
                    continue
                dt = (infos[i]["timestamp"] - infos[j]["timestamp"]) / 1e6
                dts[k].append(dt)
                Rr, tr = rel_tf(infos[j], infos[i])
                R2 = torch.as_tensor(Rr[:2, :2], dtype=torch.float32); t2 = torch.as_tensor(tr[:2], dtype=torch.float32)
                stok = infos[j]["token"]
                for src in SRC:
                    z = (T_sl if src == "teacher" else L_sl)[stok]
                    A = len(z["cls"])
                    if A == 0:
                        continue
                    nafut[(src, k)] += z["nafut"]
                    xy_np, fut_np = z["xy"], z["fut"]
                    if src == "oracle_noise":
                        xy_np, fut_np, _ = SW.noisy_slots((xy_np, fut_np), z["mv"], NOISE_S, sig_tab, SW.tok_z(stok, 16)[:A])
                    xy = torch.as_tensor(xy_np, dtype=torch.float32)[None]; fut0 = torch.as_tensor(fut_np, dtype=torch.float32)[None]
                    lw = torch.as_tensor(z["lw"])[None]; hc = torch.as_tensor(z["hc"])[None]; mv = torch.as_tensor(z["mv"])[None]
                    tab = sig_tab if src == "teacher" else (noise_tab if src == "oracle_noise" else orc_tab)
                    if src == "teacher":
                        if any(presence.get(c) is None for c in z["cls"]):
                            raise KeyError(f"존재 확률 없는 클래스 {z['cls']}")
                        w = torch.tensor([[presence[c] for c in z["cls"]]])
                    else:
                        w = torch.ones(1, A)
                    if src == "oracle" and k > 0:   # 점검 전용: 보정 없이 그대로
                        mu, cov, sg = TF.teacher_agent_gaussians(xy, fut0, lw[..., 0], lw[..., 1], hc, mv, tt, tab)
                        PN[k][n] = TF.teacher_collision_prob(exy, ecov, mu, cov, sg, w)[0].max(-1).values
                    for mode in ("fut", "static"):
                        fut = fut0 if mode == "fut" else torch.zeros_like(fut0)
                        if k == 0:
                            mu, cov, sg = TF.teacher_agent_gaussians(xy, fut, lw[..., 0], lw[..., 1], hc, mv, tt, tab)
                            if n < 50:   # 일반 경로가 k=0 에서 원 모듈과 같은지 점검
                                mu2, cov2, sg2 = stale_gaussians(xy, fut, lw[..., 0], lw[..., 1], hc, mv, tt, 0.0, tab)
                                max_eq = max(max_eq, float((mu - mu2).abs().max()), float((cov - cov2).abs().max()),
                                             float((sg - sg2).abs().max()))
                            P = TF.teacher_collision_prob(exy, ecov, mu, cov, sg, w)[0].max(-1).values
                            PT[(f"{src}_{mode}", k)][n] = P[None].expand(B, -1)
                            if src == "oracle" and mode == "fut":
                                PN[0][n] = P
                        else:
                            xyc = xy @ R2.T + t2
                            futc = fut @ R2.T
                            hcc = hc @ R2.T
                            mu, cov, sg = stale_gaussians(xyc, futc, lw[..., 0], lw[..., 1], hcc, mv, tt, dt, tab)
                            sgB = torch.sqrt(sg * sg + (sv_t[:, None, None] * dt) ** 2)           # (B,A,T)
                            P = TF.teacher_collision_prob(exyB, ecovB, mu.expand(B, -1, -1, -1), cov.expand(B, -1, -1, -1, -1),
                                                          sgB, w.expand(B, -1))
                            PT[(f"{src}_{mode}", k)][n] = P.max(-1).values
            if n % 1000 == 0:
                print(f"[seed{a.seed}] {n}/{N} ({time.time() - t0:.0f}s)", flush=True)
    if max_eq > 1e-5:
        raise RuntimeError(f"k=0 일반 경로 ≠ 원 모듈 (최대 차 {max_eq})")
    logp = torch.stack(logp); PS = torch.stack(PS); COL = torch.stack(COL); L2 = torch.stack(L2)
    sel0 = (logp + lam * torch.log((1 - PS).clamp_min(1e-6))).argmax(1)
    if int((sel0 != torch.tensor(RS)).sum()):
        raise RuntimeError("기준 선택이 rescore_splat 과 다르다")
    y = (COL.amax(-1) > 0).flatten().numpy(); ps = PS.flatten().numpy()
    boots = SW.scene_boot(scenes, PS.shape[1], G.N_BOOT)
    aucS_boot = np.asarray([G.auroc(ps[ix], y[ix]) for ix in boots])
    auc_S = G.auroc(ps, y)
    usc = list(dict.fromkeys(scenes.tolist()))
    half = np.array([usc.index(x) % 2 for x in scenes])
    pair_half = np.repeat(half, PS.shape[1])

    def ci(sa, sb_boot):
        d = np.asarray([G.auroc(sa[ix], y[ix]) for ix in boots]) - sb_boot
        if np.isnan(d).mean() > 0.01:
            raise RuntimeError(f"붓스트랩 AUROC 정의 안 됨 비율 {np.isnan(d).mean():.3f}")
        return [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5)), int(np.isnan(d).sum())]

    def comb(pt):
        return (1 - (1 - PS) * (1 - pt)).flatten().numpy()

    def metrics(selv, idx=None):
        idx = torch.arange(N) if idx is None else idx
        return SW.cum(L2[idx, selv[idx]].mean(0)), SW.cum(COL[idx, selv[idx]].mean(0))

    def select(pt, lt):
        sc = logp + lam * torch.log((1 - PS).clamp_min(1e-6))
        if lt:
            sc = sc + lt * torch.log((1 - pt).clamp_min(1e-6))
        return sc.argmax(1)

    def crossfit_lt(pt):   # gate_future_rescore 와 같은 λ_T 교차 맞춤
        base = metrics(select(pt, 0.0)); chosen = {}; final = select(pt, 0.0).clone()
        for h in (0, 1):
            idx_s = torch.as_tensor(np.where(half == h)[0]); idx_e = torch.as_tensor(np.where(half != h)[0])
            b0 = metrics(select(pt, 0.0), idx_s); feas = []
            for lt in G.LAMBDA_T[1:]:
                l2, c = metrics(select(pt, lt), idx_s)
                if l2 <= b0[0] and c <= b0[1]:
                    feas.append((c, l2, lt))
            lt_star = min(feas)[2] if feas else 0.0
            chosen[f"select_on_half{h}"] = lt_star
            final[idx_e] = select(pt, lt_star)[idx_e]
        l2f, cf = metrics(final)
        return dict(chosen=chosen, L2=l2f, col=cf, dL2=l2f - base[0], dcol=cf - base[1], n_changed=int((final != select(pt, 0.0)).sum()))

    def crossfit_sv(arm, k):
        """σ_v: 절반 h 에서 ΔAUROC 최대(동률 → 작은 σ_v) → 다른 절반에 적용."""
        P = PT[(arm, k)]
        if k == 0:
            return P[:, 0], {"k0": "부풀림 없음"}, None
        table = []
        for b in range(B):
            c = comb(P[:, b])
            table.append([G.auroc(c[pair_half == h], y[pair_half == h]) - G.auroc(ps[pair_half == h], y[pair_half == h]) for h in (0, 1)])
        table = np.asarray(table)
        out = P[:, 0].clone(); chosen = {}
        for h in (0, 1):
            b = int(np.argmax(table[:, h]))   # argmax 는 첫 최대(작은 σ_v)
            chosen[f"select_on_half{h}"] = SV_GRID[b]
            idx_e = torch.as_tensor(np.where(half != h)[0])
            out[idx_e] = P[idx_e, b]
        full = {str(SV_GRID[b]): float(G.auroc(comb(P[:, b]), y) - auc_S) for b in range(B)}
        return out, chosen, full

    res = dict(dump=dpath, sigma_v_splat=sv, penalty=lam, n_eval=N, n_pos_pairs=int(y.sum()), auroc_S=auc_S,
               base_splat=dict(zip(("L2", "col"), metrics(sel0))), no_info=no_info, nafut_slots={f"{a_}_k{k}": v for (a_, k), v in nafut.items()},
               dt=[dict(k=k, mean=float(np.mean(dts[k])) if dts[k] else None, p01=float(np.percentile(dts[k], 1)) if dts[k] else None,
                        p99=float(np.percentile(dts[k], 99)) if dts[k] else None) for k in K_GRID], arms={}, smoke=bool(a.max_samples))
    for k in K_GRID:
        cf_pt = {}
        for arm in ARMS:
            pt, chosen, full = crossfit_sv(arm, k)
            cf_pt[arm] = pt
            c = comb(pt)
            g = dict(sv_chosen=chosen, d_auroc_by_sv_inspection_only=full, auroc_SuT=G.auroc(c, y))
            g["d_auroc"] = g["auroc_SuT"] - auc_S
            g["d_auroc_ci95"] = ci(c, aucS_boot)
            g["crossfit"] = crossfit_lt(pt)
            res["arms"][f"{arm}_k{k}"] = g
        for src in SRC:
            cfu, cst = comb(cf_pt[f"{src}_fut"]), comb(cf_pt[f"{src}_static"])
            g = res["arms"][f"{src}_fut_k{k}"]
            g["future_part"] = g["auroc_SuT"] - G.auroc(cst, y)
            g["future_part_ci95"] = ci(cfu, np.asarray([G.auroc(cst[ix], y[ix]) for ix in boots]))
            print(f"[seed{a.seed}] k={k} {src}: Δ {g['d_auroc']:+.4f} {np.round(g['d_auroc_ci95'][:2], 4).tolist()} 미래 몫 "
                  f"{g['future_part']:+.4f} {np.round(g['future_part_ci95'][:2], 4).tolist()} σ_v {g['sv_chosen']} | ΔL2 "
                  f"{g['crossfit']['dL2']:+.5f} Δcol {g['crossfit']['dcol']:+.6f} ({time.time() - t0:.0f}s)", flush=True)
        c = comb(PN[k])
        res["arms"][f"oracle_naive_k{k}"] = dict(d_auroc=G.auroc(c, y) - auc_S, d_auroc_ci95=ci(c, aucS_boot), crossfit=crossfit_lt(PN[k]))
    # k=0 재현 검사(11-25 gate.json, 11-26 sweep s0.1_p1.0)
    if not a.max_samples:
        ref = json.load(open(os.path.join(ROOT, GATE_REF)))["seeds"][dpath]["arms"]
        chk = {}
        for src, rarm in (("teacher", "teacher"), ("oracle", "oracle")):
            for mode in ("fut", "static"):
                g, r = res["arms"][f"{src}_{mode}_k0"], ref[f"{rarm}_{mode}"]
                diffs = [abs(g["d_auroc"] - r["d_auroc"]), *[abs(x - y_) for x, y_ in zip(g["d_auroc_ci95"][:2], r["d_auroc_ci95"][:2])],
                         abs(g["crossfit"]["dL2"] - r["crossfit"]["dL2"]), abs(g["crossfit"]["dcol"] - r["crossfit"]["dcol"])]
                if mode == "fut":
                    diffs += [abs(g["future_part"] - r["future_part"]),
                              *[abs(x - y_) for x, y_ in zip(g["future_part_ci95"][:2], r["future_part_ci95"][:2])]]
                chk[f"{src}_{mode}"] = max(diffs)
        sw = json.load(open(os.path.join(ROOT, SWEEP_REF.format(a.seed))))["grid"]["s0.1_p1.0"]
        g = res["arms"]["oracle_noise_fut_k0"]
        chk["oracle_noise_fut"] = max(abs(g["d_auroc"] - sw["d_auroc"]), abs(g["future_part"] - sw["future_part"]))
        res["k0_repro_maxdiff"] = chk
        if max(chk.values()) > 1e-6:
            raise RuntimeError(f"k=0 재현 실패 {chk}")
    json.dump(res, open(os.path.join(a.out, f"stale_seed{a.seed}{'_smoke' if a.max_samples else ''}.json"), "w"), indent=1, ensure_ascii=False)
    print(f"[seed{a.seed}] 끝 ({time.time() - t0:.0f}s)", flush=True)


def verdict(a):
    R = [json.load(open(os.path.join(a.out, f"stale_seed{s}.json"))) for s in (0, 1, 2)]
    if any(r.get("smoke") for r in R):
        raise SystemExit("스모크 산출물")
    out = dict(rule="docs/teacher_stale_gaussian_gate_20261128.md §0.5", per_k={}, k_max={})
    for src in SRC:
        rows = []
        for k in K_GRID:
            gs = [r["arms"][f"{src}_fut_k{k}"] for r in R]
            g1 = sum(g["d_auroc_ci95"][0] > 0 for g in gs) >= 2
            g1f = sum(g["future_part_ci95"][0] > 0 for g in gs) >= 2
            dl2 = float(np.mean([g["crossfit"]["dL2"] for g in gs])); dcol = float(np.mean([g["crossfit"]["dcol"] for g in gs]))
            g2 = dl2 <= 0.002 and dcol <= 0.0
            rows.append(dict(k=k, d_auroc=[g["d_auroc"] for g in gs], d_auroc_ci_low=[g["d_auroc_ci95"][0] for g in gs],
                             future_part=[g["future_part"] for g in gs], future_ci_low=[g["future_part_ci95"][0] for g in gs],
                             sv_chosen=[g["sv_chosen"] for g in gs], mean_dL2=dl2, mean_dcol=dcol, G1=g1, G1f=g1f, G2=g2,
                             PASS=bool(g1 and g2), PASS_full_5_2=bool(g1 and g1f and g2)))
        out["per_k"][src] = rows
        km = None
        for row in rows:
            if row["PASS"]:
                km = row["k"]
            else:
                break
        out["k_max"][src] = dict(k_max=km, latency_s=None if km is None else km * 0.5,
                                 nonmonotone=[r_["k"] for r_ in rows if r_["PASS"] and (km is None or r_["k"] > km)])
    out["no_info"] = R[0]["no_info"]; out["dt"] = R[0]["dt"]
    out["oracle_naive"] = [dict(k=k, d_auroc=[r["arms"][f"oracle_naive_k{k}"]["d_auroc"] for r in R],
                                ci_low=[r["arms"][f"oracle_naive_k{k}"]["d_auroc_ci95"][0] for r in R]) for k in K_GRID]
    json.dump(out, open(os.path.join(a.out, "verdict.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out["k_max"], ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["run", "verdict"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dumps", nargs="+", default=G.DUMPS)
    ap.add_argument("--config", default=G.CONFIG)
    ap.add_argument("--stats", default="results/teacher_world_model_20261125/teacher_error_stats_trainrest.json")
    ap.add_argument("--max_samples", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    run(a) if a.part == "run" else verdict(a)


if __name__ == "__main__":
    main()

# 수정(2026-11-26): 사용자 지시 "이 내용 진행하자" — (iii) 유도 계속: η 쓸기(기록 후보 후처리, CPU). 새 파일.
"""판정 규칙 = docs/diffusion_world_model_2b_plan_20261126.md §3.4 (a) (측정 전 등록).
변형 (갈래, η, m): 갈래 ∈ {teacher_fut, oracle_fut}, η ∈ ETA_GRID, m ∈ {0.5, None(상한 없음)}.
교차 맞춤: 절반 h 에서 모드 L2 Δ ≤ +0.05 m 인 (η, m) 가운데 모드 충돌률 Δ 최소(Δ < 0 인 것만, 없으면 유도 안 함) → 다른 절반에 적용.
사용: PYTHONPATH=. python tools/teacher_world_model/gate_guide_eta.py --seed 0 --out results/teacher_world_model_20261126/guide_eta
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
import gate_sweep_guidance as GSW  # noqa: E402

ETA_GRID = [1.0, 3.0, 10.0, 30.0, 100.0]
M_GRID = [0.5, None]
ARMS = ("teacher_fut", "oracle_fut")
MODE_L2_MAX = 0.05
N_BOOT = 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", default="results/teacher_world_model_20261125/teacher_error_stats_trainrest.json")
    ap.add_argument("--max_samples", type=int, default=0)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("SELECT_THREADS", "6")))
    from tools.eval_nusc_planning import single_coll
    from projects.mmdet3d_plugin.models.common.gaussian_splat import box_cov
    from projects.mmdet3d_plugin.models.common import teacher_future_splat as TF
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    stats = json.load(open(os.path.join(ROOT, a.stats)))
    sig_tab = TF.sigma_table_from_stats(stats)
    pd = GSW.setup(argparse.Namespace(config=G.CONFIG))
    dpath = G.DUMPS[a.seed]
    dump, sel, sv, lam, S = GSW.load_seed(dpath, stats, a.max_samples)
    T_sl, L_sl = G.load_slots([s["token"] for s in dump["samples"]])
    presence = {c: v["precision_2m"] for c, v in stats["presence"].items()}
    # 로컬 산출물(이 저장소가 만든 info pkl) — 외부 입력 아님
    infos = pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"), "rb"))["infos"]
    scenes = np.array([infos[s["idx"]]["scene_token"] for s in S])
    N = len(S)
    tt = torch.arange(1, 7, dtype=torch.float32) * 0.5
    ecf = lambda yaw: box_cov(pd.ego_size[0] * 1.1, pd.ego_size[1] * 1.1, yaw)  # noqa: E731
    var = [(arm, e, m) for arm in ARMS for e in ETA_GRID for m in M_GRID]
    logp, COL, L2, RS = [], [], [], []
    GC = {v: [] for v in var}; GL = {v: [] for v in var}; GS_ = {v: [] for v in var}; GD = {v: [] for v in var}
    with torch.no_grad():
        for i, s in enumerate(S):
            cls, reg, gt, gc, col, l2, ps, rs = GSW.per_sample_base(pd, s, sv, lam)
            logp.append(torch.nn.functional.logsigmoid(cls[0])); COL.append(col); L2.append(l2); RS.append(rs)
            r = s["cmd_rec"]
            for arm in ARMS:
                z = (T_sl if arm.startswith("teacher") else L_sl)[s["token"]]
                if len(z["cls"]):
                    tab = sig_tab if arm.startswith("teacher") else {"mov": [GSW.BASE_SIG] * 4, "sta": [GSW.BASE_SIG] * 4}
                    mu, cov, sg = TF.teacher_agent_gaussians(torch.as_tensor(z["xy"])[None], torch.as_tensor(z["fut"])[None],
                                                             torch.as_tensor(z["lw"][:, 0])[None], torch.as_tensor(z["lw"][:, 1])[None],
                                                             torch.as_tensor(z["hc"])[None], torch.as_tensor(z["mv"])[None], tt, tab)
                    w = torch.tensor([[presence[c] for c in z["cls"]]]) if arm.startswith("teacher") else torch.ones(1, len(z["cls"]))
                for e in ETA_GRID:
                    for m in M_GRID:
                        if not len(z["cls"]):
                            new = reg.clone()
                        else:
                            new, _ = TF.teacher_guidance_step(reg, ecf, mu, cov, sg, w, eta=e, max_step=m,
                                                              ego_offset=pd.rescore_ego_offset, start_yaw=pd.ego_start_yaw)
                        v = (arm, e, m)
                        GC[v].append(torch.stack([(single_coll(new[0, k].clone(), s["fut"]) & ~gc).float() for k in range(new.shape[1])]))
                        GL[v].append(torch.sqrt(((new[0] - gt[None]) ** 2).sum(-1)))
                        GD[v].append((new[0] - reg[0]).norm(dim=-1).max())
                        if r["conf"].numel():
                            pd.rescore_splat(cls.clone(), new, r["mcls"][None], r["mreg"][None], r["anchors"][None], r["conf"][None],
                                             sigma_v=sv, penalty=lam)
                            GS_[v].append(pd._splat_last_P[0].clone())
                        else:
                            GS_[v].append(torch.zeros(new.shape[1]))
            if i % 500 == 0:
                print(f"[eta seed{a.seed}] {i}/{N} ({time.time() - t0:.0f}s)", flush=True)
    logp = torch.stack(logp); COL = torch.stack(COL); L2 = torch.stack(L2)
    base_sel = torch.tensor(RS)
    base_mc = COL.amax(-1).float().mean(1).numpy(); base_ml = L2.mean(-1).mean(1).numpy()   # 표본별 16 모드 평균
    usc = list(dict.fromkeys(scenes.tolist())); half = np.array([usc.index(x) % 2 for x in scenes])

    def end_metrics(Lx, Cx, selv, idx):
        return GSW.cum(Lx[idx, selv[idx]].mean(0)), GSW.cum(Cx[idx, selv[idx]].mean(0))
    b_all = end_metrics(L2, COL, base_sel, torch.arange(N))
    per = {}
    res = dict(dump=dpath, n_eval=N, base_end=dict(L2=b_all[0], col=b_all[1]), var={})
    for v in var:
        Cg = torch.stack(GC[v]); Lg = torch.stack(GL[v]); Sg = torch.stack(GS_[v])
        selv = (logp + lam * torch.log((1 - Sg).clamp_min(1e-6))).argmax(1)
        dc = Cg.amax(-1).float().mean(1).numpy() - base_mc; dl = Lg.mean(-1).mean(1).numpy() - base_ml
        per[v] = (Lg, Cg, selv, dc, dl)
        res["var"][f"{v[0]}_eta{v[1]}_m{v[2]}"] = dict(d_mode_col=float(dc.mean()), d_mode_l2=float(dl.mean()),
                                                     max_disp_p50=float(torch.stack(GD[v]).median()))
    boots = GSW.scene_boot(scenes, 1, N_BOOT)
    for arm in ARMS:
        chosen = {}; dc_f = np.zeros(N); L_f = L2.clone(); C_f = COL.clone(); s_f = base_sel.clone()
        for h in (0, 1):
            idx_s = np.where(half == h)[0]; idx_e = np.where(half != h)[0]
            feas = [(per[(arm, e, m)][3][idx_s].mean(), e, m) for e in ETA_GRID for m in M_GRID
                    if per[(arm, e, m)][4][idx_s].mean() <= MODE_L2_MAX and per[(arm, e, m)][3][idx_s].mean() < 0]
            if feas:
                _, e, m = min(feas, key=lambda x: x[0])
                chosen[f"select_on_half{h}"] = dict(eta=e, m="uncapped" if m is None else m)
                Lg, Cg, selv, dc, dl = per[(arm, e, m)]
                dc_f[idx_e] = dc[idx_e]; ie = torch.as_tensor(idx_e)
                L_f[ie] = Lg[ie]; C_f[ie] = Cg[ie]; s_f[ie] = selv[ie]
            else:
                chosen[f"select_on_half{h}"] = "no_guidance"
        bc = np.asarray([dc_f[ix].mean() for ix in boots])
        l2f, colf = end_metrics(L_f, C_f, s_f, torch.arange(N))
        res[f"crossfit_{arm}"] = dict(chosen=chosen, d_mode_col=float(dc_f.mean()),
                                      d_mode_col_ci95=[float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))],
                                      dL2=l2f - b_all[0], dcol=colf - b_all[1])
        print(f"[eta seed{a.seed}] {arm}: {json.dumps(res[f'crossfit_{arm}'])}", flush=True)
    res["smoke"] = bool(a.max_samples)
    json.dump(res, open(os.path.join(a.out, f"seed{a.seed}{'_smoke' if a.max_samples else ''}.json"), "w"), indent=1, ensure_ascii=False)
    print(f"[완료] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

# 수정(2026-11-26): 사용자 지시 "교사 토큰을 학습한 학생 모델의 디퓨전 월드 모델 가능성 검토" — 새 파일(CPU 전용).
"""판정 규칙 = docs/student_diffusion_world_model_20261126.md §3(측정 전 등록).
G1: 학생 검출 정밀도·재현율, 학생 최고 모드 미래의 축별 σ(1/2/3 s) 대 결합 문턱(0.1 σ_T).
G2: 같은 기록 후보에서 S_dep(배포 splat) / S_static(학생 모션 0) / S_cal(학생 모션 + 시간 색인 핵 + 장면 절반 교차 보정 σ).
사용: PYTHONPATH=. python tools/teacher_world_model/student_wm_gate.py --seed 0 --out results/teacher_world_model_20261126/student_wm_gate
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
import gate_sweep_guidance as GS  # noqa: E402

CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
SCORE_T = 0.15
LAMS = [0.25, 0.5, 1.0, 2.0]
N_BOOT = 1000
X, Y, Z, W, L, H, SIN_YAW, COS_YAW, VX, VY, VZ = list(range(11))


def greedy(d, thr):
    pairs = []; ui, uj = set(), set()
    if d.size == 0:
        return pairs
    for f in np.argsort(d, axis=None, kind="stable"):
        i, j = np.unravel_index(f, d.shape)
        if d[i, j] > thr:
            break
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); pairs.append((int(i), int(j)))
    return pairs


def sig_table(err, mov):
    """err: dict t -> (N,2) 오차, mov (N,) bool → {'mov': [4], 'sta': [4]} 축별 σ."""
    out = {}
    for k, m in (("mov", mov), ("sta", ~mov)):
        out[k] = [float(np.sqrt((err[t][m] ** 2).sum(-1).mean() / 2)) if m.any() else float("nan") for t in range(4)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", default="results/teacher_world_model_20261125/teacher_error_stats_trainrest.json")
    ap.add_argument("--max_samples", type=int, default=0)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("SELECT_THREADS", "6")))
    from projects.mmdet3d_plugin.models.common import teacher_future_splat as TF
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    stats = json.load(open(os.path.join(ROOT, a.stats)))
    sig_T = [float(stats["pos_error"][f"mov_t{k}"]["sigma_axis"]) for k in range(4)]
    ga = argparse.Namespace(config=G.CONFIG)
    pd = GS.setup(ga)
    dpath = G.DUMPS[a.seed]
    dump, sel, sv, lam, S = GS.load_seed(dpath, stats, a.max_samples)
    # 로컬 산출물(이 저장소의 info pkl) — 외부 입력 아님
    infos = pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"), "rb"))["infos"]
    scenes = np.array([infos[s["idx"]]["scene_token"] for s in S])
    N = len(S)
    usc = list(dict.fromkeys(scenes.tolist())); half = np.array([usc.index(x) % 2 for x in scenes])
    tt = torch.arange(1, 7, dtype=torch.float32) * 0.5
    # ---- G1: 짝짓기·오차 (표본별로 쌓고, 장면 절반별 σ 표도 만든다)
    n_det = n_gt = n_match = 0
    wsum = wmatch = 0.0; n_det5 = n_match5 = 0     # 보고: 신뢰도 가중 정밀도, 신뢰도 ≥ 0.5 정밀도
    err = {h: {t: [] for t in range(4)} for h in (0, 1)}; movT = {0: [], 1: []}
    E_mov = {t: [] for t in range(4)}; minfde = []; top_fde = []
    for i, s in enumerate(S):
        info = infos[s["idx"]]; r = s["cmd_rec"]
        conf = r["conf"].numpy(); keep = conf >= SCORE_T
        anc = r["anchors"].numpy()[keep]; mreg = r["mreg"].numpy()[keep]; mcls = r["mcls"].numpy()[keep]
        gb = np.asarray(info["gt_boxes"]); gn = np.asarray(info["gt_names"]); npts = np.asarray(info["num_lidar_pts"])
        gm = np.isin(gn, CLASSES) & (npts >= 1) & (np.hypot(gb[:, 0], gb[:, 1]) <= 55.0)
        gi = np.where(gm)[0]
        n_det += len(anc); n_gt += len(gi)
        if not len(anc) or not len(gi):
            continue
        d = np.linalg.norm(anc[:, None, :2] - gb[gi][None, :, :2], axis=-1)
        cf = conf[keep]; wsum += float(cf.sum()); n_det5 += int((cf >= 0.5).sum())
        for p_, q_ in greedy(d, 2.0):
            n_match += 1; wmatch += float(cf[p_]); n_match5 += int(cf[p_] >= 0.5)
            j = gi[q_]
            F = np.asarray(info["gt_agent_fut_trajs"])[j]; M = np.asarray(info["gt_agent_fut_masks"])[j]
            vg = np.asarray(info["gt_velocity"], float)[j]
            if not (M[:6] == 1).all() or not np.isfinite(vg).all():
                continue
            gpos = gb[j, :2] + F[:6].cumsum(0)
            k = int(mcls[p_].argmax())
            spos = anc[p_, :2] + mreg[p_, k, :6]
            e = {0: anc[p_, :2] - gb[j, :2]}
            for t, ix in ((1, 1), (2, 3), (3, 5)):
                e[t] = spos[ix] - gpos[ix]
            smv = np.hypot(anc[p_, VX], anc[p_, VY]) >= 0.5
            h = half[i]
            for t in range(4):
                err[h][t].append(e[t])
            movT[h].append(smv)
            if np.hypot(*vg) >= 1.0:
                for t in range(4):
                    E_mov[t].append(e[t])
                allm = anc[p_, None, :2] + mreg[p_, :, 5]
                minfde.append(np.linalg.norm(allm - gpos[5], axis=-1).min()); top_fde.append(np.linalg.norm(e[3]))
    E_mov = {t: np.array(v) for t, v in E_mov.items()}
    g1 = dict(report_conf_weighted_precision=wmatch / max(1e-9, wsum), report_precision_conf05=n_match5 / max(1, n_det5),
              precision=n_match / max(1, n_det), recall=n_match / max(1, n_gt), n_det=n_det, n_gt=n_gt, n_moving=len(minfde),
              sigma_axis_gt_moving=[float(np.sqrt((E_mov[t] ** 2).sum(-1).mean() / 2)) for t in range(4)],
              top_fde3_mean=float(np.mean(top_fde)), min_fde3_mean=float(np.mean(minfde)),
              threshold=[0.1 * s for s in sig_T], sigma_T_teacher=sig_T)
    g1["PASS"] = bool(g1["precision"] >= 0.9 and all(g1["sigma_axis_gt_moving"][t] <= 0.1 * sig_T[t] for t in (1, 2, 3)))
    tabs = {h: sig_table({t: np.array(err[h][t]) for t in range(4)}, np.array(movT[h], bool)) for h in (0, 1)}
    print(f"[G1 seed{a.seed}] {json.dumps(g1)} ({time.time() - t0:.0f}s)", flush=True)
    # ---- G2
    logp, PS, PST, PC, COL, L2, RS = [], [], [], [], [], [], []
    with torch.no_grad():
        for i, s in enumerate(S):
            cls, reg, gt, gc, col, l2, ps, rs = GS.per_sample_base(pd, s, sv, lam)
            logp.append(torch.nn.functional.logsigmoid(cls[0])); PS.append(ps); COL.append(col); L2.append(l2); RS.append(rs)
            r = s["cmd_rec"]
            if not r["conf"].numel():
                PST.append(torch.zeros(16)); PC.append(torch.zeros(16)); continue
            pd.rescore_splat(cls.clone(), reg, r["mcls"][None], torch.zeros_like(r["mreg"][None]), r["anchors"][None], r["conf"][None],
                             sigma_v=sv, penalty=lam)
            PST.append(pd._splat_last_P[0].clone())
            # S_cal: 모드마다 물체 하나, 가중 = 신뢰도·모드 확률(rescore_splat 과 같은 규칙), σ = 다른 장면 절반에서 잰 학생 오차 표
            anc = r["anchors"].float(); conf = r["conf"].float(); mcls = r["mcls"].float(); mreg = r["mreg"].float()
            A, K = mcls.shape
            valid = (conf >= SCORE_T).float()
            p = mcls / mcls.sum(-1, keepdim=True).clamp_min(1e-12)
            w = ((conf * valid)[:, None] * p).reshape(1, A * K)
            xy = anc[:, None, :2].expand(A, K, 2).reshape(1, A * K, 2)
            fut = mreg[:, :, [1, 3, 5]].reshape(1, A * K, 3, 2)
            dims = anc[:, [W, L]].clamp(max=5.0).exp()
            ln = dims[:, None, 0].expand(A, K).reshape(1, -1); wd = dims[:, None, 1].expand(A, K).reshape(1, -1)
            yaw = torch.atan2(anc[:, SIN_YAW], anc[:, COS_YAW])
            hc = torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)[:, None].expand(A, K, 2).reshape(1, -1, 2)
            mv = (torch.hypot(anc[:, VX], anc[:, VY]) >= 0.5)[:, None].expand(A, K).reshape(1, -1)
            tab = tabs[1 - half[i]]
            mu, cov, sg = TF.teacher_agent_gaussians(xy, fut, ln, wd, hc, mv, tt, tab)
            exy, ecov = GS.ego_boxes(pd, reg)
            PC.append(TF.teacher_collision_prob(exy, ecov, mu, cov, sg, w)[0].max(-1).values)
            if i % 1000 == 0:
                print(f"[G2 seed{a.seed}] {i}/{N} ({time.time() - t0:.0f}s)", flush=True)
    logp = torch.stack(logp); PS = torch.stack(PS); PST = torch.stack(PST); PC = torch.stack(PC); COL = torch.stack(COL); L2 = torch.stack(L2)
    base_sel = torch.tensor(RS)
    if int(((logp + lam * torch.log((1 - PS).clamp_min(1e-6))).argmax(1) != base_sel).sum()):
        raise RuntimeError("배포 선택 재현 실패")
    y = (COL.amax(-1) > 0).flatten().numpy()
    boots = GS.scene_boot(scenes, 16, N_BOOT)
    ps, pst, pc = PS.flatten().numpy(), PST.flatten().numpy(), PC.flatten().numpy()
    g2 = dict(auroc_S=G.auroc(ps, y), auroc_S_static=G.auroc(pst, y), auroc_S_cal=G.auroc(pc, y), n_pos_pairs=int(y.sum()),
              sigma_tab_half0=tabs[0], sigma_tab_half1=tabs[1])
    g2["student_future_part"] = g2["auroc_S"] - g2["auroc_S_static"]; g2["student_future_part_ci95"] = GS.boot_auc_diff(boots, ps, pst, y)
    g2["cal_minus_dep"] = g2["auroc_S_cal"] - g2["auroc_S"]; g2["cal_minus_dep_ci95"] = GS.boot_auc_diff(boots, pc, ps, y)

    def metrics(selv, idx):
        return GS.cum(L2[idx, selv[idx]].mean(0)), GS.cum(COL[idx, selv[idx]].mean(0))
    b_all = metrics(base_sel, torch.arange(N))
    final = base_sel.clone(); chosen = {}
    for h in (0, 1):
        idx_s = torch.as_tensor(np.where(half == h)[0]); idx_e = torch.as_tensor(np.where(half != h)[0])
        b0 = metrics(base_sel, idx_s); feas = []
        for lt in LAMS:
            sv_ = (logp + lt * torch.log((1 - PC).clamp_min(1e-6))).argmax(1)
            l2_, col_ = metrics(sv_, idx_s)
            if l2_ <= b0[0] and col_ <= b0[1]:
                feas.append((col_, l2_, lt))
        lt_star = min(feas)[2] if feas else None
        chosen[f"select_on_half{h}"] = lt_star if lt_star is not None else "deployed"
        if lt_star is not None:
            final[idx_e] = (logp + lt_star * torch.log((1 - PC).clamp_min(1e-6))).argmax(1)[idx_e]
    l2f, colf = metrics(final, torch.arange(N))
    g2["crossfit"] = dict(chosen=chosen, dL2=l2f - b_all[0], dcol=colf - b_all[1], base=b_all)
    print(f"[G2 seed{a.seed}] {json.dumps({k: v for k, v in g2.items() if not k.startswith('sigma_tab')})} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(dict(dump=dpath, n_eval=N, G1=g1, G2=g2, smoke=bool(a.max_samples)),
              open(os.path.join(a.out, f"seed{a.seed}{'_smoke' if a.max_samples else ''}.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

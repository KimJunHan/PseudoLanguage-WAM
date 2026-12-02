# 수정(2026-11-26): 사용자 지시 "2B 로 확산·세계 모델 확장 — 오라클 잡음 문턱 쓸기 + (iii) 유도 관문(CPU)" — 새 파일(CPU 전용).
"""판정 규칙 = docs/diffusion_world_model_2b_plan_20261126.md §3(측정 전 등록). 기록·기준·평가 집합은 gate_future_rescore.py 와 같다.

--part sweep : 정답 라벨 칸에 교사 수준 오차의 s 배(시간 상관, 이동/정지 표)를 넣고 정밀도 p(가짜 칸 + 존재 가중) 를 바꿔
               ΔAUROC(S∪T − S)·미래 몫(같은 잡음 현재 위치, 변위 0 대조)을 잰다 → 문턱 s*(p).
               잡음 난수: 표본 토큰 해시로 고정한 표준정규 z 를 모든 s·p 에서 공유(공통 난수 — 곡선이 s 에 대해 매끄럽다).
--part guide : 복원된 16 후보에 teacher_guidance_step 한 걸음(η=1, 경유점 상한 m) → 모드 수준 충돌률·L2 변화, 현 splat 으로 다시 고른 끝 지표.
--part verdict : 시드별 결과(json)를 모아 §3 규칙으로 판정.
사용: PYTHONPATH=. python tools/teacher_world_model/gate_sweep_guidance.py --part sweep --seed 0 --out results/teacher_world_model_20261126/sweep
"""
import argparse
import hashlib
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

S_GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
P_GRID = [1.0, 0.5]
M_GRID = [None, 0.1, 0.25, 0.5, 1.0]
M_JUDGE = 0.5
ETA = 1.0
N_BOOT_SWEEP = 300
N_BOOT_GUIDE = 1000
BASE_SIG = G.ORACLE_SIGMA


def tok_z(token, n, rng_tag="sweep"):
    seed = int(hashlib.sha256(f"{rng_tag}:{token}".encode()).hexdigest()[:16], 16)
    return np.random.default_rng(seed).standard_normal((n, 4, 2)).astype(np.float32)


def noisy_slots(z_slots, mvmask, s, sig_tab, z):
    """정답 칸 (xy (A,2), fut (A,3,2)) 에 시간 상관 오차: e0 = sσ0 z0, ek = e(k−1) + s sqrt(σk² − σ(k−1)²) zk."""
    xy, fut = z_slots
    A = xy.shape[0]
    e = np.zeros((A, 4, 2), np.float32)
    for a in range(A):
        sg = np.asarray(sig_tab["mov" if mvmask[a] else "sta"], np.float64)
        inc = np.sqrt(np.diff(np.concatenate([[0.0], sg ** 2])))
        e[a] = np.cumsum(s * inc[:, None] * z[a], 0)
    return xy + e[:, 0], fut + e[:, 1:] - e[:, :1], e


def setup(a):
    import torch
    torch.set_num_threads(int(os.environ.get("SELECT_THREADS", "6")))
    from mmcv.utils import build_from_cfg
    from mmdet.core.bbox.builder import BBOX_CODERS
    from tools.select_splat_rescore import _setup
    cfg = _setup(a.config)
    pdcfg = dict(cfg.model.head.onedecoder_head.plan_decoder)
    pdcfg.update(rescore_mode="box", splat_sigma_v=None, splat_penalty=None)
    return build_from_cfg(pdcfg, BBOX_CODERS)


def load_seed(dpath, stats, max_samples):
    """dump.pt·info pkl 은 이 저장소가 직접 만든 로컬 산출물(외부 입력 아님) — weights_only=False 로 읽는다."""
    import torch
    dump = torch.load(os.path.join(ROOT, dpath, "dump.pt"), map_location="cpu", weights_only=False)
    sel = json.load(open(os.path.join(ROOT, dpath, "selection.json")))
    ch = sel["choice"]
    if ch["rescore_mode"] != "splat":
        raise SystemExit(f"{dpath}: 선택이 splat 이 아님")
    if dump["scene_stride"] != stats.get("stride"):
        raise SystemExit(f"dump stride {dump['scene_stride']} != 오차 통계 stride {stats.get('stride')}")
    S = [s for s in dump["samples"] if s["fut"] is not None]
    if max_samples:
        S = S[:max_samples]
    return dump, sel, ch["splat_sigma_v"], ch["splat_penalty"], S


def ego_boxes(pd, reg):
    import torch
    from projects.mmdet3d_plugin.models.common.gaussian_splat import box_cov, traj_yaw
    ego_cat = torch.cat([reg.new_zeros(reg.shape[0], reg.shape[1], 1, 2), reg], -2)
    yaw = traj_yaw(ego_cat, pd.ego_start_yaw, 0.5)[..., 1:]
    exy = reg + pd.rescore_ego_offset * torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)
    return exy, box_cov(pd.ego_size[0] * 1.1, pd.ego_size[1] * 1.1, yaw)


def per_sample_base(pd, s, sv, lam, T_STEPS=6):
    import torch
    from tools.eval_nusc_planning import single_coll
    r = s["cmd_rec"]
    cls, reg = r["cls"][None].float(), r["reg"][None, :, :T_STEPS].float()
    gt = torch.as_tensor(s["gt"])
    gc = single_coll(gt, s["fut"])
    col = torch.stack([(single_coll(reg[0, k].clone(), s["fut"]) & ~gc).float() for k in range(reg.shape[1])])
    l2 = torch.sqrt(((reg[0] - gt[None]) ** 2).sum(-1))
    if r["conf"].numel():
        sc_rs, _ = pd.rescore_splat(cls.clone(), reg, r["mcls"][None], r["mreg"][None], r["anchors"][None], r["conf"][None],
                                    sigma_v=sv, penalty=lam)
        ps = pd._splat_last_P[0].clone(); rs = int(sc_rs[0].argmax())
    else:
        ps = torch.zeros(reg.shape[1]); rs = int(cls[0].argmax())
    return cls, reg, gt, gc, col, l2, ps, rs


def cum(v):
    return (float(v[:2].mean()) + float(v[:4].mean()) + float(v[:6].mean())) / 3


def scene_boot(scenes, n_pairs_per, n_boot):
    rep = np.repeat(scenes, n_pairs_per)
    us, inv = np.unique(rep, return_inverse=True)
    rng = np.random.default_rng(0)
    members = [np.where(inv == u)[0] for u in range(len(us))]
    return [np.concatenate([members[u] for u in rng.integers(0, len(us), len(us))]) for _ in range(n_boot)]


def boot_auc_diff(boots, sa, sb, y):
    d = np.asarray([G.auroc(sa[ix], y[ix]) - G.auroc(sb[ix], y[ix]) for ix in boots])
    if np.isnan(d).mean() > 0.01:
        raise RuntimeError(f"붓스트랩 AUROC 정의 안 됨 비율 {np.isnan(d).mean():.3f}")
    return [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5)), int(np.isnan(d).sum())]


def run_sweep(a, pd, stats, sig_tab):
    import torch
    from projects.mmdet3d_plugin.models.common import teacher_future_splat as TF
    t0 = time.time()
    dpath = a.dumps[a.seed]
    dump, sel, sv, lam, S = load_seed(dpath, stats, a.max_samples)
    _, L_sl = G.load_slots([s["token"] for s in dump["samples"]])
    infos = pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"), "rb"))["infos"]
    scenes = np.array([infos[s["idx"]]["scene_token"] for s in S])
    N = len(S)
    tt = torch.arange(1, 7, dtype=torch.float32) * 0.5
    keys = [(s_, p_, kind) for s_ in S_GRID for p_ in P_GRID for kind in ("fut", "static")]
    PT = {k: [] for k in keys}
    logp, PS, COL, L2, RS = [], [], [], [], []
    n_fake = 0
    with torch.no_grad():
        for i, s in enumerate(S):
            cls, reg, gt, gc, col, l2, ps, rs = per_sample_base(pd, s, sv, lam)
            logp.append(torch.nn.functional.logsigmoid(cls[0])); PS.append(ps); COL.append(col); L2.append(l2); RS.append(rs)
            exy, ecov = ego_boxes(pd, reg)
            z = L_sl[s["token"]]
            other = L_sl[S[(i + N // 2) % N]["token"]]   # 가짜 칸 원천: 반 바퀴 떨어진 표본(다른 장면)의 정답 칸
            A = len(z["cls"]); Ao = len(other["cls"])
            zz = tok_z(s["token"], 16)
            for p_ in P_GRID:
                nf = 0 if p_ >= 1.0 else min(Ao, int(round(A * (1 - p_) / p_)))
                if p_ < 1.0:
                    n_fake += nf
                xy0 = np.concatenate([z["xy"], other["xy"][:nf]]); fut0 = np.concatenate([z["fut"], other["fut"][:nf]])
                lw = np.concatenate([z["lw"], other["lw"][:nf]]); hc = np.concatenate([z["hc"], other["hc"][:nf]])
                mv = np.concatenate([z["mv"], other["mv"][:nf]])
                if len(xy0) == 0:
                    for s_ in S_GRID:
                        for kind in ("fut", "static"):
                            PT[(s_, p_, kind)].append(torch.zeros(reg.shape[1]))
                    continue
                for s_ in S_GRID:
                    xy, fut, _ = noisy_slots((xy0, fut0), mv, s_, sig_tab, zz[:len(xy0)])
                    tab = {k: [float(np.sqrt((s_ * v) ** 2 + BASE_SIG ** 2)) for v in sig_tab[k]] for k in ("mov", "sta")}
                    w = torch.full((1, len(xy0)), float(p_))
                    for kind in ("fut", "static"):
                        f_ = torch.as_tensor(fut)[None] if kind == "fut" else torch.zeros(1, len(xy0), 3, 2)
                        mu, cov, sg = TF.teacher_agent_gaussians(torch.as_tensor(xy)[None], f_, torch.as_tensor(lw[:, 0])[None],
                                                                 torch.as_tensor(lw[:, 1])[None], torch.as_tensor(hc)[None],
                                                                 torch.as_tensor(mv)[None], tt, tab)
                        P = TF.teacher_collision_prob(exy, ecov, mu, cov, sg, w)
                        PT[(s_, p_, kind)].append(P[0].max(-1).values)
            if i % 1000 == 0:
                print(f"[sweep seed{a.seed}] {i}/{N} ({time.time() - t0:.0f}s)", flush=True)
    logp = torch.stack(logp); PS = torch.stack(PS); COL = torch.stack(COL); L2 = torch.stack(L2)
    sel0 = (logp + lam * torch.log((1 - PS).clamp_min(1e-6))).argmax(1)
    if int((sel0 != torch.tensor(RS)).sum()):
        raise RuntimeError("기준 선택이 rescore_splat 과 다르다")
    y = (COL.amax(-1) > 0).flatten().numpy(); ps = PS.flatten().numpy()
    boots = scene_boot(scenes, PS.shape[1], a.n_boot or N_BOOT_SWEEP)
    res = dict(dump=dpath, n_eval=N, n_pos_pairs=int(y.sum()), auroc_S=G.auroc(ps, y), n_fake_slots_p05=n_fake, grid={})
    for s_ in S_GRID:
        for p_ in P_GRID:
            cf = (1 - (1 - PS) * (1 - torch.stack(PT[(s_, p_, "fut")]))).flatten().numpy()
            cs = (1 - (1 - PS) * (1 - torch.stack(PT[(s_, p_, "static")]))).flatten().numpy()
            g = dict(d_auroc=G.auroc(cf, y) - res["auroc_S"], future_part=G.auroc(cf, y) - G.auroc(cs, y),
                     d_auroc_ci95=boot_auc_diff(boots, cf, ps, y), future_part_ci95=boot_auc_diff(boots, cf, cs, y))
            res["grid"][f"s{s_}_p{p_}"] = g
            if s_ == 0.0 and p_ == 1.0 and not a.max_samples and not a.s_grid:   # 검사: s=0·p=1 은 11-25 관문 oracle_fut 와 같아야 한다
                ref = json.load(open(os.path.join(ROOT, "results/teacher_world_model_20261125/gate/gate.json")))["seeds"][dpath]["arms"]["oracle_fut"]
                if abs(ref["d_auroc"] - g["d_auroc"]) > 1e-6:
                    raise RuntimeError(f"s=0 재현 실패 {g['d_auroc']} vs {ref['d_auroc']}")
            print(f"[sweep seed{a.seed}] s={s_} p={p_}: ΔAUROC {g['d_auroc']:+.4f} {g['d_auroc_ci95'][:2]} 미래 몫 "
                  f"{g['future_part']:+.4f} {g['future_part_ci95'][:2]} ({time.time() - t0:.0f}s)", flush=True)
    res["smoke"] = bool(a.max_samples)
    return res


def run_guide(a, pd, stats, sig_tab):
    import torch
    from tools.eval_nusc_planning import single_coll
    from projects.mmdet3d_plugin.models.common.gaussian_splat import box_cov
    from projects.mmdet3d_plugin.models.common import teacher_future_splat as TF
    t0 = time.time()
    dpath = a.dumps[a.seed]
    dump, sel, sv, lam, S = load_seed(dpath, stats, a.max_samples)
    T_sl, L_sl = G.load_slots([s["token"] for s in dump["samples"]])
    presence = {c: v["precision_2m"] for c, v in stats["presence"].items()}
    infos = pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"), "rb"))["infos"]
    scenes = np.array([infos[s["idx"]]["scene_token"] for s in S])
    N = len(S)
    tt = torch.arange(1, 7, dtype=torch.float32) * 0.5
    ecf = lambda yaw: box_cov(pd.ego_size[0] * 1.1, pd.ego_size[1] * 1.1, yaw)  # noqa: E731
    arms = ("teacher_fut", "oracle_fut")
    var = [(arm, m) for arm in arms for m in M_GRID]
    logp, COL, L2, RS = [], [], [], []
    GC = {v: [] for v in var}; GL = {v: [] for v in var}; GS = {v: [] for v in var}; GD = {v: [] for v in var}
    with torch.no_grad():
        for i, s in enumerate(S):
            cls, reg, gt, gc, col, l2, ps, rs = per_sample_base(pd, s, sv, lam)
            logp.append(torch.nn.functional.logsigmoid(cls[0])); COL.append(col); L2.append(l2); RS.append(rs)
            r = s["cmd_rec"]
            for arm in arms:
                z = (T_sl if arm.startswith("teacher") else L_sl)[s["token"]]
                for m in M_GRID:
                    if len(z["cls"]) == 0:
                        new = reg.clone()
                    else:
                        tab = sig_tab if arm.startswith("teacher") else {"mov": [BASE_SIG] * 4, "sta": [BASE_SIG] * 4}
                        mu, cov, sg = TF.teacher_agent_gaussians(torch.as_tensor(z["xy"])[None], torch.as_tensor(z["fut"])[None],
                                                                 torch.as_tensor(z["lw"][:, 0])[None], torch.as_tensor(z["lw"][:, 1])[None],
                                                                 torch.as_tensor(z["hc"])[None], torch.as_tensor(z["mv"])[None], tt, tab)
                        if arm.startswith("teacher"):
                            w = torch.tensor([[presence[c] for c in z["cls"]]])
                        else:
                            w = torch.ones(1, len(z["cls"]))
                        new, _ = TF.teacher_guidance_step(reg, ecf, mu, cov, sg, w, eta=ETA, max_step=m,
                                                          ego_offset=pd.rescore_ego_offset, start_yaw=pd.ego_start_yaw)
                    GC[(arm, m)].append(torch.stack([(single_coll(new[0, k].clone(), s["fut"]) & ~gc).float()
                                                     for k in range(new.shape[1])]))
                    GL[(arm, m)].append(torch.sqrt(((new[0] - gt[None]) ** 2).sum(-1)))
                    GD[(arm, m)].append((new[0] - reg[0]).norm(dim=-1).max())
                    if r["conf"].numel():
                        pd.rescore_splat(cls.clone(), new, r["mcls"][None], r["mreg"][None], r["anchors"][None], r["conf"][None],
                                         sigma_v=sv, penalty=lam)
                        GS[(arm, m)].append(pd._splat_last_P[0].clone())
                    else:
                        GS[(arm, m)].append(torch.zeros(new.shape[1]))
            if i % 500 == 0:
                print(f"[guide seed{a.seed}] {i}/{N} ({time.time() - t0:.0f}s)", flush=True)
    logp = torch.stack(logp); COL = torch.stack(COL); L2 = torch.stack(L2)
    boots = scene_boot(scenes, 1, a.n_boot or N_BOOT_GUIDE)   # 표본 단위 색인(장면 단위로 뽑음)
    base_mc = COL.amax(-1).numpy()               # (N,16) 모드 충돌 여부
    base_ml = L2.mean(-1).numpy()                # (N,16) 모드 L2(6 시점 평균)
    usc = list(dict.fromkeys(scenes.tolist())); half = np.array([usc.index(x) % 2 for x in scenes])

    def metrics(Lx, Cx, selv, idx):
        return cum(Lx[idx, selv[idx]].mean(0)), cum(Cx[idx, selv[idx]].mean(0))
    res = dict(dump=dpath, n_eval=N, eta=ETA, base_mode_col_rate=float(base_mc.mean()), base_mode_l2=float(base_ml.mean()), var={})
    sel_by = {}
    for v in var:
        Cg = torch.stack(GC[v]); Lg = torch.stack(GL[v]); Sg = torch.stack(GS[v])
        selv = (logp + lam * torch.log((1 - Sg).clamp_min(1e-6))).argmax(1)
        sel_by[v] = (Lg, Cg, selv)
        mc = Cg.amax(-1).numpy(); ml = Lg.mean(-1).numpy()
        dc = mc.mean(1) - base_mc.mean(1); dl = ml.mean(1) - base_ml.mean(1)     # 표본별(16 모드 평균) 차
        bc = np.asarray([dc[ix].mean() for ix in boots]); bl = np.asarray([dl[ix].mean() for ix in boots])
        l2e, cole = metrics(Lg, Cg, selv, torch.arange(N))
        res["var"][f"{v[0]}_m{v[1]}"] = dict(d_mode_col=float(dc.mean()), d_mode_col_ci95=[float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))],
                                             d_mode_l2=float(dl.mean()), d_mode_l2_ci95=[float(np.percentile(bl, 2.5)), float(np.percentile(bl, 97.5))],
                                             end_full_inspection_only=dict(L2=l2e, col=cole),
                                             max_disp_p50=float(torch.stack(GD[v]).median()), max_disp_max=float(torch.stack(GD[v]).max()))
        print(f"[guide seed{a.seed}] {v}: Δ모드충돌 {dc.mean():+.5f} [{np.percentile(bc, 2.5):+.5f},{np.percentile(bc, 97.5):+.5f}] "
              f"Δ모드L2 {dl.mean():+.4f} 끝 L2 {l2e:.5f} col {cole:.6f}", flush=True)
    # 기준 끝 지표 = 유도 없음(현 splat 선택 = rescore_splat argmax, 표본별)
    base_sel = torch.tensor(RS)
    b_all = metrics(L2, COL, base_sel, torch.arange(N))
    ref = [t for t in sel["table"] if t["mode"] == "splat" and t["sigma_v"] == sv and t["penalty"] == lam][0]
    if not a.max_samples and (abs(b_all[0] - ref["L2"]) > 1e-6 or abs(b_all[1] - ref["col"]) > 1e-9):
        raise RuntimeError(f"기준 재현 실패 {b_all} vs {ref['L2']}, {ref['col']}")
    res["base_end"] = dict(L2=b_all[0], col=b_all[1])
    # 교차 맞춤: 절반 h 에서 m ∈ M_GRID(+ 유도 없음) 를 고르고 다른 절반에 적용
    for arm in arms:
        chosen = {}; L_f = L2.clone(); C_f = COL.clone(); s_f = base_sel.clone()
        for h in (0, 1):
            idx_s = torch.as_tensor(np.where(half == h)[0]); idx_e = torch.as_tensor(np.where(half != h)[0])
            b0 = metrics(L2, COL, base_sel, idx_s)
            feas = []
            for m in M_GRID:
                Lg, Cg, selv = sel_by[(arm, m)]
                l2, col = metrics(Lg, Cg, selv, idx_s)
                if l2 <= b0[0] and col <= b0[1]:
                    feas.append((col, l2, -1.0 if m is None else m, m))
            m_star = min(feas)[3] if feas else "no_guidance"   # m=None 은 '상한 없음'(유도함), 'no_guidance' 는 유도 안 함
            chosen[f"select_on_half{h}"] = "uncapped" if m_star is None else m_star
            if m_star != "no_guidance":
                Lg, Cg, selv = sel_by[(arm, m_star)]
                L_f[idx_e] = Lg[idx_e]; C_f[idx_e] = Cg[idx_e]; s_f[idx_e] = selv[idx_e]
        l2f, colf = metrics(L_f, C_f, s_f, torch.arange(N))
        res[f"crossfit_{arm}"] = dict(chosen=chosen, L2=l2f, col=colf, dL2=l2f - b_all[0], dcol=colf - b_all[1])
        print(f"[guide seed{a.seed}] 교차 맞춤 {arm}: {chosen} ΔL2 {l2f - b_all[0]:+.5f} Δcol {colf - b_all[1]:+.6f}", flush=True)
    res["smoke"] = bool(a.max_samples)
    return res


def verdict(a):
    out = {}
    sw = [json.load(open(os.path.join(a.out, f"sweep_seed{k}.json"))) for k in range(3)]
    gd = [json.load(open(os.path.join(a.out, f"guide_seed{k}.json"))) for k in range(3)]
    # §3.1: 문턱 근처 점(p=1, s=0.1·0.2)은 1,000 회 재측정 값으로 덮는다(있으면)
    for k in range(3):
        f = os.path.join(a.out, f"sweep_seed{k}_near1000.json")
        if os.path.exists(f):
            sw[k]["grid"].update(json.load(open(f))["grid"]); sw[k]["near1000_override"] = True
    if any(r.get("smoke") for r in sw + gd):
        raise SystemExit("스모크 결과로 판정 불가")
    thr = {}
    for p_ in P_GRID:
        ok = []
        for s_ in S_GRID:
            n = sum(r["grid"][f"s{s_}_p{p_}"]["d_auroc_ci95"][0] > 0 and r["grid"][f"s{s_}_p{p_}"]["future_part_ci95"][0] > 0 for r in sw)
            ok.append((s_, n >= 2))
        passing = [s_ for s_, o in ok if o]
        thr[f"p{p_}"] = dict(per_s=ok, s_star=max(passing) if passing else None,
                             note="가장 큰 통과 s(비단조면 그대로 기록)")
    out["sweep"] = thr
    gv = {}
    for arm in ("teacher_fut", "oracle_fut"):
        k = f"{arm}_m{M_JUDGE}"
        c1 = sum(r["var"][k]["d_mode_col_ci95"][1] < 0 for r in gd) >= 2
        l2m = float(np.mean([r["var"][k]["d_mode_l2"] for r in gd]))
        dl2 = float(np.mean([r[f"crossfit_{arm}"]["dL2"] for r in gd])); dcol = float(np.mean([r[f"crossfit_{arm}"]["dcol"] for r in gd]))
        gv[arm] = dict(mode_col_down=c1, mean_mode_l2=l2m, mode_l2_ok=l2m <= 0.05, crossfit_dL2=dl2, crossfit_dcol=dcol,
                       end_ok=dl2 <= 0.002 and dcol <= 0.0, PASS=bool(c1 and l2m <= 0.05 and dl2 <= 0.002 and dcol <= 0.0))
    out["guide"] = gv
    json.dump(out, open(os.path.join(a.out, "verdict.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["sweep", "guide", "verdict"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dumps", nargs="+", default=G.DUMPS)
    ap.add_argument("--config", default=G.CONFIG)
    ap.add_argument("--stats", default="results/teacher_world_model_20261125/teacher_error_stats_trainrest.json")
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--n_boot", type=int, default=0)
    ap.add_argument("--s_grid", type=float, nargs="+", default=None, help="문턱 근처 재측정용(§3.1: 1,000 회)")
    ap.add_argument("--p_grid", type=float, nargs="+", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    global S_GRID, P_GRID
    if a.s_grid:
        S_GRID = a.s_grid
    if a.p_grid:
        P_GRID = a.p_grid
    os.makedirs(a.out, exist_ok=True)
    if a.part == "verdict":
        return verdict(a)
    from projects.mmdet3d_plugin.models.common import teacher_future_splat as TF
    stats = json.load(open(os.path.join(ROOT, a.stats)))
    sig_tab = TF.sigma_table_from_stats(stats)
    pd = setup(a)
    res = (run_sweep if a.part == "sweep" else run_guide)(a, pd, stats, sig_tab)
    tag = ("_smoke" if a.max_samples else "") + a.tag
    json.dump(res, open(os.path.join(a.out, f"{a.part}_seed{a.seed}{tag}.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

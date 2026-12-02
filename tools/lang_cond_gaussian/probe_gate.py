# 수정(2026-11-28): 사용자 결정(11-28) "언어 조건 Gaussian" 사후 탐침 관문 — 새 파일(CPU 전용). 판정 규칙 = docs/lang_cond_gaussian_20261128.md §0(측정 전 등록).
"""고정된 이전 최종 모델의 train 부분집합 기록(dump_query_feats.py)으로, 물체별 공분산 Σ_u,a·위험 가중치 w_a 를 예측하는 작은 머리를
장면 절반에서 맞추고(교차 맞춤) 다른 절반에서 기존 splat rescore 와 비교한다.

갈래
  B : 배포 splat rescore(각 시드 selection.json 의 σ_v·λ, 등방 Σ_u = (σ_v t Δt)² I, w = c·p) — 기준.
  G : 전역 Σ·w(특징 없음, 매개변수 5 개: s_∥/s_⊥ 의 절편·기울기 + 존재 로그잇 이동) — 같은 손실로 맞춤.
  M : 머리(f_a, r_mask)  — 교사 토큰 0 판독(언어 정보 0, 같은 구조·같은 매개변수 수).
  L : 머리(f_a, r_lang)  — 실제 교사 토큰 판독.
손실(계획 손실 아님): 정답 짝 물체 미래 위치의 모드 혼합 NLL(모드 점수 고정) + 존재 BCE. 머리 초기값 = 그 절반의 G 맞춤 값.
λ: 맞춘 절반에서 PENALTY 격자 중 B 대비 L2·col 둘 다 나빠지지 않는 후보의 col 최소 → L2 최소 → 작은 λ(없으면 그 절반은 B 그대로).
사용: CUDA_VISIBLE_DEVICES="" SELECT_THREADS=2 nice -n 10 PYTHONPATH=. python tools/lang_cond_gaussian/probe_gate.py \
        --dump <dir>/dump.pt --out results/lang_cond_gaussian_20261128/probe_seed0.json
      판정(시드 3 개 모은 뒤): ... probe_gate.py verdict --jsons probe_seed{0,1,2}.json --out verdict.json
도구 시험: --fake_feats {noise,planted} --max_samples N --allow_smoke (기존 select_splat_rescore 기록에 가짜 특징을 붙여 흐름만 시험).
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_world_model"))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))

CONFIG = "configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py"
PENALTY = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]   # select_splat_rescore 와 같은 λ 격자
CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
SCORE_T = 0.15
MATCH_M = 2.0
N_BOOT = 1000
HEAD_SEEDS = (0, 1, 2)
TRAIN = dict(g_epochs=30, g_lr=1e-2, h_epochs=20, h_lr=1e-3, wd=1e-4, batch=4096, hidden=128,
             early_stop="맞춤 절반 내부 장면 20 %(장면 색인 % 5 == 0) 손실 최소 에폭")  # 수정(2026-11-28, 문서 §9-1)
T_STEPS = 6
DT = 0.5
G3A_MARGIN = -0.05   # nats/점 — 수정(2026-11-28, 문서 §9-2)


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


def fake_feat(s, mode, infos):
    """도구 시험 전용 가짜 특징. noise: 토큰 해시 난수(갈래 L·M 모두 정보 없음).
    planted: r_lang 채널 0 = log(최고 모드 3 s 오차 + 0.1) (정답에서 만든 신호 — L 이 M 을 이겨야 하는 양성 대조)."""
    import torch
    A = s["cmd_rec"]["conf"].numel()
    h = int(hashlib.sha256(s["token"].encode()).hexdigest()[:8], 16)
    g = torch.Generator().manual_seed(h)
    f = torch.randn(A, 256, generator=g); rl = torch.randn(A, 256, generator=g); rm = torch.randn(A, 256, generator=g)
    if mode == "planted" and A:
        info = infos[s["idx"]]; r = s["cmd_rec"]
        y, ym, matched = match_gt(r, info)
        mu = r["anchors"][:, None, None, :2] + r["mreg"][..., :T_STEPS, :]
        k = r["mcls"].argmax(-1)
        e = (mu[torch.arange(A), k, -1] - y[:, -1]).norm(dim=-1)
        rl[:, 0] = torch.where(ym[:, -1] > 0, torch.log(e + 0.1), torch.zeros_like(e)) * 3.0
    return dict(f=f.half(), r_lang=rl.half(), r_mask=rm.half(), det_cls=torch.zeros(A, 10).half(), qwen_layer=-1)


def match_gt(r, info):
    """student_wm_gate.py 와 같은 짝짓기(클래스·라이다 점 ≥ 1·55 m 이내 정답, 중심 거리 탐욕 2 m).
    반환 y (A, T, 2) 정답 미래 위치(현재 라이다 좌표), ymask (A, T), matched (A,) bool."""
    import torch
    anc = r["anchors"].numpy(); A = len(anc)
    y = np.zeros((A, T_STEPS, 2), np.float32); ym = np.zeros((A, T_STEPS), np.float32); mt = np.zeros(A, bool)
    gb = np.asarray(info["gt_boxes"]); gn = np.asarray(info["gt_names"]); npts = np.asarray(info["num_lidar_pts"])
    if A and len(gb):
        gm = np.isin(gn, CLASSES) & (npts >= 1) & (np.hypot(gb[:, 0], gb[:, 1]) <= 55.0)
        gi = np.where(gm)[0]
        if len(gi):
            d = np.linalg.norm(anc[:, None, :2] - gb[gi][None, :, :2], axis=-1)
            for p_, q_ in greedy(d, MATCH_M):
                j = gi[q_]
                Fj = np.asarray(info["gt_agent_fut_trajs"])[j][:T_STEPS]; Mj = np.asarray(info["gt_agent_fut_masks"])[j][:T_STEPS]
                # 누적 위치는 앞 시점이 모두 유효할 때만 정의된다 → 연속 유효 접두만 쓴다
                pre = np.cumprod(Mj > 0).astype(np.float32)
                y[p_] = gb[j, :2] + np.cumsum(Fj * pre[:, None], 0)
                ym[p_] = pre; mt[p_] = True
    return torch.as_tensor(y), torch.as_tensor(ym), torch.as_tensor(mt)


def build(S, infos, pd):
    """물체 단위 텐서(전 표본 이어 붙임)와 표본별 구간."""
    import torch
    from projects.mmdet3d_plugin.models.common.gaussian_splat import traj_yaw
    from projects.mmdet3d_plugin.models.common.box3d import SIN_YAW, COS_YAW
    keys = dict(f=[], r_lang=[], r_mask=[], conf=[], mu=[], p=[], yaw=[], y=[], ym=[], mt=[])
    ptr = [0]
    for s in S:
        r = s["cmd_rec"]; ft = s["feat"]; A = r["conf"].numel()
        if ft["f"].shape[0] != A:
            raise RuntimeError(f"색인 {s['idx']}: 특징 행 {ft['f'].shape[0]} != 물체 {A}")
        if A:
            anc = r["anchors"]; mreg = r["mreg"][..., :T_STEPS, :]
            mcat = torch.cat([mreg.new_zeros(mreg.shape[:-2] + (1, 2)), mreg], -2) + anc[:, None, None, :2]
            byaw = torch.atan2(anc[:, SIN_YAW], anc[:, COS_YAW])
            yaw = traj_yaw(mcat, byaw[:, None], 0.5)[..., 1:]
            y, ym, mt = match_gt(r, infos[s["idx"]])
            keys["f"].append(ft["f"].float()); keys["r_lang"].append(ft["r_lang"].float()); keys["r_mask"].append(ft["r_mask"].float())
            keys["conf"].append(r["conf"].float()); keys["mu"].append(mcat[..., 1:, :]); keys["yaw"].append(yaw)
            keys["p"].append(r["mcls"] / r["mcls"].sum(-1, keepdim=True).clamp_min(1e-12))
            keys["y"].append(y); keys["ym"].append(ym); keys["mt"].append(mt)
        ptr.append(ptr[-1] + A)
    O = {k: torch.cat(v) for k, v in keys.items()}
    return O, np.asarray(ptr)


class GlobalParams(torch.nn.Module):
    def __init__(self, init_raw):
        import torch
        super().__init__()
        self.raw = torch.nn.Parameter(torch.as_tensor(init_raw, dtype=torch.float32).clone())
        self.delta = torch.nn.Parameter(torch.zeros(()))

    def forward(self, f, r=None):
        n = f.shape[0]
        return self.raw[None].expand(n, 4), self.delta.expand(n)


def loss_fn(model, O, ix, arm, tau):
    import torch
    from projects.mmdet3d_plugin.models.common.lang_cond_gaussian import scales_from_raw, mixture_nll
    r = O["r_lang"][ix] if arm == "L" else (O["r_mask"][ix] if arm == "M" else None)
    raw, delta = model(O["f"][ix], r)
    mt = O["mt"][ix]
    lo = torch.logit(O["conf"][ix].clamp(1e-6, 1 - 1e-6)) + delta
    bce = torch.nn.functional.binary_cross_entropy_with_logits(lo, mt.float())
    if mt.any():
        sp, so = scales_from_raw(raw[mt], tau)
        nll, _ = mixture_nll(O["y"][ix][mt], O["ym"][ix][mt], O["mu"][ix][mt], O["p"][ix][mt], sp, so, O["yaw"][ix][mt])
    else:
        nll = lo.new_zeros(())
    return nll + bce, float(nll), float(bce)


def fit(arm, O, obj_ix, seed, init_raw, tau, inner_ix=None):
    """수정(2026-11-28, 문서 §9-1): inner_ix(맞춤 절반 안 내부 장면 20 %)의 손실이 가장 낮은 에폭의 가중치를 쓴다(맞추지 않은 절반은 보지 않는다).
    도구 시험(가짜 잡음 특징)에서 머리가 맞춤 절반에 과적합해 맞추지 않은 절반 NLL 이 G 의 6 배가 된 것을 막는다."""
    import copy
    import torch
    from projects.mmdet3d_plugin.models.common.lang_cond_gaussian import LangCondGaussHead
    torch.manual_seed(seed)
    if arm == "G":
        model = GlobalParams(init_raw); ep, lr = TRAIN["g_epochs"], TRAIN["g_lr"]
    else:
        model = LangCondGaussHead(hidden=TRAIN["hidden"], init_raw=init_raw[0], init_delta=float(init_raw[1]))
        ep, lr = TRAIN["h_epochs"], TRAIN["h_lr"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=TRAIN["wd"])
    g = torch.Generator().manual_seed(seed)
    hist = []
    best = None
    for e in range(ep):
        perm = obj_ix[torch.randperm(len(obj_ix), generator=g)]
        tot = []
        for b in range(0, len(perm), TRAIN["batch"]):
            ix = perm[b:b + TRAIN["batch"]]
            loss, nl, bc = loss_fn(model, O, ix, arm, tau)
            opt.zero_grad(); loss.backward(); opt.step()
            tot.append((nl, bc))
        rec = [float(np.mean([t[0] for t in tot])), float(np.mean([t[1] for t in tot]))]
        if inner_ix is not None:
            with torch.no_grad():
                model.eval(); il, inl, ibc = loss_fn(model, O, inner_ix, arm, tau); model.train()
            rec += [inl, ibc]
            if best is None or float(il) < best[0]:
                best = (float(il), e, copy.deepcopy(model.state_dict()))
        hist.append(rec)
    if best is not None:
        model.load_state_dict(best[2]); hist.append(["best_epoch", best[1]])
    return model.eval(), hist


def predict(model, O, arm):
    import torch
    with torch.no_grad():
        r = O["r_lang"] if arm == "L" else (O["r_mask"] if arm == "M" else None)
        # no_grad 안에서도 매개변수의 view(GlobalParams 의 [None]·expand)는 requires_grad=True 로 남는다(torch 2.7 view 규칙) → 떼어 낸다
        return tuple(t.detach() for t in model(O["f"], r))


def point_nll(raw, O, tau):
    """정답 짝 물체 점별 NLL (n_pts,) 과 그 물체 색인."""
    import torch
    from projects.mmdet3d_plugin.models.common.lang_cond_gaussian import scales_from_raw, mixture_nll
    mt = O["mt"]
    with torch.no_grad():
        sp, so = scales_from_raw(raw[mt], tau)
        _, nll = mixture_nll(O["y"][mt], O["ym"][mt], O["mu"][mt], O["p"][mt], sp, so, O["yaw"][mt])
    ym = O["ym"][mt] > 0
    obj = torch.nonzero(mt).squeeze(1)[:, None].expand_as(ym)
    return nll[ym].double().numpy(), obj[ym].numpy()


def run_seed(a):
    import torch
    torch.set_num_threads(int(os.environ.get("SELECT_THREADS", "2")))
    import gate_future_rescore as G
    import gate_sweep_guidance as GS
    from projects.mmdet3d_plugin.models.common.lang_cond_gaussian import rescore_splat_cond, inv_softplus, scales_from_raw
    t0 = time.time()
    ga = argparse.Namespace(config=CONFIG)
    pd = GS.setup(ga)
    torch.set_num_threads(int(os.environ.get("SELECT_THREADS", "2")))
    # 이 저장소의 도구(dump_query_feats.py / select_splat_rescore.py)가 만든 로컬 기록(외부 입력 아님) — numpy 배열·리스트가 섞여 weights_only=False
    dump = torch.load(a.dump, map_location="cpu", weights_only=False)
    smoke = bool(a.fake_feats) or bool(dump.get("smoke")) or bool(a.max_samples)
    if smoke and not a.allow_smoke:
        raise SystemExit("스모크(가짜 특징·max_samples·스모크 기록)는 --allow_smoke 에서만 — 판정에 쓰지 않는다")
    if not a.fake_feats:
        rdf = dump.get("ref_diff", {})
        if dump.get("ref_dump") is None or rdf.get("plan_mismatch", 1) != 0 or rdf.get("max_abs", 1.0) > 1e-4 \
                or rdf.get("n", 0) != dump["n"]:
            raise SystemExit(f"기록이 기존 select_splat_rescore 기록과 같지 않다(§0.2 재현 조건): {rdf}")
        sel_dir = os.path.dirname(dump["ref_dump"])
    else:
        sel_dir = os.path.dirname(a.dump)
    sel = json.load(open(os.path.join(sel_dir, "selection.json")))
    ch = sel["choice"]
    if ch["rescore_mode"] != "splat":
        raise SystemExit("기준 선택이 splat 이 아니다")
    sv, lam = ch["splat_sigma_v"], ch["splat_penalty"]
    infos = pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"), "rb"))["infos"]   # 로컬 info
    S = [s for s in dump["samples"] if s["fut"] is not None]
    if a.max_samples:
        S = S[:a.max_samples]
    if a.fake_feats:
        for s in S:
            s["feat"] = fake_feat(s, a.fake_feats, infos)
    if any(infos[s["idx"]]["token"] != s["token"] for s in S):
        raise RuntimeError("기록 색인 ↔ info 토큰 불일치")
    N = len(S)
    scenes = np.array([infos[s["idx"]]["scene_token"] for s in S])
    usc = list(dict.fromkeys(scenes.tolist())); half = np.array([usc.index(x) % 2 for x in scenes])
    # ---- B 기준(표본별) + 새 함수 동치 검사
    logp, PB, COL, L2, RS = [], [], [], [], []
    n_eq_fail = 0
    with torch.no_grad():
        for s in S:
            cls, reg, gt, gc, col, l2, ps, rs = GS.per_sample_base(pd, s, sv, lam)
            r = s["cmd_rec"]
            if r["conf"].numel():
                _, pm = rescore_splat_cond(pd, cls.clone(), reg, r["mcls"][None], r["mreg"][None], r["anchors"][None], r["conf"][None],
                                           penalty=lam, sigma_v=sv)
                n_eq_fail += int(not torch.equal(pm[0], ps))
            logp.append(torch.nn.functional.logsigmoid(cls[0])); PB.append(ps); COL.append(col); L2.append(l2); RS.append(rs)
    if n_eq_fail:
        raise RuntimeError(f"rescore_splat_cond(끔) ≠ rescore_splat 인 표본 {n_eq_fail} — 동치 깨짐")
    logp = torch.stack(logp); PB = torch.stack(PB); COL = torch.stack(COL); L2 = torch.stack(L2)

    def metrics(selv, idx=None):
        idx = torch.arange(N) if idx is None else torch.as_tensor(idx)
        return GS.cum(L2[idx, selv[idx]].mean(0)), GS.cum(COL[idx, selv[idx]].mean(0))

    def choose(P, lt):
        return (logp + lt * torch.log((1 - P).clamp_min(1e-6))).argmax(1)
    b_sel = choose(PB, lam)
    if int((b_sel != torch.tensor(RS)).sum()):
        raise RuntimeError("B 선택 ≠ rescore_splat argmax")
    base = metrics(b_sel)
    if not smoke:
        ref = [t for t in sel["table"] if t["mode"] == "splat" and t["sigma_v"] == sv and t["penalty"] == lam][0]
        if abs(base[0] - ref["L2"]) > 1e-6 or abs(base[1] - ref["col"]) > 1e-9:
            raise RuntimeError(f"B 재현 실패 {base} vs {ref}")
    print(f"[B] σ_v {sv} λ {lam}: L2 {base[0]:.4f} col {100 * base[1]:.4f}% (N {N}, {time.time() - t0:.0f}s)", flush=True)
    # ---- 물체 텐서
    O, ptr = build(S, infos, pd)
    obj_sample = np.repeat(np.arange(N), np.diff(ptr))
    obj_half = half[obj_sample]
    tau = DT * torch.arange(1, T_STEPS + 1, dtype=torch.float32)
    init0 = inv_softplus(torch.tensor([0.45, 0.5, 0.45, 0.5]))
    preds = {}       # arm -> h(맞춘 절반) -> (raw, delta)
    hist = {}
    for h in (0, 1):
        # 수정(2026-11-28, 문서 §9-1): 맞춤 절반 장면을 다시 나눠 20 % 를 내부 검증(조기 종료)으로 — 규칙: 그 절반 안 장면 순서 색인 % 5 == 0
        fit_sc = [x for x in usc if half[np.where(scenes == x)[0][0]] == h]
        inner_sc = set(fit_sc[0::5])
        obj_inner = np.array([scenes[k] in inner_sc for k in obj_sample])
        oix = torch.as_tensor(np.where((obj_half == h) & ~obj_inner)[0])
        iix = torch.as_tensor(np.where((obj_half == h) & obj_inner)[0])
        gm, gh = fit("G", O, oix, 0, init0, tau, iix)
        preds.setdefault("G", {})[h] = predict(gm, O, "G"); hist[f"G_h{h}"] = gh
        g_raw = gm.raw.detach().clone(); g_delta = float(gm.delta.detach())
        for arm in ("M", "L"):
            outs = []
            for sd in HEAD_SEEDS:
                m, hh = fit(arm, O, oix, sd, (g_raw, g_delta), tau, iix)
                outs.append(predict(m, O, arm)); hist[f"{arm}_h{h}_s{sd}"] = hh
            preds.setdefault(arm, {})[h] = (torch.stack([o[0] for o in outs]).mean(0), torch.stack([o[1] for o in outs]).mean(0))
        print(f"[맞춤 절반 {h}] G raw {g_raw.tolist()} δ {g_delta:.3f} ({time.time() - t0:.0f}s)", flush=True)
    # ---- 표본별 P
    def P_of(raw, delta):
        out = torch.zeros(N, logp.shape[1])
        with torch.no_grad():
            for n, s in enumerate(S):
                o0, o1 = ptr[n], ptr[n + 1]
                if o1 == o0:
                    continue
                r = s["cmd_rec"]
                _, pm = rescore_splat_cond(pd, r["cls"][None].float(), r["reg"][None, :, :T_STEPS].float(), r["mcls"][None], r["mreg"][None],
                                           r["anchors"][None], r["conf"][None], penalty=1.0, raw_scale=raw[o0:o1][None],
                                           w_delta=delta[o0:o1][None])
                out[n] = pm[0]
        return out
    y = (COL.amax(-1) > 0).flatten().numpy()
    boots = GS.scene_boot(scenes, logp.shape[1], N_BOOT)
    res = dict(meta=dict(dump=a.dump, sigma_v=sv, penalty=lam, n_eval=N, n_obj=int(ptr[-1]), n_matched=int(O["mt"].sum()),
                         n_pos_pairs=int(y.sum()), smoke=smoke, fake_feats=a.fake_feats, train=TRAIN, head_seeds=HEAD_SEEDS,
                         split="train 부분집합 stride 4(val 미사용)", qwen_layer=int(S[0]["feat"]["qwen_layer"]) if N else None),
               B=dict(L2=base[0], col=base[1]), arms={}, hist=hist)
    Pcross = {}
    nll_pts = {}
    pt_scene = None
    for arm in ("G", "M", "L"):
        Ph = {h: P_of(*preds[arm][h]) for h in (0, 1)}
        Pc = torch.where(torch.as_tensor(half)[:, None] == 0, Ph[1], Ph[0])   # 표본은 다른 절반에서 맞춘 모델로
        Pcross[arm] = Pc
        chosen = {}
        final = b_sel.clone()
        for h in (0, 1):
            ixs = np.where(half == h)[0]; ixe = np.where(half != h)[0]
            b0 = metrics(b_sel, ixs)
            feas = []
            for lt in PENALTY:
                l2, col = metrics(choose(Ph[h], lt), ixs)
                if l2 <= b0[0] and col <= b0[1]:
                    feas.append((col, l2, lt))
            lt_star = min(feas)[2] if feas else None
            chosen[f"select_on_half{h}"] = lt_star
            if lt_star is not None:
                final[torch.as_tensor(ixe)] = choose(Ph[h], lt_star)[torch.as_tensor(ixe)]
        l2f, colf = metrics(final)
        # 맞추지 않은 절반 NLL(점별)
        rawc = torch.where(torch.as_tensor(obj_half)[:, None] == 0, preds[arm][1][0], preds[arm][0][0])
        nll, obj = point_nll(rawc, O, tau)
        nll_pts[arm] = nll
        if pt_scene is None:
            pt_scene = scenes[obj_sample[obj]]
        dcl = torch.where(torch.as_tensor(obj_half) == 0, preds[arm][1][1], preds[arm][0][1])
        pe = torch.sigmoid(torch.logit(O["conf"].clamp(1e-6, 1 - 1e-6)) + dcl)
        bce = float(torch.nn.functional.binary_cross_entropy(pe, O["mt"].float()))
        sp, so = scales_from_raw(rawc, tau)
        g = dict(crossfit=dict(chosen=chosen, L2=l2f, col=colf, dL2=l2f - base[0], dcol=colf - base[1],
                               n_changed=int((final != b_sel).sum())),
                 auroc=G.auroc(Pc.flatten().numpy(), y), d_auroc_vs_B=G.auroc(Pc.flatten().numpy(), y) - G.auroc(PB.flatten().numpy(), y),
                 d_auroc_vs_B_ci95=GS.boot_auc_diff(boots, Pc.flatten().numpy(), PB.flatten().numpy(), y),
                 heldout_nll=float(nll.mean()), heldout_exist_bce=bce,
                 s_par_3s_mean=float(sp[:, -1].mean()), s_perp_3s_mean=float(so[:, -1].mean()))
        res["arms"][arm] = g
        print(f"[{arm}] 교차 ΔL2 {g['crossfit']['dL2']:+.5f} Δcol {g['crossfit']['dcol']:+.6f} AUROC {g['auroc']:.4f} "
              f"Δ vs B {g['d_auroc_vs_B']:+.4f} {g['d_auroc_vs_B_ci95']} NLL {g['heldout_nll']:.4f} BCE {bce:.4f} "
              f"s∥/s⊥(3 s) {g['s_par_3s_mean']:.2f}/{g['s_perp_3s_mean']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    res["B"]["auroc"] = G.auroc(PB.flatten().numpy(), y)
    # 갈래 대비: 언어(L − M), 질의 조건(M − G)
    us, inv = np.unique(pt_scene, return_inverse=True)
    rng = np.random.default_rng(0)
    bidx = [rng.integers(0, len(us), len(us)) for _ in range(N_BOOT)]

    def nll_diff_ci(a_, b_):
        d = nll_pts[a_] - nll_pts[b_]
        ssum = np.bincount(inv, weights=d, minlength=len(us)); scnt = np.bincount(inv, minlength=len(us)).astype(float)
        v = np.array([ssum[b].sum() / scnt[b].sum() for b in bidx])
        return float(d.mean()), [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    for x_, y_ in (("L", "M"), ("M", "G"), ("L", "G")):
        dn, ci = nll_diff_ci(x_, y_)
        res[f"{x_}_minus_{y_}"] = dict(
            d_nll=dn, d_nll_ci95=ci,
            d_auroc=G.auroc(Pcross[x_].flatten().numpy(), y) - G.auroc(Pcross[y_].flatten().numpy(), y),
            d_auroc_ci95=GS.boot_auc_diff(boots, Pcross[x_].flatten().numpy(), Pcross[y_].flatten().numpy(), y),
            d_L2_crossfit=res["arms"][x_]["crossfit"]["L2"] - res["arms"][y_]["crossfit"]["L2"],
            d_col_crossfit=res["arms"][x_]["crossfit"]["col"] - res["arms"][y_]["crossfit"]["col"])
        print(f"[{x_} − {y_}] ΔNLL {dn:+.4f} {ci} ΔAUROC {res[f'{x_}_minus_{y_}']['d_auroc']:+.4f} "
              f"{res[f'{x_}_minus_{y_}']['d_auroc_ci95']}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"[완료] {a.out} ({time.time() - t0:.0f}s)")


def verdict(a):
    """§0.5 판정(시드 3 개)."""
    R = [json.load(open(p)) for p in a.jsons]
    if len(R) != 3 or (any(r["meta"]["smoke"] for r in R) and not a.allow_smoke):
        raise SystemExit("판정은 스모크가 아닌 시드 3 개로만")
    out = {}
    for arm in ("L", "M", "G"):
        g1 = sum(r["arms"][arm]["d_auroc_vs_B_ci95"][0] > 0 for r in R) >= 2
        dl2 = float(np.mean([r["arms"][arm]["crossfit"]["dL2"] for r in R]))
        dcol = float(np.mean([r["arms"][arm]["crossfit"]["dcol"] for r in R]))
        g2 = dl2 <= 0 and dcol <= 0 and (dl2 < 0 or dcol < 0)
        out[arm] = dict(G1_auroc_vs_B=g1, G2_end_metric=g2, mean_dL2=dl2, mean_dcol=dcol, PASS_method=bool(g1 and g2))
    # 수정(2026-11-28, 문서 §9-2): 가짜 잡음 특징 도구 시험에서 L−M ΔNLL −0.021 (CI 상한 −0.006) 로 종전 G3a 가 거짓 통과 →
    #   L 이 M 과 G 둘 다보다 낮고(CI 상한 < 0) L−M 점추정 ≤ −0.05 nats 여야 한다.
    g3a = sum(r["L_minus_M"]["d_nll_ci95"][1] < 0 and r["L_minus_G"]["d_nll_ci95"][1] < 0 and r["L_minus_M"]["d_nll"] <= G3A_MARGIN
              for r in R) >= 2
    g3b = sum(r["L_minus_M"]["d_auroc_ci95"][0] > 0 for r in R) >= 2
    out["G3a_lang_nll"] = g3a; out["G3b_lang_auroc"] = g3b
    out["G4_query_vs_global_nll(보고)"] = sum(r["M_minus_G"]["d_nll_ci95"][1] < 0 for r in R) >= 2
    if out["L"]["PASS_method"] and g3a and g3b:
        out["decision"] = "PASS_LANG — 모델 안 머리 학습(언어/가림 두 갈래) GPU 제안"
    elif g3a and g3b:   # 수정(2026-11-28, 문서 §9-3): 언어가 보정(NLL·AUROC)만 낫고 끝 지표는 못 바꾼 경우를 따로 둔다(심은 신호 도구 시험이 이 경우)
        out["decision"] = "LANG_CAL_ONLY — 언어가 물체 불확실성 보정은 개선, 계획 끝 지표 이득 없음(계획 개선 주장 금지)"
    elif out["L"]["PASS_method"] or out["M"]["PASS_method"]:
        out["decision"] = "PASS_STUDENT_ONLY — 물체별 Σ·w 는 도움, 언어 기여 증거 없음(언어 주장 금지)"
    else:
        out["decision"] = "FAIL — 사후 탐침으로는 이득 없음(고정 판독 한계는 §0.6), 이 갈래 중단"
    json.dump(dict(verdict=out, jsons=a.jsons), open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dump", required=True); r.add_argument("--out", required=True)
    r.add_argument("--max_samples", type=int, default=0)
    r.add_argument("--fake_feats", choices=["noise", "planted"], default=None)
    r.add_argument("--allow_smoke", action="store_true")
    v = sub.add_parser("verdict")
    v.add_argument("--jsons", nargs=3, required=True); v.add_argument("--out", required=True)
    v.add_argument("--allow_smoke", action="store_true", help="도구 시험 전용")
    a = ap.parse_args()
    if a.cmd == "verdict":
        verdict(a)
    else:
        run_seed(a)


if __name__ == "__main__":
    main()

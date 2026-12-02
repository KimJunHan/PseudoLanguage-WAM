# 수정(2026-11-25): 사용자 지시 "언어 세계 모델 확장 — (3) 확산 계획기 결합, train 부분집합 관문" — 새 파일(CPU 전용).
"""교사 미래 위치(1/2/3 s)를 시간 색인 Gaussian 충돌 핵으로 splat rescore 에 더하면(추론 전용, 결합 (a)) 계획 후보 선택이 나아지는가.
판정 규칙은 docs/teacher_world_model_ext_20261125.md §5.2(사전 등록) — 여기 구현과 같다.

재추론이 필요 없다: tools/select_splat_rescore.py dump 가 이미 train 부분집합(장면 4 번째마다, 7,034 표본)에서 rescore 입력
(명령 묶음 16 모드 logit·궤적, 검출·모션)과 GT 미래 상자를 기록했다(rescore 는 계획 후처리라 다음 프레임에 영향 없음 → 기록으로 정확 재현).
보고 모델 = nuScenes 최종(이전 최종 MCMC SFT 시드 0/1/2 EMA, results/eval_prevfinal_m{0,1,2}_ema_det_sel) + 각 시드가 train 으로 고른 splat (σ_v, λ).

갈래(교사 칸 원천 × 미래 사용)
  teacher_fut    : 현 2B 교사 답(fold 밖 생성) 칸, 1/2/3 s 변위 사용, σ(t)·존재 확률 = train 나머지에서 잰 값(teacher_error_stats_trainrest.json)
  teacher_static : 같은 칸, 변위 0(현재 위치 고정) — 미래 정보의 몫을 가르는 대조
  oracle_fut     : 정답 라벨 칸(같은 8 칸 선택 규칙·0.1 m 양자화, GT 미래), σ = 0.1 m, 존재 확률 1 — 칸 형식이 완벽할 때의 상한
  oracle_static  : 정답 라벨 칸, 변위 0
점수 = log σ(logit) + λ log(1 − P_S) + λ_T log(1 − P_T)   (P_S = 현 splat, λ·σ_v = 시드별 train 선택값, λ_T = 0 이면 현 선택과 같아야 함 — 검사)
지표
  G1 판별: (표본, 모드) 쌍의 GT 충돌(평가기와 같은 single_coll, GT 자차 충돌 시점 제외, 6 시점 중 하나라도) 을 max_t P 로 가르는 AUROC.
     ΔAUROC = AUROC(1 − (1 − P_S)(1 − P_T)) − AUROC(P_S),  미래 몫 = AUROC(S∪T_fut) − AUROC(S∪T_static). 장면 붓스트랩 1,000 회.
  G2 끝 지표: λ_T ∈ {0, 0.25, 0.5, 1, 2, 4} 를 장면 절반 교차 맞춤(한쪽에서 고르고 다른 쪽에서 잼, 규칙 = select_splat_rescore 와 같음)으로 정해
     L2 avg·obj_box_col avg(평가기 누적 평균) — λ_T = 0(현 splat) 대비.
사용: PYTHONPATH=. python tools/teacher_world_model/gate_future_rescore.py --out results/teacher_world_model_20261125/gate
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
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))

DUMPS = [f"results/eval_prevfinal_m{s}_ema_det_sel/splat_rescore_trainsel" for s in (0, 1, 2)]
CONFIG = "configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py"
LAMBDA_T = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
ARMS = ["teacher_fut", "teacher_static", "oracle_fut", "oracle_static"]
ORACLE_SIGMA = 0.1
N_BOOT = 1000
SEC_A = {"front": 0, "front-left": 1, "left": 2, "back-left": 3, "back": 4, "back-right": 5, "right": 6, "front-right": 7}


def head_cs(h):
    if h is None:
        return (0.0, 0.0)
    a = np.pi / 2 + SEC_A[h] * np.pi / 4          # build_teacher_geom.head_vec 와 같은 규약
    return (float(np.cos(a)), float(np.sin(a)))


def slots_from_objs(objs):
    """parse_answer 칸 → 배열(A ≤ 8). 미래가 하나라도 <na> 이면 그 칸은 변위 0(정지)로 두고 moving=False(교사 칸 기준) — 개수 보고."""
    A = len(objs)
    xy = np.zeros((A, 2), np.float32); fut = np.zeros((A, 3, 2), np.float32); lw = np.zeros((A, 2), np.float32)
    hc = np.zeros((A, 2), np.float32); mv = np.zeros(A, bool); cls = []
    nafut = 0
    for k, o in enumerate(objs):
        xy[k] = (o["lat"], o["lon"]); lw[k] = (o["length"], o["width"]); hc[k] = head_cs(o["heading"])
        if all(p is not None for p in o["fut"]):
            fut[k] = np.asarray(o["fut"], np.float32)
            mv[k] = o["motion"] == "moving"
        else:
            nafut += 1
        cls.append(o["name"])
    return dict(xy=xy, fut=fut, lw=lw, hc=hc, mv=mv, cls=cls, nafut=nafut)


def load_slots(tokens):
    import common_v2 as C2
    tok = set(tokens)
    T, L = {}, {}
    for f in ("teacher_A.jsonl", "teacher_B.jsonl"):
        for line in open(os.path.join(ROOT, "data/nuscenes/laq_cache/_index", f)):
            r = json.loads(line)
            if r["token"] in tok:
                T[r["token"]] = slots_from_objs(C2.parse_answer(r["gen_text"])["objects"])
    for line in open(os.path.join(ROOT, "data/vla_teacher/v2/teacher_gt_train.jsonl")):
        r = json.loads(line)
        if r["token"] in tok:
            L[r["token"]] = slots_from_objs(C2.parse_answer(r["answer"])["objects"])
    if tok - set(T) or tok - set(L):
        raise RuntimeError(f"교사/라벨 답 없는 표본 {len(tok - set(T))}/{len(tok - set(L))}")
    return T, L


def auroc(score, y):
    from scipy.stats import rankdata
    y = np.asarray(y, bool); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dumps", nargs="+", default=DUMPS)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--stats", default="results/teacher_world_model_20261125/teacher_error_stats_trainrest.json")
    ap.add_argument("--max_samples", type=int, default=0, help=">0 이면 표본 일부만 — 도구 시험 전용(결과에 smoke 표시)")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("SELECT_THREADS", "8")))
    from mmcv.utils import build_from_cfg
    from mmdet.core.bbox.builder import BBOX_CODERS
    from tools.eval_nusc_planning import single_coll
    from tools.select_splat_rescore import _setup
    from projects.mmdet3d_plugin.models.common.gaussian_splat import box_cov, traj_yaw
    from projects.mmdet3d_plugin.models.common import teacher_future_splat as TF

    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    stats = json.load(open(a.stats))
    if stats.get("smoke"):
        raise SystemExit("오차 통계가 스모크 산출물이다")
    sig_tab = TF.sigma_table_from_stats(stats)
    presence = {c: v["precision_2m"] for c, v in stats["presence"].items()}
    cfg = _setup(a.config)
    pdcfg = dict(cfg.model.head.onedecoder_head.plan_decoder)
    pdcfg.update(rescore_mode="box", splat_sigma_v=None, splat_penalty=None)
    pd = build_from_cfg(pdcfg, BBOX_CODERS)
    infos = pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"), "rb"))["infos"]
    T_STEPS = 6
    tt = torch.arange(1, T_STEPS + 1, dtype=torch.float32) * 0.5
    out = dict(meta=dict(dumps=a.dumps, config=a.config, sigma_tab=sig_tab, presence=presence, oracle_sigma=ORACLE_SIGMA,
                         lambda_t=LAMBDA_T, smoke=bool(a.max_samples), split="train 부분집합 stride 4(val 미사용)"), seeds={})
    slots = None
    for dpath in a.dumps:
        dump = torch.load(os.path.join(dpath, "dump.pt"), map_location="cpu", weights_only=False)
        sel = json.load(open(os.path.join(dpath, "selection.json")))
        ch = sel["choice"]
        if ch["rescore_mode"] != "splat":
            raise SystemExit(f"{dpath}: 선택이 splat 이 아님 — 기준 정의가 다르다")
        sv, lam = ch["splat_sigma_v"], ch["splat_penalty"]
        if dump["scene_stride"] != stats.get("stride"):   # 수정(2026-11-25): 검토 B — 오차 통계 집합(부분집합 밖)과 같은 stride 여야 겹치지 않는다
            raise SystemExit(f"dump stride {dump['scene_stride']} != 오차 통계 stride {stats.get('stride')}")
        S = [s for s in dump["samples"] if s["fut"] is not None]
        if a.max_samples:
            S = S[:a.max_samples]
        if slots is None:
            slots = load_slots([s["token"] for s in dump["samples"]])
            print(f"[칸 적재] ({time.time() - t0:.0f}s)", flush=True)
        T_sl, L_sl = slots
        scenes = np.array([infos[s["idx"]]["scene_token"] for s in S])
        if any(infos[s["idx"]]["token"] != s["token"] for s in S):
            raise RuntimeError("dump 색인 ↔ info 토큰 불일치")
        logp, PS, COL, L2 = [], [], [], []
        PT = {arm: [] for arm in ARMS}
        nafut = {arm: 0 for arm in ARMS}   # 수정(2026-11-25): 검토 B — 미래 <na> 칸(변위 0·정지 σ 로 둔 칸) 수 보고
        rs_sel = []                        # 수정(2026-11-25): 검토 B — 표본별 기준 선택(rescore_splat argmax) 검사용
        dim_scale = 1.1
        with torch.no_grad():
            for s in S:
                r = s["cmd_rec"]
                cls, reg = r["cls"][None].float(), r["reg"][None, :, :T_STEPS].float()
                gt = torch.as_tensor(s["gt"])
                gc = single_coll(gt, s["fut"])
                COL.append(torch.stack([(single_coll(reg[0, k].clone(), s["fut"]) & ~gc).float() for k in range(reg.shape[1])]))
                L2.append(torch.sqrt(((reg[0] - gt[None]) ** 2).sum(-1)))
                if r["conf"].numel():
                    sc_rs, _ = pd.rescore_splat(cls.clone(), reg, r["mcls"][None], r["mreg"][None], r["anchors"][None], r["conf"][None],
                                                sigma_v=sv, penalty=lam)
                    ps = pd._splat_last_P[0]
                    rs_sel.append(int(sc_rs[0].argmax()))
                else:
                    ps = torch.zeros(reg.shape[1])
                    rs_sel.append(int(cls[0].argmax()))
                PS.append(ps); logp.append(torch.nn.functional.logsigmoid(cls[0]))
                # 자차 상자(rescore_splat 와 같은 규칙)
                ego_cat = torch.cat([reg.new_zeros(1, reg.shape[1], 1, 2), reg], -2)
                ego_yaw = traj_yaw(ego_cat, pd.ego_start_yaw, 0.5)[..., 1:]
                ego_xy = reg + pd.rescore_ego_offset * torch.stack([torch.cos(ego_yaw), torch.sin(ego_yaw)], -1)
                ego_cov = box_cov(pd.ego_size[0] * dim_scale, pd.ego_size[1] * dim_scale, ego_yaw)
                for arm in ARMS:
                    src = T_sl if arm.startswith("teacher") else L_sl
                    z = src[s["token"]]
                    if len(z["cls"]) == 0:
                        PT[arm].append(torch.zeros(reg.shape[1])); continue
                    xy = torch.as_tensor(z["xy"])[None]; fut = torch.as_tensor(z["fut"])[None]
                    if arm.endswith("static"):
                        fut = torch.zeros_like(fut)
                    lw = torch.as_tensor(z["lw"])[None]; hc = torch.as_tensor(z["hc"])[None]; mv = torch.as_tensor(z["mv"])[None]
                    tab = sig_tab if arm.startswith("teacher") else {"mov": [ORACLE_SIGMA] * 4, "sta": [ORACLE_SIGMA] * 4}
                    mu, cov, sg = TF.teacher_agent_gaussians(xy, fut, lw[..., 0], lw[..., 1], hc, mv, tt, tab)
                    if arm.startswith("teacher"):
                        if any(presence.get(c) is None for c in z["cls"]):   # 수정(2026-11-25): 검토 B — 모르는 클래스는 0 으로 두지 않고 멈춤
                            raise KeyError(f"존재 확률 없는 클래스 {z['cls']}")
                        w = torch.tensor([[presence[c] for c in z["cls"]]])
                    else:
                        w = torch.ones(1, len(z["cls"]))
                    nafut[arm] += z["nafut"]
                    P = TF.teacher_collision_prob(ego_xy, ego_cov, mu, cov, sg, w)
                    PT[arm].append(P[0].max(-1).values)
        logp = torch.stack(logp); PS = torch.stack(PS); COL = torch.stack(COL); L2 = torch.stack(L2)   # (N,16), (N,16,T)
        PT = {k: torch.stack(v) for k, v in PT.items()}
        N = len(S); ar = torch.arange(N)

        def metrics(selv, idx=None):
            idx = torch.arange(N) if idx is None else idx
            l2 = L2[idx, selv[idx]].mean(0); col = COL[idx, selv[idx]].mean(0)
            cum = lambda v: (float(v[:2].mean()) + float(v[:4].mean()) + float(v[:6].mean())) / 3  # noqa: E731
            return cum(l2), cum(col)

        def select(arm, lt):
            sc = logp + lam * torch.log((1 - PS).clamp_min(1e-6))
            if lt:
                sc = sc + lt * torch.log((1 - PT[arm]).clamp_min(1e-6))
            return sc.argmax(1)
        # 검사: λ_T = 0 → 시드 선택 표의 splat 값과 같아야 한다(평가 가능한 전 표본일 때)
        base_sel = select(ARMS[0], 0.0)
        mism = int((base_sel != torch.tensor(rs_sel)).sum())
        if mism:   # 수정(2026-11-25): 검토 B — 표본별로 배포 선택(rescore_splat argmax)과 같아야 한다
            raise RuntimeError(f"λ_T=0 표본별 선택이 rescore_splat 과 {mism} 표본에서 다르다")
        base = metrics(base_sel)
        ref = [t for t in sel["table"] if t["mode"] == "splat" and t["sigma_v"] == sv and t["penalty"] == lam][0]
        if not a.max_samples and (abs(base[0] - ref["L2"]) > 1e-6 or abs(base[1] - ref["col"]) > 1e-9):
            raise RuntimeError(f"λ_T=0 재현 실패: {base} vs 선택 표 {ref['L2']}, {ref['col']}")
        y = (COL.amax(-1) > 0).flatten().numpy()
        sc_rep = np.repeat(scenes, PS.shape[1])
        us, inv = np.unique(sc_rep, return_inverse=True)
        rng = np.random.default_rng(0)
        boots = [rng.integers(0, len(us), len(us)) for _ in range(N_BOOT)]
        members = [np.where(inv == u)[0] for u in range(len(us))]
        ps = PS.flatten().numpy()

        def boot_auc_diff(sa, sb):
            d = []
            for b in boots:
                ix = np.concatenate([members[u] for u in b])
                d.append(auroc(sa[ix], y[ix]) - auroc(sb[ix], y[ix]))
            d = np.asarray(d)
            if np.isnan(d).mean() > 0.01:   # 양성 쌍이 없는 붓스트랩 표본이 1 % 넘으면 멈춘다(1 % 이하는 nanpercentile 로 빼고 개수를 세 번째 값으로 기록)
                raise RuntimeError(f"붓스트랩 AUROC 정의 안 됨 비율 {np.isnan(d).mean():.3f} — 양성 쌍이 너무 적다")
            return [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5)), int(np.isnan(d).sum())]
        res = dict(sigma_v=sv, penalty=lam, n_eval=N, nafut_slots=nafut, n_pairs=int(len(y)), n_pos_pairs=int(y.sum()),
                   n_samples_any_pos=int((COL.amax(-1).amax(-1) > 0).sum()), base_splat=dict(L2=base[0], col=base[1]),
                   auroc_S=auroc(ps, y), arms={})
        comb = {arm: (1 - (1 - PS) * (1 - PT[arm])).flatten().numpy() for arm in ARMS}
        # 장면 절반(교차 맞춤)
        usc = list(dict.fromkeys(scenes.tolist()))
        half = np.array([usc.index(s) % 2 for s in scenes])
        for arm in ARMS:
            pt = PT[arm].flatten().numpy()
            g = dict(auroc_T=auroc(pt, y), auroc_SuT=auroc(comb[arm], y))
            g["d_auroc"] = g["auroc_SuT"] - res["auroc_S"]
            g["d_auroc_ci95"] = boot_auc_diff(comb[arm], ps)
            if arm.endswith("fut"):
                st = comb[arm.replace("fut", "static")]
                g["future_part"] = g["auroc_SuT"] - auroc(st, y)
                g["future_part_ci95"] = boot_auc_diff(comb[arm], st)
            table = []
            for lt in LAMBDA_T:
                sv_ = select(arm, lt)
                l2, col = metrics(sv_)
                table.append(dict(lambda_t=lt, L2=l2, col=col, n_changed=int((sv_ != select(arm, 0.0)).sum())))
            g["table_full_inspection_only"] = table
            # 교차 맞춤: 절반 h 에서 고른 λ_T 를 다른 절반에 적용
            chosen = {}
            final = select(arm, 0.0).clone()
            for h in (0, 1):
                idx_s = torch.as_tensor(np.where(half == h)[0]); idx_e = torch.as_tensor(np.where(half != h)[0])
                b0 = metrics(select(arm, 0.0), idx_s)
                feas = []
                for lt in LAMBDA_T[1:]:
                    l2, col = metrics(select(arm, lt), idx_s)
                    if l2 <= b0[0] and col <= b0[1]:
                        feas.append((col, l2, lt))
                lt_star = min(feas)[2] if feas else 0.0
                chosen[f"select_on_half{h}"] = lt_star
                final[idx_e] = select(arm, lt_star)[idx_e]
            l2f, colf = metrics(final)
            g["crossfit"] = dict(chosen=chosen, L2=l2f, col=colf, dL2=l2f - base[0], dcol=colf - base[1],
                                 n_changed=int((final != select(arm, 0.0)).sum()))
            res["arms"][arm] = g
            print(f"[{os.path.basename(os.path.dirname(dpath))}] {arm}: AUROC S {res['auroc_S']:.4f} T {g['auroc_T']:.4f} "
                  f"S∪T {g['auroc_SuT']:.4f} Δ {g['d_auroc']:+.4f} {g['d_auroc_ci95']} | 교차 맞춤 ΔL2 {g['crossfit']['dL2']:+.5f} "
                  f"Δcol {g['crossfit']['dcol']:+.6f} ({time.time() - t0:.0f}s)", flush=True)
        out["seeds"][dpath] = res
    # 판정(§5.2)
    seeds = list(out["seeds"].values())
    verdict = {}
    for arm in ("teacher_fut", "oracle_fut"):
        if len(seeds) != 3:
            raise SystemExit("판정 규칙(§5.2)은 시드 3 개 기준이다")
        g1 = sum(r["arms"][arm]["d_auroc_ci95"][0] > 0 for r in seeds) >= 2
        g1f = sum(r["arms"][arm]["future_part_ci95"][0] > 0 for r in seeds) >= 2
        dl2 = float(np.mean([r["arms"][arm]["crossfit"]["dL2"] for r in seeds]))
        dcol = float(np.mean([r["arms"][arm]["crossfit"]["dcol"] for r in seeds]))
        g2 = dl2 <= 0.002 and dcol <= 0.0
        verdict[arm] = dict(G1_discrimination=g1, G1_future_part=g1f, G2_end_metric=g2, mean_dL2=dl2, mean_dcol=dcol,
                            PASS=bool(g1 and g1f and g2))
    out["verdict"] = verdict
    json.dump(out, open(os.path.join(a.out, "gate.json"), "w"), indent=1, ensure_ascii=False)
    print("판정:", json.dumps(verdict, ensure_ascii=False))


if __name__ == "__main__":
    main()

# 수정(2026-11-26): 사용자 지시 "지도 쪽을 따로 맡을 작업 — 언어 기반 확산으로 지도 mAP 개선" — 새 파일.
#   (1) diag : 지도 격차 진단(클래스 × 앞뒤 거리 구간 × 문턱 0.5/1.0/1.5 m AP, 위치 오차 몫·놓친 GT 몫). CPU.
#   (2) probe: 교사 캐시가 학생 지도 오차(저점수 예측 참·거짓, 정합 예측의 꼭짓점 잔차, 놓친 GT)를 학생 자체 특징 너머로 예측하는가. CPU.
#   규칙은 docs/nusc_map_lang_diffusion_20261126.md §2 에 측정 전 고정. 통계 도구(겹 분할·PCA·로지스틱·릿지·붓스트랩)는
#   관문 B(tools/teacher2b_geom/residual_probe.py)의 함수를 그대로 부른다(같은 판정 방식).
"""사용
  CUDA_VISIBLE_DEVICES="" python tools/nusc_map_diffusion/map_probe.py diag  --pred <results.pkl> --out <json>
  CUDA_VISIBLE_DEVICES="" python tools/nusc_map_diffusion/map_probe.py probe --pred <results.pkl> --out <json>"""
import argparse
import json
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from shapely.geometry import LineString

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot"))
sys.path.insert(0, str(ROOT / "tools/teacher2b_geom"))
from eval_pcg import _CPU  # noqa: E402
import residual_probe as RP  # noqa: E402

MAP_CLASSES = ["ped_crossing", "divider", "boundary"]
THRS = (0.5, 1.0, 1.5)
NPT = 100                      # 평가는 200 점 보간; 진단·탐침은 100 점(차이 무시할 수준, 속도)
GROUND_Z = -1.84023            # 라이다 좌표 지면 높이(config map_deformable ground_height 와 같음)
Y_BINS = ((0, 10), (10, 20), (20, 30.01))   # 중심의 앞뒤 거리 |y| (roi 60 m → ±30 m)
HI = 0.3                       # 고점수 문턱(관문 B 와 같은 값)
MAP_TEACHER = ROOT / "data/nuscenes/laq_cache/map"


def interp(v, n=NPT):
    v = np.asarray(v, np.float64)[:, :2]
    line = LineString(v)
    if line.length == 0:
        return np.repeat(v[:1], n, 0)
    return np.array([line.interpolate(d).coords[0] for d in np.linspace(0, line.length, n)])


def gt_lines(info):
    """평가 config 와 같은 GT: map_annos 를 LineString → simplify(0.2) → 보간. 반환 {cls: [arr(NPT,2)]}."""
    out = {}
    for c in range(3):
        out[c] = []
        for a in info["map_annos"].get(c, []):
            a = np.asarray(a, np.float64)[:, :2]
            if len(a) < 2:
                continue
            s = np.array(LineString(a).simplify(0.2, preserve_topology=True).coords)
            out[c].append(interp(s))
    return out


def chamfer_mat(P, G):
    """P (M,n,2), G (N,n,2) → (M,N) 평가식 chamfer((a→b 평균 + b→a 평균)/2)."""
    M = np.zeros((len(P), len(G)))
    for i, p in enumerate(P):
        for j, g in enumerate(G):
            d = cdist(p, g)
            M[i, j] = (d.min(1).mean() + d.min(0).mean()) / 2
    return M


def match_tpfp(scores, D, thr):
    """공식 instance_match 와 같은 탐욕 규칙(점수 내림차순, 가장 가까운 GT, 이미 덮였으면 FP)."""
    tp = np.zeros(len(scores)); fp = np.zeros(len(scores))
    if D.shape[1] == 0:
        fp[:] = 1
        return tp, fp
    mn, am = D.min(1), D.argmin(1)
    cov = np.zeros(D.shape[1], bool)
    for i in np.argsort(-scores):
        if mn[i] <= thr and not cov[am[i]]:
            cov[am[i]] = True; tp[i] = 1
        else:
            fp[i] = 1
    return tp, fp


def ap_area(tp, fp, sc, ngt):
    if ngt == 0:
        return float("nan")
    o = np.argsort(-sc)
    tp, fp = np.cumsum(tp[o]), np.cumsum(fp[o])
    rec = tp / ngt; prec = tp / np.maximum(tp + fp, 1e-12)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())


_G = {}


def pred_lines(r):
    P = [interp(v) for v in r["vectors"]]
    return np.stack(P) if P else np.zeros((0, NPT, 2)), np.asarray(r["scores"], np.float64), np.asarray(r["labels"])


# ------------------------------------------------------------------ diag
def diag_work(i):
    info, r = _G["infos"][i], _G["res"][i]["img_bbox"]
    G = gt_lines(info); P, S, L = pred_lines(r)
    out = []
    for c in range(3):
        pc = np.where(L == c)[0]
        Pc, Sc = P[pc], S[pc]
        Gc = np.stack(G[c]) if G[c] else np.zeros((0, NPT, 2))
        D = chamfer_mat(Pc, Gc)
        ycp = np.abs(Pc[:, :, 1].mean(1)) if len(Pc) else np.zeros(0)
        ycg = np.abs(Gc[:, :, 1].mean(1)) if len(Gc) else np.zeros(0)
        rec = dict(c=c, n_gt=len(Gc), tpfp={}, bins={})
        for t in THRS:
            rec["tpfp"][t] = match_tpfp(Sc, D, t) + (Sc,)
        for bi, (a, b) in enumerate(Y_BINS):
            pm, gm = (ycp >= a) & (ycp < b), (ycg >= a) & (ycg < b)
            Db = D[pm][:, gm]
            rec["bins"][bi] = dict(n_gt=int(gm.sum()), tpfp={t: match_tpfp(Sc[pm], Db, t) + (Sc[pm],) for t in THRS})
        # GT 별 가장 가까운 고점수 예측 거리(놓침·위치 오차 몫)
        hi = Sc >= HI
        rec["gt_best_hi"] = D[hi].min(0).tolist() if (hi.any() and len(Gc)) else [np.inf] * len(Gc)
        rec["gt_best_any"] = D.min(0).tolist() if (len(Pc) and len(Gc)) else [np.inf] * len(Gc)
        out.append(rec)
    return out


def run_diag(a, infos, res):
    sel = list(range(len(infos)))
    _G.update(infos=infos, res=res)
    with mp.get_context("fork").Pool(a.workers) as pool:
        parts = pool.map(diag_work, sel, chunksize=16)
    R = dict(pred=a.pred, n_samples=len(sel), classes={})
    aps = []
    for c in range(3):
        recs = [p[c] for p in parts]
        ngt = sum(x["n_gt"] for x in recs)
        cr = dict(n_gt=ngt, ap={}, bins={})
        for t in THRS:
            tp = np.concatenate([x["tpfp"][t][0] for x in recs]); fp = np.concatenate([x["tpfp"][t][1] for x in recs])
            sc = np.concatenate([x["tpfp"][t][2] for x in recs])
            cr["ap"][str(t)] = ap_area(tp, fp, sc, ngt)
        cr["ap_mean"] = float(np.mean(list(cr["ap"].values()))); aps.append(cr["ap_mean"])
        for bi, (lo, hi_) in enumerate(Y_BINS):
            nb = sum(x["bins"][bi]["n_gt"] for x in recs)
            bap = {}
            for t in THRS:
                tp = np.concatenate([x["bins"][bi]["tpfp"][t][0] for x in recs]); fp = np.concatenate([x["bins"][bi]["tpfp"][t][1] for x in recs])
                sc = np.concatenate([x["bins"][bi]["tpfp"][t][2] for x in recs])
                bap[str(t)] = ap_area(tp, fp, sc, nb)
            cr["bins"][f"{lo}-{int(hi_)}m"] = dict(n_gt=nb, ap=bap, ap_mean=float(np.nanmean(list(bap.values()))))
        bh = np.concatenate([np.asarray(x["gt_best_hi"], float) for x in recs]) if ngt else np.zeros(0)
        ba = np.concatenate([np.asarray(x["gt_best_any"], float) for x in recs]) if ngt else np.zeros(0)
        # GT 분류: 고점수 예측이 0.5 m 안(정확) / 0.5–1.5 m(위치 오차) / 1.5 m 밖이나 저점수 예측은 1.5 m 안(점수 부족) / 아무 예측도 1.5 m 밖(놓침)
        cr["gt_split"] = dict(
            hi_within_0p5=float((bh <= 0.5).mean()), hi_0p5_1p5=float(((bh > 0.5) & (bh <= 1.5)).mean()),
            low_score_only_1p5=float(((bh > 1.5) & (ba <= 1.5)).mean()), none_within_1p5=float((ba > 1.5).mean()))
        R["classes"][MAP_CLASSES[c]] = cr
        print(MAP_CLASSES[c], json.dumps(cr, ensure_ascii=False), flush=True)
    R["mAP"] = float(np.mean(aps))
    print("mAP", R["mAP"])
    return R


# ------------------------------------------------------------------ probe
def poly_feats(v):
    """학생 자체 기하 특징: 중심 x·y, |중심|, 길이, 현 방향 sin·cos, 곧음(현/길이)."""
    cx, cy = v[:, 0].mean(), v[:, 1].mean()
    seg = np.linalg.norm(np.diff(v, axis=0), axis=1).sum()
    ch = v[-1] - v[0]; chl = np.linalg.norm(ch)
    ang = np.arctan2(ch[1], ch[0])
    return [cx, cy, np.hypot(cx, cy), seg, np.sin(2 * ang), np.cos(2 * ang), chl / max(seg, 1e-6)]


def teacher_feat(H, Mh, v, info):
    """지면 위 꼭짓점 5 개를 영상 칸에 투영 → 칸 특징(중심 + 3×3 평균)의 평균, + 지도 답 토큰 평균. 투영 칸 없으면 None."""
    pts = v[np.linspace(0, len(v) - 1, 5).round().astype(int)]
    fs = []
    for p in pts:
        pt = RP.patch_of(np.array([p[0], p[1], GROUND_Z]), info)
        if pt is not None:
            fs.append(RP.feat(H, pt).astype(np.float32))
    if not fs:
        return None
    return np.concatenate([np.mean(fs, 0), Mh]).astype(np.float16)


def load_map_tok(tok):
    d = torch.load(MAP_TEACHER / f"{tok}.pt", map_location="cpu", weights_only=False)
    h = d["hidden"].float()
    m = d.get("attn_mask")
    if m is not None and m.bool().any():
        h = h[m.bool()]
    return h.mean(0).numpy()


def probe_work(i):
    infos, res, ctrl = _G["infos"], _G["res"], _G["ctrl"]
    info, r = infos[i], res[i]["img_bbox"]
    tok = info["token"]
    H = RP.load_ctx(tok); Mh = load_map_tok(tok)
    Hc = [(RP.load_ctx(infos[k]["token"]), load_map_tok(infos[k]["token"]), infos[k]) for k in ctrl[i]]
    G = gt_lines(info); P, S, L = pred_lines(r)
    scene = info["scene_token"]
    out = dict(m1=[], m2=[], m3=[], none=0)

    def tf(v):
        t = teacher_feat(H, Mh, v, info)
        if t is None:
            return None, None
        # 대조: 다른 장면 표본의 토큰을 같은 좌표(같은 캠·칸)로 — 투영은 그 표본이 아닌 이 표본의 보정값으로 해야 같은 칸이 된다
        cs = [teacher_feat(h, m, v, info) for h, m, _ in Hc]
        return t, cs

    for c in range(3):
        pc = np.where(L == c)[0]
        Pc, Sc = P[pc], S[pc]
        Gc = np.stack(G[c]) if G[c] else np.zeros((0, NPT, 2))
        D = chamfer_mat(Pc, Gc) if len(Pc) and len(Gc) else np.full((len(Pc), len(Gc)), np.inf)
        hi = np.where(Sc >= HI)[0]
        # 고점수 예측 ↔ GT 탐욕 정합(점수순, 1.5 m)
        matched_gt, matched_pred = {}, {}
        for j in hi[np.argsort(-Sc[hi])]:
            if len(Gc) == 0:
                break
            free = [g for g in range(len(Gc)) if g not in matched_gt]
            if not free:
                break
            g = free[int(np.argmin(D[j, free]))]
            if D[j, g] <= 1.5:
                matched_gt[g] = j; matched_pred[j] = g
        DH = D[hi] if len(hi) else np.zeros((0, len(Gc)))
        Dpp = chamfer_mat(Pc, Pc[hi]) if len(hi) else np.full((len(Pc), 0), np.inf)
        onehot = list(np.eye(3)[c])
        # M1: 저점수 예측(0.05 ≤ s < 0.3, 같은 클래스 고점수 예측과 1.0 m 안에 겹치지 않음) → 아직 정합 안 된 GT 와 1.0 m 안이면 참
        for j in np.where((Sc >= 0.05) & (Sc < HI))[0]:
            dnh = Dpp[j].min() if Dpp.shape[1] else 30.0
            if dnh <= 1.0:
                continue
            t, cs = tf(Pc[j])
            if t is None or any(x is None for x in cs):
                out["none"] += 1; continue
            free = [g for g in range(len(Gc)) if g not in matched_gt]
            y = int(len(free) > 0 and D[j, free].min() <= 1.0)
            nlow = int(((Dpp[j] <= 3.0).sum()) if Dpp.shape[1] else 0)
            base = [np.log(Sc[j] / (1 - Sc[j]))] + poly_feats(Pc[j]) + [min(dnh, 30.0), nlow] + onehot
            out["m1"].append((scene, y, np.array(base, np.float32), t, cs, c))
        # M2: 정합 고점수 예측의 잔차 = 예측 꼭짓점 → 가장 가까운 GT 점 평균 변위(x, y) + log chamfer
        for j, g in matched_pred.items():
            t, cs = tf(Pc[j])
            if t is None or any(x is None for x in cs):
                out["none"] += 1; continue
            d = cdist(Pc[j], Gc[g]); nn = Gc[g][d.argmin(1)]
            off = (nn - Pc[j]).mean(0)
            Y = np.array([off[0], off[1], np.log(D[j, g] + 1e-3)], np.float32)
            base = [Sc[j]] + poly_feats(Pc[j]) + onehot
            out["m2"].append((scene, Y, np.array(base, np.float32), t, cs, c))
        # M3(정보용, 배포 불가): GT 위치 기준 — 고점수 예측이 1.0 m 안에 없으면 놓침
        for g in range(len(Gc)):
            t, cs = tf(Gc[g])
            if t is None or any(x is None for x in cs):
                out["none"] += 1; continue
            bh = DH[:, g].min() if len(hi) else 30.0
            y = int(bh > 1.0)
            ba = D[:, g].min() if len(Pc) else 30.0
            smax = float(Sc[D[:, g] <= 2.0].max()) if len(Pc) and (D[:, g] <= 2.0).any() else 0.0
            base = poly_feats(Gc[g]) + [min(ba, 30.0), smax] + onehot
            out["m3"].append((scene, y, np.array(base, np.float32), t, cs, c))
    return out


def run_probe(a, infos, res):
    n = len(infos)
    sel = np.sort(np.random.default_rng(0).choice(n, min(a.n, n), replace=False))
    tinfo = {}
    for f in ("teacher_A.jsonl", "teacher_B.jsonl"):
        for line in open(ROOT / "data/nuscenes/laq_cache/_index" / f):
            q = json.loads(line); tinfo[q["token"]] = (q["teacher"], q["part"])
    for i in sel:   # 관문 B 와 같은 단언: train 표본의 교사는 그 표본을 학습에 안 쓴 fold
        t, part = tinfo[infos[i]["token"]]
        if not part.startswith("train.") or part.endswith("." + t):
            raise RuntimeError(f"fold 안 교사 {infos[i]['token']} {t} {part}")
    ctrl = {}
    for i in sel:
        out_, k = [], 1
        while len(out_) < 3:
            j = (i + k * n // 4) % n
            while infos[j]["scene_token"] == infos[i]["scene_token"] or tinfo[infos[j]["token"]][0] != tinfo[infos[i]["token"]][0]:
                j = (j + 1) % n
            out_.append(j); k += 1
        ctrl[int(i)] = out_
    _G.update(infos=infos, res=res, ctrl=ctrl)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        parts = pool.map(probe_work, [int(i) for i in sel], chunksize=8)
    print(f"[특징] {time.time() - t0:.0f}s", flush=True)
    R = dict(pred=a.pred, n_samples=int(len(sel)), n_proj_none=int(sum(p["none"] for p in parts)),
             note="교사 = 18층 문맥 영상 토큰(지면 꼭짓점 5 개 투영 칸, 중심 + 3x3 평균) + 지도 답 토큰 평균, 대조 = 다른 장면 같은 교사 fold")
    for key in ("m1", "m3"):
        Ls = [x for p in parts for x in p[key]]
        if not Ls:
            R[key.upper()] = dict(n=0, inconclusive=True, pass_=False); continue
        sc = [x[0] for x in Ls]; y = np.array([x[1] for x in Ls]); base = np.stack([x[2] for x in Ls])
        T = np.stack([x[3] for x in Ls]); folds = RP.scene_folds(sc)
        if y.sum() < 200 or y.sum() > len(y) - 200:
            R[key.upper()] = dict(n=len(y), n_pos=int(y.sum()), inconclusive=True, pass_=False); print(key, R[key.upper()]); continue
        s0 = RP.oof_logit(base, None, y, folds); s1 = RP.oof_logit(base, T, y, folds)
        a0, a1 = RP.auroc(y, s0, folds), RP.auroc(y, s1, folds)
        actl = [RP.auroc(y, RP.oof_logit(base, np.stack([x[4][k] for x in Ls]), y, folds), folds) for k in range(3)]
        ci = RP.boot(sc, lambda ii: RP.auroc(y[ii], s1[ii], folds[ii]) - RP.auroc(y[ii], s0[ii], folds[ii]))
        cls_ = np.array([x[5] for x in Ls])
        per = {}
        for c in range(3):
            m = cls_ == c
            if m.sum() > 50 and 20 < y[m].sum() < m.sum() - 20:
                per[MAP_CLASSES[c]] = dict(n=int(m.sum()), n_pos=int(y[m].sum()),
                                           delta=RP.auroc(y[m], s1[m]) - RP.auroc(y[m], s0[m]))
        R[key.upper()] = dict(n=len(y), n_pos=int(y.sum()), auroc_base=a0, auroc_base_teacher=a1, auroc_controls=actl,
                              delta=a1 - a0, delta_ci95=ci, teacher_minus_control=a1 - max(actl), per_class=per, inconclusive=False,
                              pass_=bool(a1 - a0 >= 0.02 and ci[0] > 0 and a1 - max(actl) >= 0.01))
        print(key, R[key.upper()], flush=True)
    Ls = [x for p in parts for x in p["m2"]]
    sc = [x[0] for x in Ls]; Y = np.stack([x[1] for x in Ls]).astype(np.float64); base = np.stack([x[2] for x in Ls])
    T = np.stack([x[3] for x in Ls]); folds = RP.scene_folds(sc)
    p0 = RP.oof_ridge(base, None, Y, folds, sc); p1 = RP.oof_ridge(base, T, Y, folds, sc)
    r0, r1 = RP.r2(Y, p0), RP.r2(Y, p1)
    rc = max(RP.r2(Y, RP.oof_ridge(base, np.stack([x[4][k] for x in Ls]), Y, folds, sc)) for k in range(3))
    ci = RP.boot(sc, lambda ii: RP.r2(Y[ii], p1[ii]) - RP.r2(Y[ii], p0[ii]))
    per_dim = [dict(r2_base=RP.r2(Y[:, d:d + 1], p0[:, d:d + 1]), r2_base_teacher=RP.r2(Y[:, d:d + 1], p1[:, d:d + 1])) for d in range(3)]
    R["M2"] = dict(n=len(Y), target_rms=Y.std(0).tolist(), r2_base=r0, r2_base_teacher=r1, r2_control=rc, delta=r1 - r0,
                   delta_ci95=ci, teacher_minus_control=r1 - rc, per_dim=per_dim, inconclusive=bool(len(Y) < 500),
                   pass_=bool(len(Y) >= 500 and r1 - r0 >= 0.02 and ci[0] > 0 and r1 - rc >= 0.01))
    print("m2", R["M2"], flush=True)
    R["PASS"] = bool(R["M1"].get("pass_") or R["M2"].get("pass_"))
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["diag", "probe"])
    ap.add_argument("--infos", default="results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    t0 = time.time()
    infos = pickle.load(open(ROOT / a.infos, "rb"))["infos"]
    res = _CPU(open(ROOT / a.pred, "rb")).load()
    if len(infos) != len(res):
        raise RuntimeError(f"infos {len(infos)} ≠ 예측 {len(res)}")
    meta = Path(ROOT / a.pred).parent / "meta.json"   # 수정(검토 MINOR): 길이만이 아니라 추론에 쓴 info pkl 이 같은지 확인
    if meta.exists():
        m = json.load(open(meta))
        src = m.get("subset_pkl") or m.get("ann_file") or m.get("infos")
        if src is not None and Path(src).name != Path(a.infos).name:
            raise RuntimeError(f"예측의 info pkl {src} ≠ {a.infos}")
    R = run_diag(a, infos, res) if a.mode == "diag" else run_probe(a, infos, res)
    R["seconds"] = round(time.time() - t0, 1)
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(ROOT / a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

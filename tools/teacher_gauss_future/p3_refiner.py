# 신규(2026-12-02 19시, 사용자 "인지 갈래도 진행"): TGF-P3 — 교사 Gaussian(현재 + 미래) 카메라 EWA splat·BEV 장을 조건으로 한
#   MeanFlow 1 단계 검출 보정기(MFR). 사전 등록 b4c62642… §3.3·§4.3 + 부록 docs/teacher_gaussian_p3_addendum_20261202.md(고정 하이퍼파라미터).
#   후처리(추론 재실행 없음): 결과 pkl 의 상자(점수 ≥ 0.05) 중심 x, y·속도 vx, vy 를 고친다. 추적 ID·나머지 출력 그대로.
"""명령
  feat  <res_dir> <tag> <arm>   (CPU) 상자별 학생·교사 특징 → <OUT>/p3/<tag>_<arm>/feat.npz   arm ∈ T(실제)/S(장면 섞기)/O(교사 0)
                                 교사 기하 = 환경변수 TGF_TEACHER_GEOM / TGF_TEACHER_CALIB(기본 = 보정 교사 답) — 개선 교사·오라클로 교체 가능.
  fit   <res_dir> <tag> <arm> <seed>  (GPU 1 장) 장면 2 겹 교차 적합 OOF 보정 → <OUT>/p3/<tag>_<arm>/eval_dir/{results.pkl, meta.json}
그 뒤 tools/nusc_trainsub_eval.py eval --out <eval_dir> (CPU).
"""
import hashlib, json, os, pickle, shutil, sys, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools", "nusc_teacher_rerank"))
from tools.teacher_gauss_future import future_field as FF  # noqa: E402

OUT = os.environ.get("TGF_OUT", os.path.join(ROOT, "results/teacher_gauss_future_20261202"))
SUB_PKL = os.path.join(ROOT, "results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl")
TRAIN_PKL = os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl")
SCORE_MIN = 0.05
NT = 30   # 교사 특징 수(BEV 17 + 미래 9 + 카메라 4)
# 고정 하이퍼파라미터(부록 사전 등록) — 고르지 않음
HP = dict(width=256, depth=4, lr=1e-3, wd=1e-4, epochs=20, batch=8192, p_rt_equal=0.75, s0=0.1, p_noise_aug=0.25, temb=16)
TAU = np.array([1.0, 2.0, 3.0])


def fold(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % 2


def class_height_stats(det):
    """train 전체 GT 의 클래스별 중앙 z·높이(라이다) — 3D Gaussian 높이(카메라 투영용)."""
    p = os.path.join(OUT, "p3", "class_height.json")
    if os.path.exists(p):
        return json.load(open(p))
    inf = pickle.load(open(TRAIN_PKL, "rb"))["infos"]   # 프로젝트 내부 info pkl(신뢰)
    zs = {c: [] for c in det}; hs = {c: [] for c in det}
    for x in inf:
        for b, nm in zip(x["gt_boxes"], x["gt_names"]):
            if nm in zs:
                zs[nm].append(b[2]); hs[nm].append(b[5])
    d = dict(z=[float(np.median(zs[c])) for c in det], h=[float(np.median(hs[c])) for c in det])
    os.makedirs(os.path.dirname(p), exist_ok=True); json.dump(d, open(p, "w"), indent=1)
    return d


def lidar2img(info):
    """cam 6 개 라이다 → 원본 영상 화소 4×4 와 영상 크기(1600×900)."""
    Ps = []
    for cam in ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"):
        c = info["cams"][cam]
        R = np.asarray(c["sensor2lidar_rotation"]); t = np.asarray(c["sensor2lidar_translation"]); K = np.asarray(c["cam_intrinsic"])
        E = np.eye(4); E[:3, :3] = R.T; E[:3, 3] = -R.T @ t
        Kp = np.eye(4); Kp[:3, :3] = K
        Ps.append(Kp @ E)
    return np.stack(Ps)


def bev_w(pt, mu, cov, op, valid):
    """pt (B, 2), mu (K, 2), cov (K, 2, 2) → w (B, K)."""
    d = pt[:, None] - mu[None]
    a, b, c = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
    det = np.maximum(a * c - b * b, 1e-9)
    m = (c * d[..., 0] ** 2 - 2 * b * d[..., 0] * d[..., 1] + a * d[..., 1] ** 2) / det
    return np.minimum(op[None] * np.exp(-0.5 * m), 0.99) * valid[None]


def teacher_feats(bx, lb, fld, i, P, hz):
    """상자 bx (B, 10)·클래스 lb (B,) 에 대한 교사 특징 (B, 29). fld = nusc_future_field 결과, i = 행."""
    import torch
    from tools.teacher_gauss_future import cam_splat as CS
    B = len(bx); F = np.zeros((B, NT), np.float32)
    kn, cov0, grow, op, val, cls = fld["knots"][i], fld["cov0"][i], fld["grow"][i], fld["op"][i], fld["valid"][i], fld["cls"][i]
    if not val.any():
        return F
    vt = kn[:, 1] - kn[:, 0]                                     # 교사 1 s 변위 = 속도(m/s)
    mov = (np.linalg.norm(vt, axis=1) > 0.5).astype(np.float32)
    c = bx[:, :2]; v = bx[:, 7:9]
    w = bev_w(c, kn[:, 0], cov0, op, val)                        # (B, K)
    F[:, 0] = 1 - np.prod(1 - w, 1)
    oh = np.zeros((len(cls), 10), np.float32); oh[np.arange(len(cls)), np.clip(cls, 0, 9)] = 1
    F[:, 1:11] = w @ oh; F[:, 11:13] = w @ vt; F[:, 13] = w @ mov; F[:, 14:16] = w @ kn[:, 0] - w.sum(1, keepdims=True) * c
    F[:, 16] = (w * (cls[None] == lb[:, None])).sum(1)
    for j, t in enumerate(TAU):
        mu_t = kn[:, int(t)]; cov_t = cov0 + ((grow * t) ** 2)[:, None, None] * np.eye(2)
        pt = c + v * t
        wt = bev_w(pt, mu_t, cov_t, op, val)
        F[:, 17 + 3 * j] = 1 - np.prod(1 - wt, 1)
        F[:, 18 + 3 * j:20 + 3 * j] = wt @ mu_t - wt.sum(1, keepdims=True) * pt
    # 카메라 EWA splat(현재 Gaussian) 을 상자 중심 투영 화소에서 평가, 보이는 카메라 평균
    zc = np.array([hz["z"][k] for k in np.clip(cls, 0, 9)]); hv = np.array([hz["h"][k] for k in np.clip(cls, 0, 9)]) ** 2 / 12
    mean3, cov3 = CS.gaussians_3d(torch.as_tensor(kn[None, :, 0], dtype=torch.float64), torch.as_tensor(cov0[None], dtype=torch.float64),
                                  torch.as_tensor(zc[None]), torch.as_tensor(hv[None]))
    Pt = torch.as_tensor(P[None])
    uv, cov2, z = CS.project_gaussians(mean3, cov3, Pt)          # (1, 6, K, ·)
    uv, cov2, z = uv[0].numpy(), cov2[0].numpy(), z[0].numpy()
    bz = np.array([hz["z"][k] for k in np.clip(lb, 0, 9)])
    Xh = np.concatenate([c, bz[:, None], np.ones((B, 1))], 1)
    q = np.einsum("nij,bj->nbi", P, Xh)                           # (6, B, 4)
    ok = q[..., 2] > CS.NEAR
    pu = q[..., :2] / np.maximum(q[..., 2:3], 1e-3)
    ok &= (pu[..., 0] >= 0) & (pu[..., 0] < 1600) & (pu[..., 1] >= 0) & (pu[..., 1] < 900)
    acc = np.zeros((B, 4)); cnt = ok.sum(0)
    for n in range(6):
        vk = val & (z[n] > CS.NEAR)
        if not ok[n].any() or not vk.any():
            continue
        wn = bev_w(pu[n], uv[n], cov2[n], op, vk)                 # 영상면 2D Gaussian(같은 식, 화소 단위)
        order = np.argsort(np.where(vk, z[n], 1e9))               # 앞→뒤
        wo = wn[:, order]; tr = np.cumprod(np.concatenate([np.ones((B, 1)), 1 - wo[:, :-1]], 1), 1); wc = np.zeros_like(wn); wc[:, order] = wo * tr
        r = np.stack([1 - np.prod(1 - wn, 1), *(wc @ vt).T, (wc * (cls[None] == lb[:, None])).sum(1)], 1)
        acc[ok[n]] += r[ok[n]]
    F[:, 26:30] = acc / np.maximum(cnt, 1)[:, None]
    return F


def cmd_feat(res_dir, tag, arm):
    from tools.teacher_gauss_future.future_field import nusc_future_field
    import head as RH
    out = os.path.join(OUT, "p3", f"{tag}_{arm}"); os.makedirs(out, exist_ok=True)
    infos = pickle.load(open(SUB_PKL, "rb"))["infos"]
    R = pickle.load(open(os.path.join(res_dir, "results.pkl"), "rb"))   # 프로젝트 내부 추론 결과(신뢰)
    assert len(R) == len(infos)
    g = np.load(FF.GEOM, allow_pickle=True); det = json.loads(str(g["meta"]))["det_classes"]
    hz = class_height_stats(det)
    toks = [x["token"] for x in infos]; scene = np.array([x["scene_token"] for x in infos])
    pre = json.load(open(os.path.join(OUT, "prereg.json")))
    fld = nusc_future_field(toks, pre["future_mode"])
    rows = np.arange(len(infos))
    if arm == "S":
        rows = RH.shuffle_rows(scene, rows, seed=0); assert (scene[rows] != scene).all()
    cols = {k: [] for k in ("si", "bi", "stu", "tea", "x1", "x0", "tp", "fold")}
    t0 = time.time()
    lim = int(os.environ.get("P3_SMOKE", "0"))   # >0 = 스모크(처음 N 표본, 판정 안 함)
    for i, x in enumerate(infos):
        if lim and i >= lim:
            break
        b = R[i]["img_bbox"]; sc = b["scores_3d"].numpy(); keep = np.where(sc >= SCORE_MIN)[0]
        if len(keep) == 0:
            continue
        bx = b["boxes_3d"].numpy()[keep].astype(np.float64); lb = b["labels_3d"].numpy()[keep]
        st = np.concatenate([bx[:, :2] / 50, bx[:, 2:3] / 5, np.log(np.maximum(bx[:, 3:6], 1e-2)), np.sin(bx[:, 6:7]), np.cos(bx[:, 6:7]),
                             bx[:, 7:9] / 10, sc[keep, None], np.eye(10)[np.clip(lb, 0, 9)]], 1)
        te = teacher_feats(bx, lb, fld, rows[i], lidar2img(x), hz) if arm != "O" else np.zeros((len(keep), NT), np.float32)
        x1 = np.concatenate([bx[:, :2], bx[:, 7:9]], 1); x0 = x1.copy(); tp = np.zeros(len(keep), bool)
        if len(x["gt_boxes"]):
            gxy = x["gt_boxes"][:, :2]; gv = x["gt_velocity"]; gn = x["gt_names"]; used = set()
            D = np.linalg.norm(bx[:, None, :2] - gxy[None], axis=-1)
            for p in np.argsort(-sc[keep]):
                cand = [j for j in np.where((gn == det[lb[p]]) & (D[p] < 2.0))[0] if j not in used]
                if not cand:
                    continue
                j = min(cand, key=lambda j: D[p, j]); used.add(j); tp[p] = True
                x0[p, :2] = gxy[j]
                if np.isfinite(gv[j]).all():
                    x0[p, 2:] = gv[j]
        for k, v in (("si", np.full(len(keep), i)), ("bi", keep), ("stu", st), ("tea", te), ("x1", x1), ("x0", x0), ("tp", tp),
                     ("fold", np.full(len(keep), fold(x["scene_token"])))):
            cols[k].append(v)
        if i % 1000 == 0:
            print(f"[feat {tag} {arm}] {i}/{len(infos)} {time.time() - t0:.0f}s", flush=True)
    z = {k: np.concatenate(v) for k, v in cols.items()}
    if not np.isfinite(z["tea"]).all() or not np.isfinite(z["stu"]).all():
        raise RuntimeError("특징 비유한")
    np.savez(os.path.join(out, "feat.npz"), **{k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in z.items()},
             geom=FF.GEOM, calib=FF.CALIB, res_dir=res_dir)
    print(f"[feat {tag} {arm}] 상자 {len(z['si'])} TP {z['tp'].mean():.3f} 교사 특징 평균 |·| {np.abs(z['tea']).mean():.4f} {time.time() - t0:.0f}s", flush=True)


def build_net(d_in):
    import torch, torch.nn as nn

    class U(nn.Module):
        def __init__(self):
            super().__init__()
            L = [nn.Linear(d_in + 4 + 2 * HP["temb"], HP["width"]), nn.SiLU()]
            for _ in range(HP["depth"] - 1):
                L += [nn.LayerNorm(HP["width"]), nn.Linear(HP["width"], HP["width"]), nn.SiLU()]
            self.f = nn.Sequential(*L); self.o = nn.Linear(HP["width"], 4)

        def emb(self, t):
            fr = torch.exp(torch.arange(HP["temb"] // 2, device=t.device, dtype=t.dtype) * (-np.log(1000.0) / (HP["temb"] // 2)))
            a = t[:, None] * 1000.0 * fr[None]
            return torch.cat([a.sin(), a.cos()], 1)

        def forward(self, z, r, t, c):
            return self.o(self.f(torch.cat([z, self.emb(r), self.emb(t), c], 1)))
    return U()


def train_mf(c, y0, seed, dev):
    """MeanFlow: z_t = (1−t)·y0 + t·y1, y1 = s0·ε(학생 끝, 잔차 정규화 좌표), 잡음 보강 행은 y1 = y0 + ε.
    u_tgt = (y1 − y0) − (t − r)·d/dt u (JVP 접선 (v, 0, 1)), 손실 ‖u − sg(u_tgt)‖²."""
    import torch
    from torch.func import jvp
    torch.manual_seed(seed); g = torch.Generator(device="cpu").manual_seed(seed)
    net = build_net(c.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    C = torch.as_tensor(c, device=dev); Y0 = torch.as_tensor(y0, device=dev)
    n = len(C); steps = HP["epochs"] * int(np.ceil(n / HP["batch"]))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for ep in range(HP["epochs"]):
        perm = torch.randperm(n, generator=g).to(dev); tot = 0.0
        for b in range(0, n, HP["batch"]):
            ix = perm[b:b + HP["batch"]]; cc, yy0 = C[ix], Y0[ix]; m = len(ix)
            eps = torch.randn(m, 4, device=dev)
            aug = torch.rand(m, device=dev) < HP["p_noise_aug"]
            y1 = torch.where(aug[:, None], yy0 + eps, HP["s0"] * eps)
            t = torch.rand(m, device=dev); r = torch.rand(m, device=dev) * t
            r = torch.where(torch.rand(m, device=dev) < HP["p_rt_equal"], t, r)
            zt = (1 - t[:, None]) * yy0 + t[:, None] * y1; v = y1 - yy0
            u, dudt = jvp(lambda z_, r_, t_: net(z_, r_, t_, cc), (zt, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
            tgt = (v - (t - r)[:, None] * dudt).detach()
            # 수정(12-02 18:3x, 원인 수정): MeanFlow 원 레시피의 적응 손실 가중(w = 1/(sg‖Δ‖² + c)^p, p = 1, c = 1e-3)이 빠져
            #   JVP 목표가 망 자신의 도함수로 되먹임되어 초기 손실 ~1e5 로 발산 → 원 논문 식 그대로 넣는다.
            err = ((u - tgt) ** 2).sum(1)
            loss = (err / (err.detach() + 1e-3)).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"비유한 손실 ep {ep}")   # 건너뛰지 않음
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step(); tot += float(loss) * m
        print(f"    ep {ep + 1} 손실 {tot / n:.4f}", flush=True)
    return net


def predict(net, c, dev):
    import torch
    out = []
    with torch.no_grad():
        for b in range(0, len(c), 65536):
            cc = torch.as_tensor(c[b:b + 65536], device=dev); m = len(cc)
            z1 = torch.zeros(m, 4, device=dev); o = torch.zeros(m, device=dev); one = torch.ones(m, device=dev)
            out.append((z1 - net(z1, o, one, cc)).cpu().numpy())      # ŷ0 = y1 − u(y1, 0, 1), y1 = 0(학생 끝 평균)
    return np.concatenate(out)


def cmd_fit(res_dir, tag, arm, seed):
    import torch
    d = os.path.join(OUT, "p3", f"{tag}_{arm}"); z = dict(np.load(os.path.join(d, "feat.npz"), allow_pickle=True))
    dev = "cuda"
    c = np.concatenate([z["stu"], z["tea"]], 1).astype(np.float32)
    res = (z["x0"] - z["x1"]).astype(np.float32)
    yhat = np.zeros_like(res); info = {}
    for k in range(2):
        tr = z["fold"] != k; te = z["fold"] == k
        sig = res[tr & z["tp"]].std(0) + 1e-3                      # 학습 겹 TP 잔차 척도
        mu_c, sd_c = c[tr].mean(0), np.maximum(c[tr].std(0), 1e-2)   # 수정(12-02 18:3x): 드문 비영 열의 표준화 폭주 방지 + 아래 ±10 자르기
        print(f"[fit {tag} {arm} s{seed}] 겹 {k}: 학습 {tr.sum()} 상자, σ {np.round(sig, 3)}", flush=True)
        nz = lambda a: np.clip((a - mu_c) / sd_c, -10, 10).astype(np.float32)  # noqa: E731
        net = train_mf(nz(c[tr]), res[tr] / sig, seed, dev)
        yhat[te] = predict(net, nz(c[te]), dev) * sig
        info[f"sigma_f{k}"] = sig.tolist()
    # OOF 진단(판정 아님): TP 상자 중심·속도 오차 전/후
    tp = z["tp"]
    e = lambda a, s: float(np.linalg.norm(a[tp][:, s], axis=1).mean())   # noqa: E731
    info.update(ctr_before=e(res, slice(0, 2)), ctr_after=e(res - yhat, slice(0, 2)), vel_before=e(res, slice(2, 4)), vel_after=e(res - yhat, slice(2, 4)))
    print(f"[fit {tag} {arm}] OOF TP 중심 {info['ctr_before']:.4f}→{info['ctr_after']:.4f} 속도 {info['vel_before']:.4f}→{info['vel_after']:.4f}", flush=True)
    R = pickle.load(open(os.path.join(res_dir, "results.pkl"), "rb"))
    for si in np.unique(z["si"]):
        m = z["si"] == si; bb = R[si]["img_bbox"]["boxes_3d"]; ix = torch.as_tensor(z["bi"][m])
        dlt = torch.as_tensor(yhat[m], dtype=bb.dtype)
        bb[ix, 0:2] += dlt[:, 0:2]; bb[ix, 7:9] += dlt[:, 2:4]
    ed = os.path.join(d, "eval_dir"); os.makedirs(ed, exist_ok=True)
    pickle.dump(R, open(os.path.join(ed, "results.pkl"), "wb"))
    m = json.load(open(os.path.join(res_dir, "meta.json"))); m["p3"] = dict(arm=arm, seed=seed, hp=HP, src=res_dir, geom=str(z["geom"]), **info)
    json.dump(m, open(os.path.join(ed, "meta.json"), "w"), indent=1)
    json.dump(info, open(os.path.join(d, "fit_info.json"), "w"), indent=1)


def cmd_base(res_dir, tag):
    """보정기 없음(기준) — 결과 pkl 을 그대로 평가 폴더로(같은 평가기·같은 설정)."""
    ed = os.path.join(OUT, "p3", f"{tag}_base", "eval_dir"); os.makedirs(ed, exist_ok=True)
    shutil.copy(os.path.join(res_dir, "results.pkl"), os.path.join(ed, "results.pkl"))
    shutil.copy(os.path.join(res_dir, "meta.json"), os.path.join(ed, "meta.json"))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"feat": lambda: cmd_feat(a[1], a[2], a[3]), "fit": lambda: cmd_fit(a[1], a[2], a[3], int(a[4])),
     "base": lambda: cmd_base(a[1], a[2])}[a[0]]()

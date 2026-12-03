# 신규(2026-12-03, 사용자 "2번은 진행하자"): C2-T F0 설정에서 교사 Gaussian 매개변수를 하나씩 GT 로 바꾼 오라클 렌더 — **진단(관문 아님)**.
#   docs/c2_map_prereg_20261203.md §6(진단 정의) — train 분할(학습 525 / 보류 175 장면)만, val 미사용.
#   변형(교사 T 렌더와 같은 함수·같은 쌍·같은 자세 변환, 바뀌는 것은 한 매개변수뿐):
#     OR1 μ      : GT 와 짝(같은 군, 4 m 안, 탐욕)인 교사 물체의 평균을 GT 중심으로(미래 궤적은 같은 양 평행 이동). 지도 칸 횡위치 = GT 폴리라인 교차 횡위치(GT 있을 때).
#     OR2 존재   : 교사 FP 칸 제거, 짝 칸 불투명도 1, GT 놓침(50 m 안) 추가(평균 = GT 중심 — 추가에는 위치가 필요, 공분산 등방 1 m², 정지). 지도 칸 유효 = GT 존재(없던 칸 추가 시 GT 횡위치).
#     OR3 공분산 : 짝 물체 Σ₀ = GT 길이·폭·방위 상자 공분산(교사 오차 팽창 항 제거). 지도 칸 공분산 축 = GT 폴리라인 접선 방향(크기 σ_lat·σ_long 는 교사 값).
#     OR4 운동   : 짝 물체 미래 매듭 = 교사 μ₀ + GT 1/2/3 s 변위(GT 미래 불완전이면 교사 값), 이동 여부 = GT 1 s 변위 > 0.5 m.
#     OR5 전부 GT: 50 m 안 GT 물체 전부(μ·상자 Σ·불투명도 1·GT 미래·클래스) + GT 차선·경계 폴리라인(2 m 간격 Gaussian, σ 1.0 × 0.3 m). 상한.
"""사용: python tools/c2_temporal/oracle.py <feat_dir> <split> <variant OR1..OR5> [--max_pairs N]  → <feat_dir>/<split>_render_<variant>.npy"""
import argparse, os, pickle, sys, time
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "c2_temporal"))
import pairs as PR  # noqa: E402  (함수만 사용 — 상수·렌더 규약 공유)
from tools.teacher_gauss_future import cam_splat as CS  # noqa: E402
from tools.teacher_gauss_future import future_field as FF  # noqa: E402

PKL = dict(fit=os.path.join(ROOT, "results/nusc_trainsub/stride4/nuscenes_infos_train_excl_s4.pkl"),
           held=os.path.join(ROOT, "results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl"))
NUSC = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
MATCH_D, R_MAX = 4.0, 50.0
LANE_Y = (0.0, 10.0, 20.0)
SGN = np.array([-1.0, 1.0, -1.0, 1.0])          # div_l, div_r, bnd_l, bnd_r (라이다 x 오른쪽)
MAP_KEY = (1, 1, 2, 2)                          # map_annos: 0 횡단보도, 1 차선, 2 경계


def gt_of(info):
    gb = np.asarray(info["gt_boxes"], float).reshape(-1, 7); gn = np.asarray(info["gt_names"]).reshape(-1).astype(str)
    keep = np.isin(gn, NUSC) & (np.linalg.norm(gb[:, :2], axis=1) < R_MAX)
    gf = np.asarray(info["gt_agent_fut_trajs"], float).reshape(len(gb), 12, 2)
    gm = np.asarray(info["gt_agent_fut_masks"]).reshape(len(gb), 12).astype(bool)
    cls = np.array([NUSC.index(n) if n in NUSC else -1 for n in gn], dtype=np.int64)   # 수정(12-03): GT 0 개 표본에서 float 배열이 되어 색인 실패
    cum = np.cumsum(gf, 1)
    disp = np.full((len(gb), 3, 2), np.nan)
    for s in (1, 2, 3):
        ok = gm[:, :2 * s].all(1)
        disp[ok, s - 1] = cum[ok, 2 * s - 1]
    return dict(box=gb[keep], cls=cls[keep], disp=disp[keep])


def match(t_xy, t_cls, t_val, g):
    """교사 칸 ↔ GT 같은 군·4 m 탐욕. 반환 m (8,) GT 색인 또는 −1."""
    m = np.full(len(t_xy), -1)
    if not len(g["box"]):
        return m
    d = np.linalg.norm(t_xy[:, None] - g["box"][None, :, :2], axis=-1)
    same = PR.GROUP[np.clip(t_cls, 0, 9)][:, None] == PR.GROUP[g["cls"]][None]
    d = np.where(same & t_val[:, None], d, np.inf)
    used = set()
    for i, j in sorted(((i, j) for i in range(d.shape[0]) for j in range(d.shape[1]) if d[i, j] < MATCH_D), key=lambda ij: d[ij]):
        if m[i] < 0 and j not in used:
            m[i] = j; used.add(j)
    return m


def box_cov(l, w, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    u = np.stack([c, s], -1); v = np.stack([-s, c], -1)
    return (l ** 2 / 12)[..., None, None] * u[..., :, None] * u[..., None, :] + (w ** 2 / 12)[..., None, None] * v[..., :, None] * v[..., None, :]


def gt_lanes(info):
    """전방 y ∈ {0,10,20} 에서 (div_l, div_r, bnd_l, bnd_r) 의 GT 횡위치 x(라이다)·접선 방향. 없으면 nan."""
    ma = info["map_annos"]; X = np.full((3, 4), np.nan); T = np.zeros((3, 4, 2)); T[..., 1] = 1
    for a, y0 in enumerate(LANE_Y):
        for q in range(4):
            best = np.inf
            for pl in ma.get(MAP_KEY[q], []):
                pl = np.asarray(pl, float)
                for p0, p1 in zip(pl[:-1], pl[1:]):
                    if (p0[1] - y0) * (p1[1] - y0) > 0 or p0[1] == p1[1]:
                        continue
                    x = p0[0] + (y0 - p0[1]) / (p1[1] - p0[1]) * (p1[0] - p0[0])
                    if np.sign(x) != SGN[q] or abs(x) >= best:
                        continue
                    best = abs(x); X[a, q] = x; d = p1 - p0; T[a, q] = d / max(np.linalg.norm(d), 1e-6)
    return X, T


def teacher_map_ordered(tokens):
    """교사 지도 12 칸을 원래 순서(단면 0/10/20 × div_l, div_r, bnd_l, bnd_r)로 — ggs_field.teacher_field 의 지도 식과 같다(정렬만 안 함)."""
    import json
    GF = PR.GF
    g = np.load(PR.FF.GEOM); c = json.load(open(PR.FF.CALIB))["calib"]
    pos = {t: i for i, t in enumerate(g["tokens"])}; ix = np.array([pos[t] for t in tokens])
    mp, mv = g["map"][ix].astype(np.float64), g["map_valid"][ix].astype(bool)
    n = len(ix)
    lat = mp[:, 3:15].reshape(n, 3, 4); lv = mv[:, 3:15].reshape(n, 3, 4)
    mx = lat * SGN; my = np.broadcast_to(np.array(LANE_Y)[None, :, None], lat.shape)
    mean = np.stack([mx, my], -1).reshape(n, 12, 2)
    isb = np.array([0, 0, 1, 1], bool)
    sl = np.where(isb, c["map_sig_lat"][1], c["map_sig_lat"][0])
    cov = np.zeros((n, 3, 4, 2, 2)); cov[..., 0, 0] = sl ** 2; cov[..., 1, 1] = float(c["map_sig_long"]) ** 2
    op = np.broadcast_to(1 / (1 + np.exp(-np.where(isb, c["map_logit0"][1], c["map_logit0"][0]))), (n, 3, 4)).reshape(n, 12)
    valid = lv.reshape(n, 12) & np.isfinite(mean).all(-1)
    mean = np.nan_to_num(mean); cov = cov.reshape(n, 12, 2, 2).copy(); cov[~valid] = np.eye(2)
    mean[~valid] = 0
    return dict(mean=mean, cov=cov, op=np.where(valid, op, 0.0), valid=valid)


def scene_arrays(tokens, infos, variant):
    """표본(원천)마다 렌더할 Gaussian 집합(가변 길이 목록)."""
    fld, _ = PR.teacher_scene(tokens)
    mp = teacher_map_ordered(list(tokens))
    out = []
    for i, tok in enumerate(tokens):
        info = infos[str(tok)]; g = gt_of(info)
        kn = fld["knots"][i].astype(np.float64).copy(); cov = fld["cov0"][i].astype(np.float64).copy(); grow = fld["grow"][i].astype(np.float64).copy()
        op = fld["op"][i].astype(np.float64).copy(); val = fld["valid"][i].copy(); cls = np.clip(fld["cls"][i], 0, 9).copy()
        mov = (np.linalg.norm(kn[:, 1] - kn[:, 0], axis=-1) > 0.5).astype(float)
        mmu, mcov, mval, mop = mp["mean"][i].copy(), mp["cov"][i].copy(), mp["valid"][i].copy(), mp["op"][i].copy()
        mkind = np.tile(np.array([10, 10, 11, 11]), 3)
        m = match(kn[:, 0], cls, val, g)
        X, Tn = gt_lanes(info); Xf = X.reshape(12); Tf = Tn.reshape(12, 2)
        has = np.isfinite(Xf)
        if variant == "OR1":
            for k in np.where(m >= 0)[0]:
                kn[k] += (g["box"][m[k], :2] - kn[k, 0])[None]
            sel = mval & has; mmu[sel, 0] = Xf[sel]
        elif variant == "OR2":
            val = val & (m >= 0); op = np.where(m >= 0, 1.0, op)
            miss = np.setdiff1d(np.arange(len(g["box"])), m[m >= 0])
            add_mu = g["box"][miss, :2]; add_cls = g["cls"][miss]
            kn = np.concatenate([kn, np.repeat(add_mu[:, None], 4, 1)]); cov = np.concatenate([cov, np.repeat(np.eye(2)[None], len(miss), 0)])
            grow = np.concatenate([grow, np.full(len(miss), 0.25)]); op = np.concatenate([op, np.ones(len(miss))])
            val = np.concatenate([val, np.ones(len(miss), bool)]); cls = np.concatenate([cls, add_cls]); mov = np.concatenate([mov, np.zeros(len(miss))])
            newm = has & ~mval; mmu[newm, 0] = Xf[newm]
            mval = has.copy(); mop = np.where(has, 1.0, mop)
        elif variant == "OR3":
            for k in np.where(m >= 0)[0]:
                b = g["box"][m[k]]; cov[k] = box_cov(np.array(b[3]), np.array(b[4]), np.array(b[6]))
            for q in np.where(mval & has)[0]:
                u = Tf[q]; v = np.array([-u[1], u[0]]); sl, sg = np.sqrt(mcov[q, 0, 0]), np.sqrt(mcov[q, 1, 1])
                mcov[q] = sg ** 2 * np.outer(u, u) + sl ** 2 * np.outer(v, v)
        elif variant == "OR4":
            for k in np.where(m >= 0)[0]:
                d = g["disp"][m[k]]
                for s in (1, 2, 3):
                    if np.isfinite(d[s - 1]).all():
                        kn[k, s] = kn[k, 0] + d[s - 1]
                if np.isfinite(d[0]).all():
                    mov[k] = float(np.linalg.norm(d[0]) > 0.5)
        elif variant == "OR5":
            b = g["box"]; n = len(b)
            kn = np.repeat(b[:, None, :2], 4, 1).copy()
            for s in (1, 2, 3):
                ok = np.isfinite(g["disp"][:, s - 1]).all(1)
                last = kn[:, s - 1]
                kn[:, s] = np.where(ok[:, None], b[:, :2] + np.nan_to_num(g["disp"][:, s - 1]), last)
            cov = box_cov(b[:, 3], b[:, 4], b[:, 6]) if n else np.zeros((0, 2, 2)); grow = np.zeros(n); op = np.ones(n); val = np.ones(n, bool)
            cls = g["cls"]; mov = (np.linalg.norm(kn[:, 1] - kn[:, 0], axis=-1) > 0.5).astype(float) if n else np.zeros(0)
            pts, tang, kind = [], [], []
            for key, kd in ((1, 10), (2, 11)):
                for pl in info["map_annos"].get(key, []):
                    pl = np.asarray(pl, float)
                    for p0, p1 in zip(pl[:-1], pl[1:]):
                        L = np.linalg.norm(p1 - p0); ns = max(1, int(np.ceil(L / 2.0)))
                        for j in range(ns):
                            pts.append(p0 + (p1 - p0) * (j + 0.5) / ns); tang.append((p1 - p0) / max(L, 1e-6)); kind.append(kd)
            pts = np.array(pts).reshape(-1, 2); tang = np.array(tang).reshape(-1, 2)
            mmu = pts; mkind = np.array(kind, int); mval = np.ones(len(pts), bool); mop = np.ones(len(pts))
            mcov = np.array([1.0 ** 2 * np.outer(u, u) + 0.3 ** 2 * np.outer([-u[1], u[0]], [-u[1], u[0]]) for u in tang]).reshape(-1, 2, 2)
        elif variant != "OR0":                       # OR0 = 바꾸지 않음(교사 T 렌더 재현 검사용)
            raise ValueError(variant)
        out.append(dict(kn=kn, cov=cov, grow=grow, op=op, val=val, cls=cls, mov=mov, mmu=mmu, mcov=mcov, mval=mval, mop=mop, mkind=mkind,
                        n_match=int((m >= 0).sum()), n_gt=len(g["box"])))
    return out


def render_one(G, P_t, rel, k):
    """한 쌍: G = scene_arrays 원소(원천), 미래 τ = k/2 s, 목표 카메라. pairs.render_arm 과 같은 채널 규약."""
    tau = 0.5 * k; ko = len(G["kn"]); km = len(G["mmu"])
    if ko:
        mu = FF.future_means(G["kn"], np.array([tau]))[:, 0]
        lo = FF.future_means(G["kn"], np.array([tau - 0.5]))[:, 0]; hi = FF.future_means(G["kn"], np.array([tau + 0.5]))[:, 0]
        vel = hi - lo
        cov = G["cov"] + ((G["grow"] * tau) ** 2)[:, None, None] * np.eye(2)
    else:
        mu = vel = np.zeros((0, 2)); cov = np.zeros((0, 2, 2))
    zc = np.array(PR.HZ["z"])[G["cls"]] if ko else np.zeros(0); hv = (np.array(PR.HZ["h"])[G["cls"]] ** 2 / 12) if ko else np.zeros(0)
    mu_all = np.concatenate([mu, G["mmu"]]); cov_all = np.concatenate([cov, G["mcov"]])
    z_all = np.concatenate([zc, np.full(km, PR.Z_GROUND)]); hv_all = np.concatenate([hv, np.full(km, 0.01)])
    K = ko + km
    feat = np.zeros((K, PR.NCH))
    if ko:
        feat[np.arange(ko), PR.GROUP[G["cls"]]] = 1.0
    feat[ko:, 5] = G["mkind"] == 10; feat[ko:, 6] = G["mkind"] == 11
    op = np.concatenate([G["op"], G["mop"]]); valid = np.concatenate([G["val"], G["mval"]])
    if K == 0:
        return np.zeros((6, PR.NCH + 1, PR.H, PR.W), np.float16)
    m3, c3 = CS.gaussians_3d(torch.as_tensor(mu_all[None]), torch.as_tensor(cov_all[None]), torch.as_tensor(z_all[None]), torch.as_tensor(hv_all[None]))
    R = torch.as_tensor(rel[None, :3, :3]); tr = torch.as_tensor(rel[None, :3, 3])
    m3 = torch.einsum("bij,bkj->bki", R, m3) + tr[:, None]
    c3 = R[:, None] @ c3 @ R[:, None].transpose(-1, -2)
    f = torch.as_tensor(feat[None])
    if ko:
        f[0, :ko, 7:9] = torch.einsum("ij,kj->ki", R[0, :2, :2], torch.as_tensor(vel)) / 10.0
        f[0, :ko, 9] = torch.as_tensor(G["mov"])
    uv, cov2, z = CS.project_gaussians(m3, c3, torch.as_tensor(P_t[None].astype(np.float64)))
    out = CS.render(uv, cov2, z, torch.as_tensor(op[None].astype(np.float64)), torch.as_tensor(valid[None]), f, PR.H, PR.W, PR.STRIDE)[0]
    if not torch.isfinite(out).all():
        raise RuntimeError("오라클 렌더 비유한")
    return out.float().numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("feat_dir"); ap.add_argument("split"); ap.add_argument("variant"); ap.add_argument("--max_pairs", type=int, default=0)
    a = ap.parse_args()
    meta = dict(np.load(os.path.join(a.feat_dir, f"{a.split}_meta.npz")))
    pr = np.load(os.path.join(a.feat_dir, f"{a.split}_pairs.npz"))["pairs"]
    if a.max_pairs:
        pr = pr[:a.max_pairs]
    infos = {x["token"]: x for x in pickle.load(open(PKL[a.split], "rb"))["infos"]}   # 프로젝트 내부 info pkl(신뢰)
    t0 = time.time()
    need = np.unique(pr[:, 0])
    G = dict(zip(need, scene_arrays(meta["tokens"][need], infos, a.variant)))
    stat = dict(match=np.mean([G[s]["n_match"] for s in need]), gt=np.mean([G[s]["n_gt"] for s in need]))
    print(f"[oracle {a.split} {a.variant}] 장 {time.time() - t0:.0f}s 짝 {stat['match']:.2f}/GT {stat['gt']:.2f}", flush=True)
    P, Tg = meta["proj"], meta["T_global"]
    fn = os.path.join(a.feat_dir, f"{a.split}_render_{a.variant}.npy")
    mm = np.lib.format.open_memmap(fn + ".tmp", mode="w+", dtype=np.float16, shape=(len(pr), 6, PR.NCH + 1, PR.H, PR.W))
    for i, (s, t, k) in enumerate(pr):
        mm[i] = render_one(G[s], P[t], np.linalg.inv(Tg[t]) @ Tg[s], k)
        if i % 5000 == 0:
            print(f"[oracle {a.split} {a.variant}] {i}/{len(pr)} {time.time() - t0:.0f}s", flush=True)
    mm.flush(); del mm
    os.replace(fn + ".tmp", fn)
    print(f"[완료] {fn} {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

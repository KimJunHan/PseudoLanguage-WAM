# 신규(2026-12-02): GGS-R — 교사(Qwen2-VL-2B) 답 기반 Gaussian 장을 재선택 머리 16 후보 경로점에 렌더한다. 설계·사전 등록 docs/ggs_r_nusc_20261202.md.
#   이 파일 = (1) Gaussian 장 만들기(numpy, CPU) (2) 경로점 렌더(torch, 앞→뒤 알파 합성). 기존 소스 무수정.
#   좌표: nuScenes 라이다 프레임(x 오른쪽, y 전방, 원점 LIDAR_TOP) = 교사 답 프레임 = 학생 계획 프레임(재선택 기록 reg) — 회전 없음.
#   Gaussian(표본마다 K = 20 칸, 앞→뒤 순서 = 자차 원점 거리 오름차순으로 미리 정렬; 무효 칸은 뒤):
#     물체 8 칸 — 평균 μ(τ) = obj_xy_cal + v·τ (v = 교사 텍스트 속도 obj_vel_text, 라이다 축 m/s 자차 운동 보정 절대 속도),
#       Σ(τ) = R(h)·diag(L²/12, W²/12)·R(h)ᵀ (방위 미상이면 등방 max) + [σ_r(r)² uuᵀ + σ_t(r)² vvᵀ] / clip(conf, 0.1, 1) + (g·τ)² I,
#       σ_r/σ_t = nuScenes 보정(겹 A, calib_teacher_geom_nusc.json), g = sig_fut(2.98 m/s, 이동 칸 |v|>0) / 0.25 m/s(정지 칸),
#       불투명도 α = obj_conf(교사 칸이 2 m 안 같은 클래스 실제 물체일 확률, train 은 교차 적합 값).
#     지도 12 칸 — 교사 지도 답(전방 0/10/20 m × div_l, div_r, bnd_l, bnd_r 횡거리): 평균 (∓lat, y), Σ = diag(σ_lat², σ_long²), α = σ(map_logit0).
#   특징(머리가 학습): 칸 기하 벡터·종류 임베딩 + 교사 은닉 토큰(detection 폴더 칸별 21 토큰 평균 / map 68 토큰 평균, 기존 train PCA 256).
import json
import os

import numpy as np

K_OBJ, K_MAP = 8, 12
K = K_OBJ + K_MAP
NT = 6
DT = 0.5
G_DIM = 10            # 기하 벡터 차원
KIND_MAP_DIV, KIND_MAP_BND, KIND_STU = 10, 11, 12
N_KIND = 13
EGO_L, EGO_W, EGO_FWD = 4.084, 1.85, 0.5   # tools/eval_nusc_planning.py 자차 상자·0.5 m 전방 오프셋
PROBE_FWD = (-2.0, 0.0, 3.0)
PROBE_LAT = (-3.5, -1.75, 0.0, 1.75, 3.5)
P = len(PROBE_FWD) * len(PROBE_LAT) + 1      # 15 탐침 + 자차 상자 겹침 1
G_STATIC = 0.25
CONF_MIN = 0.1
CALIB = "results/ggs_nusc_20261201/calib_teacher_geom_nusc.json"
GEOM = "data/nuscenes/laq_cache/geom/teacher_geom_calib_20261201.npz"


def _box_cov(L, W, hx, hy, hd_ok):
    """L 은 진행 방향(hx, hy) 축, W 는 수직 축. 방위 미상 → 등방 max."""
    vl, vw = L ** 2 / 12.0, W ** 2 / 12.0
    u = np.stack([hx, hy], -1); v = np.stack([-hy, hx], -1)
    c = vl[..., None, None] * u[..., :, None] * u[..., None, :] + vw[..., None, None] * v[..., :, None] * v[..., None, :]
    iso = np.maximum(vl, vw)[..., None, None] * np.eye(2)
    return np.where(hd_ok[..., None, None], c, iso)


def _err_cov(xy, sig_r, sig_t):
    r = np.linalg.norm(xy, axis=-1)
    u = np.where((r > 1e-3)[..., None], xy / np.maximum(r, 1e-3)[..., None], np.array([0.0, 1.0]))
    v = np.stack([-u[..., 1], u[..., 0]], -1)
    sr = sig_r[0] + sig_r[1] * r; st = sig_t[0] + sig_t[1] * r
    return sr[..., None, None] ** 2 * u[..., :, None] * u[..., None, :] + st[..., None, None] ** 2 * v[..., :, None] * v[..., None, :]


def _finish(mean0, vel, cov0, grow, op, valid, kind, geom, slot):
    """앞→뒤 순서 = 원점 거리 오름차순(무효 칸은 뒤)으로 표본마다 정렬해 dict 로."""
    r = np.linalg.norm(mean0, axis=-1)
    key = np.where(valid, r, np.inf)
    perm = np.argsort(key, axis=1, kind="stable")
    tk = lambda x: np.take_along_axis(x, perm.reshape(perm.shape + (1,) * (x.ndim - 2)), 1)  # noqa: E731
    out = dict(mean0=tk(mean0), vel=tk(vel), cov0=tk(cov0), grow=tk(grow), op=tk(op), valid=tk(valid), kind=tk(kind),
               geom=tk(geom), slot=tk(slot))
    out["mean0"] = out["mean0"].astype(np.float32); out["vel"] = out["vel"].astype(np.float32)
    out["cov0"] = out["cov0"].astype(np.float32); out["grow"] = out["grow"].astype(np.float32)
    out["op"] = out["op"].astype(np.float32); out["geom"] = out["geom"].astype(np.float32)
    out["kind"] = out["kind"].astype(np.int64); out["slot"] = out["slot"].astype(np.int64)
    # 무효 칸은 값 0·공분산 단위(렌더에서 가중 0) — 비유한 금지
    inv = ~out["valid"]
    for k in ("mean0", "vel", "op", "geom", "grow"):
        out[k][inv] = 0
    out["cov0"][inv] = np.eye(2, dtype=np.float32)
    out["kind"][inv] = 0          # 수정(2026-12-02 스모크): 무효 물체 칸 클래스 −1 이 임베딩 색인 범위를 벗어남 → 0(렌더 가중 0 이라 값 무관)
    for k, v in out.items():
        if v.dtype.kind == "f" and not np.isfinite(v).all():
            raise RuntimeError(f"Gaussian 장 {k} 비유한")
    return out


def teacher_field(tokens, geom_path=GEOM, calib_path=CALIB):
    """tokens 순서의 교사 Gaussian 장. 교사 답이 없는 token 은 예외(건너뛰지 않음)."""
    g = np.load(geom_path)
    c = json.load(open(calib_path))["calib"]
    pos = {t: i for i, t in enumerate(g["tokens"])}
    miss = [t for t in tokens if t not in pos]
    if miss:
        raise RuntimeError(f"교사 기하 없음 {len(miss)} 개(예: {miss[:3]})")
    ix = np.array([pos[t] for t in tokens])
    obj, ov = g["obj"][ix].astype(np.float64), g["obj_valid"][ix].astype(bool)
    xy = g["obj_xy_cal"][ix].astype(np.float64); conf = g["obj_conf"][ix].astype(np.float64)
    vel = np.nan_to_num(g["obj_vel_text"][ix].astype(np.float64))
    cls10 = g["obj_cls"][ix].astype(np.int64)
    mp, mv = g["map"][ix].astype(np.float64), g["map_valid"][ix].astype(bool)
    n = len(ix)
    if (cls10[ov] < 0).any():
        raise RuntimeError("유효 칸인데 클래스 −1")
    L, W = np.maximum(obj[..., 2], 0.1), np.maximum(obj[..., 3], 0.1)
    hx, hy = obj[..., 4], obj[..., 5]
    hd_ok = (np.abs(hx) + np.abs(hy)) > 0.5
    cf = np.clip(conf, CONF_MIN, 1.0)
    cov_o = _box_cov(L, W, hx, hy, hd_ok) + _err_cov(xy, c["sig_r"], c["sig_t"]) / cf[..., None, None]
    spd = np.linalg.norm(vel, axis=-1)
    moving = spd > 0
    grow_o = np.where(moving, float(c["sig_fut"]), G_STATIC)
    r = np.linalg.norm(xy, axis=-1)
    geom_o = np.stack([L / 10, W / 10, spd / 10, hx * hd_ok, hy * hd_ok, hd_ok.astype(float), conf, r / 50,
                       moving.astype(float), np.zeros_like(r)], -1)
    # 지도: map 열 [pc, n_div, n_bnd, 단면 0/10/20 × (div_l, div_r, bnd_l, bnd_r), free]
    lat = mp[:, 3:15].reshape(n, 3, 4); lv = mv[:, 3:15].reshape(n, 3, 4)
    sgn = np.array([-1.0, 1.0, -1.0, 1.0])                     # 왼쪽 = −x(라이다 x 오른쪽)
    yy = np.array([0.0, 10.0, 20.0])
    mx = lat * sgn; my = np.broadcast_to(yy[None, :, None], lat.shape)
    mean_m = np.stack([mx, my], -1).reshape(n, 12, 2)
    isb = np.array([0, 0, 1, 1], bool)
    sl = np.where(isb, c["map_sig_lat"][1], c["map_sig_lat"][0])
    cov_m = np.zeros((n, 3, 4, 2, 2)); cov_m[..., 0, 0] = sl ** 2; cov_m[..., 1, 1] = float(c["map_sig_long"]) ** 2
    op_m = 1 / (1 + np.exp(-np.where(isb, c["map_logit0"][1], c["map_logit0"][0])))
    op_m = np.broadcast_to(op_m, (n, 3, 4)).reshape(n, 12)
    kind_m = np.broadcast_to(np.where(isb, KIND_MAP_BND, KIND_MAP_DIV), (n, 3, 4)).reshape(n, 12)
    geom_m = np.zeros((n, 12, G_DIM)); geom_m[..., 7] = np.linalg.norm(mean_m, axis=-1) / 50; geom_m[..., 9] = 1.0
    valid_m = lv.reshape(n, 12) & np.isfinite(mean_m).all(-1)
    mean_m = np.nan_to_num(mean_m)
    f = _finish(np.concatenate([xy, mean_m], 1), np.concatenate([vel, np.zeros((n, 12, 2))], 1),
                np.concatenate([cov_o, cov_m.reshape(n, 12, 2, 2)], 1), np.concatenate([grow_o, np.zeros((n, 12))], 1),
                np.concatenate([conf, op_m], 1), np.concatenate([ov, valid_m], 1), np.concatenate([cls10, kind_m], 1),
                np.concatenate([geom_o, geom_m], 1), np.concatenate([np.broadcast_to(np.arange(8), (n, 8)), np.full((n, 12), 8)], 1))
    return f


def student_field(samples, calib_path=CALIB):
    """진단군: 학생 검출(재선택 기록의 conf ≥ 0.15 앵커 상위 8 개)로 같은 규칙의 Gaussian 장. 지도 칸 없음, 교사 토큰 없음.
    앵커 = [x, y, z, log s0, log s1, log s2, sin, cos, vx, vy, vz](라이다); s0 를 진행축, s1 을 수직축으로 둔다."""
    c = json.load(open(calib_path))["calib"]
    n = len(samples)
    xy = np.zeros((n, 8, 2)); vel = np.zeros((n, 8, 2)); conf = np.zeros((n, 8)); ov = np.zeros((n, 8), bool)
    L = np.ones((n, 8)); W = np.ones((n, 8)); hx = np.zeros((n, 8)); hy = np.ones((n, 8))
    for i, s in enumerate(samples):
        a = s["anchors"].numpy().astype(np.float64); cf = s["conf"].numpy().astype(np.float64)
        o = np.argsort(-cf, kind="stable")[:8]; m = len(o)
        if m == 0:
            continue
        a = a[o]
        xy[i, :m] = a[:, :2]; vel[i, :m] = a[:, 8:10]; conf[i, :m] = cf[o]; ov[i, :m] = True
        L[i, :m] = np.exp(a[:, 3]); W[i, :m] = np.exp(a[:, 4])
        nr = np.hypot(a[:, 7], a[:, 6]).clip(1e-6)
        hx[i, :m] = a[:, 7] / nr; hy[i, :m] = a[:, 6] / nr
    hd_ok = ov.copy()
    cf = np.clip(conf, CONF_MIN, 1.0)
    cov = _box_cov(L, W, hx, hy, hd_ok) + _err_cov(xy, c["sig_r"], c["sig_t"]) / cf[..., None, None]
    spd = np.linalg.norm(vel, axis=-1); moving = spd > 0.5
    grow = np.where(moving, float(c["sig_fut"]), G_STATIC)
    r = np.linalg.norm(xy, axis=-1)
    geom = np.stack([L / 10, W / 10, spd / 10, hx, hy, hd_ok.astype(float), conf, r / 50, moving.astype(float), np.zeros_like(r)], -1)
    z = lambda *s: np.zeros((n, 12) + s)  # noqa: E731
    return _finish(np.concatenate([xy, z(2)], 1), np.concatenate([vel, z(2)], 1),
                   np.concatenate([cov, np.broadcast_to(np.eye(2), (n, 12, 2, 2))], 1), np.concatenate([grow, z()], 1),
                   np.concatenate([conf, z()], 1), np.concatenate([ov, np.zeros((n, 12), bool)], 1),
                   np.concatenate([np.full((n, 8), KIND_STU), np.full((n, 12), KIND_STU)], 1),
                   np.concatenate([geom, z(G_DIM)], 1), np.full((n, 20), -1))


# ---------------------------------------------------------------- 렌더(torch)
def probe_points(traj):
    """traj (R, T, 2) 라이다 누적 경로점 → 탐침 (R, T, P, 2), 진행 단위벡터 hd (R, T, 2).
    자차 상자 중심 = 경로점 + 0.5 m·hd(평가기와 같음). 탐침 15 개 = 중심 + f·hd + l·left, 마지막 1 개 = 중심(자차 상자 겹침 칸)."""
    import torch
    prev = torch.cat([torch.zeros_like(traj[:, :1]), traj[:, :-1]], 1)
    d = traj - prev
    nr = d.norm(dim=-1, keepdim=True)
    fb = torch.tensor([0.0, 1.0], device=traj.device, dtype=traj.dtype)
    hd = torch.where(nr > 0.1, d / nr.clamp_min(1e-6), fb)
    left = torch.stack([-hd[..., 1], hd[..., 0]], -1)
    ctr = traj + EGO_FWD * hd
    pf = torch.tensor(PROBE_FWD, device=traj.device, dtype=traj.dtype); pl = torch.tensor(PROBE_LAT, device=traj.device, dtype=traj.dtype)
    ff, ll = torch.meshgrid(pf, pl, indexing="ij")
    ff, ll = ff.reshape(-1), ll.reshape(-1)
    pts = ctr[:, :, None] + ff[None, None, :, None] * hd[:, :, None] + ll[None, None, :, None] * left[:, :, None]
    return torch.cat([pts, ctr[:, :, None]], 2), hd


def render_weights(traj, fld, alpha_max=0.99):
    """traj (B, M, T, 2) 후보 경로점, fld: 표본별 Gaussian 장 텐서 dict (B, K, ...) — 이미 앞→뒤 정렬.
    반환 wt (B, M, T, P, K) 앞→뒤 합성 가중 w_k Π_{j<k}(1 − w_j), A (B, M, T, P) = 1 − Π(1 − w_k).
    w_k(p) = min(α_k exp(−½ dᵀ Σ_k(τ)⁻¹ d), alpha_max)·valid_k; 마지막 탐침(자차 상자)은 Σ_k(τ) + Σ_ego(진행 방위)."""
    import torch
    B, M, T, _ = traj.shape
    pts, hd = probe_points(traj.reshape(B * M, T, 2))
    pts = pts.reshape(B, M, T, P, 2); hd = hd.reshape(B, M, T, 2)
    tau = (torch.arange(1, T + 1, device=traj.device, dtype=traj.dtype) * DT)
    mean = fld["mean0"][:, None] + fld["vel"][:, None] * tau[None, :, None, None]                # (B,T,K,2)
    eye = torch.eye(2, device=traj.device, dtype=traj.dtype)
    cov = fld["cov0"][:, None] + (fld["grow"][:, None] * tau[None, :, None]).pow(2)[..., None, None] * eye   # (B,T,K,2,2)
    vl, vw = EGO_L ** 2 / 12.0, EGO_W ** 2 / 12.0
    u = hd; v = torch.stack([-hd[..., 1], hd[..., 0]], -1)
    ce = vl * u[..., :, None] * u[..., None, :] + vw * v[..., :, None] * v[..., None, :]          # (B,M,T,2,2)
    d = pts[:, :, :, :, None, :] - mean[:, None, :, None, :, :]                                   # (B,M,T,P,K,2)
    C = cov[:, None, :, None].expand(B, M, T, P, -1, 2, 2).clone()
    C[:, :, :, P - 1] = C[:, :, :, P - 1] + ce[:, :, :, None]
    a, b, dd = C[..., 0, 0], C[..., 0, 1], C[..., 1, 1]
    det = (a * dd - b * b).clamp_min(1e-9)
    m = (dd * d[..., 0] ** 2 - 2 * b * d[..., 0] * d[..., 1] + a * d[..., 1] ** 2) / det
    w = (fld["op"][:, None, None, None] * torch.exp(-0.5 * m)).clamp(max=alpha_max) * fld["valid"][:, None, None, None].to(traj.dtype)
    one_m = 1.0 - w
    trans = torch.cumprod(torch.cat([torch.ones_like(one_m[..., :1]), one_m[..., :-1]], -1), -1)
    return w * trans, 1.0 - torch.prod(one_m, -1)


def field_to_torch(f, rows, dev):
    import torch
    return {k: torch.as_tensor(f[k][rows], device=dev) for k in ("mean0", "vel", "cov0", "grow", "op", "valid", "kind", "geom", "slot")}


def save_field(path, f, **extra):
    np.savez(path, **f, **extra)


def load_field(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


if __name__ == "__main__":
    print(os.path.abspath(__file__))

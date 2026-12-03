# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-02): 데이터셋 공통 선택 스택 — nuScenes 어댑터(자료 D 와 라벨만 만든다; 계산은 tools/selstack/core·geom).
"""입력(기존 기록, 새 GPU 추론 없음):
  results/rebaseline_scenereset_20261203/rerank/prep_s{s}_{split}.npz  — 16 모드 궤적 reg (6×2 누적, 라이다 좌표 y 전진), cls, feat16, 시점별 L2·충돌(GT 상자,
      tools/eval_nusc_planning.py single_coll, GT 자차 충돌 시점 제외), ev(미래 GT 완비 = 평가 5,119 표본 집합).
  results/rebaseline_scenereset_20261203/rerank/dump_s{s}_{split}/dump.pt — 모델 자신의 검출 앵커(≥ 0.15) [X,Y,Z,W,L,H,sin,cos,VX,VY,VZ]·확신도,
      운동 예측 6 모드 × 6 걸음(누적 변위)·모드 점수. (rescore_splat 과 같은 규약: 크기 exp(clamp(W/L, 5)), 위치 = 변위 + 앵커 중심)
  data/infos/nuscenes_infos_{split}.pkl — 장면·시각(사슬 직전 관계), ego2global·lidar2ego(전역 자세), ego_status(속도·가속도 크기).
산출 results/rebaseline_scenereset_20261203/selstack/nusc/D_s{s}_{split}.npz:
  tokens, log(=scene), prev, poses (n,16,6,3) x 전진 자차 좌표(라이다를 −90° 회전) + 방위(traj_yaw 규칙), traj (n,16,12) 정규화, feat (n,16,256) f16,
  L, raw(cls logit), veto(전부 False — nuScenes 모델에 −999 거부 없음), cmd, ego (n,7) = 라이다 원점 전역 [x, y, 라이다 x 축 방위, vx, vy, ax, ay],
  af (n,16,13) 에이전트 기하(geom.ag_block), fail (n,16,1) 안전 실패 = 3 s 안 GT 상자 충돌, L2w·Cw (n,16) 평가기 가중 L2·충돌(표본 기여),
  ev. EC (n,16,16) 은 ec_pdm.py(공식 EC 정의) 산출을 load 에서 붙인다.
지도 묶음(mf): 기존 nuScenes 기록에 예측 지도가 없다 → 이번 nuScenes 스택은 map 묶음 없이 돈다(사전 등록에 명시; 재기록은 GPU 필요).
교사 답 묶음(lf): nuScenes 교사 답 파싱 기록이 없다 → lang 묶음 없음(교사 경로는 상류 교사 재선택 머리의 선택·점수 resc 로 들어온다).
"""
import argparse
import os
import pickle  # 신뢰 자료: 저장소 자체 infos
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
from tools.rebaseline_scenereset.selstack import geom as G  # noqa: E402

RR = os.path.join(ROOT, "results/rebaseline_scenereset_20261203/rerank")
OUT = os.path.join(ROOT, "results/rebaseline_scenereset_20261203/selstack/nusc")
WT = np.array([(1 / 3) * ((t <= 1) / 2 + (t <= 3) / 4 + (t <= 5) / 6) for t in range(6)])   # head.py WT(평가기 누적 평균 가중)
EGO_LEN, EGO_WID, EGO_OFF = 4.08, 1.73, 0.5    # plan_decoder: nuScenes ego_size[0:2]·rescore_ego_offset(라이다 원점 → 상자 중심 전방)
RECT = (EGO_OFF - EGO_LEN / 2, EGO_OFF + EGO_LEN / 2, EGO_WID / 2)
START_YAW = 0.0   # 수정(2026-12-02): 아래 x 전진 좌표로 돌린 뒤의 시작 방위(라이다 y 전진 → x 전진, NAVSIM 과 같은 축 규약)
TRAJ_OFF = np.array([8.0, 0.0]); TRAJ_SCALE = np.array([10.0, 4.0])
ROT = lambda xy: np.stack([xy[..., 1], -xy[..., 0]], -1)   # 라이다(y 전진) → x 전진: x' = y, y' = −x (방위 −π/2)   # 후보 궤적 정규화(데이터셋 상수, 안전 헤드 입력)


def traj_yaw(xy, start_yaw=START_YAW, thr=0.5):
    """models/common/gaussian_splat.traj_yaw 의 numpy 판. xy (...,T,2) → (...,T) (원점 앞에 붙여 계산)."""
    z = np.zeros(xy.shape[:-2] + (1, 2))
    Q = np.concatenate([z, xy], -2)
    yaw = np.zeros(Q.shape[:-1])
    yaw[..., 1:-1] = np.arctan2(Q[..., 2:, 1] - Q[..., :-2, 1], Q[..., 2:, 0] - Q[..., :-2, 0])
    yaw[..., -1] = np.arctan2(Q[..., -1, 1] - Q[..., -2, 1], Q[..., -1, 0] - Q[..., -2, 0])
    yaw[..., 0] = start_yaw
    dist = np.linalg.norm(Q[..., -1, :] - Q[..., 0, :], axis=-1)
    yaw = np.where((dist < thr)[..., None], yaw[..., :1], yaw)
    return yaw[..., 1:]


def quat_yaw_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def build(seed, split):
    import torch
    t0 = time.time()
    z = np.load(os.path.join(RR, f"prep_s{seed}_{split}.npz"))
    dump = torch.load(os.path.join(RR, f"dump_s{seed}_{split}", "dump.pt"), map_location="cpu", weights_only=False)
    S = dump["samples"]
    toks = z["tokens"].astype(str); n = len(toks)
    if [s["token"] for s in S] != list(toks):
        raise RuntimeError("dump 와 prep 의 표본 순서가 다르다")
    inf = pickle.load(open(os.path.join(ROOT, f"data/infos/nuscenes_infos_{split}.pkl"), "rb"))["infos"]
    I = {x["token"]: x for x in inf}
    reg = ROT(z["reg"].astype(np.float64))                             # (n,16,6,2) x 전진
    yaw = traj_yaw(reg)
    poses = np.concatenate([reg, yaw[..., None]], -1)
    traj = ((reg - TRAJ_OFF) / TRAJ_SCALE).reshape(n, 16, 12).astype(np.float32)
    # 전역 자세(라이다 원점)
    ego = np.zeros((n, 7)); ts = np.zeros(n); scene = z["scene"].astype(str)
    for k, t in enumerate(toks):
        x = I[t]
        Re = quat_yaw_R(x["ego2global_rotation"]); Rl = quat_yaw_R(x["lidar2ego_rotation"])
        R = Re @ Rl; tr = Re @ np.asarray(x["lidar2ego_translation"]) + np.asarray(x["ego2global_translation"])
        es = np.asarray(x["ego_status"], np.float64)
        ego[k] = [tr[0], tr[1], np.arctan2(R[1, 0], R[0, 0]) + np.pi / 2, es[6], es[7], es[0], es[1]]   # x' 축(= 라이다 y 축) 전역 방위
        ts[k] = x["timestamp"] / 1e6
        if x["scene_token"] != scene[k]:
            raise RuntimeError("장면 불일치")
    prev = np.full(n, -1)
    for sc in np.unique(scene):
        ii = np.where(scene == sc)[0]; ii = ii[np.argsort(ts[ii])]
        for a, b in zip(ii[:-1], ii[1:]):
            dt = ts[b] - ts[a]
            if 0.35 < dt < 0.65:
                prev[b] = a
    # 사슬 순서(직전이 항상 앞)로 정렬
    order = np.lexsort((ts, scene))
    inv = np.empty(n, int); inv[order] = np.arange(n)
    prev_o = np.where(prev[order] >= 0, inv[np.maximum(prev[order], 0)], -1)
    assert all(p < i for i, p in enumerate(prev_o))
    # 에이전트 기하
    A = max(len(s["conf"]) for s in S); A = max(A, 1)
    sc_ = np.zeros((n, A)); ctr = np.zeros((n, A, 2)); yaw0 = np.zeros((n, A)); vel = np.zeros((n, A, 2))
    Lh = np.full((n, A), 0.1); Wd = np.full((n, A), 0.1); vru = np.zeros((n, A), bool)
    tj = np.zeros((n, A, 6, 6, 2)); tsc = np.zeros((n, A, 6)); tsc[..., 0] = 1.0
    for k, s in enumerate(S):
        m = len(s["conf"])
        if m == 0:
            continue
        an = s["anchors"].double().numpy(); sc_[k, :m] = s["conf"].double().numpy()
        ctr[k, :m] = ROT(an[:, :2]); yaw0[k, :m] = np.arctan2(an[:, 6], an[:, 7]) - np.pi / 2; vel[k, :m] = ROT(an[:, 8:10])
        dims = np.exp(np.minimum(an[:, [3, 4]], 5.0))
        Lh[k, :m] = np.maximum(dims[:, 0], 0.1); Wd[k, :m] = np.maximum(dims[:, 1], 0.1)
        vru[k, :m] = (dims[:, 0] < 2.0) & (dims[:, 1] < 1.0)          # 클래스 미기록 → 크기 대용(보행자·자전거 크기)
        tj[k, :m] = ROT(s["mreg"].double().numpy()[:, :, :6] + an[:, None, None, :2])
        tsc[k, :m] = s["mcls"].double().numpy()
    af = np.zeros((n, 16, len(G.AG_NAMES)), np.float32)
    for b in range(0, n, 64):
        sl = slice(b, min(n, b + 64))
        af[sl] = G.ag_block(poses[sl], sc_[sl], ctr[sl], yaw0[sl], vel[sl], Lh[sl], Wd[sl], vru[sl], tj[sl], tsc[sl], RECT, dt=0.5)
    L2 = np.nan_to_num(z["L2"].astype(np.float64)); COL = z["COL"].astype(np.float64)
    D = dict(tokens=toks, log=scene, poses=poses, traj=traj, feat=z["feat16"], L=np.linalg.norm(reg[:, :, -1], axis=-1),
             raw=z["cls"].astype(np.float64), veto=np.zeros((n, 16), bool), cmd=np.array([s["cmd"] for s in S]), ego=ego, af=af,
             fail=(COL.max(-1) > 0)[..., None].astype(np.float32), L2w=L2 @ WT, Cw=COL @ WT, ev=z["ev"], sel_dep=z["sel_dep"], ts=ts)
    D = {k: v[order] for k, v in D.items()}
    D["prev"] = prev_o
    # EC 라벨은 공식 정의(PDM 시뮬 상태)로 tools/selstack/adapters/ec_pdm.py 가 따로 만든다(EC_D_*.npz, navsim env).
    D["order"] = order
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, f"D_s{seed}_{split}.npz"), **D)
    print(f"[nusc D] s{seed} {split}: n {n}, 직전 있음 {int((prev_o >= 0).sum())}, ev {int(D['ev'].sum())}, "
          f"검출 ≥0.3 평균 {float((sc_ >= 0.3).sum(1).mean()):.1f}, {time.time() - t0:.0f}s", flush=True)


def load(seed, split):
    z = np.load(os.path.join(OUT, f"D_s{seed}_{split}.npz"))
    D = {k: z[k] for k in z.files}
    e = np.load(os.path.join(OUT, f"EC_D_s{seed}_{split}.npz"))
    if not np.array_equal(e["tokens"], D["tokens"]):
        raise RuntimeError("EC 표 token 순서 불일치")
    D["EC"] = e["EC"]
    return D


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--split", required=True)
    a = ap.parse_args()
    build(a.seed, a.split)

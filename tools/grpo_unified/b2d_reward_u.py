# 수정(2026-12-02): 통일 GRPO 의 B2D 보상(공통 곱 형식) — 새 파일. 설계 docs/grpo_unified_20261202.md §2.
"""B2D 보상 r = 1[새 충돌 없음] · 1[새 차로 이탈 없음] × progress  (unified.product_reward 와 같은 꼴: 관문 2 개 × 연속 항 1 개).

- 새 충돌·progress: tools/b2d/grpo/b2d_reward.frame_rewards 그대로(평가기 함수, 무수정 import).
- 새 차로 이탈(NAVSIM DAC 의 B2D 대응 — 폐쇄 루프 DS 의 'outside route lanes' 벌점과 같은 성격):
  경유점 t 에서 후보가 GT 'Center' 중심선(b2d_map_infos.pkl, 라이다 좌표) 거리 > D_OFF(2.0 m) 이고 GT 경유점은 ≤ D_OFF 일 때.
  D_OFF = tools/b2d_teacher_rerank/common_b2d.D_OFF 와 같은 사전 고정값(차로 폭 3.5 m 의 절반 + 여유). 새 충돌과 같은 원칙
  (GT 자신도 이탈한 시점은 세지 않음). 중심선이 없는 프레임은 이탈 관문 1(정의 안 됨, 기록).
- j_f(시간 커널) = 두 관문 중 처음 실패한 경유점(unified.first_fail).
"""
import numpy as np

import b2d_reward as RW      # tools/b2d/grpo (호출자가 sys.path 에 넣음)
import unified as U

D_OFF = 2.0
SOFT_W = np.array([5.0])      # 연속 항 1 개(progress) — 가중 값은 결과에 영향 없음(평균 = progress)


def lane_dist(pts, segs):
    """pts (..., 2), segs (S, 2, 2) → 거리 (...). BLAS 행렬곱 없이 원소 연산만(서버 OpenBLAS 결함 회피 — common_b2d 주석 참고)."""
    P = np.asarray(pts, np.float64)
    a, b = segs[:, 0], segs[:, 1]
    d = b - a
    L2 = np.maximum((d ** 2).sum(-1), 1e-12)
    flat = P.reshape(-1, 2)
    t = np.clip(((flat[:, None] - a[None]) * d[None]).sum(-1) / L2[None], 0, 1)
    proj = a[None] + t[..., None] * d[None]
    dist = np.sqrt(((flat[:, None] - proj) ** 2).sum(-1)).min(1)
    return dist.reshape(P.shape[:-1]), None


def lane_dist_near(pts, segs, seg_max=2.0, d_off=D_OFF):
    """수정(2026-12-02, 속도): lane_dist 와 같은 '> d_off' 판정만 필요한 호출용. 선분 중점 KD 트리로 각 점에서 d_off + seg_max/2 + 0.5 안
    선분만 정확히 재고, 그 안에 선분이 없으면 inf(→ > d_off, 판정 같음). 중심선 조각 길이 ≤ seg_max(LaneStore 가 나눔)가 전제."""
    from scipy.spatial import cKDTree
    P = np.asarray(pts, np.float64)
    flat = P.reshape(-1, 2)
    out = np.full(len(flat), np.inf)
    if len(segs) == 0:
        return out.reshape(P.shape[:-1]), None
    L = np.sqrt(((segs[:, 1] - segs[:, 0]) ** 2).sum(-1))
    if L.max() > seg_max + 1e-6:
        raise ValueError(f"중심선 조각 길이 {L.max():.3f} > {seg_max} — LaneStore 조각 나누기 전제 위반")
    tree = cKDTree(0.5 * (segs[:, 0] + segs[:, 1]))
    for i, ids in enumerate(tree.query_ball_point(flat, d_off + seg_max / 2 + 0.5)):
        if ids:
            out[i] = lane_dist(flat[i:i + 1], segs[ids])[0][0]
    return out.reshape(P.shape[:-1]), None


def frame_rewards_u(cands, gt, boxes, attr, segs, pm=None):
    o = RW.frame_rewards(cands, gt, boxes, attr, pm)
    segs = np.asarray(segs, np.float64).reshape(-1, 2, 2)
    off = U.offlane_steps(cands, gt, lane_dist_near, segs, D_OFF)   # 수정(2026-12-02, 속도) #이전 lane_dist
    no_off = ~off.any(1)
    first_off = np.where(off.any(1), off.argmax(1), -1)
    gates = np.stack([o["no_new_coll"].astype(np.float64), no_off.astype(np.float64)], 1)
    r = U.product_reward(gates, o["progress"][:, None], SOFT_W)
    jf = U.first_fail(np.stack([o["first_new_coll"], first_off], 1))
    o.update(r=r, r_old=o["r"], no_new_off=no_off, first_new_off=first_off, jf=jf, n_segs=len(segs))
    return o


def score_job_u(job):
    pm = RW.planning_metric()
    out = {}
    for f in job["frames"]:
        out[f["tok"]] = frame_rewards_u(f["cands"], f["gt"], f["boxes"], f["attr"], f["segs"], pm)
    return dict(key=job["key"], out=out)


class LaneStore:
    """도시별 GT 'Center' 중심선 선분(세계 좌표) → 프레임마다 질의 점(후보·GT 경유점) 근처 선분만 world2lidar 로 옮겨 돌려준다.
    common_b2d.center_lanes 와 같은 원천·같은 변환(world2lidar @ [x, y, z, 1]), 행렬곱은 einsum(BLAS 미사용).
    수정(2026-12-02, 스모크 실측): 도시 전체 선분(Town12·13 은 2,400만–3,200만 개)을 프레임마다 거르면 6.8 s/프레임, 반경 80 m 안
      19,200 선분으로 거리 계산 1.5 s/프레임 → B2D step 이 3 s 에서 85 s 로 느려졌다. 원인 자리에서 고친다: (1) 선분을 SEG_MAX(2 m)
      이하 조각으로 나눠(기하 불변) 중점 격자(CELL m) 색인, (2) 질의 점들의 세계 좌표 상자 ± (D_OFF + SEG_MAX/2 + 0.5 m) 안 격자 칸만 읽는다.
      어떤 점에서 거리 ≤ D_OFF 인 선분 조각은 중점이 그 점에서 D_OFF + SEG_MAX/2 안이므로 이탈 판정(> D_OFF 여부)은 전체 선분과 같다
      (tests/test_unified_cpu.py t_lanes 가 center_lanes 와 비교)."""
    CELL = 10.0
    SEG_MAX = 2.0

    def __init__(self, map_pkl):
        import pickle  # 저장소 자체 지도 pkl(신뢰 자료)
        maps = pickle.load(open(map_pkl, "rb"))
        self.town = {}
        for name, mi in maps.items():
            A, B = [], []
            for pts, typ in zip(mi["lane_points"], mi["lane_types"]):
                if typ != "Center":
                    continue
                p = np.asarray(pts, np.float64)
                if len(p) >= 2:
                    p3 = p[:, :3] if p.shape[1] >= 3 else np.concatenate([p[:, :2], np.zeros((len(p), 1))], 1)
                    A.append(p3[:-1]); B.append(p3[1:])
            if not A:
                self.town[name] = None
                continue
            A, B = np.concatenate(A), np.concatenate(B)
            n = np.maximum(1, np.ceil(np.sqrt(((B[:, :2] - A[:, :2]) ** 2).sum(-1)) / self.SEG_MAX)).astype(np.int64)
            idx = np.repeat(np.arange(len(A)), n)
            k = np.arange(len(idx)) - np.repeat(np.cumsum(n) - n, n)
            f0, f1 = (k / n[idx])[:, None], ((k + 1) / n[idx])[:, None]
            a = A[idx] + f0 * (B[idx] - A[idx]); b = A[idx] + f1 * (B[idx] - A[idx])
            del A, B, idx, k, f0, f1
            mid = 0.5 * (a[:, :2] + b[:, :2])
            cx, cy = np.floor(mid[:, 0] / self.CELL).astype(np.int64), np.floor(mid[:, 1] / self.CELL).astype(np.int64)
            key = cx * 1_000_003 + cy
            order = np.argsort(key, kind="stable")
            key = key[order]
            uk, st, cnt = np.unique(key, return_index=True, return_counts=True)
            self.town[name] = dict(a=a[order].astype(np.float32), b=b[order].astype(np.float32),
                                   cells={int(u): (int(s0), int(s0 + c)) for u, s0, c in zip(uk, st, cnt)})
            del a, b, mid, cx, cy, key, order
        del maps

    def get(self, town, world2lidar, query_lidar, d_off=D_OFF):
        """query_lidar (..., 2) 라이다 점(후보·GT 경유점) → (S, 2, 2) 라이다 선분."""
        tw = self.town[town]
        if tw is None:
            return np.zeros((0, 2, 2))
        w2l = np.asarray(world2lidar, np.float64)
        l2w = np.linalg.inv(w2l)
        q = np.asarray(query_lidar, np.float64).reshape(-1, 2)
        qw = np.einsum("ij,nj->ni", l2w, np.concatenate([q, np.zeros((len(q), 1)), np.ones((len(q), 1))], 1))[:, :2]
        m = d_off + self.SEG_MAX / 2 + 0.5
        lo = np.floor((qw.min(0) - m) / self.CELL).astype(np.int64)
        hi = np.floor((qw.max(0) + m) / self.CELL).astype(np.int64)
        sl = [tw["cells"].get(int(x * 1_000_003 + y)) for x in range(lo[0], hi[0] + 1) for y in range(lo[1], hi[1] + 1)]
        sl = [s for s in sl if s is not None]
        if not sl:
            return np.zeros((0, 2, 2))
        a = np.concatenate([tw["a"][s0:s1] for s0, s1 in sl]).astype(np.float64)
        b = np.concatenate([tw["b"][s0:s1] for s0, s1 in sl]).astype(np.float64)
        S = np.stack([a, b], 1)
        h = np.concatenate([S, np.ones(S.shape[:2] + (1,))], -1)
        return np.einsum("ij,snj->sni", w2l, h)[..., :2]

# 신규(2026-11-27): NAVSIM EPDMS ≥ 92 — 시험 시각 후보 늘리기 여유 진단용. 16 후보 경로를 따라 진행 거리만 f 배로 늘린(줄인) 후보 16 개를 만든다.
"""입력 modes.npz 의 poses16 (n,16,8,3)(ego 프레임 x, y, heading, 0.5 s 간격) 각 후보를 원점에서 시작하는 꺾은선으로 보고,
시각 k 의 점을 호 길이 f·s_k 위치로 옮긴다(끝을 넘으면 마지막 구간 방향으로 직선 연장). heading 은 옮긴 위치가 속한 구간의 원래 heading 을 선형 보간.
나머지 키는 그대로 복사(채점기는 tokens·poses16·sel·raw16·resc16 만 읽음). 출력은 navtrain 진단 전용 — 배포 경로 변경 없음.
사용: $NAVSIM_PY tools/navsim/epdms92/make_aug_modes.py --modes <in>/modes.npz --factor 1.15 --out <out>/modes.npz
"""
import argparse
import os

import numpy as np


def stretch(P, f):
    """P (...,8,3) → 같은 모양, 진행 거리 f 배."""
    sh = P.shape
    Q = P.reshape(-1, 8, 3).astype(np.float64)
    out = np.empty_like(Q)
    for r in range(len(Q)):
        pts = np.concatenate([np.zeros((1, 3)), Q[r]], 0)
        seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        tgt = f * s[1:]
        for k, t in enumerate(tgt):
            if s[-1] < 1e-6:
                out[r, k] = pts[k + 1]
                continue
            j = int(np.searchsorted(s, t, side="right") - 1)
            j = min(max(j, 0), len(seg) - 1)
            while j > 0 and seg[j] < 1e-9:
                j -= 1
            a = (t - s[j]) / max(seg[j], 1e-9)
            if t > s[-1]:   # 끝 너머: 마지막 0 아닌 구간 방향으로 연장
                jj = len(seg) - 1
                while jj > 0 and seg[jj] < 1e-9:
                    jj -= 1
                d = (pts[jj + 1, :2] - pts[jj, :2]) / max(seg[jj], 1e-9)
                out[r, k, :2] = pts[-1, :2] + d * (t - s[-1])
                out[r, k, 2] = pts[-1, 2]
            else:
                out[r, k] = pts[j] + a * (pts[j + 1] - pts[j])
    return out.reshape(sh).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", required=True)
    ap.add_argument("--factor", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.modes)
    d = {k: z[k] for k in z.files}
    d["poses16"] = stretch(d["poses16"], a.factor)
    d["modes16"] = d["poses16"][..., :2].copy()
    d["aug_factor"] = np.array(a.factor)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out, **d)
    # 점검: f = 1 이면 원래와 같아야 한다
    assert np.allclose(stretch(z["poses16"][:50], 1.0), z["poses16"][:50], atol=1e-4)
    print("ok", a.out, d["poses16"].shape)


if __name__ == "__main__":
    main()

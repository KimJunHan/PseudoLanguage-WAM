# 수정(2026-12-02): 사용자 지시 "교사 3D 공간 인지 개선(검증 가능한 기하 보상 GRPO)" — 새 파일(CPU 보상 함수).
"""MF-PCG 카메라 행 답 → 검증 가능한 기하 보상(docs/teacher_spatial_improve_20261202.md §4, 사전 등록 — 계수 고정, 고르지 않음).

R = F1@2m + 0.5·F1@1m − 0.5·[형식 위반]
  - 답 물체: mf_format.parse_answer → lift_objects(c,d + 보정 → 현재 라이다 BEV x,y). x,y 는 모델이 쓰지 않는다(SFT 와 같은 형식).
  - 정답: pcg_common.objects_for_cam(이 카메라에 3D 중심이 보이는 10 클래스·LiDAR ≥ 1·55 m GT) 의 BEV 중심 = SFT 정답과 같은 대상.
  - 짝: 클래스별 헝가리안(scipy linear_sum_assignment, 비용 = BEV 거리, 문 밖은 짝 아님). F1 = 2TP/(2TP+FP+FN), 둘 다 비면 1.
    (F1 은 재현율·정밀도를 같이 묶어 '많이 말하기' 보상 해킹을 막는다 — VLM-R1·Perception-R1 근거)
  - 형식 위반 = 상한 도달(hit_max) ∨ 틀린 줄 ≥ 1 ∨ 개수 줄 없음 ∨ 선언 개수 ≠ 줄 수. 틀린 줄은 버리지 않고 FP 로도 세지 않는다(파서 규칙 그대로).
LiDAR·GT 는 보상(학습 라벨)에만 쓴다. 추론 입력은 카메라 영상 + 자차 상태 문장뿐(SFT 와 같음).
"""
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_geom_accuracy"))
import mf_format as M  # noqa: E402
import pcg_common as P1  # noqa: E402  (mf_format 이 경로를 넣는다)

W_F1_2, W_F1_1, W_FMT = 1.0, 0.5, 0.5


def gt_bev(info, cam):
    objs = P1.objects_for_cam(info, cam)
    gb = np.asarray(info["gt_boxes"])
    return [(o["cls"], float(gb[o["box_index"], 0]), float(gb[o["box_index"], 1])) for o in objs]


def hungarian_tp(pred, gt, gate):
    """pred, gt: list (cls, x, y). 클래스별 헝가리안, 거리 ≤ gate 인 짝 수."""
    tp = 0
    for c in {p[0] for p in pred} & {g[0] for g in gt}:
        P = np.array([[p[1], p[2]] for p in pred if p[0] == c]); G = np.array([[g[1], g[2]] for g in gt if g[0] == c])
        D = np.linalg.norm(P[:, None] - G[None], axis=2)
        C = np.where(D <= gate, D, 1e6)
        r, k = linear_sum_assignment(C)
        tp += int((D[r, k] <= gate).sum())
    return tp


def f1(tp, n_pred, n_gt):
    if n_pred == 0 and n_gt == 0:
        return 1.0
    return 2.0 * tp / (n_pred + n_gt)


def reward(gen_text, hit_max, info, cam, gt=None):
    """반환 (R, 세부 dict). info = 현재 표본 info(1F: 이전 프레임 사용 안 함)."""
    objs, bad, nd = M.parse_answer(gen_text)
    lifted = M.lift_objects(objs, [info, None, None, None], cam)
    pred = [(o["cls"], o["x"], o["y"]) for o in lifted]
    gt = gt_bev(info, cam) if gt is None else gt
    tp2 = hungarian_tp(pred, gt, 2.0); tp1 = hungarian_tp(pred, gt, 1.0)
    fmt_bad = bool(hit_max) or bad > 0 or nd is None or (nd != len(objs) + bad)
    F2 = f1(tp2, len(pred), len(gt)); F1_ = f1(tp1, len(pred), len(gt))
    R = W_F1_2 * F2 + W_F1_1 * F1_ - W_FMT * float(fmt_bad)
    return R, dict(f1_2=F2, f1_1=F1_, tp2=tp2, n_pred=len(pred), n_gt=len(gt), fmt_bad=fmt_bad, bad=bad)

# 수정(2026-12-02): 조정자 지시(P3 오라클 곡선: 교사 정보가 학생에 도움되려면 짝 위치 오차 ≲ 0.5 m·속도 오차 ≲ 0.5 m/s) — 새 파일.
"""정밀도 겨냥 보상(군 grpo_prec, docs/teacher_spatial_improve_20261202.md §9 사전 등록 — 계수 고정).

R = F1@2m + R_pos + 0.5·R_vel − 0.5·[형식 위반]
  R_pos = Σ_{TP@2m} exp(−(d/0.5)²) / max(n_pred, n_gt)          (연속 짝 거리 보상; 0.5 m 척도 = 학생 쓸모 문턱)
  R_vel = Σ_{TP@2m, GT 속도 유효} exp(−(‖v_ans − v_gt‖/0.5)²) / max(n_pred, n_gt)   (v_ans = 답의 v(vx,vy), 'na' 는 0 점)
  - 분모 max(n_pred, n_gt): 쉬운 물체만 말하거나 많이 말해 평균을 올리는 해킹을 막는다(소프트 F1 꼴).
  - 0–20 m 거리 과소 편향은 R_pos 의 연속 거리 항이 직접 벌한다(별도 편향 항은 중복이라 두지 않음).
  - 짝: 클래스별 헝가리안(BEV, 2 m 문) — geo_reward 와 같음. 정답 = pcg_common.objects_for_cam, 속도 = info gt_velocity.
LiDAR·GT 는 보상에만. 입력 = 같은 카메라 4 프레임 + 자차 상태 문장(파일럿 4F 와 같음).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

import geo_reward as GR

M, P1 = GR.M, GR.P1
W_F1, W_POS, W_VEL, W_FMT, S_POS, S_VEL = 1.0, 1.0, 0.5, 0.5, 0.5, 0.5


def gt_full(info, cam):
    objs = P1.objects_for_cam(info, cam)
    gb = np.asarray(info["gt_boxes"]); gv = np.asarray(info["gt_velocity"], float)
    return [(o["cls"], float(gb[o["box_index"], 0]), float(gb[o["box_index"], 1]),
             gv[o["box_index"]] if np.isfinite(gv[o["box_index"]]).all() else None) for o in objs]


def hungarian_pairs(pred, gt, gate=2.0):
    out = []
    for c in {p[0] for p in pred} & {g[0] for g in gt}:
        pi = [i for i, p in enumerate(pred) if p[0] == c]; gi = [j for j, g in enumerate(gt) if g[0] == c]
        D = np.linalg.norm(np.array([[pred[i][1], pred[i][2]] for i in pi])[:, None] - np.array([[gt[j][1], gt[j][2]] for j in gi])[None], axis=2)
        r, k = linear_sum_assignment(np.where(D <= gate, D, 1e6))
        out += [(pi[a], gi[b], float(D[a, b])) for a, b in zip(r, k) if D[a, b] <= gate]
    return out


def reward(gen_text, hit_max, info, cam, gt=None):
    objs, bad, nd = M.parse_answer(gen_text)
    lifted = M.lift_objects(objs, [info, None, None, None], cam)
    pred = [(o["cls"], o["x"], o["y"], o["v_direct"]) for o in lifted]
    gt = gt_full(info, cam) if gt is None else gt
    pr = hungarian_pairs(pred, gt)
    den = max(len(pred), len(gt))
    F1 = GR.f1(len(pr), len(pred), len(gt))
    r_pos = sum(np.exp(-(d / S_POS) ** 2) for _, _, d in pr) / den if den else 1.0
    vs = []
    for i, j, _ in pr:
        if gt[j][3] is None:
            continue
        v = pred[i][3]
        vs.append(0.0 if v is None else float(np.exp(-(np.hypot(v[0] - gt[j][3][0], v[1] - gt[j][3][1]) / S_VEL) ** 2)))
    r_vel = sum(vs) / den if den else 1.0
    fmt_bad = bool(hit_max) or bad > 0 or nd is None or (nd != len(objs) + bad)
    R = W_F1 * F1 + W_POS * r_pos + W_VEL * r_vel - W_FMT * float(fmt_bad)
    d_m = [d for _, _, d in pr]
    return R, dict(f1_2=F1, r_pos=r_pos, r_vel=r_vel, pos_err=float(np.mean(d_m)) if d_m else float("nan"),
                   n_pred=len(pred), n_gt=len(gt), fmt_bad=fmt_bad, bad=bad, f1_1=float("nan"), tp2=len(pr))

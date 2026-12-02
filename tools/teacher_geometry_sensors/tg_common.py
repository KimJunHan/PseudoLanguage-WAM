# 수정(2026-12-01): 사용자 지시 "교사 Qwen 이 인지한 depth·속도·동적 객체를 LiDAR·레이더·모델과 비교" — 새 파일(CPU 전용).
"""공통 상수·적재·짝·좌표 변환. 규칙은 docs/teacher_geometry_vs_sensors_20261201.md §2(사전 고정)와 같다."""
import json
import math
import os
import sys

import numpy as np
from pyquaternion import Quaternion

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))
import common_v2 as C2  # noqa: E402
import common as C1  # noqa: E402

OUT_DIR = os.path.join(ROOT, "results/teacher_geometry_sensors_20261201")
FIG_DIR = os.path.join(ROOT, "docs/figures/teacher_geometry_20261201")
INFO_VAL = os.path.join(ROOT, "data/infos/nuscenes_infos_val.pkl")
NUSC_ROOT = os.path.join(ROOT, "data/nuscenes")

DET = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian",
       "traffic_cone"]
NO_VEL = ("barrier", "traffic_cone")          # nuScenes AVE 제외 클래스
GATE = 2.0                                    # M1 주 문
GATE2 = 4.0                                   # M1 민감도 문
CAND_R = 57.0                                 # M1 후보 GT 거리
SCORE_TH = 0.3                                # M3 모델 작동점
MOVE_TH = 0.5                                 # M6
RADAR_PAD = 0.5                               # M5 한쪽 여유(m)
DIST_BINS = [(0, 10), (10, 20), (20, 30), (30, 50), (50, 99)]
RADARS = ["RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT"]
SEC_DEG = {"front": 0, "front-right": 45, "right": 90, "back-right": 135, "back": 180, "back-left": 225,
           "left": 270, "front-left": 315}
MODELS = {   # 표기 → (결과 경로 형식, 상태)
    "lang_dn": ("results/eval_hipad_nusc_dnfinal_lang_stage3_sft_mcmc_s{k}_ema_det_sel", "적용 최종"),
    "lang": ("results/eval_prevfinal_m{k}_ema_det_sel", "이전 최종(참고)"),
    "lidar_tok": ("results/eval_hipad_nusc_token_lidar_e3_nuim_stage3_sft_mcmc_s{k}_ema_det_sel", "비교"),
    "radar_tok": ("results/eval_hipad_nusc_token_radar_e3_nuim_stage3_sft_mcmc_s{k}_ema_det_sel", "비교"),
}
MODEL_LABEL = {"lang_dn": "Language+DN (final)", "lang": "Language (prev. final)", "lidar_tok": "LiDAR-token",
               "radar_tok": "Radar-token"}
SEEDS = (0, 1, 2)
RUNS = [f"{m}_s{k}" for m in MODELS for k in SEEDS]


def sec_unit(sec):
    b = math.radians(SEC_DEG[sec])
    return np.array([math.sin(b), math.cos(b)])


def sector_of(vx, vy):
    return C1.sector(C1.bearing_xy(vx, vy))


def condition(desc):
    d = desc.lower()
    if "night" in d:
        return "night"
    if "rain" in d:
        return "rain"
    return "day"


def load_teacher_val():
    """token → (teacher fold, [obj dict]). 파싱 실패는 예외(캐시 parse_ok 전부 참 — 조용히 버리지 않음)."""
    out = {}
    for f in ("teacher_A.jsonl", "teacher_B.jsonl"):
        for line in open(os.path.join(ROOT, "data/nuscenes/laq_cache/_index", f)):
            r = json.loads(line)
            if not r["part"].startswith("val"):
                continue
            p = C2.parse_answer(r["gen_text"])
            out[r["token"]] = (r["teacher"], p["objects"])
    return out


def load_label_val():
    """token → 정답 라벨 8 칸의 infos 상자 색인(box_index) 목록(재현율 분모)."""
    out = {}
    for line in open(os.path.join(ROOT, "data/vla_teacher/v2/teacher_gt_val.jsonl")):
        r = json.loads(line)
        out[r["token"]] = [int(t["box_index"]) for t in r["targets"]["objects"]]
    return out


def lidar2global(info):
    Re = Quaternion(info["ego2global_rotation"]).rotation_matrix
    Rl = Quaternion(info["lidar2ego_rotation"]).rotation_matrix
    R = Re @ Rl
    t = Re @ np.asarray(info["lidar2ego_translation"]) + np.asarray(info["ego2global_translation"])
    return R, t


def greedy_class(tp, tn, gp, gn, gate):
    """클래스별 거리 오름차순 탐욕 1:1. tp (N,2), tn 이름 목록, gp (M,2), gn. 반환 {교사 i: GT j}."""
    pairs = {}
    if len(tp) == 0 or len(gp) == 0:
        return pairs
    D = np.linalg.norm(tp[:, None, :] - gp[None, :, :], axis=2)
    same = np.asarray(tn)[:, None] == np.asarray(gn)[None, :]
    D = np.where(same, D, np.inf)
    used_i, used_j = set(), set()
    for f in np.argsort(D, axis=None):
        i, j = np.unravel_index(f, D.shape)
        if D[i, j] > gate:
            break
        if i in used_i or j in used_j:
            continue
        used_i.add(i); used_j.add(j); pairs[int(i)] = int(j)
    return pairs


def match_model(pred, gp_glob, gn, gate=GATE):
    """nuScenes 방식: 점수 내림차순, 같은 클래스·짝 안 된 가장 가까운 GT(≤ gate). 반환 {GT j: 예측 i}."""
    out = {}
    if pred is None or len(pred["score"]) == 0 or len(gp_glob) == 0:
        return out
    gn = np.asarray(gn)
    taken = np.zeros(len(gp_glob), bool)
    order = np.argsort(-pred["score"], kind="stable")
    for i in order:
        c = pred["name"][i]
        d = np.linalg.norm(gp_glob - pred["xy"][i][None], axis=1)
        d = np.where((gn == c) & ~taken, d, np.inf)
        j = int(np.argmin(d))
        if d[j] <= gate:
            taken[j] = True; out[j] = int(i)
    return out


def inbox_mask(pts, b, pad=0.0, use_z=True):
    x, y, z, l, w, h, yaw = b[:7]
    dx = pts[:, 0] - x; dy = pts[:, 1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    u = dx * c + dy * s; v = -dx * s + dy * c
    m = (np.abs(u) <= l / 2 + pad) & (np.abs(v) <= w / 2 + pad)
    if use_z:
        m &= np.abs(pts[:, 2] - z) <= h / 2
    return m


def box_corners(b):
    x, y, z, l, w, h, yaw = b[:7]
    c, s = math.cos(yaw), math.sin(yaw)
    xs = np.array([1, 1, -1, -1]) * l / 2; ys = np.array([1, -1, -1, 1]) * w / 2
    cx = x + xs * c - ys * s; cy = y + xs * s + ys * c
    bot = np.stack([cx, cy, np.full(4, z - h / 2)], 1); top = bot.copy(); top[:, 2] = z + h / 2
    return np.concatenate([bot, top], 0)


def bootstrap_ci(values, scenes, n=1000, seed=20261201, stat=np.nanmean):
    """장면 붓스트랩 95 % 구간(평균). values, scenes: 같은 길이."""
    values = np.asarray(values, float); scenes = np.asarray(scenes)
    ok = np.isfinite(values)
    values, scenes = values[ok], scenes[ok]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    us, inv = np.unique(scenes, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(us)); cnts = np.bincount(inv, minlength=len(us))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(us), size=(n, len(us)))
    bs = sums[idx].sum(1) / np.maximum(cnts[idx].sum(1), 1)
    return float(stat(values)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(values))

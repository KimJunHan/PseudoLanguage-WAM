# 신규(2026-12-02): 행동 토큰 주행 머리 v2 — B2D 폐쇄 루프용 온라인 부품(준비만, 미실행). 사전 등록 docs/b2d_action_head_20261202.md §6.
"""dump_b2d.py·prep_b2d.py 와 같은 정의를 틱마다 계산한다:
  attach(model)        : plan_cls_branch hook(마지막 층 align_query) + plan_decoder.select 감싸기(temp_2hz 모드 궤적·refer cls·박스 재채점 표시) — 모델 출력 불변
  x0_from(rec)         : prep_b2d 의 X0 33 열 + head_v2.anchor_cols(−cls) 3 열 = 36 (같은 순서)
  teacher_action(qh, qt, pca) : 온라인 교사 출력 qwen_hidden (1,L,1536)·qwen_type (1,L) 에서 action 폴더(형 6) 8 토큰 → 학습과 같은 PCA-256
  resample_5hz(traj2hz) / resample_spat2m(traj2hz) : 복호 궤적(0.5 s × 6, 3 s) → PID 입력(plan_speed_5hz 자리: 0.2 s × 6, plan_spat_2m 자리: 원점 거리 2 m × 6)
"""
import numpy as np

GROUPS = [("temp", "5hz"), ("spat", "2m"), ("temp", "2hz"), ("spat", "5m")]
ACTION_TYPE = 6          # teacher_folders = [context, detection, tracking, motion, map, plan, action]


def attach(model):
    """model = mmdet 모델(.head.onedecoder_head.plan_decoder). 반환 rec dict(틱마다 갱신)."""
    pd = model.head.onedecoder_head.plan_decoder
    at = [tuple(t) for t in pd.anchor_types]
    ref_g = at.index(tuple(pd.anchor_refer)); t2 = at.index(("temp", "2hz"))
    cap, rec = {}, {}
    n = 0
    for name, mod in model.named_modules():
        if name.startswith("head.onedecoder_head.plan_refine.") and name.endswith(".plan_cls_branch"):
            mod.register_forward_hook(lambda m, i, o: cap.__setitem__("feat", i[0].detach()))
            n += 1
    if n == 0:
        raise RuntimeError("plan_cls_branch 없음")
    orig = pd.select

    def sel(ego_output, det_output, motion_output, cls_preds, reg_preds, data):
        rec.clear()
        rec["cls"] = cls_preds[ref_g][0, 0].detach().float().cpu().numpy().copy()
        rec["reg2"] = reg_preds[t2][0, 0].detach().float().cpu().numpy().copy()
        cb = np.zeros(len(rec["cls"]), bool)
        if pd.with_rescore and len(det_output["prediction"]) > 0 and len(motion_output["prediction"]) > 0:
            c0 = cls_preds[t2][:, 0].detach().clone(); r0 = reg_preds[t2][:, 0].detach().clone()
            mc = motion_output["classification"][-1].sigmoid(); mr = motion_output["prediction"][-1].cumsum(-2)
            conf = det_output["classification"][-1].sigmoid().max(dim=-1).values
            c1, _ = pd.rescore(c0.clone(), r0, mc, mr, det_output["prediction"][-1], conf, ego_fut_mode=r0.shape[1])
            cb = (c1 != c0)[0].cpu().numpy()
        rec["coll_box"] = cb
        rec["feat"] = cap["feat"][0].float().cpu().numpy().copy()
        return orig(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
    pd.select = sel
    return rec


def x0_from(rec):
    import head_v2  # anchor_cols 정의 공유
    cls = rec["cls"][None]; reg = rec["reg2"][None]; n, M = cls.shape
    r12 = reg.reshape(n, M, 12)
    rank = np.argsort(np.argsort(-cls, 1), 1).astype(np.float32); top = reg[np.arange(n), cls.argmax(1)]
    x = np.concatenate([r12, r12 - r12.mean(1, keepdims=True), cls[..., None], rank[..., None],
                        np.linalg.norm(reg - top[:, None], axis=-1), rec["coll_box"].astype(np.float32)[None, :, None]], -1)
    return np.concatenate([x, head_v2.anchor_cols(-cls)], -1).astype(np.float32)        # (1, M, 36)


def teacher_action(qwen_hidden, qwen_type, pca_mean, pca_W, n_tok=8):
    h = qwen_hidden[0].float().cpu().numpy(); t = qwen_type[0].cpu().numpy()
    a = h[t == ACTION_TYPE]
    if a.shape != (n_tok, h.shape[-1]):
        raise RuntimeError(f"교사 action 토큰 {a.shape} (기대 {n_tok})")
    return ((a.astype(np.float64) - pca_mean) @ pca_W).astype(np.float32)[None]           # (1, 8, 256)


def resample_5hz(traj, dt_in=0.5, dt_out=0.2, n_out=6):
    """원점 포함 시간 선형 보간: 0.2..1.2 s"""
    t_in = np.arange(len(traj) + 1) * dt_in
    p = np.concatenate([np.zeros((1, 2)), traj], 0)
    t_out = np.arange(1, n_out + 1) * dt_out
    return np.stack([np.interp(t_out, t_in, p[:, k]) for k in (0, 1)], -1).astype(np.float32)


def resample_spat2m(traj, step=2.0, n_out=6):
    """학습 GT(get_ego_spatial_trajs 'uniform' 2 m)와 같은 뜻: 원점에서 거리 2k m 인 경로 위 점(첫 통과, 선분 안 선형 보간).
    복호 경로가 그 거리에 못 미치면 마지막 진행 방향(경로 길이 < 0.1 m 면 자차 전방 +y)으로 곧게 연장한다."""
    p = np.concatenate([np.zeros((1, 2)), np.asarray(traj, np.float64)], 0)
    d = np.linalg.norm(p, axis=1)
    seg = p[-1] - p[-2] if np.linalg.norm(p[-1] - p[-2]) >= 0.1 else (p[-1] if np.linalg.norm(p[-1]) >= 0.1 else np.array([0.0, 1.0]))
    u = seg / np.linalg.norm(seg)
    out, j = [], 1
    for k in range(1, n_out + 1):
        r = k * step
        while j < len(p) and d[j] < r:
            j += 1
        if j < len(p):
            a, b = p[j - 1], p[j]
            # |a + s(b − a)| = r 의 해(s ∈ [0,1])
            ab = b - a; A = ab @ ab; B = 2 * a @ ab; C = a @ a - r * r
            s = (-B + np.sqrt(max(B * B - 4 * A * C, 0.0))) / (2 * A) if A > 0 else 0.0
            out.append(a + np.clip(s, 0, 1) * ab)
        else:
            # 끝점에서 u 방향 연장: |e + s u| = r
            e = p[-1]; B = 2 * e @ u; C = e @ e - r * r
            s = (-B + np.sqrt(max(B * B - 4 * C, 0.0))) / 2
            out.append(e + s * u)
    return np.array(out, np.float32)

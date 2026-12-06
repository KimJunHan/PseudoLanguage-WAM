# 수정(2026-12-06): B2D 통합 C2 최종(C2-R + C2-RP + EntON + C3-E, 현 교사) 학생 디코더 — 새 파일. 사전 등록 초안 docs/c2_final_b2d_prereg_20261206.md.
#   nuScenes 통합 C2 최종(models/decoder/c2_r/*)·NAVSIM 판(models/decoder/c2_navsim/*)은 실행 중 사슬이 import → 무수정, 상속만 한다.
#   B2D 에서 데이터셋에 묶인 곳만 바꾼다.
#   (1) 교사 기하 장(_teacher_occ): B2D GGS npz(tools/b2d/ggs/build_teacher_geom_b2d.py → results/ggs_b2d_20261201/teacher_geom_b2d.npz,
#       obj (n,8,16)·mp (n,17)·kf_lidar2world (n,4,4), 2 Hz 키프레임 token "<clip>/<kf:05d>", ego_flu 좌표 = x 전방·y 왼쪽, 원점 = 라이다)
#       + B2D GGS 보정표(results/ggs_b2d_20261201/calib_teacher_geom_b2d.json, NAVSIM 표와 같은 키).
#       10 Hz 학습 프레임 → 키프레임은 C1 교사 캐시와 같은 키(LoadTeacherCacheB2D 의 out["teacher_key"], kf ≤ f·나이 ≤ 0.4 s)를 img_metas 로 받는다.
#       키프레임 기하를 현재 프레임으로 강체 보상(T = world2lidar_f @ kf_lidar2world → lidar_to_flu_T → compensate_geom; 빌더와 같은 식의 사본,
#       tools/b2d/ggs/test_ggs_b2d_cpu.py 의 보상 시험 통과 함수) 뒤, NAVSIM navsim_teacher_field 와 같은 규칙으로 Gaussian 장을 만들고
#       ego_flu → 학생 라이다 프레임(x 오른쪽·y 전방; x_l = −y_e, y_l = x_e)으로 돌린다(역공분산 [a,b,c] → [c,−b,a]).
#       규칙(nuScenes·NAVSIM 과 같음): 물체 Σ = 상자 + 오차/clip(conf, 0.1, 1), 불투명도 = conf = σ(obj_logit0[클래스, 거리 구간]),
#       지도 12 칸, 20 m 밖 exp(−(r − 20)/10) 감쇠. 교사 답 없는 키는 예외(대체 없음).
#   (2) 계획 확장(C2-RP/RPE): 시점 수 6(B2D ego_fut_ts = 6, 2 Hz = nuScenes 와 같음), 정규화 = B2D 계획 확산 값 (0, 16)/(31, 32)(라이다 축,
#       NAVSIM 판과 같은 규칙 "그 데이터셋 확산 정규화"), 명령 one-hot 6 차원(B2D command2hot) → MeanFlow 조건 폭 128 + 6 + ego_status 6.
#   (3) 미래 점유 재채점(eval 전용, 식 동일 z' = logit(σ(z)·(1 − P·c(E))^λ)): B2D 계획은 10 묶음(temp 5hz·2hz, spat 2m·5m, speed 6)이고
#       최종 모드 = anchor_refer ('spat','2m') 묶음 argmax 이며 모드 번호는 모든 묶음이 공유한다(모드 배정 기준 = spat 2m).
#       시각 t = 0.5/1/2 s 위치가 정확히 있는 묶음은 ('temp','2hz')(색인 0/1/3) 하나뿐이다 → 모드별 P 를 그 묶음 궤적으로 계산하고,
#       선택 묶음(anchor_refer)과 시간 묶음 자신의 logit 에 같은 벌점을 준다(nuScenes·NAVSIM 은 시간 묶음 = 선택 묶음이라 같은 결과).
#       speed·temp 5hz·spat 5m 묶음은 그대로(기존 box 재채점 경로 무변경). z 기울기는 NAVSIM 판처럼 보존(P 만 no_grad, 값 동일).
#   (4) MCMC SFT: SparseOneDecoderB2DSFT(tools/b2d_mcmc_sft_register.py)와 같은 plan_sft_key_multi(("temp","2hz") 묶음 정답만 SFT 키).
#   미래 물체 점유 MeanFlow 표적(gt_agent_fut_trajs 색인 0/1/3): B2D 데이터셋은 split_group = 5 로 info 를 5 프레임 간격 묶음으로 재배열하므로
#   get_agent_trajs(sample_rate 1)의 한 칸 = 0.5 s(nuScenes 2 Hz 와 같음) — 바꿀 것 없음(스모크에서 프레임 간격 5 확인).
import json
import os

import numpy as np
import torch
import torch.nn.functional as Fn
from mmdet.models import HEADS

from ..c2_r.c2r_decoder import _render_gauss, _sample
from ..c2_r.c2rp_decoder import _MFE, T_FUT
from ..c2_r.c2re_decoder import SparseOneDecoderDNC2RE, SparseOneDecoderDNC2RPE

__all__ = ["SparseOneDecoderDNC2REB2D", "SparseOneDecoderDNC2RPEB2D", "b2d_field_rows", "compensate_geom", "lidar_to_flu_T"]

_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))
CONF_MIN = 0.1
LANE_X = (0.0, 10.0, 20.0)          # ego_flu 전방 단면(build_teacher_geom_b2d.LANE_Y 와 같은 값)
GATE_R, GATE_L = 20.0, 10.0
R_L_E = np.array([[0.0, -1.0], [1.0, 0.0]])   # ego_flu → 라이다(build_teacher_geom_b2d.R_L_E 와 같음)


def _abs(p):
    return p if os.path.isabs(p) else os.path.join(_ROOT, p)


def compensate_geom(obj, mp, T_cur_kf):
    """tools/b2d/ggs/build_teacher_geom_b2d.compensate_geom 사본(같은 식; 빌더 모듈은 교사 파서를 import 하므로 학습 경로에서 부르지 않는다)."""
    T = np.asarray(T_cur_kf, np.float64)
    if T.shape == (4, 4):
        T = np.array([[T[0, 0], T[0, 1], T[0, 3]], [T[1, 0], T[1, 1], T[1, 3]], [0, 0, 1.0]])
    R, t = T[:2, :2], T[:2, 2]
    dyaw = float(np.arctan2(R[1, 0], R[0, 0]))
    o = np.array(obj, np.float64, copy=True); m = np.array(mp, np.float64, copy=True)
    v = o[:, 0] > 0.5
    o[v, 2:4] = o[v, 2:4] @ R.T + t
    hv = v & np.isfinite(o[:, 6])
    o[hv, 6] = (o[hv, 6] + dyaw + np.pi) % (2 * np.pi) - np.pi
    for j in range(3):
        f = o[:, 9 + 2 * j: 11 + 2 * j]
        ok = v & np.isfinite(f).all(1)
        f[ok] = f[ok] @ R.T
        o[:, 9 + 2 * j: 11 + 2 * j] = f
    if m[0] > 0.5:
        for s, xs in enumerate(LANE_X):
            for q, sg in enumerate((1.0, -1.0, 1.0, -1.0)):
                val = m[4 + 4 * s + q]
                if np.isfinite(val):
                    p = R @ np.array([xs, sg * val]) + t
                    m[4 + 4 * s + q] = sg * p[1]
    return o.astype(np.asarray(obj).dtype), m.astype(np.asarray(mp).dtype)


def lidar_to_flu_T(T_lidar):
    """tools/b2d/ggs/build_teacher_geom_b2d.lidar_to_flu_T 사본."""
    E = np.eye(3); E[:2, :2] = R_L_E.T
    T2 = np.array([[T_lidar[0, 0], T_lidar[0, 1], T_lidar[0, 3]], [T_lidar[1, 0], T_lidar[1, 1], T_lidar[1, 3]], [0, 0, 1.0]])
    return E @ T2 @ np.linalg.inv(E)


def b2d_field_rows(obj, mp, c):
    """obj (n,8,16), mp (n,17) ego_flu, c = 보정표 dict → mu (n,20,2), icov (n,20,3), op (n,20) — ego_flu.
    models/decoder/c2_navsim/c2_navsim_decoder.navsim_teacher_field 의 계산부와 같은 식(파일 대신 배열 입력; 동일성은 스모크에서 대조)."""
    obj = np.asarray(obj, np.float64); mp = np.asarray(mp, np.float64)
    n = obj.shape[0]
    valid = obj[..., 0] > 0.5
    cls = np.clip(np.nan_to_num(obj[..., 1]).astype(np.int64), 0, 6)
    xy = np.nan_to_num(obj[..., 2:4])
    L = np.maximum(np.nan_to_num(obj[..., 4], nan=1.0), 0.1); W = np.maximum(np.nan_to_num(obj[..., 5], nan=1.0), 0.1)
    hd_ok = np.isfinite(obj[..., 6]); hd = np.nan_to_num(obj[..., 6])
    hx, hy = np.cos(hd), np.sin(hd)
    vl, vw = L ** 2 / 12.0, W ** 2 / 12.0
    u = np.stack([hx, hy], -1); v = np.stack([-hy, hx], -1)
    box = vl[..., None, None] * u[..., :, None] * u[..., None, :] + vw[..., None, None] * v[..., :, None] * v[..., None, :]
    box = np.where(hd_ok[..., None, None], box, np.maximum(vl, vw)[..., None, None] * np.eye(2))
    r = np.linalg.norm(xy, axis=-1)
    ur = np.where((r > 1e-3)[..., None], xy / np.maximum(r, 1e-3)[..., None], np.array([1.0, 0.0]))
    vr = np.stack([-ur[..., 1], ur[..., 0]], -1)
    sr = c["sig_r"][0] + c["sig_r"][1] * r; st = c["sig_t"][0] + c["sig_t"][1] * r
    err = sr[..., None, None] ** 2 * ur[..., :, None] * ur[..., None, :] + st[..., None, None] ** 2 * vr[..., :, None] * vr[..., None, :]
    edges = np.asarray(c["range_edges"], np.float64)
    rb = np.clip(np.searchsorted(edges[1:-1], r, side="right"), 0, len(edges) - 2)
    lg = np.asarray(c["obj_logit0"], np.float64)
    if lg.shape != (7, len(edges) - 1):
        raise ValueError(f"obj_logit0 모양 {lg.shape}")
    conf = 1.0 / (1.0 + np.exp(-lg[cls, rb]))
    cov_o = box + err / np.clip(conf, CONF_MIN, 1.0)[..., None, None]
    op_o = np.where(valid, conf, 0.0)
    lat = mp[:, 4:16].reshape(n, 3, 4)
    sgn = np.array([1.0, -1.0, 1.0, -1.0]); isb = np.array([False, False, True, True])
    mx = np.broadcast_to(np.asarray(LANE_X)[None, :, None], lat.shape); my = np.nan_to_num(lat) * sgn
    mean_m = np.stack([mx, my], -1).reshape(n, 12, 2)
    mval = (np.isfinite(lat) & (mp[:, 0] > 0.5)[:, None, None]).reshape(n, 12)
    sl = np.where(isb, c["map_sig_lat"][1], c["map_sig_lat"][0])
    cov_m = np.zeros((n, 3, 4, 2, 2)); cov_m[..., 0, 0] = float(c["map_sig_long"]) ** 2; cov_m[..., 1, 1] = sl ** 2
    op_m = 1.0 / (1.0 + np.exp(-np.where(isb, c["map_logit0"][1], c["map_logit0"][0])))
    op_m = np.where(mval, np.broadcast_to(op_m, (n, 3, 4)).reshape(n, 12), 0.0)
    mu = np.concatenate([xy, mean_m], 1)
    cov = np.concatenate([cov_o, cov_m.reshape(n, 12, 2, 2)], 1)
    op = np.concatenate([op_o, op_m], 1)
    gate = np.exp(-np.maximum(np.linalg.norm(mu, axis=-1) - GATE_R, 0.0) / GATE_L)
    a, b, d = cov[..., 0, 0], cov[..., 0, 1], cov[..., 1, 1]
    det = np.maximum(a * d - b * b, 1e-9)
    icov = np.stack([d / det, -b / det, a / det], -1)
    out = dict(mu=mu, icov=icov, op=op * gate)
    for k, x in out.items():
        if not np.isfinite(x).all():
            raise RuntimeError(f"B2D 교사 장 {k} 비유한")
    return out


def flu_to_lidar_field(f):
    """ego_flu 장 → 라이다 프레임: mu_l = R_L_E mu_e, Σ_l = R Σ Rᵀ ⇒ 역공분산 [a,b,c] → [c,−b,a]."""
    mu = f["mu"] @ R_L_E.T
    a, b, c = f["icov"][..., 0], f["icov"][..., 1], f["icov"][..., 2]
    return dict(mu=mu.astype(np.float32), icov=np.stack([c, -b, a], -1).astype(np.float32), op=f["op"].astype(np.float32))


class _B2DTeacherMixin:
    """_teacher_occ 만 B2D 장(키프레임 → 현재 프레임 강체 보상 → 라이다 프레임)으로 바꾼다. 렌더·사전 세기·사용처는 부모 그대로."""

    def _b2d_check_cfg(self, kwargs):
        c2r = kwargs.get("c2r") or {}
        if "geom" not in c2r or "calib" not in c2r:
            raise ValueError("B2D C2: c2r.geom·c2r.calib 를 config 에 명시해야 한다(nuScenes 기본값 사용 금지)")

    def _b2d_load(self):
        z = np.load(_abs(self.c2r_geom), allow_pickle=False)
        if z["obj"].shape[1:] != (8, 16) or z["mp"].shape[1:] != (17,) or z["kf_lidar2world"].shape[1:] != (4, 4):
            raise ValueError(f"B2D 교사 기하 모양 {self.c2r_geom}: obj {z['obj'].shape} mp {z['mp'].shape}")
        toks = [str(t) for t in z["tokens"]]
        if len(set(toks)) != len(toks):
            raise ValueError("B2D 교사 기하: 중복 token")
        self._t_index = {t: i for i, t in enumerate(toks)}
        self._t_np = dict(obj=z["obj"].astype(np.float64), mp=z["mp"].astype(np.float64), l2w=z["kf_lidar2world"].astype(np.float64))
        self._t_calib = json.load(open(_abs(self.c2r_calib)))["calib"]

    def _teacher_occ(self, tokens, dev):
        if self._t_index is None:
            self._b2d_load()
        im = getattr(self, "_c2b_im", None)
        if im is None or len(im) != len(tokens):
            raise RuntimeError("B2D C2: img_metas 가 없다(forward 에서 넣어야 함)")
        O, M = [], []
        for m in im:
            key = m.get("teacher_key")
            if key is None:
                raise KeyError("B2D C2: img_metas['teacher_key'] 없음 — Collect meta_keys 에 'teacher_key' 필요(LoadTeacherCacheB2D 출력)")
            if key not in self._t_index:
                raise KeyError(f"교사 기하 없음: {key}")                 # 대체 없음
            i = self._t_index[key]
            T = np.asarray(m["T_global_inv"], np.float64) @ self._t_np["l2w"][i]       # 키프레임 라이다 → 현재 라이다
            o, p = compensate_geom(self._t_np["obj"][i], self._t_np["mp"][i], lidar_to_flu_T(T))
            O.append(o); M.append(p)
        f = flu_to_lidar_field(b2d_field_rows(np.stack(O), np.stack(M), self._t_calib))
        T_ = {k: torch.as_tensor(v, device=dev) for k, v in f.items()}
        return _render_gauss(T_["mu"], T_["icov"], T_["op"])

    def forward(self, img, feature_maps, metas):
        self._c2b_im = metas.get("img_metas") if isinstance(metas, dict) else None
        try:
            return super().forward(img, feature_maps, metas)
        finally:
            self._c2b_im = None


@HEADS.register_module()
class SparseOneDecoderDNC2REB2D(_B2DTeacherMixin, SparseOneDecoderDNC2RE):
    """1 단계(C2-R + EntON + DN): nuScenes SparseOneDecoderDNC2RE 와 같고 교사 장만 B2D."""

    def __init__(self, **kwargs):
        self._b2d_check_cfg(kwargs)
        super().__init__(**kwargs)


@HEADS.register_module()
class SparseOneDecoderDNC2RPEB2D(_B2DTeacherMixin, SparseOneDecoderDNC2RPE):
    """2 단계·SFT·평가: nuScenes SparseOneDecoderDNC2RPE 와 같은 식. 명령 폭·정규화·재채점 묶음만 B2D(c2rp_b2d)."""

    def __init__(self, c2rp_b2d=None, plan_sft_key_multi=None, **kwargs):
        self._b2d_check_cfg(kwargs)
        cfg = dict(c2rp_b2d or {})
        need = {"cmd_dim", "norm_offset", "norm_scale", "time_group", "rescore_groups"}
        if set(cfg) != need:
            raise ValueError(f"c2rp_b2d 는 {sorted(need)} 모두 필요(받음 {sorted(cfg)})")
        if kwargs.get("plan_sft_key") is not None:
            raise ValueError("B2D C2: plan_sft_key 대신 plan_sft_key_multi 를 쓴다(SparseOneDecoderB2DSFT 와 같은 규칙)")
        super().__init__(**kwargs)
        if self.ego_fut_ts != T_FUT:
            raise ValueError(f"B2D C2-RP: ego_fut_ts {self.ego_fut_ts} != {T_FUT}")
        types = [tuple(t) for t in self.plan_anchor_types]
        self._ptypes = types
        tg = tuple(cfg["time_group"]); rg = [tuple(g) for g in cfg["rescore_groups"]]
        if tg != ("temp", "2hz") or tg not in types or any(g not in types for g in rg):
            raise ValueError(f"c2rp_b2d 묶음 {tg} {rg} 가 anchor_types {types} 에 없다(시간 묶음은 ('temp','2hz') 만)")
        if tuple(self.plan_anchor_refer) not in rg:
            raise ValueError(f"재채점 묶음 {rg} 에 선택 묶음 anchor_refer {self.plan_anchor_refer} 가 없다")
        self._tg = types.index(tg); self._rg = [types.index(g) for g in rg]
        self.cmd_dim = int(cfg["cmd_dim"])
        self.mfe = _MFE(128 + self.cmd_dim + self.es_dim)           # 부모(명령 3 가정)와 같은 구조·같은 0 초기화, 조건 폭만 B2D
        pdf = getattr(self, "plan_diffusion", None)
        off = tuple(map(float, cfg["norm_offset"])); scl = tuple(map(float, cfg["norm_scale"]))
        if pdf is None or tuple(pdf.norm_offset.tolist()) != off or tuple(pdf.norm_scale.tolist()) != scl:
            raise ValueError("c2rp_b2d 정규화가 plan_diffusion 의 norm_offset·norm_scale 과 다르다")
        if "n_off" not in self._buffers or "n_scl" not in self._buffers:
            raise RuntimeError("C2-RP B2D: 부모 버퍼 n_off·n_scl 가 없다")
        self.n_off = torch.tensor(off); self.n_scl = torch.tensor(scl)   # 비저장 버퍼 이름 그대로
        if plan_sft_key_multi is not None:
            if ("temp", "2hz") not in types:
                raise ValueError(f"plan_sft_key_multi 는 ('temp','2hz') 묶음이 있어야 한다: {types}")
            if getattr(self, "plan_splat_loss", None) is not None:
                raise ValueError("plan_sft_key_multi 와 plan_splat_loss 를 함께 쓰지 않는다(검증 안 됨)")
        self.plan_sft_key = plan_sft_key_multi                   # get_gt_trajs 가 ("temp","2hz") 에서만 읽는다(SparseOneDecoderB2DSFT 와 같음)

    def _cond(self, key):
        m = self._metas
        cmd = m["gt_ego_fut_cmd"].float().reshape(key.shape[0], -1)
        es = m["ego_status"].float().reshape(key.shape[0], -1)
        if cmd.shape[1] != self.cmd_dim or es.shape[1] != self.es_dim:
            raise RuntimeError(f"C2-RP B2D: 명령 {cmd.shape[1]}/{self.cmd_dim}, ego_status {es.shape[1]}/{self.es_dim}")
        return torch.cat([key.mean((2, 3)), key.amax((2, 3)), cmd, es], 1)

    def _rescore_occ(self, plan_output):
        """머리 주석 (3). P(모드별) = 시간 묶음 궤적의 0.5/1/2 s 위치 미래 점유 × E 신뢰도의 최대, 재채점 묶음 logit 에 같은 벌점."""
        z = plan_output["classification"][-1]
        reg = plan_output["prediction"][-1]
        B, C, Q = z.shape
        G = len(self._ptypes)
        if C != 1 or Q % G:
            raise RuntimeError(f"C2-RP B2D: 계획 점수 모양 {tuple(z.shape)}(명령 묶음 1·묶음 {G} 가정)")
        Mm = Q // G
        with torch.no_grad():
            sh = self._kin[:, -3:].float()
            conf = torch.where(self._emap[:, 1:2] > 0, 0.5 + 0.5 * (1 - self._emap[:, :1]), torch.ones_like(self._emap[:, :1]))
            pos = reg.float().reshape(B, Q, T_FUT, 2)[:, self._tg * Mm:(self._tg + 1) * Mm].cumsum(-2)   # (B, M, 6, 2) 누적
            P = torch.zeros(B, Mm, device=z.device)
            for ch, ti in enumerate((0, 1, 3)):
                p = _sample(sh[:, ch:ch + 1], pos[:, :, ti])[..., 0] * _sample(conf, pos[:, :, ti])[..., 0]
                P = torch.maximum(P, p)
            P = P.clamp(0.0, 0.999)
            pen = self.lam_occ * torch.log1p(-P)                                                         # (B, M)
        cols = []
        zf = z.float()[:, 0]
        for g in range(G):
            zg = zf[:, g * Mm:(g + 1) * Mm]
            if g in self._rg:
                lp = Fn.logsigmoid(zg) + pen
                zg = lp - torch.log((-torch.expm1(lp)).clamp_min(1e-12))       # 등록 식(괄호 수정판, nuScenes 추가 등록 2 와 같음)
            cols.append(zg)
        plan_output["classification"][-1] = torch.cat(cols, 1)[:, None].to(z.dtype)

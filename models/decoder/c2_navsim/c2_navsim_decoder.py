# 수정(2026-12-05): 사용자 결정(12-05 코디네이터 전달) "NAVSIM 현 교사 C2 최종 학생 — 1 단계 처음부터, DN 켬, box + 선택 스택 유지,
#   GGS 보정표 재사용, 관문 (가)" — 새 파일. nuScenes 통합 C2 최종(models/decoder/c2_r/*, 실행 중 사슬이 import → 무수정)을 상속해
#   NAVSIM 에서 데이터셋에 묶인 곳만 바꾼다. 사전 등록 docs/c2_final_navsim_prereg_20261205.md.
#   (1) 교사 기하 장(_teacher_occ): nuScenes 는 보정 npz(obj_xy_cal·교차 적합 obj_conf, 라이다 x 오른쪽·y 전방)를 ggs_field.teacher_field 로 읽는다.
#       NAVSIM 은 GGS npz(tools/navsim/ggs/build_teacher_geom.py: obj (n,8,16)·mp (n,17), ego x 전방·y 왼쪽 = 학생 프레임, lidar2ego 단위행렬)와
#       GGS 보정표(results/ggs_20261201/calib_teacher_geom.json: σ_r·σ_t·클래스×거리 logit 표·지도 σ·logit)를 쓴다.
#       규칙은 nuScenes 와 같다: 물체 Σ = 상자(L²/12, W²/12, 방위 미상 → 등방 max) + 오차(σ_r²uuᵀ + σ_t²vvᵀ) / clip(conf, 0.1, 1),
#       불투명도 = conf, 지도 12 칸(전방 0/10/20 m × div_l, div_r, bnd_l, bnd_r) Σ = diag(σ_long², σ_lat²)(ego 축), α = σ(map_logit0),
#       20 m 밖 exp(−(r − 20)/10) 감쇠. 방법 차이(등록에 기록): conf = σ(obj_logit0[클래스, 거리 구간])(GGS 보정표) — nuScenes 는 교차 적합 conf·보정 xy.
#   (2) 계획 확장(C2-RP/RPE): nuScenes 값 고정(6 시점, DiffusionDrive 정규화 (−1,27)/(13,29) 라이다 축) → NAVSIM 8 시점·NAVSIM 확산 정규화
#       (config plan_diffusion 의 norm_offset (32,−1)·norm_scale (34,24), ego 축). 식·초기화·손실 가중은 같다.
#   (3) 미래 점유 재채점(eval 전용, 식 동일): z 에 대한 기울기를 보존한다(P 만 no_grad). nuScenes 판(@torch.no_grad)은 마지막 층 계획 logit 을
#       기울기 없는 텐서로 바꿔, eval 모드로 순전파하는 NAVSIM GRPO(tools/navsim/grpo/rollout.py)의 L_cls 기울기를 끊는다. 값은 비트 동일.
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from mmdet.models import HEADS

from ..c2_r.c2r_decoder import _render_gauss, _sample, _temb
from ..c2_r.c2re_decoder import SparseOneDecoderDNC2RE, SparseOneDecoderDNC2RPE

__all__ = ["SparseOneDecoderDNC2RENavsim", "SparseOneDecoderDNC2RPENavsim", "navsim_teacher_field"]

_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))
CONF_MIN = 0.1
LANE_X = (0.0, 10.0, 20.0)          # ego 전방(ggs_teacher.LANE_Y 와 같은 값)
GATE_R, GATE_L = 20.0, 10.0          # nuScenes C2 와 같은 20 m 밖 감쇠


def _abs(p):
    return p if os.path.isabs(p) else os.path.join(_ROOT, p)


def navsim_teacher_field(geom_paths, calib_path):
    """→ tokens (list), mu (n,20,2), icov (n,20,3)=[a,b,c] 역공분산, op (n,20) — 모두 ego(x 전방, y 왼쪽). 교사 답 없는 token 은 호출자가 예외."""
    if isinstance(geom_paths, str):
        geom_paths = [geom_paths]
    toks, OBJ, MP = [], [], []
    for p in geom_paths:
        z = np.load(_abs(p), allow_pickle=False)
        if z["obj"].shape[1:] != (8, 16) or z["mp"].shape[1:] != (17,):
            raise ValueError(f"NAVSIM 교사 기하 모양 {p}: obj {z['obj'].shape} mp {z['mp'].shape}")
        toks += [str(t) for t in z["tokens"]]; OBJ.append(z["obj"].astype(np.float64)); MP.append(z["mp"].astype(np.float64))
    if len(set(toks)) != len(toks):
        raise ValueError("NAVSIM 교사 기하: 파일 사이 중복 token")
    obj, mp = np.concatenate(OBJ), np.concatenate(MP)
    c = json.load(open(_abs(calib_path)))["calib"]
    n = len(toks)
    # ---- 물체 8 칸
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
    # ---- 지도 12 칸: mp[4:16] = 단면 0/10/20 × (div_l, div_r, bnd_l, bnd_r) 크기(m), 왼쪽 = +y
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
    out = dict(mu=mu.astype(np.float32), icov=icov.astype(np.float32), op=(op * gate).astype(np.float32))
    for k, x in out.items():
        if not np.isfinite(x).all():
            raise RuntimeError(f"NAVSIM 교사 장 {k} 비유한")
    return toks, out


class _NavsimTeacherMixin:
    """_teacher_occ 만 NAVSIM 장으로 바꾼다(렌더 _render_gauss·사전 세기 g_tprior·사용처는 부모 그대로)."""

    def _teacher_occ(self, tokens, dev):
        if self._t_index is None:
            toks, self._t_np = navsim_teacher_field(self.c2r_geom, self.c2r_calib)
            self._t_index = {t: i for i, t in enumerate(toks)}
        rows = []
        for t in tokens:
            if t not in self._t_index:
                raise KeyError(f"교사 기하 없음: {t}")        # 대체 없음
            rows.append(self._t_index[t])
        rows = np.asarray(rows)
        T = {k: torch.as_tensor(v[rows], device=dev) for k, v in self._t_np.items()}
        return _render_gauss(T["mu"], T["icov"], T["op"])


@HEADS.register_module()
class SparseOneDecoderDNC2RENavsim(_NavsimTeacherMixin, SparseOneDecoderDNC2RE):
    """1 단계(C2-R + EntON + DN): nuScenes SparseOneDecoderDNC2RE 와 같고 교사 장만 NAVSIM."""

    def __init__(self, **kwargs):
        c2r = kwargs.get("c2r") or {}
        if "geom" not in c2r or "calib" not in c2r:
            raise ValueError("NAVSIM C2: c2r.geom·c2r.calib 를 config 에 명시해야 한다(nuScenes 기본값 사용 금지)")
        super().__init__(**kwargs)


class _MFET(nn.Module):
    """c2rp_decoder._MFE 와 같은 구조, 시점 수 T 인자."""
    def __init__(s, c_dim, T, w=256):
        super().__init__()
        s.c = nn.Sequential(nn.Linear(c_dim, w), nn.SiLU(), nn.Linear(w, w))
        s.net = nn.Sequential(nn.Linear(T * 2 + 128 + w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(),
                              nn.Linear(w, w), nn.SiLU(), nn.Linear(w, T * 2))
        nn.init.zeros_(s.net[-1].weight); nn.init.zeros_(s.net[-1].bias)

    def forward(s, z, r, t, c):
        return s.net(torch.cat([z, _temb(r), _temb(t - r), s.c(c)], -1))


@HEADS.register_module()
class SparseOneDecoderDNC2RPENavsim(_NavsimTeacherMixin, SparseOneDecoderDNC2RPE):
    """2 단계·SFT·GRPO·평가: nuScenes SparseOneDecoderDNC2RPE 와 같은 식, 시점 수·정규화는 NAVSIM(c2rp_navsim)."""

    def __init__(self, c2rp_navsim=None, **kwargs):
        cfg = dict(c2rp_navsim or {})
        unknown = set(cfg) - {"t_fut", "norm_offset", "norm_scale"}
        if unknown or len(cfg) != 3:
            raise ValueError(f"c2rp_navsim 는 t_fut·norm_offset·norm_scale 셋 모두 필요(받음 {sorted(cfg)})")
        c2r = kwargs.get("c2r") or {}
        if "geom" not in c2r or "calib" not in c2r:
            raise ValueError("NAVSIM C2: c2r.geom·c2r.calib 를 config 에 명시해야 한다")
        super().__init__(**kwargs)
        self.t_fut = int(cfg["t_fut"])
        if self.t_fut != self.ego_fut_ts:
            raise ValueError(f"c2rp_navsim.t_fut {self.t_fut} != ego_fut_ts {self.ego_fut_ts}")
        pdf = getattr(self, "plan_diffusion", None)
        if pdf is not None and (tuple(pdf.norm_offset.tolist()) != tuple(map(float, cfg["norm_offset"]))
                                or tuple(pdf.norm_scale.tolist()) != tuple(map(float, cfg["norm_scale"]))):
            raise ValueError("c2rp_navsim 정규화가 plan_diffusion 의 norm_offset·norm_scale 과 다르다")
        # 부모가 만든 6 시점 모듈을 같은 규칙(마지막 층 0 초기화)의 T 시점 모듈로 바꾼다.
        self.mfe = _MFET(128 + 3 + self.es_dim, self.t_fut)
        self.k_plan = nn.Sequential(nn.Linear(128 + self.t_fut * 2, 256), nn.ReLU(inplace=True), nn.Linear(256, 256))
        nn.init.zeros_(self.k_plan[-1].weight); nn.init.zeros_(self.k_plan[-1].bias)
        # 부모가 비저장 버퍼로 등록한 nuScenes 정규화 값을 NAVSIM 값으로 바꾼다(버퍼 이름·비저장 그대로).
        self.n_off = torch.tensor(tuple(map(float, cfg["norm_offset"])))
        self.n_scl = torch.tensor(tuple(map(float, cfg["norm_scale"])))
        if "n_off" not in self._buffers or "n_scl" not in self._buffers:
            raise RuntimeError("C2-RP NAVSIM: 부모 버퍼 n_off·n_scl 가 없다")

    def _ego_mf(self, key):
        """c2rp_decoder._ego_mf 와 같은 식, T = self.t_fut."""
        T = self.t_fut
        with torch.autocast("cuda", enabled=False):
            key = key.float(); c = self._cond(key); B = key.shape[0]
            zero = torch.zeros(B, device=key.device); one = torch.ones(B, device=key.device)
            x_hat = -self.mfe(torch.zeros(B, T * 2, device=key.device), zero, one, c)
            tau = (x_hat.reshape(B, T, 2) * self.n_scl + self.n_off)
            if self.training:
                m = self._metas
                gt = m["gt_ego_fut_trajs_2hz"].float().cumsum(1)
                if gt.shape[1] != T:
                    raise RuntimeError(f"C2-RP NAVSIM: GT 시점 {gt.shape[1]} != {T}")
                ok = (m["gt_ego_fut_masks_2hz"].float().reshape(B, -1)[:, :T] > 0).all(1).float()
                x0 = ((gt - self.n_off) / self.n_scl).reshape(B, -1); x1 = torch.randn_like(x0)
                t = torch.rand(B, device=key.device); r = torch.rand(B, device=key.device)
                t, r = torch.maximum(t, r), torch.minimum(t, r)
                r = torch.where(torch.rand(B, device=key.device) < 0.75, t, r)
                z = (1 - t)[:, None] * x0 + t[:, None] * x1
                vel = x1 - x0
                u, dudt = torch.func.jvp(lambda z_, r_, t_: self.mfe(z_, r_, t_, c), (z, r, t),
                                         (vel, torch.zeros_like(r), torch.ones_like(t)))
                tgt = (vel - (t - r)[:, None] * dudt).detach()
                err = ((u - tgt) ** 2).mean(1)
                wgt = ok / (err.detach() + 1e-3) ** 0.5
                loss = self.w_mfe * (wgt * err).sum() / ok.sum().clamp_min(1.0)
                if not torch.isfinite(loss):
                    raise RuntimeError("C2-RP 비유한 손실 c2r_loss_mfe")   # 건너뛰지 않는다
                self._c2r_loss["c2r_loss_mfe"] = loss
        return tau

    def _hook_plan(self, module, inputs, output):
        if self._key is None:
            return output
        T = self.t_fut
        if self._tau is None:
            self._tau = self._ego_mf(self._key)
        anc = inputs[0].detach().float(); B, Q = anc.shape[:2]
        pts = anc.reshape(B, Q, T, 2)
        k = _sample(self._key.float(), pts.reshape(B, Q * T, 2)).reshape(B, Q, T, -1)
        dev = ((pts - self._tau[:, None]) / 10.0).reshape(B, Q, -1)
        add = self.k_plan(torch.cat([k.mean(2), k.amax(2), dev], -1))
        if isinstance(output, tuple):
            return (output[0] + add.to(output[0].dtype),) + tuple(output[1:])
        return output + add.to(output.dtype)

    def _rescore_occ(self, plan_output):
        """c2re_decoder.SparseOneDecoderDNC2RPE._rescore_occ 와 같은 식(시점 수만 T). P 는 기울기 없음, z 는 기울기 보존(머리 주석 (3))."""
        T = self.t_fut
        with torch.no_grad():
            sh = self._kin[:, -3:].float()
            conf = torch.where(self._emap[:, 1:2] > 0, 0.5 + 0.5 * (1 - self._emap[:, :1]), torch.ones_like(self._emap[:, :1]))
            reg = plan_output["prediction"][-1]
            z0 = plan_output["classification"][-1]
            B, _, Q = z0.shape
            pos = reg.float().cumsum(-2).reshape(B, Q, T, 2)
            P = torch.zeros(B, Q, device=z0.device)
            for ch, ti in enumerate((0, 1, 3)):
                p = _sample(sh[:, ch:ch + 1], pos[:, :, ti])[..., 0] * _sample(conf, pos[:, :, ti])[..., 0]
                P = torch.maximum(P, p)
            P = P.clamp(0.0, 0.999)
            pen = self.lam_occ * torch.log1p(-P)
        z = plan_output["classification"][-1]
        lp = Fn.logsigmoid(z.float()[:, 0]) + pen
        # 수정(2026-12-05 스모크): nuScenes 원식 `torch.log(-torch.expm1(lp).clamp_min(1e-12))` 은 연산 순서상 clamp 가 음수 expm1 에 먼저 걸려
        #   log(−1e−12) = NaN 이 된다(모든 후보 logit NaN, NAVSIM 덤프 단언에서 발견). 의도한 식 log(clamp(1 − σ(z'), 1e−12)) 로 괄호만 고침.
        z_new = lp - torch.log((-torch.expm1(lp)).clamp_min(1e-12))
        plan_output["classification"][-1] = z_new[:, None].to(z.dtype)

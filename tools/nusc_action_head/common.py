# 신규(2026-12-02): 행동(Action) 머리 — 데이터셋 공통부(코드북·머리 구조·학습·지표). 사전 등록 docs/nusc_action_head_20261202.md.
"""세 벤치마크(nuScenes·NAVSIM·B2D) 공통 설계. 데이터셋별 차이는 DatasetSpec(코드북 경로·토큰 수·L2 지평·교사 행동 토큰 수)과
prep_<ds>.py 가 만드는 같은 스키마의 npz 뿐이다.

배열 스키마 act_s{seed}_{split}.npz (prep_<ds>.py 산출)
  tokens (n,) str · scene (n,) str · ev (n,) bool(미래 GT 완비 = 학습·평가 표본)
  feat (n, M, 256) fp16 = 배포 학생의 계획 질의(정답 명령 그룹 M 모드) · X0 (n, M, dx) f32 = 모드별 학생 특징
  gt (n, T, 2) f32 · gt_tok (n, T) int(-1 = 미래 불완전) · plan_dep (n, T, 2) f32 = 배포 계획 출력 · trow (n,) int = 교사 행 번호
교사 파일 teacher_act.npz: tokens (N,) · T (N, L, D) fp16 = 교사 생성 답의 Intent+Action 은닉 토큰(PCA) · emitted (N, T) int(-1 = 없음)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "teacher_splat_mf"))
from probe_hidden_nusc import fold_of, shuffle_rows  # noqa: E402,F401  (재순위 머리와 같은 겹·섞기 규칙)

# ------------------------------------------------------------------ 데이터셋 사양
SPECS = dict(
    nusc=dict(codebook=os.path.join(ROOT, "results/diag_teacher_cache_score_20261110/nusc_action_codebook_k2048_regen.npz"),
              # 원본 data/qwen3d/nusc_action_codebook_k2048.npz 는 이 서버에 없음 — 같은 스크립트·시드 0 재생성본(val 정답 토큰 복호 ADE 0.0183 m =
              # 교사 check_report action_recon_ade 0.01826 → 같은 코드북, score_cache.py L30–34 기록). K 2041.
              K=2041, T=6, horizons=(2, 4, 6), n_teacher=8),
    # 다음 단계(어댑터 prep_navsim.py / prep_b2d.py 작성 예정) — 같은 머리·같은 군·같은 규칙. 교사 캐시 action = Intent 2 + Action T 토큰.
    navsim=dict(codebook="/home1/irteam/data-vol1/dl/navsim_v2/teacher/navsim_codebook_20261019/navsim_action_codebook.npz",
                K=2045, T=8, horizons=(2, 4, 6, 8), n_teacher=10),      # 4 s @ 2 Hz, 교사 좌표 +x 오른쪽 +y 전방(자차 x 전방 → 회전)
    b2d=dict(codebook="/home1/irteam/data-vol1/dl/b2d_v2/teacher/gt_v2_sensor_b2d/b2d_action_codebook.npz",
             K=2040, T=6, horizons=(2, 4, 6), n_teacher=8),
)
GRID = dict(lr=(3e-4, 1e-3), ls=(0.0, 0.1), eps=(8, 16))   # 사전 등록 격자(train 교차 적합으로만 선택)
BATCH = 256
WARM = 200


def step_weights(T, horizons):
    """평가기 L2/충돌 avg = mean_h( mean_{t<h} v_t ) → 시점 가중치(표본 단위 기여를 선형으로 만들기 위함)."""
    w = np.zeros(T)
    for h in horizons:
        w[:h] += 1.0 / h / len(horizons)
    return w


def cum_avg(v, horizons):
    """v: (T,) 시점별 평균 → [h 별 누적 평균..., 평균]"""
    hs = [float(v[:h].mean()) for h in horizons]
    return hs + [float(np.mean(hs))]


# ------------------------------------------------------------------ 코드북(AutoVLA 식, tools/vla_teacher/common.py ActionCodebook 와 같은 알고리즘)
class Codebook:
    def __init__(self, path, K=None):
        z = np.load(path)
        self.book = np.asarray(z["codebook"], np.float64)
        self.K = len(self.book)
        if K is not None and self.K != K:
            raise RuntimeError(f"코드북 크기 {self.K} != {K}")

    def tokenize(self, fut):
        book = self.book
        pos, th, toks = np.zeros(2), 0.0, []
        for t in range(len(fut)):
            c, s = np.cos(-th), np.sin(-th)
            d = fut[t] - pos
            tgt = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
            j = int(np.argmin(np.linalg.norm(book[:, :2] - tgt, axis=1)))
            toks.append(j)
            c2, s2 = np.cos(th), np.sin(th)
            pos = pos + np.array([c2 * book[j, 0] - s2 * book[j, 1], s2 * book[j, 0] + c2 * book[j, 1]])
            th += book[j, 2]
        return np.array(toks, np.int64)

    def decode_batch(self, toks):
        """toks (n, T) → (n, T, 2) 누적 위치(벡터화, decode 와 같은 순차 자세 누적)."""
        toks = np.asarray(toks)
        n, T = toks.shape
        pos = np.zeros((n, 2)); th = np.zeros(n); out = np.zeros((n, T, 2))
        for t in range(T):
            b = self.book[toks[:, t]]
            c, s = np.cos(th), np.sin(th)
            pos = pos + np.stack([c * b[:, 0] - s * b[:, 1], s * b[:, 0] + c * b[:, 1]], -1)
            th = th + b[:, 2]
            out[:, t] = pos
        return out


# ------------------------------------------------------------------ 머리(세 데이터셋 같은 구조)
def build_model(arm, d0, K, T, n_teacher, d_t=256, d=256):
    """모드 토큰 = MLP([X0, LN(계획 질의)]) → 모드 self-attn 1 층 → 행동 단계 질의 T 개가 모드 토큰을 읽는 디코더 1 층
    → (G/S) 교사 행동 은닉 토큰 gated cross-attn h += tanh(g)·MHA(LN(h), kv) (g = 0 초기화 → 시작 시 O 와 같은 함수) → FFN → K 분류.
    O(교사 끔) = 교사 cross-attn 모듈 자체가 없음(나머지 같음) — '교사 없는 머리(N)' 와 같은 것이므로 N 을 따로 두지 않는다."""
    import torch
    import torch.nn as nn

    class ActionHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.qn = nn.LayerNorm(256)
            self.inp = nn.Sequential(nn.Linear(d0 + 256, d), nn.GELU(), nn.Linear(d, d))
            self.enc = nn.TransformerEncoderLayer(d, 8, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.sq = nn.Parameter(torch.randn(T, d) * 0.02)
            self.dec = nn.TransformerDecoderLayer(d, 8, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.use_t = arm != "O"
            if self.use_t:
                self.tn = nn.LayerNorm(d_t); self.tp = nn.Linear(d_t, d)
                self.tpos = nn.Parameter(torch.zeros(n_teacher, d))
                self.xn = nn.LayerNorm(d); self.xa = nn.MultiheadAttention(d, 8, dropout=0.1, batch_first=True)
                self.gate = nn.Parameter(torch.zeros(1))
            self.fn = nn.LayerNorm(d); self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(4 * d, d))
            self.on = nn.LayerNorm(d); self.cls = nn.Linear(d, K)

        def forward(self, x0, q, t=None):
            m = self.enc(self.inp(torch.cat([x0, self.qn(q)], -1)))
            h = self.dec(self.sq.unsqueeze(0).expand(m.shape[0], -1, -1), m)
            if self.use_t:
                kv = self.tp(self.tn(t)) + self.tpos
                a, _ = self.xa(self.xn(h), kv, kv, need_weights=False)
                h = h + torch.tanh(self.gate) * a
            h = h + self.ff(self.fn(h))
            return self.cls(self.on(h))          # (n, T, K)
    return ActionHead()


class Data:
    """한 시드·한 분할의 머리 입력(장치에 올림). stats = X0 표준화(학습 표본으로만)."""

    def __init__(self, z, arm, Tt, idx_fit, device):
        import torch
        x0 = z["X0"].astype(np.float32)
        f = x0[idx_fit].reshape(-1, x0.shape[-1])
        self.stats = (f.mean(0), f.std(0) + 1e-6)
        self.dev = device
        self.x0 = torch.as_tensor((x0 - self.stats[0]) / self.stats[1], device=device)
        self.q = torch.as_tensor(z["feat"].astype(np.float32), device=device)
        self.y = torch.as_tensor(np.maximum(z["gt_tok"], 0), device=device)
        rows = shuffle_rows(z["scene"], z["trow"], seed=0) if arm == "S" else z["trow"]
        self.rows = rows
        self.T = Tt
        self.tr = torch.as_tensor(rows, device=device)

    def with_stats(self, stats, z):
        import torch
        self.stats = stats
        self.x0 = torch.as_tensor((z["X0"].astype(np.float32) - stats[0]) / stats[1], device=self.dev)
        return self

    def batch(self, ix):
        import torch
        ix = torch.as_tensor(ix, device=self.dev)
        t = self.T[self.tr[ix]].float() if self.T is not None else None
        return self.x0[ix], self.q[ix], t, self.y[ix]


def train_eval(arm, spec, d_tr, tr_idx, evals, lr, ls, eps, seed=0, log=print):
    """tr_idx 로 학습, eps 의 각 epoch 끝에 evals[(data, idx)] 에 대해 (로짓 argmax 토큰, 정답 로그확률) 반환."""
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = build_model(arm, d_tr.x0.shape[-1], spec["K"], spec["T"], spec["n_teacher"],
                    d_t=d_tr.T.shape[-1] if d_tr.T is not None else 256).to(d_tr.dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    steps_ep = int(np.ceil(len(tr_idx) / BATCH)); step = 0; out = {}
    for ep in range(1, max(eps) + 1):
        m.train(); perm = rng.permutation(tr_idx); tot = 0.0
        for b in range(steps_ep):
            x0, q, t, y = d_tr.batch(perm[b * BATCH:(b + 1) * BATCH])
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (step + 1) / WARM)
            lo = m(x0, q, t)
            loss = F.cross_entropy(lo.reshape(-1, lo.shape[-1]), y.reshape(-1), label_smoothing=ls)
            if not torch.isfinite(loss):
                raise RuntimeError(f"비유한 손실 ep {ep} step {step}")   # 건너뛰지 않음
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1; tot += float(loss)
        if ep in eps:
            m.eval(); res = []
            with torch.no_grad():
                for d, idx in evals:
                    P = []
                    for b in range(0, len(idx), 1024):
                        x0, q, t, _ = d.batch(idx[b:b + 1024])
                        P.append(m(x0, q, t).argmax(-1).cpu().numpy())
                    res.append(np.concatenate(P) if P else np.zeros((0, spec["T"]), np.int64))
            out[ep] = res
            g = float(torch.tanh(m.gate)) if m.use_t else None
            log(f"  [{arm} lr {lr:g} ls {ls}] ep {ep} 평균 손실 {tot / steps_ep:.4f} tanh(g) {g}")
    return out, m


def traj_metrics(pred, gt, horizons):
    """pred, gt (n, T, 2) → (L2 [h..., avg], 표본별 가중 L2)"""
    e = np.sqrt(((pred - gt) ** 2).sum(-1))
    w = step_weights(gt.shape[1], horizons)
    return cum_avg(e.mean(0), horizons), (e * w).sum(1)


def tok_acc(pred, gt):
    """단계별 top-1 정확도 (T,) 와 표본별 평균 정확도 (n,)"""
    c = (pred == gt).astype(np.float64)
    return c.mean(0), c.mean(1)

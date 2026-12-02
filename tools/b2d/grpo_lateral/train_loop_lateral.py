# 수정(2026-11-24): B2D GRPO + GT 경로 횡 이탈 보상 항 — 새 파일. 기존 tools/b2d/grpo/train_loop.py(무수정)를 import 해
#   (1) 보상 작업자 함수만 b2d_reward_lateral.score_job 으로 바꾸고, (2) grpo 설정에 lat_d0·prog_sym 키를 더하고, (3) GPU 검사를 GPU0(HIPAD_ALLOW_GPU0=1)·
#   GPU1(B2D_LAT_ALLOW_GPU1=1)·GPU2 로 넓히고, (4) 로그에 배포 모드의 temp-2hz·spat-2m 경로 횡 이탈과 끝점 비를 더한다(감시 전용,
#   spat-2m 은 RO.plan_bundle 을 감싸 같은 순전파 출력에서 detach 사본만 꺼낸다 — 손실·기울기 불변). 그 밖의 학습 동작(롤아웃·이점·손실·최적화·EMA·
#   G3·이어하기·σ_ref 측정)은 기존 Trainer 그대로다. 설계 docs/b2d_grpo_lateral_20261124.md.
"""사용(기존 train_loop 와 같은 인자): CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 PYTHONPATH=. python tools/b2d/grpo_lateral/train_loop_lateral.py \
    configs/b2d/v2_teacher/grpo_lateral/full_s0.py --model-config ... --init-ckpt ... --work-dir ... --gates-dir ..."""
import os
import signal
import sys
from pathlib import Path

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "grpo"))
import b2d_reward_lateral as RL  # noqa: E402
import train_loop as TL  # noqa: E402  (tools/b2d/grpo/train_loop.py — 읽기만)

LAT_DEFAULT = dict(lat_d0=RL.LAT_D0, prog_sym=True)
LAT_KEYS = tuple(LAT_DEFAULT)
_SPAT = {}


def _plan_bundle_with_spat(det, outs, _orig=TL.RO.plan_bundle):
    """기존 plan_bundle 그대로 + ('spat','2m') 회귀 누적(B,48,6,2)을 detach 해 _SPAT['spat'] 에 둔다(감시 전용)."""
    sel, mu = _orig(det, outs)
    RO = TL.RO
    pdec = det.head.onedecoder_head.plan_decoder
    pred = outs[3]["prediction"][-1]
    regs = list(pred.chunk(chunks=pdec.num_group, dim=2))
    i_s = [tuple(t) for t in pdec.anchor_types].index(RO.SEL_TYPE)
    B = pred.shape[0]
    _SPAT["spat"] = regs[i_s].detach().reshape(B, 1, -1, RO.T, 2).cumsum(dim=-2)[:, 0].double().cpu().numpy()
    return sel, mu


class LateralScorer(TL.Scorer):
    """기존 Scorer 와 같은 spawn 풀·같은 작업 분할, 작업 함수만 횡 항 판(같은 _worker_init)."""

    d0 = None        # load 뒤 main 이 설정
    prog_sym = None

    def submit(self, key, frames):
        n = max(1, min(self.workers, len(frames)))
        parts = [frames[i::n] for i in range(n)]
        return [self.ex.submit(RL.score_job, dict(key=key, d0=self.d0, prog_sym=self.prog_sym, frames=p)) for p in parts if p]


class LateralTrainer(TL.Trainer):
    """감시 전용 로그: 배포 모드(선택 logit argmax)의 temp-2hz 횡 이탈·계수, spat-2m 경로 횡 이탈, 끝점 비(‖μ 끝‖/‖GT 끝‖, GT 끝 > 5 m)·
    대칭 진행 비. step 로그 키 lat_deployed_mean, lat_factor_deployed_mean, lat_spat_deployed_mean, endratio_deployed_median,
    endratio_deployed_gt1_1, prog_ratio_deployed_median."""

    def forward_mb(self, k, batch, N, grad=True, kappas=None):
        _SPAT.pop("spat", None)
        pm = super().forward_mb(k, batch, N, grad=grad, kappas=kappas)
        if "spat" not in _SPAT:
            raise RuntimeError("spat-2m 경로를 받지 못했다(plan_bundle 감싸기 확인)")
        pm["spat_np"] = _SPAT.pop("spat")
        return pm

    def finish_mb(self, pm, res, record):
        buf = self.__dict__.setdefault("_lat_buf", [])
        for f in pm["frames"]:
            b = f["b"]
            s = int(np.argmax(pm["sel_np"][b]))
            o = res[f["tok"]]
            gt = np.asarray(f["gt"], np.float64)
            ds, _ = RL.lateral_dists(pm["spat_np"][b, s], gt) if "spat_np" in pm else (np.full(1, np.nan), None)
            ge = float(np.linalg.norm(gt[-1]))
            er = float(np.linalg.norm(pm["mu_np"][b][s, -1]) / ge) if ge > 5.0 else float("nan")
            buf.append((float(o["lat_mean"][s]), float(o["lat_factor"][s]), float(ds.mean()), er, float(o["prog_ratio"][s])))
        return super().finish_mb(pm, res, record)

    def run_step(self, record):
        self._lat_buf = []
        out, acc = super().run_step(record)
        if self._lat_buf:
            a = np.asarray(self._lat_buf)
            out["lat_deployed_mean"] = float(a[:, 0].mean())
            out["lat_factor_deployed_mean"] = float(a[:, 1].mean())
            out["lat_spat_deployed_mean"] = float(np.nanmean(a[:, 2])) if np.isfinite(a[:, 2]).any() else None
            er = a[np.isfinite(a[:, 3]), 3]
            out["endratio_deployed_median"] = float(np.median(er)) if len(er) else None
            out["endratio_deployed_gt1_1"] = float((er > 1.1).mean()) if len(er) else None
            pr = a[np.isfinite(a[:, 4]), 4]
            out["prog_ratio_deployed_median"] = float(np.median(pr)) if len(pr) else None
        return out, acc


def check_gpu():
    dev = os.environ.get("CUDA_VISIBLE_DEVICES")
    if dev is None or dev.strip() == "" or "," in dev:
        raise SystemExit(f"CUDA_VISIBLE_DEVICES={dev!r} — 정확히 한 장")
    if dev == "0" and os.environ.get("HIPAD_ALLOW_GPU0") == "1":
        return dev
    if dev == "1" and os.environ.get("B2D_LAT_ALLOW_GPU1") == "1":
        return dev
    if dev == "2":
        return dev
    raise SystemExit(f"GPU{dev} — GPU0 은 HIPAD_ALLOW_GPU0=1, GPU1 은 B2D_LAT_ALLOW_GPU1=1(사용자 지시) 일 때만, 또는 GPU2")


def load_grpo_lateral(path, sets, smoke):
    """기존 load_grpo 와 같은 규칙(알 수 없는 키 거부, --set 은 스모크 전용)에 lat_d0·prog_sym 키를 더한다. 값은 config 의 grpo dict 안에 둔다."""
    from mmcv import Config
    c = Config.fromfile(path)
    g = dict(TL.GRPO_DEFAULT)
    g.update(LAT_DEFAULT)
    unknown = set(c.grpo) - set(g)
    if unknown:
        raise SystemExit(f"알 수 없는 grpo 키 {unknown}")
    miss = [k for k in LAT_KEYS if k not in c.grpo]
    if miss:
        raise SystemExit(f"grpo_lateral config 에 {miss} 가 없다(조용한 기본값 금지)")
    g.update(c.grpo)
    for s in sets:
        if not smoke:
            raise SystemExit("--set 은 스모크 전용(본 런 설정은 config 로만)")
        k, v = s.split("=", 1)
        if k not in g:
            raise SystemExit(f"--set 키 {k}")
        g[k] = type(g[k])(v) if not isinstance(g[k], bool) else v in ("1", "true", "True")
    if g["variant"] not in TL.AD.VARIANTS:
        raise SystemExit(f"variant {g['variant']}")
    if not (float(g["lat_d0"]) > 0):
        raise SystemExit(f"lat_d0 {g['lat_d0']}")
    return g


def main():
    a = TL.parse()
    check_gpu()
    if a.smoke_val and not a.smoke:
        raise SystemExit("--smoke-val 은 --smoke 와만")
    if a.smoke and a.max_steps == 0 and not a.gate_dump and not a.measure_sigma_ref:
        a.max_steps = 2
    if a.smoke and a.max_steps > 20:
        raise SystemExit("스모크는 20 step 이하")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC"):
        raise SystemExit("학습·관문에는 HIPAD_DAF_DETERMINISTIC 를 쓰지 않는다(결정적 커널은 최종 평가 추론 전용)")
    if a.gate_dump:
        raise SystemExit("관문 덤프는 기존 결과(results/b2d_grpo_20261112/gates)를 쓴다 — 이 진입점에서는 막는다")
    os.chdir(TL.ROOT)
    g = load_grpo_lateral(a.grpo_config, a.set, a.smoke)
    LateralScorer.d0 = float(g["lat_d0"])
    LateralScorer.prog_sym = bool(g["prog_sym"])
    TL.Scorer = LateralScorer          # Trainer.__init__ 가 모듈 전역 Scorer 를 부른다(이 프로세스 안에서만 교체)
    TL.RO.plan_bundle = _plan_bundle_with_spat   # forward_mb 가 RO.plan_bundle 을 부른다(같은 반환값 + spat 사본)
    gates = TL.resolve_gates(a, g)
    tr = LateralTrainer(a, g, gates)
    print(f"[횡 항] lat_d0 {g['lat_d0']} m, prog_sym {g['prog_sym']}, κ {gates['kappa']}, σ_ref {gates['sigma_ref']}", flush=True)

    def _term(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, _term)
    try:
        if a.measure_sigma_ref > 0:
            code = tr.measure_sigma(a.measure_sigma_ref)
        else:
            code = tr.train()
    finally:
        tr.scorer.close()
    sys.exit(code)


if __name__ == "__main__":
    main()

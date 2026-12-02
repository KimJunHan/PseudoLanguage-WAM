# 수정(2026-11-25): B2D GRPO 횡 항 v2 학습 루프 — 새 파일. 11-24 루프(tools/b2d/grpo_lateral/train_loop_lateral.py, 무수정)와
#   기존 루프(tools/b2d/grpo/train_loop.py, 무수정)를 import 해 한 가지만 바꾼다: L_cls 목표의 48 모드 ξ=0 보상에 각 모드 spat-2m(조향 경로)의
#   GT 경로 횡 계수를 곱한다(b2d_reward_lateral_v2). 설계 docs/b2d_grpo_lateral_v2_20261125.md.
#   바뀌는 곳(이 프로세스 안에서만):
#     (1) 보상 작업자 = b2d_reward_lateral_v2.score_job, 작업마다 그 프레임의 spat-2m 48 모드 사본(detach, 11-24 감시용 감싸기가 이미 꺼냄)을 붙인다.
#     (2) b2d_advantage.scene_advantage 를 감싸 r[:48] 자리에 r_sel48 을 넣는다. scene_advantage 에서 r[:48] 은 cls_target 에만 쓰이므로
#         정책 표본의 단계·RLOO·L_g 는 그대로다(시험 3 이 비트 동일 확인).
#     (3) grpo 설정 키 sel_spat_lat(True) 추가. False 면 감싸기가 원래 r 을 넘긴다(대조용).
#     (4) 감시 로그 추가: 배포 모드의 r_sel·f_spat, 선택 손해 = D_spat[배포] − min_q D_spat[q] (진단 §1 의 지표),
#         L_cls 목표 엔트로피·KL(목표‖예측)·선택 logit 과 −D_spat 의 순위 상관(검토 B).
#   학습 대상·손실 식·하이퍼파라미터·롤아웃·EMA·G3·이어하기·σ_ref 측정 규칙은 11-24 그대로다.
"""사용(기존과 같은 인자): CUDA_VISIBLE_DEVICES=1 B2D_LAT_ALLOW_GPU1=1 PYTHONPATH=. python tools/b2d/grpo_lateral_v2/train_loop_lateral_v2.py \
    configs/b2d/v2_teacher/grpo_lateral_v2/full_s0.py --model-config ... --init-ckpt ... --work-dir ... --gates-dir ..."""
import os
import signal
import sys
from pathlib import Path

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "grpo_lateral"))
sys.path.insert(0, str(HERE.parent / "grpo"))
import b2d_reward_lateral_v2 as RL2  # noqa: E402
import train_loop_lateral as TLL  # noqa: E402  (11-24 루프 — 읽기만)

TL = TLL.TL
AD = TL.AD
N_MODE = TL.N_MODE
V2_DEFAULT = dict(sel_spat_lat=True)
V2_KEYS = tuple(V2_DEFAULT)
_CUR = {}                 # 현재 micro-batch: tok → 배치 색인(첫 등장)
_ORIG_SCENE_ADV = AD.scene_advantage


def scene_advantage_v2(out, M, G, mu48, gt_traj, variant="Full", _orig=_ORIG_SCENE_ADV):
    """sel_spat_lat 이면 r[:48] → r_sel48 (cls_target 에만 쓰임), 나머지는 원 함수 그대로."""
    if not LateralV2Scorer.sel_spat_lat:
        return _orig(out, M, G, mu48, gt_traj, variant)
    if "r_sel48" not in out:
        raise RuntimeError("보상 출력에 r_sel48 이 없다(v2 작업자가 아님)")
    r = np.asarray(out["r"], np.float64)
    o = dict(out)
    o["r"] = np.concatenate([np.asarray(out["r_sel48"], np.float64), r[N_MODE:]])
    return _orig(o, M, G, mu48, gt_traj, variant)


class LateralV2Scorer(TLL.LateralScorer):
    sel_spat_lat = None

    def submit(self, key, frames):
        spat = TLL._SPAT.get("spat")
        t2b = _CUR.get("tok2b")
        if spat is None or t2b is None:
            raise RuntimeError("spat-2m 사본 또는 tok→색인 표가 없다(감싸기 순서 확인)")
        fr = []
        for f in frames:
            b = t2b[f["tok"]]
            fr.append(dict(f, spat48=np.asarray(spat[b], np.float64)))
        n = max(1, min(self.workers, len(fr)))
        parts = [fr[i::n] for i in range(n)]
        return [self.ex.submit(RL2.score_job, dict(key=key, d0=self.d0, prog_sym=self.prog_sym, frames=p)) for p in parts if p]


class LateralV2Trainer(TLL.LateralTrainer):
    def _frame_list(self, data):
        out = super()._frame_list(data)
        spat = TLL._SPAT.get("spat")
        if spat is None or spat.shape[0] != len(out):
            raise RuntimeError(f"spat-2m 사본 배치 {None if spat is None else spat.shape} ≠ 프레임 {len(out)}")
        t2b = {}
        for f in out:
            # 수정(2026-11-25): 검토 A — forward_mb 는 유효 프레임만 seen 에 넣어 "첫 유효 등장"을 채점한다. 같은 규칙으로 유효 프레임만 기록한다
            #   (무효 첫 등장이 있으면 다른 색인의 spat 이 붙을 수 있었다).
            if f["valid"]:
                t2b.setdefault(f["tok"], f["b"])
        _CUR["tok2b"] = t2b
        return out

    def forward_mb(self, k, batch, N, grad=True, kappas=None):
        _CUR.pop("tok2b", None)
        try:
            return super().forward_mb(k, batch, N, grad=grad, kappas=kappas)
        finally:
            _CUR.pop("tok2b", None)

    def finish_mb(self, pm, res, record):
        buf = self.__dict__.setdefault("_v2_buf", [])
        for f in pm["frames"]:
            s = int(np.argmax(pm["sel_np"][f["b"]]))
            o = res[f["tok"]]
            D = np.asarray(o["spat_lat_mean48"])
            # 수정(2026-11-25): 검토 B — L_cls 가 선택을 실제로 움직이는지 가르는 감시: 목표 엔트로피 H(t), KL(t‖p), 선택 logit 과 −D_spat 의
            #   프레임 안 순위 상관(Spearman; D 가 전부 같으면(정지 GT) nan 으로 두고 평균에서 뺀다 — 정의되지 않는 값이라 0 으로 채우지 않음)
            lg = np.asarray(pm["sel_np"][f["b"]], np.float64)
            t = AD.cls_target(o["r_sel48"] if LateralV2Scorer.sel_spat_lat else np.asarray(o["r"][:N_MODE]))
            lp = lg - lg.max(); lp = lp - np.log(np.exp(lp).sum())
            H = float(-(t * np.log(np.maximum(t, 1e-300))).sum())
            KL = float((t * (np.log(np.maximum(t, 1e-300)) - lp)).sum())
            sp = float("nan")
            if np.ptp(D) > 0:
                ra, rb = np.argsort(np.argsort(lg)), np.argsort(np.argsort(-D))
                sp = float(np.corrcoef(ra, rb)[0, 1])
            buf.append((float(o["r_sel48"][s]), float(o["spat_lat_factor48"][s]), float(D[s] - D.min()), H, KL, sp))
        return super().finish_mb(pm, res, record)

    def run_step(self, record):
        self._v2_buf = []
        out, acc = super().run_step(record)
        if self._v2_buf:
            a = np.asarray(self._v2_buf)
            out["rsel_deployed_mean"] = float(a[:, 0].mean())
            out["spat_factor_deployed_mean"] = float(a[:, 1].mean())
            out["spat_sel_regret_mean"] = float(a[:, 2].mean())
            out["cls_target_entropy_mean"] = float(a[:, 3].mean())
            out["cls_kl_target_pred_mean"] = float(a[:, 4].mean())
            out["sel_spearman_negDspat_mean"] = float(np.nanmean(a[:, 5])) if np.isfinite(a[:, 5]).any() else None
        return out, acc


def load_grpo_lateral_v2(path, sets, smoke):
    """11-24 load_grpo_lateral 과 같은 규칙 + sel_spat_lat 키(조용한 기본값 금지). C1 은 거부(cls_target 을 직접 부르는 경로라 감싸기가 안 닿는다)."""
    from mmcv import Config
    c = Config.fromfile(path)
    g = dict(TL.GRPO_DEFAULT)
    g.update(TLL.LAT_DEFAULT)
    g.update(V2_DEFAULT)
    unknown = set(c.grpo) - set(g)
    if unknown:
        raise SystemExit(f"알 수 없는 grpo 키 {unknown}")
    miss = [k for k in TLL.LAT_KEYS + V2_KEYS if k not in c.grpo]
    if miss:
        raise SystemExit(f"grpo_lateral_v2 config 에 {miss} 가 없다(조용한 기본값 금지)")
    g.update(c.grpo)
    for s in sets:
        if not smoke:
            raise SystemExit("--set 은 스모크 전용(본 런 설정은 config 로만)")
        k, v = s.split("=", 1)
        if k not in g:
            raise SystemExit(f"--set 키 {k}")
        g[k] = type(g[k])(v) if not isinstance(g[k], bool) else v in ("1", "true", "True")
    if g["variant"] not in ("Full", "B1"):
        raise SystemExit(f"variant {g['variant']} — v2 는 Full·B1 만")
    if not (float(g["lat_d0"]) > 0):
        raise SystemExit(f"lat_d0 {g['lat_d0']}")
    if not isinstance(g["sel_spat_lat"], bool):
        raise SystemExit(f"sel_spat_lat {g['sel_spat_lat']!r} — bool")
    return g


def install(g):
    """이 프로세스 안의 교체(학습·σ_ref 측정·건식 실행이 같은 경로를 쓰도록 한 곳에서)."""
    LateralV2Scorer.d0 = float(g["lat_d0"])
    LateralV2Scorer.prog_sym = bool(g["prog_sym"])
    LateralV2Scorer.sel_spat_lat = bool(g["sel_spat_lat"])
    TL.Scorer = LateralV2Scorer
    TL.RO.plan_bundle = TLL._plan_bundle_with_spat
    AD.scene_advantage = scene_advantage_v2


def main():
    a = TL.parse()
    TLL.check_gpu()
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
    g = load_grpo_lateral_v2(a.grpo_config, a.set, a.smoke)
    install(g)
    gates = TL.resolve_gates(a, g)
    tr = LateralV2Trainer(a, g, gates)
    print(f"[횡 항 v2] lat_d0 {g['lat_d0']} m, prog_sym {g['prog_sym']}, sel_spat_lat {g['sel_spat_lat']}, κ {gates['kappa']}, "
          f"σ_ref {gates['sigma_ref']}", flush=True)

    def _term(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, _term)
    try:
        code = tr.measure_sigma(a.measure_sigma_ref) if a.measure_sigma_ref > 0 else tr.train()
    finally:
        tr.scorer.close()
    sys.exit(code)


if __name__ == "__main__":
    main()

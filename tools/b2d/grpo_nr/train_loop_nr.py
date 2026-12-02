# 수정(2026-12-02): B2D GRPO = NAVSIM safe 레시피(사용자 규칙 12-02 18시, docs/b2d_grpo_navsimrecipe_20261202.md) — tools/b2d/grpo/train_loop.py(무수정) 사본.
#   바뀐 것: 탐색 축 = GT 중심선 차선축(b2d_reward_nr.lane_axis), 보상 = NAVSIM safe 식(b2d_reward_nr + advantage.weighted_reward),
#   이점 = NAVSIM advantage(T=6 판, b2d_adv_nr: G0 커널·u, ④ c, ③ 사람 안내), EC 용 직전 배포 궤적 캐시, 관문 덤프에 G1 편안함 조건·G0 입력 저장.
# (원본 머리말) 수정(2026-11-12): B2D GRPO 학습 루프 — 새 파일. NAVSIM tools/navsim/grpo/train_loop.py(무수정)와 같은 구조(1-pass 롤아웃·비동기 채점·
#   즉시 역전파·AdamW·cosine·EMA·G3 감시·이어하기·σ_ref 측정)를 B2D 모델·보상에 맞춘 판. 설계 docs/b2d_grpo_20261112.md.
"""B2D GRPO 학습 루프(mmcv runner 없음). hipad_bw env, GPU 1 장(B2D 전용 GPU2; 스모크만 GPU0 + HIPAD_ALLOW_GPU0=1).

1 step = micro-batch accum(4) × B(8) 프레임(2단계와 같은 8 × 4, 스트림 그룹 4).
  ① accum 개 micro-batch 를 먼저 받아 RL 프레임 수 n_rl(GT 마스크 6 시점 완비 — 평가기 fut_valid_flag 와 같은 조건)을 센다 → N = n_rl·M·G.
  ② micro-batch 마다: grad 켠 롤아웃(eval 모드, 계획 기울기 격리) → 선택 logit(spat 2m 묶음, 원시) 48·평가 궤적 μ48(temp 2hz 회귀)
     → 상위 M(선택 logit 순) → 자차 접선 축 AR(1) 표본(η = default_rng([seed, step, token_hash, mode])) → 후보 [48 ξ=0, M×G] 와
     평가기 입력(GT·물체)을 CPU 보상 작업자(spawn 풀)에 비동기 제출. L_BC(2단계 계획 손실, 목표 = MCMC SFT 정답)는 바로 계산.
  ③ 보상이 도착한 micro-batch 부터 L = L_RL + L_g + λ_BC·L_BC + λ_cls·L_cls → 즉시 backward(누적), 그래프 해제.
     L_RL = ar1 정확 점수 손실(N = step 전체 정책 표본 수), L_g·L_cls 는 프레임 합 / (B·accum), L_BC / accum.
     L_cls = 선택 logit 48 개의 교차 엔트로피(목표 softmax(ξ=0 보상/0.1)).
  ④ clip 1.0 → AdamW(lr 1e-5, wd 1e-4, 학습 대상만) → cosine(warmup 100) → EMA(d = decay·(1 − exp(−n/ramp))).
GT 미완비 프레임: 순전파(뱅크 갱신)·L_BC 만(보상이 정의되지 않음 — 평가기도 세지 않는다). 버리지 않는다.
감시(G3, NAVSIM §9.8 의 B2D 판): 매 step RL 프레임의 배포 궤적(선택 logit argmax 모드의 μ, ξ=0)의 진행 비율·정지(끝 변위 < 2 m ∧ GT 호 길이 > 5 m)·
  새 충돌·보상·KL(μ_ref 가 있는 프레임). 50 step 마다 이동 창(< 500: 처음부터, 이후 직전 500)으로 B0 대비, step ≥ 250 부터:
  정지율 +5 %p 초과 또는 평균 진행 비율 −0.05 초과면 G3_STOP.json + 저장 후 종료 코드 3.
모드: 기본 학습 | --measure-sigma-ref K(갱신 없이 K step γ = ‖g_RL‖/‖g_BC+g_cls‖ 중앙값 → σ_ref 규칙) | --gate-dump OUT(G1·B0·μ_ref).
산출: work_dir/{log.jsonl, monitor.jsonl, latest.pth, final.pth, final_ema.pth(test.py 형식: meta + 전체 state_dict, 학습 대상만 EMA), DONE}.
"""
import argparse
import concurrent.futures as cf
import fcntl
import json
import math
import multiprocessing as mp
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools" / "grpo_unified"))   # 수정(2026-12-02): LaneStore(무수정 재사용)
sys.path.insert(0, str(ROOT / "tools" / "navsim" / "grpo"))
sys.path.insert(0, str(ROOT / "tools" / "b2d" / "grpo"))
sys.path.insert(0, str(HERE))
import b2d_advantage as AD  # noqa: E402
import b2d_adv_nr as ADN  # noqa: E402  수정(2026-12-02)
import b2d_reward_nr as RWN  # noqa: E402  수정(2026-12-02)
from b2d_reward_u import LaneStore  # noqa: E402  수정(2026-12-02)
import b2d_policy as PO  # noqa: E402
import b2d_reward as RW  # noqa: E402
import b2d_rollout as RO  # noqa: E402

ar1 = PO.ar1
T = PO.T
N_MODE = RO.N_MODE
KAPPAS = (0.5, 1.0, 2.0, 4.0)
G1_MIN_FRAC = 0.25
G1_COMFORT_PP = 0.05   # 수정(2026-12-02): NAVSIM G1 편안함 조건(comfort_inc ≤ 0.05) — B2D 도 hc 를 계산하므로 같은 조건
SEG_MARGIN = RWN.MAX_LAT + 1.5          # 수정(2026-12-02): 프레임 중심선 질의 여유(축·lk·c 는 5 m 안 선분만 씀)
G0_SEG_MARGIN = 10.0                    # G0 섭동 후보까지 덮는 여유(관문 덤프 저장용)
NR_VARIANTS = ("Full", "B1")

GRPO_DEFAULT = dict(variant="Full", seed=0, steps=3000, M=4, G=8, micro_batch=8, accum=4, workers=12, lr=1e-5, wd=1e-4,
                    warmup=100, warmup_ratio=0.1, clip=1.0, ema_decay=0.99708, ema_ramp=137, lambda_bc=0.1, lambda_cls=0.5,
                    rho=0.8, ckpt_interval=250, log_interval=10, monitor_interval=50, g3_start=250, g3_window=500,
                    g3_stop_pp=0.05, g3_prog_drop=0.05, bc_target="sft", score_workers=16,
                    reward_weights=None)   # 수정(2026-12-02): NAVSIM safe 가중 dict(ep, ttc, lk, hc, ec) — config 필수


# ---------------------------------------------------------------- 보조(NAVSIM 과 같음)
def acquire_lock(path):
    fp = open(path, "a")
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fp.close()
        raise SystemExit(f"{path} 가 잠겨 있다 — 같은 work_dir 에서 다른 train_loop 가 실행 중")
    fp.seek(0); fp.truncate(); fp.write(f"pid {os.getpid()} {time.strftime('%F %T')}\n"); fp.flush()
    return fp


def truncate_jsonl(path, keep, tag):
    path = Path(path)
    if not path.exists():
        return 0, 0
    kept, dropped = [], []
    for ln in path.read_text().splitlines(keepends=True):
        if not ln.strip():
            continue
        try:
            ok = keep(json.loads(ln))
        except (json.JSONDecodeError, TypeError, KeyError):
            ok = False
        (kept if ok else dropped).append(ln if ln.endswith("\n") else ln + "\n")
    if dropped:
        with open(path.with_name(f"{path.name}.{tag}.dropped"), "a") as f:
            f.writelines(dropped)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("".join(kept))
        os.replace(tmp, path)
    return len(kept), len(dropped)


def log_line(fp, rec):
    fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
    fp.flush()


def lr_at(step, g):
    if step < g["warmup"]:
        return g["lr"] * (g["warmup_ratio"] + (1 - g["warmup_ratio"]) * step / g["warmup"])
    t = (step - g["warmup"]) / max(1, g["steps"] - g["warmup"])
    return g["lr"] * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


def check_gpu(a):
    dev = os.environ.get("CUDA_VISIBLE_DEVICES")
    if dev is None or dev.strip() == "" or "," in dev:
        raise SystemExit(f"CUDA_VISIBLE_DEVICES={dev!r} — 정확히 한 장")
    # 수정(2026-12-02): 조정자 지시 — GPU3(NAVSIM 통일 런 중단으로 빈 메모리) 또는 GPU2, GPU1 금지. 체인이 B2D_NR_GPU 로 같은 번호를 명시.
    if dev == "1":
        raise SystemExit("GPU1 사용 금지")
    if dev == "0" and os.environ.get("HIPAD_ALLOW_GPU0") == "1" and a.smoke:
        return dev
    # 수정(2026-12-02 20시): 조정자 승인 — 병렬 시드는 GPU0 도(HIPAD_ALLOW_GPU0=1 + B2D_NR_GPU=0) 허용. 학습 수식 무관(장치 허용 검사만).
    if dev == "0" and os.environ.get("HIPAD_ALLOW_GPU0") == "1" and os.environ.get("B2D_NR_GPU") == "0":
        return dev
    if dev in ("2", "3") and os.environ.get("B2D_NR_GPU") == dev:
        return dev
    raise SystemExit(f"GPU{dev} — B2D_NR_GPU={dev}(2·3) 로 명시하거나 GPU0 은 HIPAD_ALLOW_GPU0=1 + --smoke 만")


def load_json(p):
    return json.loads(Path(p).read_text())


def resolve_gates(a, g):
    """κ·σ_ref·B0·μ_ref 를 관문 산출물(또는 명시 인자)에서 읽는다. 조용한 기본값 없음."""
    gd = Path(a.gates_dir) if a.gates_dir else None
    out = {}
    if a.kappa is not None:
        out["kappa"] = a.kappa
    elif a.gate_dump:
        out["kappa"] = None
    else:
        j = load_json(gd / "g1.json")
        if j.get("decision") != "go":
            raise SystemExit(f"G1 결정 {j.get('decision')} — no-go 면 학습하지 않는다")
        out["kappa"] = float(j["kappa"])
    if a.sigma_ref is not None:
        out["sigma_ref"] = a.sigma_ref
    elif a.measure_sigma_ref > 0 or a.gate_dump:
        out["sigma_ref"] = PO.SIGMA_REF
    else:
        out["sigma_ref"] = float(load_json(gd / "sigma_ref.json")["sigma_ref"])
    # 수정(2026-12-02): G0 커널(NAVSIM 과 같은 sensitivity 규칙으로 B2D 에서 잰 값) — 본 런 필수
    if a.kernel:
        out["kernel"] = a.kernel
    elif a.gate_dump or a.measure_sigma_ref > 0 or a.smoke:
        out["kernel"] = None
    else:
        out["kernel"] = str(gd / "g0_kernel.json")
    out["b0"] = None if (a.no_b0 or a.gate_dump) else load_json(a.b0_stats or gd / "b0_stats.json")
    mp_ = None if (a.no_mu_ref or a.gate_dump) else (a.mu_ref or str(gd / "mu_ref.npz"))
    out["mu_ref_path"] = mp_
    if out["b0"] is None and not (a.smoke or a.measure_sigma_ref > 0 or a.gate_dump):
        raise SystemExit("본 런은 B0 기준(b0_stats.json) 필요 — G3 감시")
    if mp_ is None and not (a.smoke or a.measure_sigma_ref > 0 or a.gate_dump):
        raise SystemExit("본 런은 μ_ref(mu_ref.npz) 필요 — KL 감시")
    return out


class MuRef:
    """관문 덤프의 μ_ref(부분집합 프레임). 없는 token 은 KL 을 재지 않는다(감시 전용, λ_KL = 0 — 학습 표본에는 영향 없음)."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.idx = {str(t): i for i, t in enumerate(z["tokens"])}
        self.mu = z["mu48"]

    def get(self, tok):
        i = self.idx.get(tok)
        return None if i is None else self.mu[i].astype(np.float64)


class Scorer:
    """CPU 보상 작업자(spawn 풀 — CUDA 문맥·데이터로더 스레드와 무관). 작업자가 죽으면 BrokenProcessPool 로 학습을 멈춘다(재시작 없음)."""

    def __init__(self, workers):
        ctx = mp.get_context("spawn")
        self.ex = cf.ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx, initializer=RWN.worker_init, initargs=(str(ROOT),))  # 수정(2026-12-02)
        self.workers = int(workers)

    def submit(self, key, frames, weights):
        """frames 를 작업자 수만큼 나눠 제출 → future 목록."""
        n = max(1, min(self.workers, len(frames)))
        parts = [frames[i::n] for i in range(n)]
        return [self.ex.submit(RWN.score_job, dict(key=key, frames=p, weights=weights)) for p in parts if p]  # 수정(2026-12-02) #이전 RW.score_job

    def close(self):
        self.ex.shutdown(wait=True, cancel_futures=True)


# ---------------------------------------------------------------- 본체
class Trainer:
    def __init__(self, a, g, gates):
        import torch
        self.torch = torch
        self.a, self.g, self.gates = a, g, gates
        # 수정(2026-11-12): 검토 A — 샘플러(b2d_policy, ar1.RHO)와 손실·KL(config rho)의 ρ 가 같아야 로그 확률이 맞다
        assert float(g["rho"]) == float(ar1.RHO), f"config rho {g['rho']} ≠ 샘플러 ρ {ar1.RHO}"
        self.dev = "cuda:0"
        self.work = Path(a.work_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        self._lock = acquire_lock(self.work / ".train.lock")
        self.scorer = Scorer(a.score_workers or g["score_workers"])          # CUDA 초기화 전에 띄운다
        self.variant = g["variant"]
        self.rl = self.variant in NR_VARIANTS
        self.rw = g["reward_weights"]   # 수정(2026-12-02)
        self.kernel = ADN.load_kernel(gates["kernel"]) if gates.get("kernel") else None
        self.ec_cache = {}              # token → (step, 배포 궤적 (6,2) 그 프레임 라이다, world2lidar)
        self.M, self.G, self.B, self.accum = g["M"], g["G"], g["micro_batch"], g["accum"]
        self.kappa = gates["kappa"]
        self.sig = PO.sigma_table(self.kappa) if self.kappa is not None else None
        self.sigma_ref = gates["sigma_ref"]
        if a.max_gpu_mib > 0:
            tot = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gpu_mib * 2 ** 20 / tot), 0)
        cfg = RO.load_model_cfg(a.model_config, bc_target=g["bc_target"])
        self.cfg = cfg
        from mmdet.apis import set_random_seed
        set_random_seed(g["seed"], deterministic=False)
        self.det = RO.build_rl_model(cfg, a.init_ckpt, self.dev)
        self.dec = self.det.head.onedecoder_head
        if self.dec.num_stream_groups != self.accum:
            raise SystemExit(f"누적 {self.accum} ≠ 디코더 스트림 그룹 {self.dec.num_stream_groups}")
        self.train_names = RO.select_trainable(self.det)
        pm = dict(self.det.named_parameters())
        self.params = [pm[n] for n in self.train_names]
        self.opt = torch.optim.AdamW(self.params, lr=g["lr"], weight_decay=g["wd"])
        self.ema = [p.detach().clone().float() for p in self.params]
        self.n_ema = 0
        sv = a.smoke_val
        self.ds = RO.build_rl_dataset(cfg, g["bc_target"], select=a.scene_select,
                                      ann_file=sv[0] if sv else None, ego_input_file=sv[1] if sv else None,
                                      sft_file=sv[2] if sv else None, allow_val=bool(sv))
        self.mu_ref = MuRef(gates["mu_ref_path"]) if gates["mu_ref_path"] else None
        # 수정(2026-12-02): GT 중심선(token → 도시·world2lidar)·자차 상태(속력·종가속) — 축·dac·lk·hc·c 용
        infos = self.ds.data_infos if hasattr(self.ds, "data_infos") else self.ds.ds.data_infos
        self.frame_geo = {f"{i['folder']}_{i['frame_idx']}": (i["town_name"], np.asarray(i["sensors"]["LIDAR_TOP"]["world2lidar"], np.float64))
                          for i in infos}
        # hc 이력 = 1.0·0.5 s 전(10·5 프레임 전, 10 Hz) 라이다 원점을 현재 라이다 프레임으로(NAVSIM 처럼 실제 이력). 경로 시작은 None.
        org = {t: np.linalg.inv(w)[:, 3] for t, (_, w) in self.frame_geo.items()}
        self.frame_ego = {}
        for i in infos:
            tok = f"{i['folder']}_{i['frame_idx']}"
            pts = [org.get(f"{i['folder']}_{i['frame_idx'] - d}") for d in (10, 5)]
            w = self.frame_geo[tok][1]
            hist = None if any(p_ is None for p_ in pts) else np.stack([np.einsum("ij,j->i", w, p_)[:2] for p_ in pts])
            self.frame_ego[tok] = dict(v0=float(np.linalg.norm(np.asarray(i["ego_vel"])[:2])), a0=float(np.asarray(i["ego_accel"])[0]),
                                       hist=hist)
        del org
        self.lanes = RWN.make_lane_store(str(ROOT / "data" / "infos" / "b2d_map_infos.pkl"))   # 수정(2026-12-02, 속도): 2 cm 단순화 #이전 LaneStore(...)
        print(f"[중심선] 단순화 {self.lanes.simplify}", flush=True)
        self.step = 0
        self.mon = []
        self.stats = dict(dup_tokens=0, frames_bc_only=0, frames_rl=0, static_modes=0)
        if (self.work / "latest.pth").exists() and not a.no_resume and not a.gate_dump:
            self._resume()
        self.loader = RO.build_rl_loader(self.ds, self.B, self.accum, g["workers"], g["seed"], fast_forward=self.step * self.accum)
        if getattr(self, "_np_state", None) is not None:
            np.random.set_state(self._np_state)
        self.it = iter(self.loader)
        tag = time.strftime("%m%d_%H%M%S")
        for name, keep in (("log.jsonl", lambda r: r["step"] < self.step), ("monitor.jsonl", lambda r: r["step"] <= self.step)):
            nk, nd = truncate_jsonl(self.work / name, keep, f"resume{self.step}_{tag}")
            if nd:
                print(f"[이어하기] {name}: {nd} 줄 잘라 백업(남김 {nk})", flush=True)
        self.log = open(self.work / "log.jsonl", "a")
        self.monlog = open(self.work / "monitor.jsonl", "a")
        self.mem_peak = 0.0

    # ---------------- 체크포인트(NAVSIM 과 같은 형식)
    def _ckpt_obj(self):
        torch = self.torch
        return dict(step=self.step, variant=self.variant, grpo=self.g, gates=dict(kappa=self.kappa, sigma_ref=self.sigma_ref,
                                                                                 mu_ref_path=self.gates["mu_ref_path"]),
                    trainable={n: p.detach().cpu() for n, p in zip(self.train_names, self.params)},
                    opt=self.opt.state_dict(), ema=[e.cpu() for e in self.ema], n_ema=self.n_ema,
                    stream_states=self.dec._stream_states, run_step=self.dec.run_step,
                    rng=dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(), numpy=np.random.get_state(),
                             py=random.getstate()),
                    mon=self.mon, stats=self.stats, ec_cache=self.ec_cache, init_ckpt=os.path.abspath(self.a.init_ckpt),
                    model_config=os.path.abspath(self.a.model_config))

    def save(self, name="latest.pth"):
        p = self.work / name
        self.torch.save(self._ckpt_obj(), str(p) + ".tmp")
        os.replace(str(p) + ".tmp", p)

    def _resume(self):
        torch = self.torch
        st = torch.load(self.work / "latest.pth", map_location="cpu", weights_only=False)   # 이 루프가 쓴 파일
        if st["variant"] != self.variant or st["grpo"] != self.g:
            raise SystemExit("latest.pth 의 변형·설정이 지금과 다르다 — 다른 work_dir 를 쓸 것")
        if st["init_ckpt"] != os.path.abspath(self.a.init_ckpt):
            raise SystemExit(f"시작 체크포인트가 다르다: {st['init_ckpt']}")
        if st["gates"]["kappa"] != self.kappa or st["gates"]["sigma_ref"] != self.sigma_ref:
            raise SystemExit(f"관문 값이 다르다: {st['gates']}")
        pm = dict(self.det.named_parameters())
        with torch.no_grad():
            for n, v in st["trainable"].items():
                pm[n].copy_(v)
        self.opt.load_state_dict(st["opt"])
        self.ema = [e.to(self.dev) for e in st["ema"]]
        self.n_ema = st["n_ema"]

        def to_dev(o):
            if isinstance(o, torch.Tensor):
                return o.to(self.dev)
            if isinstance(o, dict):
                return {k: to_dev(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return type(o)(to_dev(v) for v in o)
            return o
        self.dec._stream_states = to_dev(st["stream_states"])
        self.dec.run_step = st["run_step"]
        torch.set_rng_state(st["rng"]["torch"])
        torch.cuda.set_rng_state_all(st["rng"]["cuda"])
        random.setstate(st["rng"]["py"])
        self._np_state = st["rng"]["numpy"]
        self.mon, self.stats, self.step = st["mon"], st["stats"], st["step"]
        self.ec_cache = st.get("ec_cache", {})   # 수정(2026-12-02)
        print(f"[재개] step {self.step}", flush=True)

    def final_ema(self):
        torch = self.torch
        sd = {k: v.detach().cpu().clone() for k, v in self.det.state_dict().items()}
        for n, e in zip(self.train_names, self.ema):
            sd[n] = e.cpu().to(sd[n].dtype)
        meta = dict(grpo=self.g, variant=self.variant, step=self.step, n_ema=self.n_ema, ema_decay=self.g["ema_decay"],
                    ema_ramp=self.g["ema_ramp"], init_ckpt=os.path.abspath(self.a.init_ckpt), gates=self._ckpt_obj()["gates"])
        for name, d in (("final_ema.pth", sd), ("final.pth", {k: v.detach().cpu().clone() for k, v in self.det.state_dict().items()})):
            torch.save(dict(meta=meta, state_dict=d), str(self.work / name) + ".tmp")
            os.replace(str(self.work / name) + ".tmp", self.work / name)

    # ---------------- micro-batch
    def _frame_list(self, data):
        metas = RO.NRO.frame_metas(data) if hasattr(RO.NRO, "frame_metas") else data["img_metas"]
        out = []
        for b in range(len(metas)):
            gt, valid, boxes, attr = RO.frame_eval_inputs(data, b)
            out.append(dict(b=b, tok=str(metas[b]["token"]), gt=gt, valid=valid, boxes=boxes, attr=attr))
        return out

    @staticmethod
    def count_rl(batch):
        """forward 전 RL 프레임 수(GT 마스크 완비, micro-batch 안 같은 token 1 번)."""
        metas = batch["img_metas"].data[0]
        from mmcv.parallel import DataContainer as DC
        mk_all = batch["gt_ego_fut_masks_2hz"]
        # 수정(2026-11-12): torch.Tensor 에도 .data 속성이 있어 hasattr 판정이 텐서 첫 행을 집었다(GPU0 스모크 IndexError) → DC 형 검사
        masks = mk_all.data[0] if isinstance(mk_all, DC) else mk_all
        seen, n = set(), 0
        for b, m in enumerate(metas):
            mk = np.asarray(masks[b]).reshape(-1)[:T]
            if (mk == 1).all() and m["token"] not in seen:
                seen.add(m["token"]); n += 1
        return n

    def forward_mb(self, k, batch, N, grad=True, kappas=None):
        torch = self.torch
        data = RO.to_device(batch, self.dev)
        outs, data = RO.forward_heads(self.det, data, grad=grad)
        sel, mu48 = RO.plan_bundle(self.det, outs)
        L_bc = None
        if grad and self.g["lambda_bc"] > 0:
            lp = self.dec.loss_plan(outs[0], outs[1], outs[4], outs[3], data)
            L_bc = sum(lp.values())
        mu_np = mu48.detach().double().cpu().numpy()
        sel_np = sel.detach().double().cpu().numpy()
        jobs, fr, seen = [], [], set()
        for f in self._frame_list(data):
            if not f["valid"]:
                self.stats["frames_bc_only"] += 1
                continue
            if f["tok"] in seen:
                self.stats["dup_tokens"] += 1           # 같은 micro-batch 안 같은 token: 두 번째는 BC 만(기록)
                continue
            seen.add(f["tok"])
            b = f["b"]
            top = PO.top_modes(sel_np[b], self.M)
            rec = dict(b=b, tok=f["tok"], top=top, gt=f["gt"])
            # 수정(2026-12-02): 탐색 축 = GT 중심선 차선축(NAVSIM 차선축의 B2D 판) #이전 PO.policy_candidates(자차 접선 축)
            town, w2l = self.frame_geo[f["tok"]]
            segs = self.lanes.get(town, w2l, np.concatenate([mu_np[b].reshape(-1, 2), f["gt"]]), d_off=SEG_MARGIN)
            E, flane = RWN.lane_axis(mu_np[b], segs)
            rec.update(E=E, flane=flane)
            if kappas is not None:                        # 관문: κ 마다 표본(같은 η, step 0)
                eta0 = np.stack([ar1.sample_eta(self.g["seed"], 0, f["tok"], int(q), self.G, T) for q in top])
                cands = [mu_np[b]]
                for kp in kappas:
                    sg = PO.sigma_table(kp)
                    cands.append(np.stack([ar1.sample_tau(mu_np[b][q], E[q], sg, eta0[m]) for m, q in enumerate(top)]).reshape(-1, T, 2))
                cands = np.concatenate(cands, 0)
                rec.update(segs_g0=self.lanes.get(town, w2l, np.concatenate([mu_np[b][top].reshape(-1, 2), f["gt"]]), d_off=G0_SEG_MARGIN),
                           boxes=f["boxes"], attr=f["attr"])
            elif self.rl:
                eta = np.stack([ar1.sample_eta(self.g["seed"], self.step, f["tok"], int(q), self.G, T) for q in top])
                tau = np.stack([ar1.sample_tau(mu_np[b][q], E[q], self.sig, eta[m]) for m, q in enumerate(top)])
                cands = np.concatenate([mu_np[b], tau.reshape(-1, T, 2)], 0)
                rec.update(eta=eta)
            else:
                cands = mu_np[b]
            prev = self._ec_prev(f["tok"], w2l) if kappas is None else None
            rec["ec_def"] = prev is not None
            s_dep = int(np.argmax(sel_np[b]))
            if kappas is None:
                self.ec_cache[f["tok"]] = (self.step, mu_np[b][s_dep].copy(), w2l)
            jobs.append(dict(tok=f["tok"], cands=cands, gt=f["gt"], boxes=f["boxes"], attr=f["attr"], segs=segs,
                             ego=self.frame_ego[f["tok"]], prev=prev))
            fr.append(rec)
        futs = self.scorer.submit((self.step, k), jobs, self.rw) if jobs else []
        mem = torch.cuda.max_memory_allocated() / 2 ** 20
        return dict(k=k, sel=sel, mu48=mu48, L_bc=L_bc, mu_np=mu_np, sel_np=sel_np, frames=fr, futs=futs, N=N, mem_peak_mib=mem)

    def _ec_prev(self, tok, w2l_cur):
        """수정(2026-12-02): NAVSIM EC 와 같은 규칙 — 직전 step 에 같은 장면 0 < dt ≤ 0.5 s 앞 프레임의 배포 궤적이 있으면 현재 라이다로 옮겨 준다.
        B2D 프레임 간격 0.1 s(10 Hz, 2 Hz 미래 = 5 프레임 간격). 없으면 None(EC 정의 안 됨 → v = 0)."""
        folder, idx = tok.rsplit("_", 1)
        idx = int(idx)
        for d in range(1, 6):
            e = self.ec_cache.get(f"{folder}_{idx - d}")
            if e is None or e[0] != self.step - 1:
                continue
            _, traj, w2l_p = e
            l2w = np.linalg.inv(w2l_p)
            pts = np.concatenate([np.zeros((1, 2)), traj], 0)
            h = np.concatenate([pts, np.zeros((len(pts), 1)), np.ones((len(pts), 1))], 1)
            q = np.einsum("ij,nj->ni", w2l_cur, np.einsum("ij,nj->ni", l2w, h))[:, :2]
            return dict(origin=q[0], traj=q[1:], dt=0.1 * d)
        return None

    @staticmethod
    def collect(pm):
        res = {}
        for fu in pm["futs"]:
            res.update(fu.result()["out"])
        return res

    def finish_mb(self, pm, res, record):
        torch = self.torch
        B, accum, M, G = self.B, self.accum, self.M, self.G
        rec = dict(n_rl=len(pm["frames"]), stage=[0, 0, 0, 0], cls_n=0, lg_n=0, mon=[], nr=[])
        mu_l, E_l, eta_l, A_l, lg_terms, cls_terms = [], [], [], [], [], []
        mu48 = pm["mu48"]
        gmu_innov = np.zeros(T)
        for f in pm["frames"]:
            out = res[f["tok"]]
            b = f["b"]
            mu_b = pm["mu_np"][b]
            s = int(np.argmax(pm["sel_np"][b]))                          # 배포 선택(select 와 같은 argmax)
            endd = float(np.linalg.norm(mu_b[s, -1]))
            stop = endd < 2.0 and out["S"] > 5.0
            kl = float("nan")
            if self.mu_ref is not None:
                ref = self.mu_ref.get(f["tok"])
                if ref is not None and self.sig is not None:
                    kl = float(ar1.kl_np(mu_b[s], ref[s], f["E"][s], self.sig))   # 수정(2026-12-02): KL 기저 = 차선축
            rec["mon"].append((self.step, bool(stop), float(out["progress"][s]), endd / 3.0, kl, float(out["r"][s]),
                               bool(not out["no_new_coll"][s])))
            self.stats["frames_rl"] += 1
            # 수정(2026-11-12): 검토 A — C1(RL 없음)은 무잡음 48 후보만 채점하므로 scene_advantage(48+M·G 가정)를 부르면 ValueError.
            #   NAVSIM train_loop 의 use_cls 분기와 같이 분류 목표만 만든다.
            if self.rl:   # 수정(2026-12-02): NAVSIM 이점(T=6 판) #이전 AD.scene_advantage(out, M, G, mu_b, f["gt"], self.variant)
                sc = ADN.build_scene(f["tok"], out, M, G, mu_b, f["gt"], out["r_human"])
                r = ADN.scene_advantage(sc, self.variant, self.kernel)
                sub = np.asarray(out["subscores"])
                rec["nr"].append(dict(flane=f["flane"], ec_def=f["ec_def"], sub_pol=sub[N_MODE:].mean(0).tolist(),
                                      ec_pol=float(np.nanmean(out["ec"][N_MODE:])) if f["ec_def"] else None,
                                      src=[x for x in r["src"].reshape(-1).tolist() if x], st4=int((r["stage"] == 4).sum()),
                                      ndl=float(out["no_dir_lane_frac"]), filt=[int(v) for v in out["filtered"].values()]))
            else:
                r = dict(stage=[], A=None, Lg=None, cls_target=ADN.AD.cls_target(out["r"][:N_MODE])[0])
            if self.rl:
                for st_ in r["stage"]:
                    rec["stage"][int(st_) - 1] += 1
                A = r["A"]
                if np.any(A != 0):
                    top = f["top"]
                    mu_l.append(mu48[b, torch.as_tensor(top, device=mu48.device)].repeat_interleave(G, 0))
                    Er = np.repeat(f["E"][top], G, 0)
                    et = f["eta"].reshape(M * G, T, 2)
                    Ar = A.reshape(M * G, T, 2)
                    E_l.append(Er); eta_l.append(et); A_l.append(Ar)
                    if record:
                        for kk in range(T):
                            A1 = np.zeros_like(Ar); A1[:, kk] = Ar[:, kk]
                            gmu_innov[kk] += (ar1.grad_mu_np(Er, self.sig, et, A1, self.sigma_ref, pm["N"]) ** 2).sum()
            if self.rl:  # 수정(2026-11-12): 검토 A — Lg 는 RL 변형에서만
                Lg = r["Lg"]
                if Lg is not None and Lg["weight"] > 0:
                    tau = torch.as_tensor(Lg["tau_star"], dtype=mu48.dtype, device=mu48.device)
                    lg_terms.append(Lg["weight"] * (mu48[b, Lg["q_star"]] - tau).abs().sum() / T)
                    rec["lg_n"] += 1
            t = torch.as_tensor(r["cls_target"], dtype=pm["sel"].dtype, device=mu48.device)
            cls_terms.append(-(t * torch.log_softmax(pm["sel"][b], -1)).sum())
            rec["cls_n"] += 1
        terms = {}
        if mu_l:
            terms["rl"] = ar1.loss_rl_torch(torch.cat(mu_l), np.concatenate(E_l), self.sig, np.concatenate(eta_l),
                                            np.concatenate(A_l), sigma_ref=self.sigma_ref, N=pm["N"], rho=self.g["rho"])
        if lg_terms:
            terms["g"] = torch.stack(lg_terms).sum() / (B * accum)
        if pm["L_bc"] is not None:
            terms["bc"] = self.g["lambda_bc"] * pm["L_bc"] / accum
        if cls_terms and self.g["lambda_cls"] > 0:
            terms["cls"] = self.g["lambda_cls"] * torch.stack(cls_terms).sum() / (B * accum)
        rec["loss"] = {k: float(v.detach()) for k, v in terms.items()}
        if record:
            rec["gmu_innov_sq"] = gmu_innov.tolist()
        return terms, rec

    def backward(self, terms, acc=None):
        torch = self.torch
        live = {k: v for k, v in terms.items() if v.requires_grad}
        if not live:
            return
        if acc is None:
            sum(live.values()).backward()
            return
        names = list(live)
        for i, k in enumerate(names):
            gs = torch.autograd.grad(live[k], self.params, retain_graph=i < len(names) - 1, allow_unused=True)
            buf = acc.setdefault(k, [torch.zeros_like(p) for p in self.params])
            for j, gi in enumerate(gs):
                if gi is not None:
                    buf[j] += gi
                    if not self.a.measure_sigma_ref:
                        self.params[j].grad = gi.clone() if self.params[j].grad is None else self.params[j].grad + gi

    def run_step(self, record):
        torch = self.torch
        t0 = time.time()
        batches = [next(self.it) for _ in range(self.accum)]
        n_rl = sum(self.count_rl(bt) for bt in batches)
        N = max(1, n_rl * self.M * self.G)
        for p in self.params:
            p.grad = None
        pend, recs, acc = {}, [], ({} if record else None)
        t_wait, mems = 0.0, []

        def drain(block):
            nonlocal t_wait
            for k in sorted(pend):
                pm = pend[k]
                if not block and not all(fu.done() for fu in pm["futs"]):
                    continue
                tw = time.time()
                res = self.collect(pm)
                t_wait += time.time() - tw
                terms, rec = self.finish_mb(pm, res, record)
                self.backward(terms, acc)
                recs.append(rec)
                del pend[k]

        for k, bt in enumerate(batches):
            torch.cuda.reset_peak_memory_stats()
            pm = self.forward_mb(k, bt, N)
            mems.append(pm["mem_peak_mib"])
            if not pm["futs"]:
                terms = {"bc": self.g["lambda_bc"] * pm["L_bc"] / self.accum} if pm["L_bc"] is not None else {}
                self.backward(terms, acc)
                recs.append(dict(n_rl=0, stage=[0, 0, 0, 0], cls_n=0, lg_n=0, mon=[], loss={k2: float(v.detach()) for k2, v in terms.items()}))
                continue
            pend[k] = pm
            del pm
            drain(False)
        drain(True)
        out = dict(step=self.step, n_rl=n_rl, N=N, t_step=time.time() - t0, t_wait_score=t_wait, mem_mb_peak_mib=mems,
                   mem_peak_after_mib=torch.cuda.max_memory_allocated() / 2 ** 20)
        for key in ("rl", "g", "bc", "cls"):
            out[f"loss_{key}"] = float(sum(r["loss"].get(key, 0.0) for r in recs))
        out["stage_counts"] = np.sum([r["stage"] for r in recs], 0).tolist()
        out["cls_n"] = int(sum(r["cls_n"] for r in recs))
        out["lg_n"] = int(sum(r["lg_n"] for r in recs))
        # 수정(2026-12-02): NAVSIM 레시피 기록 — 차선축 비율, EC 정의 비율, 정책 표본 하위 점수 평균, 커널 출처, ④ 그룹 수, 사람 필터
        nr = [x for r in recs for x in r.get("nr", [])]
        if nr:
            out["axis_lane_frac"] = float(np.mean([x["flane"] for x in nr]))
            out["ec_defined_frac"] = float(np.mean([x["ec_def"] for x in nr]))
            ev = [x["ec_pol"] for x in nr if x["ec_pol"] is not None]
            out["ec_pol_mean"] = float(np.mean(ev)) if ev else None
            out["sub_pol_mean"] = dict(zip(RWN.SUB_KEYS, np.mean([x["sub_pol"] for x in nr], 0).tolist()))
            srcs = [y for x in nr for y in x["src"]]
            out["kernel_src"] = {k: srcs.count(k) for k in sorted(set(srcs))}
            out["stage4_groups"] = int(sum(x["st4"] for x in nr))
            out["no_dir_lane_frac"] = float(np.mean([x["ndl"] for x in nr]))
            out["human_filter_frac"] = dict(zip(("dac", "ttc", "lk", "hc"), np.mean([x["filt"] for x in nr], 0).tolist()))
        self.ec_cache = {t: v for t, v in self.ec_cache.items() if v[0] >= self.step}   # 다음 step 에서 step−1 항목만 남게
        mon = [m for r in recs for m in r["mon"]]
        self.mon.extend(mon)
        if mon:
            out["r_deployed_mean"] = float(np.mean([m[5] for m in mon]))
            out["newcoll_deployed"] = float(np.mean([m[6] for m in mon]))
        if record:
            out["gnorm_term"] = {k: float(torch.sqrt(sum((x.float() ** 2).sum() for x in v))) for k, v in acc.items()}
            out["gmu_innov"] = np.sqrt(np.sum([r.get("gmu_innov_sq", [0] * T) for r in recs], 0)).tolist()
        return out, acc

    def optimizer_step(self, out):
        torch = self.torch
        tot = torch.nn.utils.clip_grad_norm_(self.params, self.g["clip"])
        out["grad_norm"] = float(tot)
        out["clipped"] = bool(float(tot) > self.g["clip"])
        if not math.isfinite(float(tot)):
            raise RuntimeError(f"step {self.step}: 기울기 노름 비유한({tot}) — 원인 조사 필요(건너뛰지 않음)")
        lr = lr_at(self.step, self.g)
        for gr in self.opt.param_groups:
            gr["lr"] = lr
        out["lr"] = lr
        self.opt.step()
        self.n_ema += 1
        d = self.g["ema_decay"] * (1.0 - math.exp(-self.n_ema / self.g["ema_ramp"]))
        with torch.no_grad():
            for e, p in zip(self.ema, self.params):
                e.mul_(d).add_(p.detach().float(), alpha=1 - d)

    def g3(self):
        s = self.step
        lo = 0 if s < self.g["g3_window"] else s - self.g["g3_window"]
        w = [m for m in self.mon if m[0] >= lo]
        if not w:
            return dict(step=s, n=0, halt=False), False
        stop = float(np.mean([m[1] for m in w]))
        prog = float(np.mean([m[2] for m in w]))
        kls = [m[4] for m in w if np.isfinite(m[4])]
        rec = dict(step=s, window_from=lo, n=len(w), stop_rate=stop, progress_mean=prog, speed_mean=float(np.mean([m[3] for m in w])),
                   r_mean=float(np.mean([m[5] for m in w])), newcoll_rate=float(np.mean([m[6] for m in w])),
                   kl_mean=float(np.mean(kls)) if kls else None, kl_n=len(kls))
        halt = False
        b0 = self.gates["b0"]
        if b0 is not None:
            rec["d_stop"] = stop - b0["stop_rate"]
            rec["d_progress"] = prog - b0["progress_mean"]
            if s >= self.g["g3_start"] and (rec["d_stop"] > self.g["g3_stop_pp"] or rec["d_progress"] < -self.g["g3_prog_drop"]):
                halt = True
        rec["halt"] = halt
        return rec, halt

    # ---------------- 실행
    def train(self):
        a, g = self.a, self.g
        steps = a.max_steps if a.max_steps else g["steps"]
        while self.step < steps:
            record = (self.step % g["monitor_interval"] == 0)
            out, _ = self.run_step(record)
            self.mem_peak = max(self.mem_peak, max(out["mem_mb_peak_mib"]))
            self.optimizer_step(out)
            if self.step % g["log_interval"] == 0 or record or a.smoke:
                log_line(self.log, out)
                print(f"[step {self.step}] rl {out['loss_rl']:.4g} g {out['loss_g']:.4g} bc {out['loss_bc']:.4g} cls {out['loss_cls']:.4g} "
                      f"|g| {out['grad_norm']:.3g} n_rl {out['n_rl']} 단계 {out['stage_counts']} r배포 {out.get('r_deployed_mean', float('nan')):.3f} "
                      f"{out['t_step']:.1f}s(보상 대기 {out['t_wait_score']:.1f}s) mem {max(out['mem_mb_peak_mib']):.0f}MiB", flush=True)
            self.step += 1
            if self.step % g["monitor_interval"] == 0:
                rec, halt = self.g3()
                log_line(self.monlog, rec)
                if halt:
                    self.save(); self.final_ema()
                    (self.work / "G3_STOP.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
                    print(f"[G3 중단] {rec}", flush=True)
                    return 3
            if self.step % g["ckpt_interval"] == 0:
                self.save()
        self.save()
        self.final_ema()
        (self.work / "mem_summary.json").write_text(json.dumps(dict(peak_mib=self.mem_peak, steps=self.step), indent=1))
        if not a.smoke and not a.max_steps:
            (self.work / "DONE").write_text(json.dumps(dict(step=self.step, stats=self.stats)))
        return 0

    def measure_sigma(self, K):
        """NAVSIM G2-5 규칙: 갱신 없이 K step, γ = ‖g_RL‖ / ‖g_BC + g_cls‖ 중앙값. [0.5, 2] 면 σ_ref 유지, 아니면 σ_ref² × 2^round(log2(1/γ))."""
        gam = []
        for _ in range(self.a.sigma_warmup):
            out, _ = self.run_step(False)
            for p in self.params:
                p.grad = None
            self.step += 1
        for _ in range(K):
            out, acc = self.run_step(True)
            if out["n_rl"] == 0:
                raise RuntimeError(f"σ_ref 측정 step {self.step} 에 RL 프레임이 없다 — --sigma-warmup 을 늘릴 것")

            def nrm(keys):
                vs = [acc[k] for k in keys if k in acc]
                if not vs:
                    return 0.0
                return math.sqrt(sum(float((sum(v[j] for v in vs).float() ** 2).sum()) for j in range(len(self.params))))
            g_rl, g_bc = nrm(["rl"]), nrm(["bc", "cls"])
            gm = g_rl / g_bc if g_bc > 0 else float("nan")
            gam.append(gm)
            out.update(g_rl=g_rl, g_bccls=g_bc, gamma=gm)
            log_line(self.log, out)
            print(f"[σ_ref 측정 step {self.step}] ‖g_RL‖ {g_rl:.4g} ‖g_BC+cls‖ {g_bc:.4g} γ {gm:.4g}", flush=True)
            self.step += 1
        # 수정(2026-11-12): 검토 A — NaN step(‖g_BC+cls‖=0)을 nanmedian 으로 조용히 빼지 않고 멈춘다
        if not all(math.isfinite(x) for x in gam):
            raise RuntimeError(f"γ 에 유한하지 않은 값 {gam} — ‖g_BC+cls‖=0 인 step 원인 확인 필요")
        med = float(np.median(gam))
        if not math.isfinite(med) or med <= 0:
            raise RuntimeError(f"γ 중앙값 {med} — RL 기울기 0(전 표본 붕괴?) 원인 확인 필요")
        if 0.5 <= med <= 2.0:
            s2, rule = self.sigma_ref ** 2, "keep"
        else:
            e = round(math.log2(1.0 / med))
            s2, rule = self.sigma_ref ** 2 * 2.0 ** e, f"scale 2^{e}"
        res = dict(variant=self.variant, steps=K, warmup=self.a.sigma_warmup, gammas=gam, gamma_median=med, sigma_ref_in=self.sigma_ref,
                   sigma_ref=math.sqrt(s2), rule=rule, kappa=self.kappa, init_ckpt=os.path.abspath(self.a.init_ckpt),
                   note="NAVSIM G2-5 규칙. B2D 의 Full 과 B1 은 RL 항(균등 RLOO)이 같아 γ 도 같다(L_g 는 분자·분모 어디에도 없음)")
        (self.work / "sigma_ref.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print(f"[σ_ref] γ 중앙값 {med:.4g} → σ_ref {res['sigma_ref']:.4g} ({rule})", flush=True)
        return 0

    def gate_dump(self, out_dir, max_frames, max_mb):
        """G1(κ 선택)·B0(배포 궤적 기준)·μ_ref 를 GRPO 롤아웃 경로(같은 샘플러·스트림 문맥, no_grad)로 한 번에 만든다.
        처음 방문한 RL 프레임만 기록, max_frames 개 또는 부분집합의 RL 프레임을 모두 방문하면 끝."""
        torch = self.torch
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        toks, mus, rows = [], [], []
        g0_in = []   # 수정(2026-12-02): G0 민감도(b2d_sensitivity_nr.py) 입력 — 상위 M 모드 μ·차선축·평가 입력
        seen = set()
        nk = len(KAPPAS)
        n_mb = 0
        t0 = time.time()
        while len(toks) < max_frames:
            if n_mb >= max_mb:
                raise SystemExit(f"micro-batch {max_mb} 개 안에 RL 프레임 {max_frames} 개를 모으지 못했다({len(toks)}) — 부분집합·상한 확인")
            bt = next(self.it)
            with torch.no_grad():
                pm = self.forward_mb(n_mb, bt, 1, grad=False, kappas=KAPPAS)
            res = self.collect(pm)
            n_mb += 1
            for f in pm["frames"]:
                if f["tok"] in seen:
                    continue
                seen.add(f["tok"])
                o = res[f["tok"]]
                b = f["b"]
                s = int(np.argmax(pm["sel_np"][b]))
                r = np.asarray(o["r"])
                pol = r[N_MODE:].reshape(nk, self.M, self.G)
                hc = np.asarray(o["subscores"])[:, 7]
                hc_pol = (hc[N_MODE:].reshape(nk, self.M * self.G) < 1).mean(1)      # κ 별 정책 표본 hc 실패율
                hc_mu = float((hc[np.asarray(f["top"])] < 1).mean())                 # 같은 앵커(상위 M 모드, ξ=0) hc 실패율
                rows.append(dict(r_sel=float(r[s]), prog_sel=float(o["progress"][s]), coll_sel=bool(not o["no_new_coll"][s]),
                                 stop=bool(np.linalg.norm(pm["mu_np"][b][s, -1]) < 2.0 and o["S"] > 5.0),
                                 grp_var=(pol.std(-1) > AD.EQ_TOL).tolist(), stage=[AD.stages(pol[i]).tolist() for i in range(nk)],
                                 r48_mean=float(r[:N_MODE].mean()), stationary=bool(o["stationary"]),
                                 hc_pol=hc_pol.tolist(), hc_mu=hc_mu, flane=f["flane"]))
                top = np.asarray(f["top"])
                g0_in.append(dict(tok=f["tok"], mu=pm["mu_np"][b][top].copy(), E=f["E"][top].copy(), gt=f["gt"], boxes=f["boxes"],
                                  attr=f["attr"], segs=f["segs_g0"], ego=self.frame_ego[f["tok"]]))
                toks.append(f["tok"]); mus.append(pm["mu_np"][b].astype(np.float32))
            if n_mb % 50 == 0:
                print(f"[관문 덤프] micro-batch {n_mb}, RL 프레임 {len(toks)}/{max_frames}, {time.time() - t0:.0f}s", flush=True)
        n = len(rows)
        gv = np.array([r["grp_var"] for r in rows])                  # (n, κ, M)
        frac = gv.reshape(n, nk, -1).mean((0, 2))
        st = np.array([r["stage"] for r in rows])                    # (n, κ, M)
        hcp = np.array([r["hc_pol"] for r in rows]).mean(0)
        hcm = float(np.mean([r["hc_mu"] for r in rows]))
        inc = hcp - hcm
        # 수정(2026-12-02): NAVSIM G1 규칙 그대로 — var_frac ≥ 0.25 ∧ comfort_inc ≤ 0.05 인 가장 작은 κ
        cand = [k for i, k in enumerate(KAPPAS) if frac[i] >= G1_MIN_FRAC and inc[i] <= G1_COMFORT_PP]
        g1 = dict(decision="go" if cand else "no-go", kappa=min(cand) if cand else None, kappas=list(KAPPAS), candidates=cand,
                  frac_group_var=frac.tolist(), comfort_fail_pol=hcp.tolist(), comfort_fail_mu=hcm, comfort_inc=inc.tolist(),
                  stage_frac={str(k): [float((st[:, i] == s).mean()) for s in (1, 2, 3, 4)] for i, k in enumerate(KAPPAS)},
                  axis_lane_frac=float(np.mean([r["flane"] for r in rows])),
                  rule=f"var_frac ≥ {G1_MIN_FRAC} ∧ comfort_inc ≤ {G1_COMFORT_PP}, 가장 작은 κ (NAVSIM §9.6 과 같은 규칙)",
                  n_frames=n, n_microbatch=n_mb, scene_select=self.a.scene_select)
        b0 = dict(stop_rate=float(np.mean([r["stop"] for r in rows])), progress_mean=float(np.mean([r["prog_sel"] for r in rows])),
                  r_mean=float(np.mean([r["r_sel"] for r in rows])), newcoll_rate=float(np.mean([r["coll_sel"] for r in rows])),
                  stationary_gt_frac=float(np.mean([r["stationary"] for r in rows])), n_frames=n,
                  init_ckpt=os.path.abspath(self.a.init_ckpt), scene_select=self.a.scene_select)
        tmp = out_dir / "mu_ref.tmp.npz"
        np.savez(tmp, tokens=np.array(toks), mu48=np.stack(mus))
        os.replace(tmp, out_dir / "mu_ref.npz")
        (out_dir / "g1.json").write_text(json.dumps(g1, ensure_ascii=False, indent=1))
        import pickle  # 이 루프가 쓰는 자체 산출물
        with open(out_dir / "g0_inputs.pkl.tmp", "wb") as fp:
            pickle.dump(dict(rows=g0_in, M=self.M, init_ckpt=os.path.abspath(self.a.init_ckpt), scene_select=self.a.scene_select), fp)
        os.replace(out_dir / "g0_inputs.pkl.tmp", out_dir / "g0_inputs.pkl")
        (out_dir / "b0_stats.json").write_text(json.dumps(b0, ensure_ascii=False, indent=1))
        (out_dir / "DONE").write_text(json.dumps(dict(n=n, seconds=time.time() - t0)))
        print(f"[관문] G1 {g1['decision']} κ {g1['kappa']} 분산 비율 {np.round(frac, 3).tolist()} | B0 {b0}", flush=True)
        return 0


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("grpo_config", help="configs/b2d/v2_teacher/grpo/<run>.py (grpo dict 만)")
    ap.add_argument("--model-config", required=True, help="모델 config(MODEL_CFG = stage2/mcmc_sft/sft_mcmc.py)")
    ap.add_argument("--init-ckpt", required=True, help="시작 체크포인트(MCMC SFT 시드 0 EMA)")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--gates-dir", default=None, help="g1.json, sigma_ref.json, b0_stats.json, mu_ref.npz")
    ap.add_argument("--kappa", type=float, default=None)
    ap.add_argument("--sigma-ref", type=float, default=None)
    ap.add_argument("--b0-stats", default=None)
    ap.add_argument("--kernel", default=None, help="G0 커널 json(기본 gates_dir/g0_kernel.json)")
    ap.add_argument("--mu-ref", default=None)
    ap.add_argument("--no-b0", action="store_true")
    ap.add_argument("--no-mu-ref", action="store_true")
    ap.add_argument("--scene-select", default="all")
    ap.add_argument("--score-workers", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-gpu-mib", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-val", nargs=3, default=None, metavar=("ANN", "EGO_INPUT", "SFT_NPZ"),
                    help="스모크 전용: val 분할·가짜 SFT 정답으로 배관만 검사")
    ap.add_argument("--measure-sigma-ref", type=int, default=0)
    ap.add_argument("--sigma-warmup", type=int, default=5)
    ap.add_argument("--gate-dump", default=None, help="G1·B0·μ_ref 덤프 출력 폴더(학습 없음)")
    ap.add_argument("--gate-max-frames", type=int, default=4000)
    ap.add_argument("--gate-max-mb", type=int, default=4000)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="grpo 키=값(스모크 전용)")
    return ap.parse_args()


def load_grpo(path, sets, smoke):
    from mmcv import Config
    c = Config.fromfile(path)
    g = dict(GRPO_DEFAULT)
    unknown = set(c.grpo) - set(g)
    if unknown:
        raise SystemExit(f"알 수 없는 grpo 키 {unknown}")
    g.update(c.grpo)
    for s in sets:
        if not smoke:
            raise SystemExit("--set 은 스모크 전용(본 런 설정은 config 로만)")
        k, v = s.split("=", 1)
        if k not in g:
            raise SystemExit(f"--set 키 {k}")
        g[k] = type(g[k])(v) if not isinstance(g[k], bool) else v in ("1", "true", "True")
    if g["variant"] not in NR_VARIANTS:   # 수정(2026-12-02)
        raise SystemExit(f"variant {g['variant']}")
    rw = g.get("reward_weights")
    if rw is None or set(rw) != set(ADN.AD.REWARD_KEYS):
        raise SystemExit(f"reward_weights {rw} — 키 {ADN.AD.REWARD_KEYS} 필수(NAVSIM safe 가중)")
    g["reward_weights"] = {k: float(v) for k, v in dict(rw).items()}
    return g


def main():
    a = parse()
    check_gpu(a)
    if a.smoke_val and not a.smoke:
        raise SystemExit("--smoke-val 은 --smoke 와만")
    if a.smoke and a.max_steps == 0 and not a.gate_dump and not a.measure_sigma_ref:
        a.max_steps = 2
    if a.smoke and a.max_steps > 20:
        raise SystemExit("스모크는 20 step 이하")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC"):
        raise SystemExit("학습·관문에는 HIPAD_DAF_DETERMINISTIC 를 쓰지 않는다(결정적 커널은 최종 평가 추론 전용)")
    os.chdir(ROOT)
    g = load_grpo(a.grpo_config, a.set, a.smoke)
    gates = resolve_gates(a, g)
    tr = Trainer(a, g, gates)

    def _term(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, _term)
    try:
        if a.gate_dump:
            code = tr.gate_dump(a.gate_dump, a.gate_max_frames, a.gate_max_mb)
        elif a.measure_sigma_ref > 0:
            code = tr.measure_sigma(a.measure_sigma_ref)
        else:
            code = tr.train()
    finally:
        tr.scorer.close()
    sys.exit(code)


if __name__ == "__main__":
    main()

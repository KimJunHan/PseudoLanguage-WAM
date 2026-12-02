# 수정(2026-11-17): NAVSIM 최종 모델(안전 보상 GRPO) + 안전 판정 필터의 프레임당 지연 — 신규 파일(기존 navsim_latency_20261109.py 무수정, 함수만 import).
"""규약은 navsim_latency_20261109.py 와 같다(DataLoader 표본 → 결과 dict, 앞뒤 synchronize, 배치 1, navtest 순서, 예열 제외, 정상/초기화/전체).
다른 점: tools/navsim/safety_scorer/online_filter.py 의 OnlineSafetyFilter 를 모델에 건다.
  eager          : plan_decoder.rescore·select 감싸기(hook 으로 plan_cls_branch 입력 포착 포함) — 필터가 eager GPU 연산으로 돈다.
  graph_post_cw  : 같은 필터를 FastStudent._plan_part 안에 넣어 **CUDA Graph 캡처 안**에서 돈다(첫 프레임·장면 초기화 eager 프레임은 eager 연결).
추가 측정(시간 측정 구간 밖):
  결정 검사 — 측정한 모든 프레임에서 온라인 결정 == 같은 프레임 입력(특징 fp16·원시/rescore logit·궤적)에 오프라인 규칙(common.predict_logits CPU +
             rules.apply, apply_split.py 와 같은 계산)을 적용한 결정.
  필터 단독 — 측정 프레임의 실제 입력으로 core() 만: (가) eager, 매 호출 앞뒤 synchronize, (나) core() 만 따로 캡처한 CUDA Graph replay.
반드시 flock /tmp/claude-500/gpu0_timing.lock 안에서(scripts/navsim/run_latency_safetyfilter_20261117.sh)."""
import argparse
import json
import os
import os.path as osp
import sys
import time

import numpy as np
import torch

_HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, osp.join(osp.dirname(_HERE), "quant"))
sys.path.insert(0, osp.join(osp.dirname(_HERE), "navsim", "safety_scorer"))
import navsim_latency_20261109 as NL  # noqa: E402
import student_common as common  # noqa: E402
import common as SC  # noqa: E402  (safety_scorer/common.py — student_common 과 다른 모듈)
import rules as RU  # noqa: E402
from online_filter import OnlineSafetyFilter  # noqa: E402

assert SC.__file__.endswith("safety_scorer/common.py") and RU.__file__.endswith("safety_scorer/rules.py"), (SC.__file__, RU.__file__)


def summ(a):
    a = np.asarray(a, np.float64)
    return dict(n=len(a), mean_ms=float(a.mean()), p50_ms=float(np.median(a)), p95_ms=float(np.percentile(a, 95)),
                p99_ms=float(np.percentile(a, 99)), min_ms=float(a.min()), max_ms=float(a.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", choices=["eager", "graph_post_cw"], default="eager")
    ap.add_argument("--precision", choices=["mixed", "fp32"], default="mixed")
    ap.add_argument("--heads", required=True); ap.add_argument("--rule-json", required=True)
    ap.add_argument("--warmup", type=int, default=30); ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--limit-scenes", type=int, default=0)
    ap.add_argument("--teacher-json", nargs="*", default=None); ap.add_argument("--periods", default="1,2,4,8")
    ap.add_argument("--require-idle", action="store_true"); ap.add_argument("--max-gpu-gb", type=float, default=20.0)
    a = ap.parse_args()
    if osp.exists(a.out):
        raise FileExistsError(a.out)
    # navsim_latency_20261109.build 가 읽는 인자(양자화 없음)
    a.quant, a.scope, a.exclude_ego_out, a.ego_amax_json, a.calib_windows, a.calib_seed = "none", "bb", False, None, 64, 0
    if a.max_gpu_gb > 0:
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gpu_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory), 0)
    me = os.getpid()
    before = NL.gpu_snapshot()
    foreign0 = [x for x in before["apps"] if int(x.split(",")[0]) != me]
    if a.require_idle and foreign0:
        raise SystemExit(f"[중단] GPU{NL.PHYS} 에 다른 프로세스: {foreign0} (--require-idle)")
    load0 = os.getloadavg()
    cfg, ds, dl, model, _ = NL.build(a)
    if a.warmup + a.n > len(ds):
        raise ValueError("warmup+n > 데이터셋")
    flt = OnlineSafetyFilter(model.module, a.heads, a.rule_json)
    flt.install_eager()
    refs = {}

    sel0 = flt.pdec.select

    def select_mark(*args, **kw):
        out = sel0(*args, **kw)
        refs["eager"] = True
        refs["e"] = dict(feat=flt._last_q, raw=flt.cap["raw"], resc=flt.pdec._vis_modes[1], reg=flt.pdec._vis_modes[0], **flt.last)
        return out
    flt.pdec.select = select_mark
    core0 = flt.core

    def core_keep(q, raw, resc, reg):   # 입력 참조 보관(검사·단독 측정용, 연산 추가 없음)
        flt._last_q = q
        return core0(q, raw, resc, reg)
    flt.core = core_keep
    fs = None
    if a.variant == "eager":
        def run(data):
            return model(return_loss=False, rescale=True, **data)
    else:
        from student_bench_navsim import make_navsim_fast
        from student_equiv import VARIANTS
        fs = make_navsim_fast(model, **VARIANTS[a.variant])
        NL.add_ego_input_buffer(fs, model)
        flt.install_fast(fs)
        part1 = fs._plan_part

        def part_mark(*args, **kw):   # 캡처(및 예열) 때만 Python 이 돈다 → 마지막 호출 = 캡처된 graph 텐서
            out = part1(*args, **kw)
            refs["g"] = dict(feat=flt._last_q, raw=flt.cap["raw"], resc=flt._resc_full, reg=out["plan_modes"][None], **flt.last)
            return out
        fs._plan_part = part_mark
        run = fs
    mon = NL.Monitor(); mon.start()
    steady, resets, first = [], [], []
    rec = {k: [] for k in ("feat", "raw", "resc", "reg", "new", "sel", "risk", "eager")}
    torch.cuda.reset_peak_memory_stats()
    prev = None
    it = iter(dl)
    t_start = time.time()
    with torch.no_grad():
        for i in range(a.warmup + a.n):
            data = next(it)
            sc = data["img_metas"].data[0][0]["scene_token"]
            is_reset = sc != prev
            prev = sc
            refs["eager"] = False
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            run(data)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000
            if fs is not None and fs.last_reset != is_reset:
                raise RuntimeError("장면 경계 판정 불일치")
            if i >= a.warmup:
                (resets if is_reset else steady).append(dt)
                src = refs["e"] if refs["eager"] else refs["g"]
                rec["feat"].append(src["feat"][0].half().cpu().numpy()); rec["raw"].append(src["raw"][0].float().cpu().numpy())
                rec["resc"].append(src["resc"][0].float().cpu().numpy()); rec["reg"].append(src["reg"][0].float().cpu().numpy())
                rec["new"].append(int(src["new"][0])); rec["sel"].append(int(src["sel"][0])); rec["risk"].append(src["risk"][0].cpu().numpy())
                rec["eager"].append(bool(refs["eager"]))
            elif i < 3:
                first.append(dt)
    mon.stop_ev.set(); mon.join()
    # ---- 결정 검사(오프라인 규칙, CPU)
    R = {k: np.asarray(v) for k, v in rec.items()}
    m16 = R["reg"].astype(np.float32)
    d = dict(tokens=np.arange(len(m16)).astype(str), feat=R["feat"], traj=((m16 - SC.NORM_OFFSET) / SC.NORM_SCALE).reshape(len(m16), 16, 16),
             veto=R["resc"] <= -998.0, L=np.linalg.norm(m16[:, :, -1].astype(np.float64), axis=-1),
             resc=R["resc"].astype(np.float64), raw=R["raw"].astype(np.float64), sel=R["resc"].argmax(1))
    ck = torch.load(a.heads, map_location="cpu", weights_only=True)
    hm = SC.SafetyHeads(n_extra=int(ck.get("n_extra", 0))); hm.load_state_dict(ck["state_dict"])
    p = 1 / (1 + np.exp(-SC.predict_logits(hm, d) / np.array([ck["temperatures"][h] for h in SC.HEADS])))
    rj = json.load(open(a.rule_json))
    off_new = RU.apply(rj["rule"], rj["params"], p, d["resc"], d["veto"], d["sel"], d["L"])
    check = dict(n_frames=int(len(off_new)), n_graph_frames=int((~R["eager"]).sum()), n_eager_frames=int(R["eager"].sum()),
                 sel_equal=int((R["sel"] == d["sel"]).sum()), decision_equal=int((R["new"] == off_new).sum()),
                 n_override=int((R["new"] != R["sel"]).sum()), max_abs_risk_diff=float(np.abs(R["risk"] - RU.risk(p)).max()),
                 mismatch_frames=np.nonzero(R["new"] != off_new)[0].tolist()[:20])
    # ---- 필터 단독(측정 프레임의 실제 입력)
    dev = torch.device("cuda")
    X = [(torch.from_numpy(R["feat"][j][None]).to(dev).float(), torch.from_numpy(R["raw"][j][None]).to(dev),
          torch.from_numpy(R["resc"][j][None]).to(dev), torch.from_numpy(R["reg"][j][None]).to(dev)) for j in range(len(m16))]
    t_e, t_g = [], []
    with torch.no_grad():
        for _ in range(20):
            core0(*X[0])
        for x in X:
            torch.cuda.synchronize(); t0 = time.perf_counter()
            core0(*x)
            torch.cuda.synchronize(); t_e.append((time.perf_counter() - t0) * 1000)
        S = [t.clone() for t in X[0]]
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                core0(*S)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = core0(*S)
        g_eq = 0
        for j, x in enumerate(X):
            for sb, xb in zip(S, x):
                sb.copy_(xb)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            g.replay()
            torch.cuda.synchronize(); t_g.append((time.perf_counter() - t0) * 1000)
            g_eq += int(gout[0][0]) == int(R["new"][j])
    res = dict(config=a.config, checkpoint=a.checkpoint, variant=a.variant, precision=a.precision, safety_filter=True,
               heads=osp.abspath(a.heads), rule=rj["rule"], params=rj["params"], filter_in_cuda_graph=(a.variant != "eager"),
               warmup=a.warmup, n=a.n, n_dataset=len(ds), gpu=torch.cuda.get_device_name(0), phys_gpu=NL.PHYS, torch=torch.__version__,
               cudnn_benchmark=torch.backends.cudnn.benchmark,
               frame_ms_steady=common.summarize(steady), frame_ms_reset=common.summarize(resets) if resets else None,
               frame_ms_all=common.summarize(steady + resets), n_steady=len(steady), n_reset=len(resets), first_frames_ms=first,
               decision_check=check, filter_only_eager_ms=summ(t_e), filter_only_graph_replay_ms=summ(t_g), filter_only_graph_decision_equal=g_eq,
               build_timings_s=getattr(fs, "timings", None), peak_allocated_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
               measure_wall_s=time.time() - t_start, gpu_before=before, gpu_during=mon.summary(me), gpu_after=NL.gpu_snapshot(),
               cpu_loadavg_before=load0, cpu_loadavg_after=os.getloadavg(), ncpu=os.cpu_count(), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    res["teacher_period"] = NL.teacher_table(a.teacher_json, [int(x) for x in a.periods.split(",")], res)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False, default=str)
    s_, g_ = res["frame_ms_steady"], res["gpu_during"]
    print(f"[latency+filter] {a.variant} {a.precision}: 정상 median {s_['median_ms']:.2f} p90 {s_['p90_ms']:.2f} | 전체 mean {res['frame_ms_all']['mean_ms']:.2f}"
          f" | 결정 일치 {check['decision_equal']}/{check['n_frames']} (덮어쓰기 {check['n_override']}) | 필터 단독 eager p50 {res['filter_only_eager_ms']['p50_ms']:.3f}"
          f" graph p50 {res['filter_only_graph_replay_ms']['p50_ms']:.3f} | SM {g_['sm_clock_mhz']} | 다른 프로세스 {g_['foreign_pids']}", flush=True)
    for t in res["teacher_period"]:
        print(f"  교사 {t['teacher']} P={t['P']}: 프레임당 평균 ≈ {t['est_frame_ms_mean']:.1f} ms ({t['est_hz_mean']:.2f} Hz)", flush=True)
    if check["decision_equal"] != check["n_frames"] or check["sel_equal"] != check["n_frames"] or g_eq != len(X):
        raise SystemExit("[실패] 온라인 결정이 오프라인 규칙과 다르다")
    print(f"-> {a.out}", flush=True)


if __name__ == "__main__":
    main()

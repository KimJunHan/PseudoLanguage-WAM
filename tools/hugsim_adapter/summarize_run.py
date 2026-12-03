# 수정(2026-12-03): HUGSIM 실행 1 회 시간·메모리 요약(새 파일). 인자: 실행 출력 폴더(…/<tag>/<scene>_<mode>)
import json
import statistics as st
import sys
from pathlib import Path

o = Path(sys.argv[1])
sim = [json.loads(l) for l in open(o / "sim_timing.jsonl")]
cli = [json.loads(l) for l in open(o / "client_timing.jsonl")]


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 1) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 1) if xs else None


out = dict(steps=len(sim))
out["render_env_step_ms"] = dict(median=med([s["env_step_ms"] for s in sim]), mean=mean([s["env_step_ms"] for s in sim]))
out["ad_roundtrip_ms"] = dict(median=med([s["ad_roundtrip_ms"] for s in sim[1:]]), mean=mean([s["ad_roundtrip_ms"] for s in sim[1:]]))
out["control_ms"] = med([s["control_ms"] for s in sim])
c1 = cli[1:]   # step 0 = 적재·graph capture 포함
fresh = [c for c in c1 if c.get("teacher_fresh")]
reuse = [c for c in c1 if c.get("teacher_fresh") is False]
out["client"] = dict(
    student_fwd_ms=dict(median=med([c["student_fwd_ms"] for c in c1]), mean=mean([c["student_fwd_ms"] for c in c1])),
    student_prep_ms=med([c["student_prep_ms"] for c in c1]),
    teacher_fresh_ms=dict(n=len(fresh), median=med([c["teacher_total_ms"] for c in fresh]), mean=mean([c["teacher_total_ms"] for c in fresh])),
    teacher_fresh_parts_ms={k: med([c["teacher"].get(k) for c in fresh]) for k in ("wall", "cpu_prep", "vision", "prefill", "decode_total", "hidden")} if fresh else None,
    teacher_reuse_tick_ms=med([c["teacher_total_ms"] for c in reuse]) if reuse else None,
    client_total_ms=dict(median=med([c["client_total_ms"] for c in c1]), mean=mean([c["client_total_ms"] for c in c1])),
    unpickle_ms=med([c["unpickle_ms"] for c in c1]), obs_bytes=cli[0]["bytes"],
    step0_client_ms=round(cli[0]["client_total_ms"], 0),
    gpu_client_max_reserved_gb=round(max(c["gpu_max_reserved_gb"] for c in cli), 2),
    grammar_ok=all(c["teacher"]["grammar_ok"] for c in fresh) if fresh else None)
out["gpu_sim_max_alloc_gb"] = round(max(s["gpu_max_alloc_gb"] for s in sim), 2)
out["wall_per_step_ms_est"] = round(out["render_env_step_ms"]["mean"] + out["ad_roundtrip_ms"]["mean"] + (out["control_ms"] or 0), 1)
out["speed_m_s"] = dict(min=round(min(s["ego_velo"] for s in sim), 2), max=round(max(s["ego_velo"] for s in sim), 2),
                        last=round(sim[-1]["ego_velo"], 2))
summ = o / "run_summary.json"
if summ.exists():
    r = json.load(open(summ))
    out["end_reason"] = r.get("end_reason")
    out["score"] = {k: r["results"][k] for k in ("nc", "dac", "ttc", "c", "rc", "hdscore")}
json.dump(out, open(o / "timing_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1, ensure_ascii=False))

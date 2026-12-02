# 수정(2026-11-26 15:5x): main 지시 (b) — B2D GPU(2, 그다음 1)에 본 교사 생성 1 칸을 열어 보고 B2D 감속을 재서 유지/철회(새 파일).
"""절차(GPU 마다, GPU2 → GPU1 차례):
  0) 생성 분배기(sched_gen)가 실제로 돌기 시작할 때까지 기다린다(sched.log 에 '조각 ... → GPU3').
  1) 빈 메모리 ≥ 26 + 15 GB 가 아니면 열지 않는다(기록).
  2) 기준 = 직전 30 분 B2D 측정, 칸 열기(b2d_slots.json 에 1) → 적재 10 분 기다림 → 30 분 측정.
  3) 유지 조건(모두): 교사 서버 배치 시간(sec) 평균 증가 ≤ 20 %, 평가기 진행 속도(게임 시각 증가 / 실제 시각 증가, 셰드 평균) 감소 ≤ 20 %,
     측정 중 30 초마다 본 빈 메모리 최솟값 ≥ 15 GB. 아니면 칸을 0 으로 되돌린다(분배기가 그 작업자를 끝내고 조각을 되돌림).
  유지 중에도 30 초마다 빈 메모리 < 15 GB 이면 즉시 0 으로(기록).
측정 원천: evaluation/<fold>/b2d220/logs/n16/teacher_server_<YYYYmmdd_HHMMSS>.jsonl(kind=batch, t = 서버 시작 뒤 초, sec = 배치 시간),
  *.eval.log 의 'Wallclock = … System time = … Game time = …' 줄. 폴드 → GPU 는 교사 서버 프로세스의 CUDA_VISIBLE_DEVICES 로 정한다.
결과: <log_dir>/b2d_probe.json, 진행은 <log_dir>/b2d_probe.log.
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EVAL = {"A": ROOT / "evaluation/b2d_grpo_full_s0_b2d220_foldA/b2d220/logs/n16",
        "B": ROOT / "evaluation/b2d_grpo_full_s0_b2d220_foldB/b2d220/logs/n16"}
WL = re.compile(r"Wallclock = (\S+ \S+) -- System time = ([\d.]+) -- Game time = ([\d.]+)")


def free_gb(g):
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits", "-i", str(g)],
                       capture_output=True, text=True, check=True).stdout.split(",")
    return (int(o[1]) - int(o[0])) / 1024


def fold_gpus():
    m = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
            if not any(b"laq_teacher_server_b2d" in c for c in cmd):
                continue
            fold = cmd[cmd.index(b"--fold") + 1].decode()
            env = dict(x.split(b"=", 1) for x in open(f"/proc/{pid}/environ", "rb").read().split(b"\0") if b"=" in x)
            m[fold] = int(env[b"CUDA_VISIBLE_DEVICES"].decode().split(",")[0])
        except (OSError, ValueError, KeyError, IndexError):
            continue
    return m


def measure(fold, t0, t1):
    """[t0, t1] (epoch 초) 의 교사 배치 평균 sec, 평가기 셰드별 게임/실제 속도 평균."""
    d = EVAL[fold]
    js = sorted(glob.glob(str(d / "teacher_server_*.jsonl")), key=os.path.getmtime)
    js = [j for j in js if not j.endswith("client_fatal.jsonl")]
    secs = []
    if js:
        f = js[-1]
        st = dt.datetime.strptime(re.search(r"teacher_server_(\d{8}_\d{6})", f).group(1), "%Y%m%d_%H%M%S").timestamp()
        for l in open(f):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            if r.get("kind") == "batch" and t0 <= st + r["t"] <= t1:
                secs.append(r["sec"])
    rates = []
    for f in glob.glob(str(d / "*.eval.log")):
        if os.path.getmtime(f) < t0:
            continue
        pts = []
        for l in open(f, errors="ignore"):
            m = WL.search(l)
            if m:
                w = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").timestamp()
                if t0 <= w <= t1:
                    pts.append((float(m.group(2)), float(m.group(3))))
        # 경로가 바뀌면 System time 이 다시 0 부터 — 단조 구간마다 합
        ds = dg = 0.0
        for (s0, g0), (s1, g1) in zip(pts, pts[1:]):
            if s1 >= s0 and g1 >= g0:
                ds += s1 - s0; dg += g1 - g0
        if ds > 60:
            rates.append(dg / ds)
    return dict(n_batches=len(secs), batch_sec_mean=(sum(secs) / len(secs)) if secs else None,
                n_shards=len(rates), eval_rate_mean=(sum(rates) / len(rates)) if rates else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", required=True)
    ap.add_argument("--gpus", default="2,1")
    ap.add_argument("--need_gb", type=float, default=26)
    ap.add_argument("--keep_gb", type=float, default=15)
    ap.add_argument("--window_min", type=float, default=30)
    ap.add_argument("--load_min", type=float, default=10)
    ap.add_argument("--max_slow", type=float, default=0.20)
    a = ap.parse_args()
    # --log_dir 에 '*' 가 있으면(드라이버가 판정 뒤 정하는 sched_<RUN>) sched.log 가 생길 때까지 기다려 정한다
    while "*" in a.log_dir:
        hits = sorted(glob.glob(str(ROOT / a.log_dir / "sched.log")))
        if len(hits) > 1:
            raise SystemExit(f"분배기 로그 후보가 여럿: {hits}")
        if hits:
            a.log_dir = str(Path(hits[0]).parent)
        else:
            time.sleep(300)
    ld = ROOT / a.log_dir; ld.mkdir(parents=True, exist_ok=True)
    LOG = open(ld / "b2d_probe.log", "a")

    def log(s):
        LOG.write(f"[{time.strftime('%m-%d %H:%M:%S')}] {s}\n"); LOG.flush()

    slots = {}

    def set_slots():
        json.dump({str(k): v for k, v in slots.items()}, open(ld / "b2d_slots.json.tmp", "w")); os.replace(ld / "b2d_slots.json.tmp", ld / "b2d_slots.json")
    log("시작 — 분배기 기동 대기")
    while not ((ld / "sched.log").exists() and "→ GPU3" in open(ld / "sched.log").read()):
        time.sleep(120)
    res = []
    fg = fold_gpus(); log(f"폴드→GPU {fg}")
    gpu_fold = {g: f for f, g in fg.items()}
    for g in map(int, a.gpus.split(",")):
        rec = dict(gpu=g, fold=gpu_fold.get(g))
        if rec["fold"] is None:
            rec.update(decision="열지 않음", reason="이 GPU 에 B2D 교사 서버 없음(측정 기준 없음)"); res.append(rec); log(rec); continue
        fr = free_gb(g)
        if fr < a.need_gb + a.keep_gb:
            rec.update(decision="열지 않음", reason=f"빈 메모리 {fr:.1f} < {a.need_gb}+{a.keep_gb} GB"); res.append(rec); log(rec); continue
        now = time.time(); W = a.window_min * 60
        rec["before"] = measure(rec["fold"], now - W, now); rec["before_window"] = [now - W, now]
        slots[g] = 1; set_slots(); log(f"GPU{g} 칸 1 열기, 기준 {rec['before']}")
        time.sleep(a.load_min * 60)
        t0 = time.time(); mins = []
        while time.time() - t0 < W:
            mins.append(free_gb(g))
            if mins[-1] < a.keep_gb:
                break
            time.sleep(30)
        t1 = time.time(); rec["after"] = measure(rec["fold"], t0, t1); rec["after_window"] = [t0, t1]; rec["min_free_gb"] = min(mins)
        b, c = rec["before"], rec["after"]
        ok, why = True, []
        if rec["min_free_gb"] < a.keep_gb:
            ok = False; why.append(f"빈 메모리 최소 {rec['min_free_gb']:.1f} < {a.keep_gb}")
        if b["batch_sec_mean"] and c["batch_sec_mean"]:
            rec["batch_slowdown"] = c["batch_sec_mean"] / b["batch_sec_mean"] - 1
            if rec["batch_slowdown"] > a.max_slow:
                ok = False; why.append(f"교사 배치 +{rec['batch_slowdown']:.1%}")
        else:
            ok = False; why.append("교사 배치 측정 없음")
        if b["eval_rate_mean"] and c["eval_rate_mean"]:
            rec["eval_slowdown"] = 1 - c["eval_rate_mean"] / b["eval_rate_mean"]
            if rec["eval_slowdown"] > a.max_slow:
                ok = False; why.append(f"평가기 속도 −{rec['eval_slowdown']:.1%}")
        else:
            ok = False; why.append("평가기 측정 없음")
        rec["decision"] = "유지" if ok else "철회"; rec["reason"] = "; ".join(why) or "조건 모두 통과"
        if not ok:
            slots[g] = 0; set_slots()
        res.append(rec); log(rec)
        json.dump(res, open(ld / "b2d_probe.json", "w"), indent=1)
    json.dump(res, open(ld / "b2d_probe.json", "w"), indent=1)
    log("측정 끝 — 유지된 칸 감시(빈 메모리 < 15 GB 면 즉시 0)")
    while any(v > 0 for v in slots.values()) and not (ld / "STOP").exists():
        if "모든 조각 끝" in open(ld / "sched.log").read():
            break
        for g, v in list(slots.items()):
            if v > 0 and free_gb(g) < a.keep_gb:
                slots[g] = 0; set_slots(); log(f"GPU{g} 빈 메모리 < {a.keep_gb} GB — 칸 0")
        time.sleep(30)


if __name__ == "__main__":
    main()

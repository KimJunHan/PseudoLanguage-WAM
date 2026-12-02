# 수정(2026-11-26): 사용자 지시 "VRAM 최대 사용·단축" — 본 교사 생성 작업 분배기(새 파일). 생성 자체는 gen_wm_cache.py.
"""교사 A·B 의 생성 행을 고정 조각(--n_shards, 행 색인 i::n — 조각 내용은 작업자·GPU 와 무관하게 같다)으로 나누고,
GPU 별 작업자 칸에 남은 조각을 차례로 띄운다. 조각 완료 = <run>/gen/shard_<i>.jsonl.cost.json. 재시작하면 끝난 조각은 건너뛰고 덜 된 조각은 이어 쓴다.
GPU 규칙:
  GPU3 : 항상 --slots3 칸.
  GPU0 : DN 관문·PCG v2 시험판 run.log 가 끝 표시를 남기고(또는 그 프로세스가 없고) 빈 메모리 ≥ 칸당 필요 + 30 GB 일 때만 칸을 늘린다(--slots0 까지).
  GPU1·2 : --b2d_slots > 0 일 때만, 빈 메모리 ≥ 칸당 필요 + 15 GB 일 때만(기본 0 — B2D 220 폐쇄 루프 보호).
DEVICE_LOST: B2D 로그(FOLDLOGS)에 새 VK_ERROR_DEVICE_LOST 가 생기면 GPU0·1·2 작업자를 모두 끝내고 그 GPU 들을 더 쓰지 않는다(GPU3 은 계속).
STOP 파일(<log_dir>/STOP)이 있으면 모두 끝낸다.
수정(11-26 15:5x, main 지시 b): <log_dir>/b2d_slots.json({"1": n, "2": n})이 있으면 매 순환 GPU1·2 칸 수를 그 값으로 바꾼다(b2d_slot_probe.py 가 씀).
  칸 수가 줄면 그 GPU 의 가장 늦게 띄운 작업자부터 끝내고(분배기가 끈 것 → 실패 아님) 그 조각은 남은 조각으로 돌린다.
"""
import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FOLDLOGS = ["results/b2d_closedloop_220_20261124/foldA_resume_20261126.log", "results/b2d_closedloop_220_20261124/foldB.log",
            "evaluation/b2d_grpo_full_s0_b2d220_foldA", "evaluation/b2d_grpo_full_s0_b2d220_foldB"]
GPU0_BUSY_PROCS = ["run_pilot_v2.sh", "dn_gate"]   # DN 관문·PCG v2 시험판이 끝난 뒤에만 GPU0 (map_diff 관문은 30 GB 여유로 공존)


def devlost():
    n = 0
    for p in FOLDLOGS:
        pp = ROOT / p
        files = [pp] if pp.is_file() else [Path(f) for f in glob.glob(str(pp / "**/*.log"), recursive=True)]
        for f in files:
            try:
                n += open(f, errors="ignore").read().count("VK_ERROR_DEVICE_LOST")
            except OSError:
                pass
    return n


def free_mib(g):
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits", "-i", str(g)],
                         capture_output=True, text=True, check=True).stdout.split(",")
    return int(out[1]) - int(out[0])


def gpu0_others_running():
    ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    return any(k in ps for k in GPU0_BUSY_PROCS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs=2, required=True, help="교사 A, B 실행 폴더")
    ap.add_argument("--rows", nargs=2, required=True, help="gen_A.jsonl, gen_B.jsonl")
    ap.add_argument("--fmt", choices=["v1", "v2"], required=True)
    ap.add_argument("--n_shards", type=int, default=64)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--max_new_tokens", type=int, required=True)
    ap.add_argument("--slots3", type=int, default=3)
    ap.add_argument("--slots0", type=int, default=3)
    ap.add_argument("--b2d_slots", type=int, default=0)
    ap.add_argument("--need_gb", type=float, default=16.0, help="작업자 1 칸 최대 메모리(벤치 실측으로 정함)")
    ap.add_argument("--log_dir", required=True)
    a = ap.parse_args()
    log_dir = ROOT / a.log_dir; log_dir.mkdir(parents=True, exist_ok=True)
    LOG = open(log_dir / "sched.log", "a")

    def log(s):
        LOG.write(f"[{time.strftime('%m-%d %H:%M:%S')}] {s}\n"); LOG.flush()
    jobs = [(T, i) for T in (0, 1) for i in range(a.n_shards)]
    done = lambda j: (ROOT / a.runs[j[0]] / "gen" / f"shard_{j[1]}.jsonl.cost.json").exists()  # noqa: E731
    running = {}   # pid -> (job, gpu, Popen)
    killed = set()   # 검토 2: 분배기가 일부러 끝낸 작업자 — 실패가 아니라 남은 조각으로 돌린다
    started = {}     # pid -> 띄운 시각(적재 중 칸의 메모리를 예약분으로 셈)
    dl0 = devlost(); banned = set()
    env0 = dict(os.environ, PYTHONPATH=".", TOKENIZERS_PARALLELISM="false", CUDA_DEVICE_ORDER="PCI_BUS_ID")
    log(f"시작: 조각 {len(jobs)}, 끝난 조각 {sum(map(done, jobs))}, DEVICE_LOST 기준 {dl0}")
    while True:
        if (log_dir / "STOP").exists():
            for pid, (j, g, p) in running.items():
                p.send_signal(signal.SIGTERM)
            for pid, (j, g, p) in running.items():
                p.wait()
            log("STOP 파일 — 끝냄"); sys.exit(3)
        n = devlost()
        if n > dl0:
            for pid, (j, g, p) in list(running.items()):
                if g != 3:
                    p.send_signal(signal.SIGTERM); killed.add(pid); log(f"DEVICE_LOST({dl0}→{n}) — GPU{g} 작업자 {j} 중지")
            banned |= {0, 1, 2}; dl0 = n
        for pid, (j, g, p) in list(running.items()):
            if pid in killed and p.poll() is None:
                continue
            rc = p.poll()
            if rc is not None:
                del running[pid]; started.pop(pid, None)
                if pid in killed:
                    log(f"조각 {j} GPU{g} 중지됨(DEVICE_LOST) — 남은 조각으로 되돌림(이어 씀)"); continue
                if rc != 0 and not done(j):
                    log(f"조각 {j} GPU{g} 실패 rc={rc} — 로그 확인, 분배기 멈춤(다시 띄우면 이어 씀)")
                    for _, (_, _, q) in running.items():
                        q.send_signal(signal.SIGTERM)
                    for _, (_, _, q) in running.items():
                        q.wait()
                    sys.exit(1)
                log(f"조각 {j} GPU{g} 끝")
        dyn = {}
        try:
            dyn = {int(k): int(v) for k, v in json.load(open(log_dir / "b2d_slots.json")).items()}
        except FileNotFoundError:
            pass
        except (json.JSONDecodeError, ValueError):
            log("b2d_slots.json 읽기 실패 — 이번 순환은 이전 값")
        for g in (1, 2):
            cap_g = dyn.get(g, a.b2d_slots)
            mine = sorted([(started.get(pid, 0), pid) for pid, r in running.items() if r[1] == g and pid not in killed])
            while len(mine) > cap_g:
                _, pid = mine.pop()
                running[pid][2].send_signal(signal.SIGTERM); killed.add(pid); log(f"GPU{g} 칸 {cap_g} 로 줄임 — 작업자 {running[pid][0]} 중지")
        pend = [j for j in jobs if not done(j) and all(j != r[0] for r in running.values())]
        if not pend and not running:
            log("모든 조각 끝"); break
        for g in (3, 0, 1, 2):
            if g in banned or not pend:
                continue
            cap = {3: a.slots3, 0: a.slots0, 1: dyn.get(1, a.b2d_slots), 2: dyn.get(2, a.b2d_slots)}[g]
            head = {3: 4, 0: 30, 1: 15, 2: 15}[g]
            if g == 0 and gpu0_others_running():
                continue
            def avail(g=g):   # 검토 2: 띄운 지 10 분이 안 된 칸은 아직 최대 메모리에 못 닿았다고 보고 need 만큼 예약
                young = sum(1 for pid, r in running.items() if r[1] == g and time.time() - started.get(pid, 0) < 600)
                return free_mib(g) / 1024 - young * a.need_gb
            while pend and sum(1 for r in running.values() if r[1] == g) < cap and avail() >= a.need_gb + head:
                j = pend.pop(0); T, i = j
                run = ROOT / a.runs[T]; (run / "gen").mkdir(parents=True, exist_ok=True)
                cmd = [sys.executable, "tools/teacher_world_model/wm_full/gen_wm_cache.py", "--run", str(run), "--rows", a.rows[T],
                       "--out", str(run / "gen" / f"shard_{i}.jsonl"), "--shard", f"{i}/{a.n_shards}", "--batch", str(a.batch),
                       "--max_new_tokens", str(a.max_new_tokens), "--stage_dir", str(run / "stage"), "--fmt", a.fmt]
                p = subprocess.Popen(cmd, cwd=ROOT, env=dict(env0, CUDA_VISIBLE_DEVICES=str(g)),
                                     stdout=open(run / "gen" / f"shard_{i}.log", "a"), stderr=subprocess.STDOUT)
                running[p.pid] = (j, g, p); started[p.pid] = time.time(); log(f"조각 {j} → GPU{g} (빈 메모리 {free_mib(g)} MiB)")
        time.sleep(60)


if __name__ == "__main__":
    main()

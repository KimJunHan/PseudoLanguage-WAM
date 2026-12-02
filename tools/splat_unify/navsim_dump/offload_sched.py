# 신규(2026-12-02): NAVSIM splat 재덤프 분산(코디네이터 승인 12-02 21:4x "no idle GPU") — 원 실행기(run.1202_180438.sh)는 무수정.
"""원 실행기의 남은 작업(held2 6·navtest 3·navhard 3)과 진행 중인 tune 6 조각의 '아직 시작 안 한 덩어리'를 GPU0·2·3 에 나눠 돌린다(GPU1 절대 금지).
중복 없음:
  - 원 실행기의 제어 bash 는 이 스케줄러 기동 전에 멈춘다(자식 tune 6 조각은 setsid 라 그대로 돈다). 이후 남은 작업을 시작하는 것은 이 스케줄러뿐.
  - tune 조각 J 의 덩어리 c 는 J 의 현재 덩어리 cur(자기 chunk_c_ann.pkl 가 있는 최대 c)보다 MARGIN 이상 앞일 때만 가져간다(뒤에서부터).
    결과는 offload/J_cXXXX 에 만들고, 끝나면 J/chunk_c.npz(임시 이름 → os.replace) 다음 J/chunk_c.done 순서로 넣는다.
    원 덤프 도구는 덩어리마다 시작 때 chunk_c.done 을 보고 건너뛴다(dump_eval_features_agent_splatp.py 242 행) → 같은 덩어리를 두 번 계산하지 않는다.
    만약 J 가 먼저 c 를 시작했으면(자기 ann 생김) 넣지 않고, J 가 끝낸 덩어리와 비트 대조만 한다(대조 실패 = 멈춤).
  - held2 조각은 덩어리 단위로 나눠 같은 방식으로 J 폴더에 넣고, 덩어리가 다 차면 원 명령을 그 폴더에 그대로 실행 → 모든 덩어리를 건너뛰고 병합·manifest·DONE.
  - navtest·navhard 는 원 명령 그대로(분할 없음, 기준 pred 비트 단언 포함).
비트 동일: 덩어리 단독 실행(--start S+c·2500 --count n_c --chunk 2500)은 원 조각의 덩어리 c 와 같은 창·같은 순서·같은 base_idx 다.
  기동 전 겹침 검사(overlap/, 창 2490–2509 를 GPU0·GPU2 에서) 로 확인하고, 실행 중에도 겹친 덩어리는 전부 비트 대조한다.
GPU: 후보 2·0·3, 여유 ≥ NEED_GB, 우리 프로세스 수 상한, GPU0 은 CarlaUE4 가 GPU0 에 없을 때만. 실패 = 전부 멈춤(재시도·건너뛰기 없음). STOP 파일 = 멈춤.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

R = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
W = f"{R}/results/splat_unify_20261202/navsim_dump"
O = f"{W}/offload"
LOG = f"{O}/sched.log"
CFG = "configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py"
EV = "evaluation/grpo_navsim_safe_20261116"
CH = "results/navsim_epdms90_20261123/chains_ext.npz"
CH2 = "results/navsim_teacher_rerank_20261202/chains_held2.npz"
T = "tools/splat_unify/navsim_dump"
CHUNK = 2500
MARGIN = 2
NEED_GB = 20
CAP = {2: 8, 0: 6, 3: 10}   # GPU3 상한은 원 tune 6 조각 포함
GPUS = (2, 0, 3)
LAUNCH_GAP = 60
NTUNE, NH2 = 36205, 27834
HT, HH = NTUNE // 2, NH2 // 2


def ck(s):
    return f"results/grpo_navsim_safe_20261116/runs/full_s{s}/final_ema.pth"


def log(msg):
    line = f"[{time.strftime('%F %T')}] [splat 재덤프 분산] {msg}"
    print(line, flush=True)
    open(LOG, "a").write(line + "\n")


def chain_cmd(chains, out, start, count):
    return ["python", f"{T}/dump_chain_windows_agent_splatp.py", CFG, None, "--chains", chains, "--out", out,
            "--start", str(start), "--count", str(count), "--workers", "3", "--max-gpu-gb", "3"]


def shard_specs():
    """원 실행기와 같은 조각 정의: name → (seed, chains, start, count)."""
    S = {}
    for s in (0, 1, 2):
        S[f"tune_s{s}_a"] = (s, CH, 0, HT); S[f"tune_s{s}_b"] = (s, CH, HT, NTUNE - HT)
        S[f"held2_s{s}_a"] = (s, CH2, 0, HH); S[f"held2_s{s}_b"] = (s, CH2, HH, NH2 - HH)
    return S


def nch(count):
    return (count + CHUNK - 1) // CHUNK


def tune_pids():
    """원 실행기 로그의 tune 조각 PGID(= setsid 한 bash -c 의 pid)."""
    P = {}
    for ln in open(f"{W}/run.log"):
        if "시작(PGID" in ln:
            name = ln.split("] ")[-1].split(" 시작")[0]
            P[name] = int(ln.split("PGID ")[1].split(",")[0])
    return P


def alive_group(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def gpu_state():
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    free = {int(a): int(b) / 1024 for a, b in (l.split(",") for l in q.strip().splitlines())}
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,process_name", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout
    uu = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout
    u2i = {b.strip(): int(a) for a, b in (l.split(",") for l in uu.strip().splitlines())}
    carla = {u2i.get(l.split(",")[0].strip()) for l in apps.strip().splitlines() if "Carla" in l}
    return free, carla


def env_for(g):
    e = dict(os.environ)
    for k in ("HIPAD_ALLOW_GPU0", "EPDMS92_ALLOW_GPU2", "HEADROOM_ALLOW_GPU"):
        e.pop(k, None)
    e.update(HIPAD_DAF_DETERMINISTIC="1", CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(g), PYTHONPATH=".", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    if g == 0:
        e["HIPAD_ALLOW_GPU0"] = "1"
    elif g == 2:
        e["EPDMS92_ALLOW_GPU2"] = "1"
    elif g == 3:
        e["HEADROOM_ALLOW_GPU"] = "3"
    else:
        raise RuntimeError("GPU1 금지")
    return e


def npz_equal(a, b):
    x, y = np.load(a), np.load(b)
    if sorted(x.files) != sorted(y.files):
        return False, "키 다름"
    for k in x.files:
        if x[k].shape != y[k].shape or not np.array_equal(x[k], y[k]):
            return False, k
    return True, ""


class Sched:
    def __init__(self):
        self.specs = shard_specs()
        self.tpid = tune_pids()
        assert sorted(self.tpid) == sorted(n for n in self.specs if n.startswith("tune")), self.tpid
        self.running = {}   # pid → dict(unit, gpu, popen)
        self.placed_check = []   # (J, c, offload npz) — J 가 먼저 시작해서 넣지 못한 덩어리: J 끝나면 비트 대조
        self.last_launch = 0.0
        self.claimed = set()
        self.final_started = set()

    # ---------- 작업 단위
    def unit_out(self, J, c):
        return f"{O}/{J}_c{c:04d}"

    def shard_cur(self, J):
        d = f"{W}/{J}"
        own = [c for c in range(nch(self.specs[J][3])) if os.path.exists(f"{d}/chunk_{c:04d}_ann.pkl")]
        return max(own) if own else -1

    def pending_units(self):
        U = []
        for s in (0, 1, 2):   # 1) navtest·navhard (긴 단일 작업)
            for sp in ("navtest", "navhard"):
                n = f"{sp}_s{s}"
                if not os.path.exists(f"{W}/{n}/DONE") and ("E", n) not in self.claimed:
                    U.append(("E", n))
        for J in sorted(n for n in self.specs if n.startswith("tune")):   # 2) tune 덩어리(뒤에서부터)
            if os.path.exists(f"{W}/{J}/DONE"):
                continue
            cur = self.shard_cur(J)
            for c in range(nch(self.specs[J][3]) - 1, cur + MARGIN - 1, -1):
                if not os.path.exists(f"{W}/{J}/chunk_{c:04d}.done") and ("C", J, c) not in self.claimed:
                    U.append(("C", J, c))
        for J in sorted(n for n in self.specs if n.startswith("held2")):   # 3) held2 덩어리
            if os.path.exists(f"{W}/{J}/DONE"):
                continue
            for c in range(nch(self.specs[J][3])):
                if not os.path.exists(f"{W}/{J}/chunk_{c:04d}.done") and ("C", J, c) not in self.claimed:
                    U.append(("C", J, c))
            if all(os.path.exists(f"{W}/{J}/chunk_{c:04d}.done") for c in range(nch(self.specs[J][3]))) and ("F", J) not in self.claimed:
                U.insert(0, ("F", J))   # 병합은 짧다 — 먼저
        return U

    def cmd_of(self, u):
        if u[0] == "E":
            n = u[1]; sp, s = n.split("_s"); s = int(s)
            if sp == "navtest":
                return ["python", f"{T}/dump_eval_split_agent_splatp.py", CFG, ck(s), "--ref-pred", f"{EV}/full_s{s}/navsim_pred.pkl",
                        "--out", f"{W}/{n}", "--workers", "3"], f"{W}/{n}.log"
            return ["python", f"{T}/dump_eval_split_agent_splatp.py", f"{EV}/full_s{s}_navhard/navhard_test_cfg.py", ck(s),
                    "--ref-pred", f"{EV}/full_s{s}_navhard/navsim_pred.pkl", "--out", f"{W}/{n}", "--workers", "3"], f"{W}/{n}.log"
        if u[0] == "C":
            _, J, c = u
            s, chains, S0, N = self.specs[J]
            cmd = chain_cmd(chains, self.unit_out(J, c), S0 + c * CHUNK, min(CHUNK, N - c * CHUNK)); cmd[3] = ck(s)
            return cmd + ["--chunk", str(CHUNK)], f"{self.unit_out(J, c)}.log"
        _, J = u   # F: 원 명령 그대로(모든 덩어리 done → 병합만)
        s, chains, S0, N = self.specs[J]
        cmd = chain_cmd(chains, f"{W}/{J}", S0, N); cmd[3] = ck(s)
        return cmd, f"{W}/{J}.log"

    # ---------- 넣기·대조
    def place(self, J, c):
        src = f"{self.unit_out(J, c)}/chunk_0000.npz"
        man = json.load(open(f"{self.unit_out(J, c)}/manifest.json"))
        sel = man["selection"]; s, chains, S0, N = self.specs[J]
        assert sel["start"] == S0 + c * CHUNK and sel["count"] == min(CHUNK, N - c * CHUNK) and os.path.abspath(sel["chains"]) == os.path.abspath(f"{R}/{chains}")
        dst = f"{W}/{J}"
        os.makedirs(dst, exist_ok=True)
        if os.path.exists(f"{dst}/chunk_{c:04d}.done") or os.path.exists(f"{dst}/chunk_{c:04d}_ann.pkl"):
            log(f"{J} 덩어리 {c}: 원 조각이 먼저 시작/끝냄 → 넣지 않고 비트 대조 대기(중복 계산 1 덩어리)")
            self.placed_check.append((J, c, src)); return
        shutil.copyfile(src, f"{dst}/chunk_{c:04d}.offload_tmp.npz")
        os.replace(f"{dst}/chunk_{c:04d}.offload_tmp.npz", f"{dst}/chunk_{c:04d}.npz")
        open(f"{dst}/chunk_{c:04d}.done", "w").write(time.strftime("%F %T") + " offload\n")
        log(f"{J} 덩어리 {c} 넣음(분산 결과)")

    def check_overlaps(self):
        keep = []
        for J, c, src in self.placed_check:
            if os.path.exists(f"{W}/{J}/chunk_{c:04d}.done"):
                ok, k = npz_equal(src, f"{W}/{J}/chunk_{c:04d}.npz")
                if not ok:
                    raise RuntimeError(f"{J} 덩어리 {c}: 분산 결과와 원 조각 결과가 비트 단위로 다름(키 {k})")
                log(f"{J} 덩어리 {c}: 원 조각 결과와 비트 동일")
            else:
                keep.append((J, c, src))
        self.placed_check = keep

    # ---------- 실행
    def count_on(self, g):
        n = sum(1 for r in self.running.values() if r["gpu"] == g)
        if g == 3:
            n += sum(1 for J, p in self.tpid.items() if alive_group(p))
        return n

    def pick_gpu(self):
        free, carla = gpu_state()
        for g in GPUS:
            if g == 1:
                continue
            if g == 0 and 0 in carla:
                continue
            if free.get(g, 0) >= NEED_GB and self.count_on(g) < CAP[g]:
                return g, free[g]
        return None, None

    def launch(self, u, g, f):
        cmd, lf = self.cmd_of(u)
        if u[0] == "C":
            os.makedirs(self.unit_out(u[1], u[2]), exist_ok=True)
        p = subprocess.Popen(cmd, cwd=R, env=env_for(g), stdout=open(lf, "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        self.running[p.pid] = dict(unit=u, gpu=g, popen=p)
        self.claimed.add(u)
        self.last_launch = time.time()
        log(f"{u} 시작 GPU{g}(여유 {f:.0f} GB, PID {p.pid})")

    def reap(self):
        for pid in list(self.running):
            r = self.running[pid]; rc = r["popen"].poll()
            if rc is None:
                continue
            u = r["unit"]; del self.running[pid]
            if u[0] == "C":
                if rc != 0 or not os.path.exists(f"{self.unit_out(u[1], u[2])}/DONE"):
                    raise RuntimeError(f"{u} 실패 rc={rc}")
                self.place(u[1], u[2])
            else:
                n = u[1]
                if rc != 0 or not os.path.exists(f"{W}/{n}/DONE"):
                    raise RuntimeError(f"{u} 실패 rc={rc}")
                log(f"{u} 끝")
        for J, p in self.tpid.items():
            if not alive_group(p) and not os.path.exists(f"{W}/{J}/DONE") and J not in self.final_started:
                raise RuntimeError(f"원 tune 조각 {J}(PGID {p}) 가 DONE 없이 끝남")

    def kill_all(self):
        for pid in self.running:
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def all_done(self):
        names = list(self.specs) + [f"{sp}_s{s}" for s in (0, 1, 2) for sp in ("navtest", "navhard")]
        return all(os.path.exists(f"{W}/{n}/DONE") for n in names) and not self.running and not self.placed_check

    def loop(self):
        log(f"=== 시작: tune PGID {self.tpid}, GPU 후보 {GPUS}, 상한 {CAP}, 여유 ≥ {NEED_GB} GB, 여유 덩어리 {MARGIN} ===")
        while True:
            if os.path.exists(f"{O}/STOP"):
                log("STOP → 중지"); self.kill_all(); sys.exit(3)
            try:
                self.reap(); self.check_overlaps()
            except Exception as e:
                log(f"실패 → 전부 멈춤: {e}"); self.kill_all(); open(LOG, "a").write("FAILED\n"); sys.exit(1)
            if self.all_done():
                log("=== 전부 끝 ==="); open(LOG, "a").write("ALL_DONE\n"); return
            if time.time() - self.last_launch >= LAUNCH_GAP:
                U = self.pending_units()
                if U:
                    g, f = self.pick_gpu()
                    if g is not None:
                        self.launch(U[0], g, f)
                        continue
            time.sleep(30)


if __name__ == "__main__":
    os.makedirs(O, exist_ok=True)
    Sched().loop()

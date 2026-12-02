# 수정(2026-12-01 19시): 사용자 결정 "마감 12-04 — B2D 정지 수정 관문 축소, 판정 실행을 r1 한 번으로" — 새 파일(b2d_agent_fix_twolane_20261201.py 사본).
#   원본·실행 사본(…run_1201_1150.py, pid 1027701)은 고치지 않는다. 사후 변경 기록 docs/b2d_agent_fix_20261130.md §7.5.
#   원본과 다른 점:
#     1) SEL_ORDER = a_r1, ac_r1 (base r2·a r2·ac r2 를 돌리지 않음).
#     2) 판정 = tools/b2d_control/decide_agent_fix_r1only_20261201.py (r1 만, ε 는 사전 반복 잡음의 기댓값 — §7.5).
#     3) 넘겨받기: 전 대기열(pid ADOPT_FROM_PID)이 띄운 GPU3 진단 실행기(ADOPT_DIAG_PID)가 살아 있으면 다시 띄우지 않고 끝날 때까지 기다린다.
#        끝난 뒤 DONE 이 있으면 다음으로, 없으면 원 실패 규칙대로 GPU3 줄을 멈춘다(재시도 없음).
#     4) 경로 F 에서 원 대기열이 SEL_ORDER 밖의 실행(a r2)을 돌리면 원 대기열 STOP 규칙으로 멈춘다(r1 전용이라 필요 없음).
# 수정(2026-12-01): 새 파일 — B2D 에이전트 수정 선택·220 을 GPU1·GPU3 두 줄로(사용자 결정 12-01 "MeanFlow 관문 뒤 GPU3 추가").
#   사전 등록 docs/b2d_agent_fix_20261130.md §7.2(두 줄·하네스), §7.3(중간 판정). 실행은 사본으로(scripts/b2d/b2d_agent_fix_twolane_20261201.sh 가 복사·기동).
#
#   [넘겨받기] 실행 중인 원 대기열(…queue….run_1130_1639.sh, pid 389088)·후속 대기열(…followup….run_1130_1849.sh, pid 491302)·sel_base_r1 은 편집하지 않는다.
#     원 대기열 GPU1 줄은 base r1 이 끝나면 곧바로 run_one(ac r1) 을 부르고, run_one 은 GPU 확인 뒤 STOP($C/STOP) 이 있으면 rc 6 으로 돌아간다
#     → 줄이 끝나고 원 대기열은 "선택 실행 미완료"로 판정·220 없이 끝난다. 후속 대기열은 원 대기열을 기다리는 동안 STOP 을 보면 exit 6.
#     실행기는 STOP 을 평가 중·새 조각 전·전 조각 끝난 뒤 한 번(집계 전) 확인하고, 그다음 교사 서버를 끄고(stop_teacher_server) 집계·DONE 을 쓴다.
#     → 신호 = base r1 실행기 로그에 [s0..s7] 완료 8 줄 + base r1 교사 서버 PID 소멸(= 마지막 STOP 확인을 지남). 이때 STOP 을 만들면
#       base r1 은 끝까지 집계·DONE 하고, 원 대기열은 ac r1 을 시작하지 않으며, 후속 대기열도 끝난다(경로 T). 둘 다 끝난 것을 확인하고 STOP 을 지운다.
#     놓쳐서 원 대기열이 ac r1 을 120 s 넘게 돌리고 있으면(경로 F) 원 줄(ac r1 → a r2)은 그대로 두고, 원 대기열 잠금($C/.queue.lock)을 막힘 대기로
#       기다려 원 대기열이 끝나는 순간 잡는다 → 후속 대기열은 flock -n 실패로 아무것도 시작하지 않고 끝난다(그 스크립트 규칙).
#   [두 줄] GPU1(넘겨받은 뒤)·GPU3(MeanFlow 관문 run.log 끝 표시 + GPU3 연산 프로세스 0 을 60 s 간격 3 회 연속 확인 뒤).
#     남은 실행을 우선순위(a r1 → ac r1 → base r2 → a r2 → ac r2)로 claim($T/claims/<run>, mkdir 원자적)해 비는 줄이 가져간다.
#     실행 이름·config·학생·교사 폴드(A)·동시 8·조각 8·실행기 원본(사본)은 종전과 같다. 경로 순서만 우선 집합 P 먼저(같은 48 조각, §7.3).
#     실행마다 CTRL_DIR=$T/ctl/<run>(실행별 STOP). 전체 STOP = $T/STOP 또는 (넘겨받은 뒤) $C/STOP → 모든 실행 STOP, 새 실행 안 함.
#     실패(rc ≠ 0, 중간 판정 취소 rc 6 제외)·VK_ERROR_DEVICE_LOST(rc 4)·남의 GPU 프로세스(rc 5) → 그 줄 중단, 자동 재시도 없음, 판정·220 안 함(원 규칙).
#   [중간 판정] §7.3: 갈래 r1 이 P(18) 를 기록하면 interim_check selection → 탈락이면 그 갈래 실행 STOP·남은 실행 취소.
#     220: 두 폴드가 중간 집합(48/폴드)을 기록하면 interim_check b2d220 → 중단이면 두 폴드 STOP.
#   [판정·220] 선택이 끝나면 decide_agent_fix_v2 → 채택 없으면 끝(220 안 함). 있으면 GPU1 에서 스모크(정책 카메라 6 대 영상 비교) → 통과면 220 하네스
#     실행기(…fix_220fast_20261201.sh), 아니면 원 실행기 → 폴드 A(GPU1)·B(GPU3) 동시, 경로 = 220 섞은 순서 xml(같은 220 경로), 조각 16·동시 8.
#   GPU 는 1·3 만(0·2 금지, 코드에서 거부). CARLA 는 학습과 같은 GPU 를 쓰지 않는다: 실행 전 그 GPU 연산 프로세스 0 확인, 실행 중은 실행기 보호 장치(rc 5).
import argparse, fcntl, json, os, re, shutil, signal, subprocess, sys, threading, time

R = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
C = os.environ.get("TWOLANE_C", f"{R}/results/b2d_agent_fix_20261130")
E = os.environ.get("TWOLANE_EVAL", f"{R}/evaluation")
T = f"{C}/twolane"
LOG = f"{C}/queue.log"
ORIG_PID = int(os.environ.get("ORIG_PID", "389088"))
FOLLOW_PID = int(os.environ.get("FOLLOW_PID", "491302"))
MF_LOG = os.environ.get("MF_LOG", f"{R}/results/meanflow_20261130/run.log")
MF_END = "=== MeanFlow 관문 G1 끝"
FAKE = os.environ.get("TWOLANE_FAKE") == "1"          # 시험 전용: GPU 확인·실행기를 가짜로
ALLOWED_GPUS = (1, 3)
CKPT = f"{R}/results/b2d_grpo_20261112/runs/full_s0/final_ema.pth"
CFG = {"base": f"{R}/configs/b2d/v2_teacher/stage2/test_e3_nuim.py", "a": f"{R}/configs/b2d/agent_fix/test_e3_nuim_fix_a.py",
       "ac": f"{R}/configs/b2d/agent_fix/test_e3_nuim_fix_ac.py"}
XC = f"{C}/train_cuts/cuts_all.xml"
XP = f"{C}/train_cuts_prio/cuts_all.xml"
X220 = f"{C}/b2d220_interleaved/bench2drive220_interleaved_20261201.xml"
SEL_RUNNER_SRC = os.environ.get("TWOLANE_SEL_RUNNER", f"{R}/bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_fix_20261130.sh")
FAST_RUNNER_SRC = os.environ.get("TWOLANE_FAST_RUNNER", f"{R}/bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_server_fix_220fast_20261201.sh")
SMOKE = os.environ.get("TWOLANE_SMOKE", f"{R}/scripts/b2d/smoke_220fast_20261201.sh")
PY = os.environ.get("TWOLANE_PY", "/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python")
SEL_ORDER = ["a_r1", "ac_r1"]   # 수정(12-01 19시): r1 전용(사용자 결정, 마감 12-04)
ADOPT_DIAG_PID = int(os.environ.get("ADOPT_DIAG_PID", "0"))   # 수정(12-01 19시): 전 대기열이 띄운 진단 실행기
# 수정(2026-12-01 오후): 사용자 결정(12-01) — GPU3 줄은 선택 실행보다 먼저 HiP-AD 공식 체크포인트 진단(docs/b2d_hipad_control_20261130.md §8)을 돈다.
#   V2(오프셋 0) r1 → r2, 220 중간 판정 48 경로, 교사 없는 공식 에이전트·대조 실행기(run_eval_b2d_hipad_control_20261130.sh 사본), GPU3 단독.
#   rc 0·6(진단만 STOP) → 선택 실행으로, 그 밖(4 VK·5 남의 GPU 프로세스·실패) → GPU3 줄 멈춤(재시도 없음). V1(0.384)은 V2 결과를 본 뒤 사용자 결정.
DIAG = os.environ.get("TWOLANE_DIAG", "1") == "1"
DIAG_RUNNER_SRC = os.environ.get("TWOLANE_DIAG_RUNNER", f"{R}/bench2drive/leaderboard/scripts/run_eval_b2d_hipad_control_20261130.sh")
DIAG_CKPT = f"{R}/ckpts/hipad_stage2.pth"
DIAG_CFG = f"{R}/configs/b2d/hipad_control/official_rescore_off0.py"
DIAG_XML = os.environ.get("TWOLANE_DIAG_XML", f"{R}/results/b2d_hipad_control_20261130/diag48_20261201/diag48_20261201.xml")
DIAG_RUNS = ["b2d_hipad_official_diag48_v2_off0_r1", "b2d_hipad_official_diag48_v2_off0_r2"]
POLL = float(os.environ.get("TWOLANE_POLL", "60"))

lock = threading.RLock()
state = dict(dropped=set(), judged=set(), running={}, failed=None, orig_retired=False, our_stop=False, orig_owned=set(), gpu3=False)
decided = threading.Event()   # 넘겨받기 경로(T/F)가 정해짐 — 그 전에는 원 줄 몫(ac r1·a r2)을 claim 하지 않는다


def log(msg):
    line = f"[{time.strftime('%F %T')}] [두 줄] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def alive(pid):
    try:
        os.kill(pid, 0); return True
    except OSError:
        return False


def run_name(r):
    arm, rep = r.split("_r"); return f"b2d_agentfix_sel_{arm}_r{rep}"


def sel_done(r): return os.path.exists(f"{E}/{run_name(r)}/custom_cuts_all/DONE")


def gpu_clear(g):
    assert g in ALLOWED_GPUS, g
    if FAKE:
        return not os.path.exists(f"{T}/fake_busy_gpu{g}")
    u = subprocess.run(["nvidia-smi", "-i", str(g), "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    return bool(u) and u not in apps


def global_stop():
    if os.path.exists(f"{T}/STOP"):
        return True
    return state["orig_retired"] and not state["our_stop"] and os.path.exists(f"{C}/STOP")


def ctl(run):
    d = f"{T}/ctl/{run}"; os.makedirs(d, exist_ok=True); return d


def stop_run(run, why):
    open(f"{ctl(run)}/STOP", "w").write(why + "\n"); log(f"{run}: STOP ({why})")


# ------------------------------------------------------------------ 넘겨받기
_rl_cache = {"size": -1, "txt": ""}


def base_r1_window():
    rl = f"{C}/runner_b2d_agentfix_sel_base_r1.log"
    if not os.path.exists(rl):
        return False
    sz = os.path.getsize(rl)
    if sz != _rl_cache["size"]:
        _rl_cache.update(size=sz, txt=open(rl, errors="ignore").read())
    txt = _rl_cache["txt"]
    m = re.findall(r"교사 서버 기동 pid=pgid (\d+)", txt)
    if not m:
        return False
    done8 = all(f"[s{k}] 완료" in txt for k in range(8))
    pg = m[-1]
    cleaned = f"교사 서버 그룹 {pg} 정리됨" in txt or f"교사 서버 그룹 {pg} KILL" in txt or f"교사 서버 그룹 {pg} 가 30 s" in txt
    return done8 and (cleaned or proc_dead(int(pg)))


def proc_dead(pid):
    """없거나 좀비(Z)면 죽은 것으로 본다(실행기 bash 가 아직 거두지 않은 교사 서버도 '끝남')."""
    try:
        return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


def queue_lines():
    return open(LOG, errors="ignore").read() if os.path.exists(LOG) else ""


def started_at(run):
    m = re.findall(rf"\[(\d{{4}}-\d\d-\d\d \d\d:\d\d:\d\d)\] \[GPU1\] {run} 시작", queue_lines())
    return time.mktime(time.strptime(m[-1], "%Y-%m-%d %H:%M:%S")) if m else None


def retire_orig(reason):
    """원·후속 대기열을 그 스크립트의 STOP 규칙으로 끝낸다(새 실행을 시작하지 않은 상태에서만 부른다)."""
    state["our_stop"] = True
    open(f"{C}/STOP", "w").write(f"두 줄 대기열 넘겨받기: {reason} ({time.strftime('%F %T')})\n")
    log(f"넘겨받기 STOP 생성({reason}) — 원 대기열 {ORIG_PID}·후속 {FOLLOW_PID} 종료 대기")
    t0 = time.time()
    while alive(ORIG_PID) or alive(FOLLOW_PID):
        if time.time() - t0 > 900:
            log("[중단] 15 분 안에 원·후속 대기열이 끝나지 않음 — STOP 은 남겨 둠, 사용자 확인 필요"); return False
        time.sleep(2)
    os.remove(f"{C}/STOP"); state["our_stop"] = False
    log("원·후속 대기열 종료 확인 → STOP 삭제")
    return True


def take_lock(blocking):
    fd = os.open(f"{C}/.queue.lock", os.O_WRONLY | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB))
    state["lockfd"] = fd   # 프로세스가 끝날 때까지 쥔다(자식에게 넘기지 않음: subprocess close_fds 기본)


def takeover():
    """GPU1 줄을 쓸 수 있게 되면 True. 원 줄 실패 등으로 못 쓰면 False."""
    if not alive(ORIG_PID):
        log(f"원 대기열 {ORIG_PID} 이미 없음"); take_lock(False); state["orig_retired"] = True; decided.set()
        if not sel_done("base_r1"):
            log("[중단] base r1 완료 표식 없음"); state["failed"] = "base_r1"; return False
        return True
    while True:
        if os.path.exists(f"{T}/STOP"):
            return False
        ql = queue_lines()
        m = re.search(r"\[GPU1\] b2d_agentfix_sel_base_r1 rc=(\d+)", ql)
        if m and m.group(1) != "0":
            log(f"[중단] base r1 rc {m.group(1)} — 원 규칙대로 그 줄 중단, 판정·220 안 함"); state["failed"] = "base_r1"; decided.set(); return False
        t_ac = started_at("b2d_agentfix_sel_ac_r1")
        if base_r1_window() or (t_ac is not None):
            if t_ac is not None and time.time() - t_ac > 120:
                break   # 경로 F
            if not retire_orig("base r1 마지막 STOP 확인 지남"):
                state["failed"] = "takeover"; decided.set(); return False
            ql = queue_lines()
            if started_at("b2d_agentfix_sel_ac_r1") is not None:
                log("원 대기열이 ac r1 을 막 시작했다가 STOP 으로 멈춤(rc 6, CARLA 전) — ac r1 은 원 순서 xml 로 이어 돈다")
            t1 = time.time()
            while not sel_done("base_r1") and time.time() - t1 < 600:
                time.sleep(5)
            if not sel_done("base_r1"):
                log("[중단] base r1 완료 표식이 생기지 않음 — 확인 필요"); state["failed"] = "base_r1"; decided.set(); return False
            take_lock(False); state["orig_retired"] = True; decided.set()
            log("경로 T: GPU1 넘겨받음(base r1 완료, 원·후속 대기열 종료)"); return True
        time.sleep(0.2)   # 신호(교사 소멸)와 원 대기열의 다음 run_one 사이는 수 초(집계·nvidia-smi) — 5 Hz 로 본다(로그는 크기가 바뀔 때만 다시 읽음)
    # 경로 F
    log("경로 F: 원 대기열이 ac r1 을 돌리는 중 — 원 줄(ac r1 → a r2)은 그대로, 원 대기열이 끝날 때 잠금을 넘겨받는다")
    with lock:
        state["orig_owned"] |= {"ac_r1", "a_r2"}
    decided.set()
    take_lock(True)   # 원 대기열이 끝나야 풀린다 → 후속 대기열은 flock -n 실패로 끝남
    state["orig_retired"] = True
    with lock:
        state["orig_owned"].clear()
    t0 = time.time()
    while alive(FOLLOW_PID) and time.time() - t0 < 180:
        time.sleep(5)
    if alive(FOLLOW_PID):
        log(f"[경고] 후속 대기열 {FOLLOW_PID} 가 잠금 실패 뒤에도 살아 있음 — 확인 필요")
    for r in ("ac_r1", "a_r2"):
        m = re.search(rf"\[GPU1\] {run_name(r)} rc=(\d+)", queue_lines())
        if m and m.group(1) not in ("0", "6"):
            log(f"[중단] 원 줄 {r} rc {m.group(1)} — 원 규칙대로 판정·220 안 함"); state["failed"] = r; return False
    log("경로 F: GPU1 넘겨받음(원 대기열 종료)"); return True


def wait_meanflow():
    n = 0; last = 0
    while True:
        if global_stop():
            return False
        end = os.path.exists(MF_LOG) and MF_END in open(MF_LOG, errors="ignore").read()
        n = n + 1 if (end and gpu_clear(3)) else 0
        if n >= 3:
            log("GPU3: MeanFlow 관문 끝 표시 + 연산 프로세스 0 (60 s 간격 3 회) → B2D 둘째 줄 시작"); return True
        if time.time() - last > 3600:
            log(f"GPU3 대기: MeanFlow 끝 표시 {'있음' if end else '없음'}, 연산 0 연속 {n}"); last = time.time()
        time.sleep(POLL)


# ------------------------------------------------------------------ 실행
def xml_for(run):
    s0 = f"{E}/{run}/custom_cuts_all/routes/n8/custom_cuts_all_s0of8.xml"
    if os.path.exists(s0):
        first = re.search(r'<route id="(\d+)"', open(s0).read()).group(1)
        return XC if first == "9000" else XP
    return XP


def launch(g, run, cfg, xml, ns, par, fold, runner, ckpt=CKPT):   # 수정(2026-12-01 오후): ckpt 인자(공식 진단)
    assert g in ALLOWED_GPUS
    w = 0
    while not gpu_clear(g):
        if global_stop() or os.path.exists(f"{ctl(run)}/STOP"):
            return 6
        if w % 30 == 0:
            log(f"[GPU{g}] 연산 프로세스가 있어 대기({run})")
        w += 1; time.sleep(POLL)
    if global_stop() or os.path.exists(f"{ctl(run)}/STOP"):
        return 6
    log(f"[GPU{g}] {run} 시작(config {os.path.basename(cfg)}, 경로 {xml}, 조각 {ns}, 동시 {par}, 교사 폴드 {fold}, 실행기 {os.path.basename(runner)}, CTRL_DIR {ctl(run)})")
    env = dict(os.environ, GPU=str(g), B2D_ALLOW_GPU=str(g), LAQ_TEACHER_FOLD=fold, RUN_NAME=run, CFG=cfg, CKPT=CKPT, ROUTE_SET=xml,
               NUM_SPLITS=str(ns), PARALLEL=str(par), FORCE_220="1", CTRL_DIR=ctl(run), CKPT_=ckpt)
    env["CKPT"] = ckpt; env.pop("CKPT_")
    with open(f"{C}/runner_{run}.log", "a") as lf:
        p = subprocess.Popen(["bash", runner], env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=R)
        with lock:
            state["running"][run] = (g, p.pid)
        rc = p.wait()
    with lock:
        state["running"].pop(run, None)
    log(f"[GPU{g}] {run} rc={rc} (로그 {C}/runner_{run}.log)")
    return rc


def next_sel(g):
    with lock:
        for r in SEL_ORDER:
            arm = r.split("_r")[0]
            if arm in state["dropped"] or (arm == "base" and state["dropped"] >= {"a", "ac"}):
                continue
            if r in state["orig_owned"] or sel_done(r):
                continue
            if r in ("ac_r1", "a_r2") and not decided.is_set():
                continue
            try:
                os.makedirs(f"{T}/claims/{r}")
            except FileExistsError:
                try:   # 전 두 줄 대기열 프로세스의 claim(그 프로세스가 없으면 넘겨받음 — 실행기는 checkpoint 로 이어 돈다)
                    opid = int(re.search(r"pid (\d+)", open(f"{T}/claims/{r}/owner").read()).group(1))
                except Exception:
                    continue
                if opid == os.getpid() or alive(opid):
                    continue
            open(f"{T}/claims/{r}/owner", "w").write(f"GPU{g} pid {os.getpid()} {time.strftime('%F %T')}\n")
            return r
    return None


def lane(g, runner):
    while True:
        if global_stop() or state["failed"]:
            return
        r = next_sel(g)
        if r is None:
            return
        rc = launch(g, run_name(r), CFG[r.split("_r")[0]], xml_for(run_name(r)), 8, 8, "A", runner)
        arm = r.split("_r")[0]
        if rc == 0 and sel_done(r):
            continue
        if rc == 6 and (arm in state["dropped"] or global_stop()):
            log(f"[GPU{g}] {r} 취소됨(중간 판정 탈락 또는 STOP)"); continue
        if rc == 6 and arm == "base" and state["dropped"] >= {"a", "ac"}:
            continue
        log(f"[GPU{g}][중단] {r} rc {rc}(완료 표식 {'있음' if sel_done(r) else '없음'}) — 그 줄 중단, 자동 재시도 없음, 판정·220 안 함")
        with lock:
            state["failed"] = r
        return


def interim_selection():
    for arm in ("a", "ac"):
        if arm in state["judged"]:
            continue
        p = subprocess.run([PY, f"{R}/tools/b2d_control/interim_check_20261201.py", "selection", "--arm", arm], capture_output=True, text=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        if p.returncode == 10:
            continue
        if p.returncode != 0:
            log(f"[경고] 중간 판정 도구 오류({arm}): {p.stdout[-300:]} {p.stderr[-300:]}"); continue
        v = json.load(open(f"{C}/interim_selection_{arm}.json"))
        with lock:
            state["judged"].add(arm)
        log(f"중간 판정(선택) {arm}: {v['verdict']} — ΔDS {v['delta_ds']:+.2f}, Δ정지 {v['delta_stall']:+d} (K {v['K']}, {C}/interim_selection_{arm}.json)")
        if v["verdict"] == "drop":
            with lock:
                state["dropped"].add(arm)
                runs = [r for r in state["running"] if r.startswith(f"b2d_agentfix_sel_{arm}_r") or
                        (state["dropped"] >= {"a", "ac"} and r == "b2d_agentfix_sel_base_r2")]
            for r in runs:
                stop_run(r, f"중간 판정 탈락 {arm}")
    orig_dropped_check()


def orig_current():
    """경로 F 에서 원 대기열이 지금 돌리는 실행(시작 줄 뒤 rc 줄이 없는 것)."""
    ql = queue_lines(); cur = None
    for m in re.finditer(r"\[GPU1\] (b2d_agentfix_sel_\w+?) (시작|rc=)", ql):
        cur = m.group(1) if m.group(2) == "시작" else (None if cur == m.group(1) else cur)
    return cur


def orig_dropped_check():
    """경로 F 에서 원 대기열이 탈락 갈래의 실행을 돌리고 있으면 그 스크립트의 STOP 규칙으로 멈춘다(원 줄의 나머지는 두 줄이 맡음)."""
    if not state["orig_owned"] or not alive(ORIG_PID) or state["our_stop"]:
        return
    cur = orig_current()
    # 수정(12-01 19시): r1 전용 — SEL_ORDER 밖 실행(a r2 등)도 멈춘다
    if cur and (any(cur.startswith(f"b2d_agentfix_sel_{a}_r") for a in state["dropped"]) or
                not any(cur == run_name(r) for r in SEL_ORDER)):
        log(f"원 대기열이 탈락 갈래 실행 {cur} 를 돌리는 중 → 원 대기열 STOP 규칙으로 멈춤")
        retire_orig(f"{cur} 중간 판정 탈락")


def propagate_stop():
    if global_stop():
        with lock:
            runs = list(state["running"])
        for r in runs:
            if not os.path.exists(f"{ctl(r)}/STOP"):
                stop_run(r, "전체 STOP")


def diag_done(run): return os.path.exists(f"{E}/{run}/custom_{os.path.basename(DIAG_XML)[:-4]}/DONE")


def diag_phase():
    """수정(2026-12-01 오후): GPU3 에서 공식 체크포인트 진단. True = GPU3 를 선택 실행에 계속 쓴다."""
    runner = f"{DIAG_RUNNER_SRC[:-3]}.run_twolane_{time.strftime('%m%d_%H%M')}.sh"; shutil.copy(DIAG_RUNNER_SRC, runner)
    for run in DIAG_RUNS:
        if diag_done(run):
            log(f"[GPU3] 진단 {run} 이미 완료"); continue
        if global_stop():
            return False
        # 수정(12-01 19시): 전 대기열이 띄운 실행기가 이 진단을 돌리는 중이면 넘겨받아 기다린다(다시 띄우지 않음)
        if ADOPT_DIAG_PID and alive(ADOPT_DIAG_PID) and not proc_dead(ADOPT_DIAG_PID) and run == DIAG_RUNS[0]:
            log(f"[GPU3] 진단 {run}: 전 대기열의 실행기 pid {ADOPT_DIAG_PID} 가 돌고 있음 → 넘겨받아 끝날 때까지 기다림(다시 띄우지 않음)")
            with lock:
                state["running"][run] = (3, ADOPT_DIAG_PID)
            while alive(ADOPT_DIAG_PID) and not proc_dead(ADOPT_DIAG_PID):
                time.sleep(POLL)
            with lock:
                state["running"].pop(run, None)
            if diag_done(run):
                log(f"[GPU3] 진단 {run} 완료(넘겨받은 실행기, DONE 확인)"); continue
            if os.path.exists(f"{ctl(run)}/STOP") and not global_stop():
                log(f"[GPU3] 진단 {run} STOP(사용자가 진단을 멈춤) — 남은 진단은 돌리지 않고 선택 실행으로"); return True
            log(f"[GPU3] 진단 {run}: 넘겨받은 실행기가 DONE 없이 끝남 — 원 실패 규칙대로 GPU3 줄 멈춤(재시도 없음, 확인 필요)"); return False
        rc = launch(3, run, DIAG_CFG, DIAG_XML, 8, 8, "-", runner, ckpt=DIAG_CKPT)
        if rc == 6 and not global_stop():
            log(f"[GPU3] 진단 {run} STOP(rc 6, 사용자가 진단을 멈춤) — 남은 진단은 돌리지 않고 선택 실행으로(진단 재개는 사용자 결정)"); return True
        if rc != 0:
            log(f"[GPU3] 진단 {run} rc {rc} — 원 실패 규칙대로 GPU3 줄 멈춤(재시도 없음, 확인 필요)"); return False
    q = subprocess.run([PY, f"{R}/tools/b2d_control/official_diag_check_20261201.py", "--variant", "v2_off0"], capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    log(f"공식 체크포인트 진단(V2 오프셋 0) 판정 rc {q.returncode}: " + " ".join(q.stdout.split())[:600])
    log("진단 끝 — V1(0.384) 실행 여부는 사용자 결정. GPU3 는 선택 실행으로")
    return True


def lane3():
    # 수정(12-01 19시): 넘겨받은 진단 실행기가 돌고 있으면 GPU3 는 이미 진단 단계(전 대기열이 15:12 에 MeanFlow 끝·연산 0 확인) → 바로 진단 단계로
    adopt = ADOPT_DIAG_PID and alive(ADOPT_DIAG_PID) and not proc_dead(ADOPT_DIAG_PID)
    if adopt or wait_meanflow():
        if DIAG and not diag_phase():
            return
        state["gpu3"] = True
        lane(3, state["sel_runner"])


def lane1():
    if takeover():
        lane(1, state["sel_runner"])


def needed():
    out = []
    for r in SEL_ORDER:
        arm = r.split("_r")[0]
        if arm in state["dropped"] or (arm == "base" and state["dropped"] >= {"a", "ac"}) or sel_done(r):
            continue
        out.append(r)
    return out


def selection_phase():
    t1 = threading.Thread(target=lane1, daemon=True); t3 = threading.Thread(target=lane3, daemon=True)
    t1.start(); t3.start()
    while True:
        propagate_stop(); interim_selection(); orig_dropped_check()
        busy = bool(state["running"]) or alive(ORIG_PID)
        need = needed()
        if (state["failed"] or global_stop()) and not busy and not t1.is_alive():
            return False
        if not need and not busy and decided.is_set():
            return True
        if need and not busy and not t1.is_alive() and not t3.is_alive():
            log(f"[중단] 남은 실행 {need} 를 맡을 줄이 없음"); return False
        if need and not busy and not t1.is_alive() and t3.is_alive() and not state["gpu3"] and decided.is_set():
            pass   # GPU3 대기 중 — GPU1 줄은 claim 할 것이 없어 끝났을 수 있다(아래에서 다시 띄움)
        if need and decided.is_set() and state["orig_retired"] and not t1.is_alive() and not state["failed"] and not global_stop():
            if any(not os.path.isdir(f"{T}/claims/{r}") for r in need):
                t1 = threading.Thread(target=lane, args=(1, state["sel_runner"]), daemon=True); t1.start()   # GPU1 줄 다시(새로 claim 할 실행이 생김)
        if need and state["gpu3"] and not t3.is_alive() and not state["failed"] and not global_stop():
            if any(not os.path.isdir(f"{T}/claims/{r}") for r in need):
                t3 = threading.Thread(target=lane, args=(3, state["sel_runner"]), daemon=True); t3.start()
        time.sleep(POLL)


# ------------------------------------------------------------------ 220
def b220_done(run): return os.path.exists(f"{E}/{run}/custom_{os.path.basename(X220)[:-4]}/DONE")


def b220_phase(kept, kcfg):
    smoke_dir = f"{C}/smoke_220fast_{time.strftime('%m%d_%H%M')}"
    while not gpu_clear(1):
        if global_stop():
            return
        time.sleep(POLL)
    p = subprocess.run(["bash", SMOKE, "1", smoke_dir], capture_output=True, text=True)
    log(f"220 하네스 스모크 rc {p.returncode} ({smoke_dir}/compare.json): {p.stdout.strip()[-400:]}")
    if p.returncode == 0:
        runner = f"{FAST_RUNNER_SRC[:-3]}.run_twolane_{time.strftime('%m%d_%H%M')}.sh"; shutil.copy(FAST_RUNNER_SRC, runner)
        log("스모크 통과 → 220 하네스 실행기(BEV 없음·관전 뷰 축소·metric_info 지연 쓰기)")
    else:
        runner = state["sel_runner"]; log("스모크 불통과·오류 → 원 하네스 실행기로 220(정책·하네스 종전과 같음)")
    folds = {"A": 1, "B": 3 if state["gpu3"] else 1}
    res = {}
    def go(fd):
        run = f"b2d_agentfix_{kept}_b2d220_fold{fd}"
        if b220_done(run):
            res[fd] = 0; return
        res[fd] = launch(folds[fd], run, kcfg, X220, 16, 8, fd, runner)
    if folds["B"] == 1:
        log("GPU3 를 못 써 220 폴드 A → B 를 GPU1 에서 차례로(중간 판정은 폴드 A 만으로: --folds A)")
        ths = [threading.Thread(target=lambda: (go("A"), state.get("b220_stop") or go("B")), daemon=True)]
    else:
        ths = [threading.Thread(target=go, args=(fd,), daemon=True) for fd in "AB"]
    for t in ths:
        t.start()
    judged = False
    while any(t.is_alive() for t in ths):
        propagate_stop()
        if not judged:
            fl = "A" if folds["B"] == 1 else "AB"
            q = subprocess.run([PY, f"{R}/tools/b2d_control/interim_check_20261201.py", "b2d220", "--kept", kept, "--folds", fl],
                               capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
            if q.returncode == 0:
                judged = True
                v = json.load(open(f"{C}/interim_b2d220_{kept}.json"))
                log(f"중간 판정(220) {kept}: {v['verdict']} — ΔDS {v['delta_ds']:+.2f}, ΔSR {v['delta_sr']:+.3f} ({v['pairs']} 짝)")
                if v["verdict"] == "stop":
                    state["b220_stop"] = True
                    for fd in "AB":
                        stop_run(f"b2d_agentfix_{kept}_b2d220_fold{fd}", "220 중간 판정: 종전 대비 개선 없음")
            elif q.returncode != 10:
                log(f"[경고] 220 중간 판정 도구 오류: {q.stdout[-300:]} {q.stderr[-300:]}")
        time.sleep(POLL)
    log(f"=== 220 끝: 폴드 rc {res}, 중간 판정 {'중단' if state.get('b220_stop') else '계속/미판정'} ===")
    if state.get("b220_stop"):
        log("220 중간 판정 중단 — 사용자 결정(12-01): 다른 방안 도입 후 재학습으로 넘어간다(이 대기열은 여기서 끝)")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--status", action="store_true", help="읽기만: 지금 상태와 넘겨받기 신호")
    a = ap.parse_args()
    os.makedirs(f"{T}/claims", exist_ok=True)
    if a.status:
        print(dict(orig_alive=alive(ORIG_PID), follow_alive=alive(FOLLOW_PID), base_r1_window=base_r1_window(),
                   done={r: sel_done(r) for r in ["base_r1"] + SEL_ORDER}, ac_r1_started=started_at("b2d_agentfix_sel_ac_r1"),
                   meanflow_end=os.path.exists(MF_LOG) and MF_END in open(MF_LOG, errors="ignore").read(),
                   gpu_clear={g: gpu_clear(g) for g in ALLOWED_GPUS}, xml_choice={r: xml_for(run_name(r)) for r in SEL_ORDER},
                   diag=dict(enabled=DIAG, xml=os.path.exists(DIAG_XML), ckpt=os.path.exists(DIAG_CKPT), done={r: diag_done(r) for r in DIAG_RUNS})))
        return 0
    if not alive(ORIG_PID) and alive(FOLLOW_PID):
        log(f"[중단] 원 대기열은 없고 후속 대기열 {FOLLOW_PID} 가 살아 있음 — 후속이 GPU1 을 쓰는 중일 수 있어 두 줄을 띄우지 않음"); return 1
    state["sel_runner"] = f"{SEL_RUNNER_SRC[:-3]}.run_twolane_{time.strftime('%m%d_%H%M')}.sh"
    shutil.copy(SEL_RUNNER_SRC, state["sel_runner"])
    log(f"=== 두 줄 대기열(r1 전용) 시작(pid {os.getpid()}, 실행기 사본 {state['sel_runner']}) — 전체 STOP: {T}/STOP ===")
    signal.signal(signal.SIGTERM, lambda *_: (open(f"{T}/STOP", "w").write("SIGTERM\n"), log("SIGTERM → 전체 STOP")))
    if not selection_phase():
        log("선택 실행 미완료 — 판정·220 안 함"); return 1
    log("선택 실행 끝(탈락 갈래: %s)" % (sorted(state["dropped"]) or "없음"))
    p = subprocess.run([PY, f"{R}/tools/b2d_control/decide_agent_fix_r1only_20261201.py"], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    open(LOG, "a").write(p.stdout + p.stderr)
    if p.returncode != 0:
        log("[중단] 판정 실패"); return 1
    v = json.load(open(f"{C}/selection_verdict.json"))
    if not v.get("kept"):
        log("판정: 채택 수정 없음 → 220 안 함. 사용자 결정(12-01): 다른 방안 도입 후 재학습으로"); return 0
    log(f"판정: 채택 {v['kept']} ({v['config']}) → 220")
    b220_phase(v["kept"], v["config"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""수정(2026-11-18): 새 파일 — B2D 폐쇄루프 실행 스크립트 서버 감시(watchdog) 수정안 시험.

대상: bench2drive/leaderboard/scripts/run_eval_b2d_laq_teacher_e3_nuim.proposed_20261118.sh (원본 + 서버 감시 + NEED_GB_PER_TASK 50,
      diff docs/b2d_closedloop_watchdog_20261118.diff). 기존 시험 test_run_script_ckpt_b2d.py 의 harness(실행 스크립트의
      '# >>> funcs … # <<< funcs' 구간을 그대로 떼어 가짜 서버·평가기로 run_split 실행)를 재사용하고, 대상 스크립트만 바꾼다.

  (W1) 가짜 서버가 5 s 뒤 죽고 평가기는 접속 재시도처럼 멈춤(sleep) → 감시가 평가기를 끝내고 재시작, 두 번째 시도 완료(RC=0, 평가기 2 회).
       대조: 원본 스크립트로 같은 상황(멈춤 45 s) → 평가기 멈춤을 끝까지 기다림.
  (W2) 실제 CARLA 서버(-nullrhi, 렌더링 없음, --gpu 로 지정한 GPU, 기본 0)를 첫 시도 서버로 띄우고 30 s 뒤 시험이 그 서버의 PGID 만 TERM →
       감시가 평가기를 끝내고(서버 종료 뒤 ≤ 감시 주기 + 여유), 서버 포트 해제 확인 뒤 두 번째 시도(가짜 서버)로 완료.
  (W3) 원 시험 전체(test_run_script_ckpt_b2d.py 의 (2)(A)(B)(C)(D)(1))를 수정안 스크립트에 대해 다시 돌림 → ALL PASS 여야 함.
  (W4) 정적: NEED_GB_PER_TASK 기본 50, 수정 줄 표식.

실행: source /home1/irteam/data-vol1/hipad_env.sh; HIPAD_ALLOW_GPU0=1 python tools/verify_b2d/test_run_script_watchdog_b2d_20261118.py [--gpu 0] [--skip_w2] [--skip_w3]
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_run_script_ckpt_b2d as H  # noqa: E402  (모듈 상단 = 경로 설정만, 시험은 __main__ 에서)

ORIG = H.SCRIPT
PROP = os.path.join(H.LB, "scripts", "run_eval_b2d_laq_teacher_e3_nuim.proposed_20261118.sh")
CARLA_START_OPTS = "/home1/irteam/data-vol1/src/HiP-AD_refactor/results/b2d_closedloop_dryrun_20261118/carla_probe/start_carla_gpu_opts.sh"
FAIL = []


def check(name, ok, extra=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {extra}" if extra else ""), flush=True)
    if not ok:
        FAIL.append(name)


# 첫 호출: 접속 재시도처럼 멈춤(최대 FAKE_HANG_S), 두 번째부터: 원 FAKE_EVAL 과 같이 checkpoint 를 씀
HANG_EVAL = r"""
import os, sys, time
cnt = os.environ["FAKE_COUNT"]
c = int(open(cnt).read()) if os.path.exists(cnt) else 0
if c == 0:
    open(cnt, "w").write("1")
    print("fake eval call 0: 서버 접속 재시도 흉내(멈춤)", flush=True)
    time.sleep(float(os.environ.get("FAKE_HANG_S", "900")))
    sys.exit(3)
""" + H.FAKE_EVAL


def start_script(T, mode):
    """mode=die5: 첫 기동 = 5 s 뒤 죽는 가짜 서버, 그 뒤 = 오래 사는 가짜 서버.
       mode=carla: 첫 기동 = 실제 CARLA -nullrhi(PGID 를 T/carla.pg 에), 그 뒤 = 가짜 서버."""
    first = (f'setsid nohup python3 {T}/fake_server.py $2 5 > $3 2>&1 < /dev/null &\necho $!' if mode == "die5" else
             f'pg=$(bash {CARLA_START_OPTS} $1 $2 $3 -nullrhi); echo $pg > {T}/carla.pg; echo $pg')
    return f"""n=$(cat {T}/start_count 2>/dev/null || echo 0); echo $((n + 1)) > {T}/start_count
if [ "$n" = 0 ]; then
{first}
else
setsid nohup python3 {T}/fake_server.py $2 > $3 2>&1 < /dev/null &
echo $!
fi
"""


def run_case(tmp, name, script, mode, body, port, gpu="9", env_extra=None, timeout=600):
    """H.harness 와 같지만 (1) 대상 스크립트 지정 (2) 평가기 = HANG_EVAL (3) 기동 스크립트 = start_script(mode)."""
    H.SCRIPT = script
    T = os.path.join(tmp, name)
    os.makedirs(T, exist_ok=True)
    orig_eval, orig_srv = H.FAKE_EVAL, H.FAKE_SERVER
    try:
        H.FAKE_EVAL = HANG_EVAL
        # harness 가 fake_start.sh 를 쓰므로, 그 뒤 내용을 바꿔 쓰는 대신 START_CARLA 를 body 앞에서 다시 지정한다.
        open(os.path.join(T, "start.sh"), "w").write(start_script(T, mode))
        b = f"START_CARLA={T}/start.sh; GPU={gpu}; MAX_RESTARTS=2; SERVER_WAIT_S=120\n" + body
        T2, log, calls = H.harness(tmp, name, b, dict(dict(FAKE_PLAN=""), **(env_extra or {})), port=port)  # 두 번째 시도 = 실패 없음
    finally:
        H.FAKE_EVAL, H.FAKE_SERVER, H.SCRIPT = orig_eval, orig_srv, ORIG
    return T2, log, calls


def test_w1(tmp):
    print("(W1) 가짜 서버 5 s 뒤 소멸 + 멈춘 평가기", flush=True)
    t0 = time.time()
    T, log, calls = run_case(tmp, "W1", PROP, "die5", 'run_split 0 0; echo "RC=$?"', 42000)
    el = time.time() - t0
    print("    " + "\n    ".join(l for l in log.splitlines() if "서버 그룹" in l or "RC=" in l or "최종 기록" in l))
    check("수정안: 서버 소멸 감지 → 평가기 종료 → 재시작 → 완료(RC=0, 평가기 2 회)",
          "RC=0" in log and calls == 2 and "평가 중 종료됨" in log, f"calls {calls}, {el:.0f}s")
    check("수정안: 전체 소요 < 90 s(멈춤 900 s 를 기다리지 않음)", el < 90, f"{el:.0f}s")
    check("수정안: resume.log 에 서버 종료 기록", "평가 중 서버 그룹" in open(os.path.join(T, "out", "logs", "t_s0of1.resume.log")).read())


def test_w1_orig(tmp):
    """원본: 평가기 멈춤(FAKE_HANG_S=45 s)을 그대로 기다린 뒤에야 다음 시도로 넘어간다 → 소요 ≥ 45 s, 로그에 감시 문구 없음."""
    H.SCRIPT = ORIG
    T = os.path.join(tmp, "W1o")
    os.makedirs(T, exist_ok=True)
    open(os.path.join(T, "start.sh"), "w").write(start_script(T, "die5"))
    orig_eval = H.FAKE_EVAL
    H.FAKE_EVAL = HANG_EVAL
    t0 = time.time()
    try:
        T, log, calls = H.harness(tmp, "W1o", f'START_CARLA={T}/start.sh; GPU=9; MAX_RESTARTS=2\nrun_split 0 0; echo "RC=$?"',
                                  dict(FAKE_HANG_S="45", FAKE_PLAN=""), port=42200)
    finally:
        H.FAKE_EVAL, H.SCRIPT = orig_eval, ORIG
    el = time.time() - t0
    check("대조(원본): 평가기 멈춤 45 s 를 다 기다림(감시 없음)", el >= 45 and "평가 중 종료됨" not in log, f"{el:.0f}s calls {calls}")


def test_w2(tmp, gpu):
    print(f"(W2) 실제 CARLA(-nullrhi, GPU{gpu}) 를 30 s 뒤 자기 PGID 로 TERM", flush=True)
    T = os.path.join(tmp, "W2")
    body = (f'( for i in $(seq 1 120); do [ -s {T}/carla.pg ] && break; sleep 1; done; sleep 30; '
            f'echo "[killer] $(date +%T) CARLA PGID $(cat {T}/carla.pg) TERM"; date +%s.%N > {T}/killed_at; '
            f'kill -TERM -- -$(cat {T}/carla.pg) ) &\n'
            'run_split 0 0; echo "RC=$?"; wait')
    T, log, calls = run_case(tmp, "W2", PROP, "carla", body, 42400, gpu=str(gpu))
    print("    " + "\n    ".join(l for l in log.splitlines() if "서버 그룹" in l or "RC=" in l or "killer" in l or "최종 기록" in l
                                  or "포트" in l))
    pg = open(os.path.join(T, "carla.pg")).read().strip() if os.path.exists(os.path.join(T, "carla.pg")) else ""
    alive = subprocess.run(["bash", "-c", f"kill -0 -- -{pg} 2>/dev/null && echo ALIVE"], capture_output=True, text=True).stdout if pg else ""
    check("실제 CARLA: 서버 종료 감지 → 평가기 종료 → 두 번째 시도 완료(RC=0, 평가기 2 회)",
          "RC=0" in log and calls == 2 and "평가 중 종료됨" in log and "[killer]" in log, f"calls {calls}")
    m = re.search(r"\[(\d\d:\d\d:\d\d)\] \[s0\] CARLA 서버 그룹", log)
    k = re.search(r"\[killer\] (\d\d:\d\d:\d\d)", log)
    if m and k:
        f = lambda s: sum(int(x) * w for x, w in zip(s.split(":"), (3600, 60, 1)))
        d = f(m.group(1)) - f(k.group(1))
        check("감지 지연 ≤ 서버 종료 대기 + 감시 주기 + 여유(40 s)", 0 <= d <= 40, f"{d}s")
    check("시험 뒤 CARLA 그룹이 남지 않음", alive.strip() == "", f"PGID {pg}")
    left = subprocess.run(["bash", "-c", "ss -ltnH | grep -E ':(4240[0-2]|42000|42200) ' || true"], capture_output=True, text=True).stdout
    check("시험 뒤 시험 포트가 남지 않음", left.strip() == "", left)


def test_static():
    print("(W4) 정적 점검", flush=True)
    s = open(PROP).read()
    check("NEED_GB_PER_TASK 기본 50", "NEED_GB_PER_TASK=${NEED_GB_PER_TASK:-50}" in s)
    added = [l for l in subprocess.run(["diff", ORIG, PROP], capture_output=True, text=True).stdout.splitlines() if l.startswith("> ")]
    unmarked = [l for l in added if "수정(2026-11-18)" not in l and l.strip("> ").strip() and not l.startswith("> #")]
    check("추가·변경 코드 줄 모두 '# 수정(2026-11-18)' 표식", not unmarked, str(unmarked[:3]))
    r = subprocess.run(["bash", "-n", PROP], capture_output=True, text=True)
    check("bash -n 문법", r.returncode == 0, r.stderr[-200:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--skip_w2", action="store_true")
    ap.add_argument("--skip_w3", action="store_true")
    a = ap.parse_args()
    if a.gpu == "0" and os.environ.get("HIPAD_ALLOW_GPU0") != "1" and not a.skip_w2:
        sys.exit("GPU0 은 HIPAD_ALLOW_GPU0=1 일 때만")
    tmp = tempfile.mkdtemp(prefix="b2d_watchdog_test_")
    print(f"[임시 폴더] {tmp}", flush=True)
    test_static()
    test_w1(tmp)
    test_w1_orig(tmp)
    if not a.skip_w2:
        test_w2(tmp, a.gpu)
    if not a.skip_w3:
        print("(W3) 원 시험 전체를 수정안 스크립트로", flush=True)
        H.SCRIPT = PROP
        H.FAIL.clear()
        t2 = tempfile.mkdtemp(prefix="b2d_ckpt_test_prop_")
        H.test_resume(t2)
        H.test_harness(t2)
        H.test_agg(t2)
        check(f"원 시험 전체(수정안 대상) — 실패 {len(H.FAIL)}", not H.FAIL, str(H.FAIL))
        H.SCRIPT = ORIG
    print("ALL PASS" if not FAIL else f"FAIL {len(FAIL)}: {FAIL}")
    sys.exit(1 if FAIL else 0)

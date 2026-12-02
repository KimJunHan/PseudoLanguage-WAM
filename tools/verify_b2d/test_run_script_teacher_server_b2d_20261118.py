"""수정(2026-11-18, 검토): 새 파일 — 교사 서버 판 실행 스크립트(run_eval_b2d_laq_teacher_server_20261118.sh)의 통합 부분 시험(CPU, GPU·CARLA 안 씀).
  스크립트의 '# >>> teacher funcs' 구간과 '# >>> funcs' 구간을 그대로 떼어, 가짜 교사 서버(소켓만 만드는 파이썬)·가짜 CARLA 서버·가짜 평가기로 돌린다.
  (S1) 정상: 서버 기동·소켓 대기 → run_split 완료(rc 0) → 셸 종료 때 EXIT 트랩이 서버 PGID 를 끝내고 소켓·폴더 삭제
  (S2) 평가 중 교사 서버 그룹 소멸 → 평가기(자기 PID) 종료, [중단][교사 서버]·표식 파일, run_split rc 3, 재시작 없음(평가기 호출 1 회)
  (S3) 평가기가 rc 75(클라이언트 치명 종료)로 끝남 → run_split rc 3·표식, 재시작 없음
  (S4) 서버 기동 뒤 die → EXIT 트랩이 서버 그룹 정리·소켓 삭제, 셸 rc 1
  (S5) 서버가 적재 중 죽음 → die(rc 1), 소켓 안 기다림
  (S6) 이전 실패 표식이 있으면 서버를 띄우지 않고 die
  (S7) 실제 클라이언트 build(): 서버 없음(연결 시한) → rc 75·치명 기록 / hello 의 layer 불일치 → rc 75 / 추론 중 서버 연결 끊김 → rc 75
       (LAQ_TEACHER_FATAL_EXIT=0 이면 예외) — 가짜 프로토콜 서버(multiprocessing.connection, 같은 인증키)
실행: source /home1/irteam/data-vol1/hipad_env.sh; python tools/verify_b2d/test_run_script_teacher_server_b2d_20261118.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LB = os.path.join(R, "bench2drive", "leaderboard")
SCRIPT = os.path.join(LB, "scripts", "run_eval_b2d_laq_teacher_server_20261118.sh")
TOOL = os.path.join(LB, "scripts", "b2d_ckpt_tool.py")
DEV10 = "/home1/irteam/data-vol1/src/Bench2Drive/leaderboard/data/drivetransformer_bench2drive_dev10.xml"
FAIL = []


def check(name, ok, extra=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {extra}" if extra else ""), flush=True)
    if not ok:
        FAIL.append(name)


FAKE_TS = r"""
import os, socket, sys, time, signal
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
mode = os.environ.get("FAKE_TS_MODE", "ok")
open(os.environ["FAKE_TS_PIDFILE"], "w").write(str(os.getpid()))
time.sleep(float(os.environ.get("FAKE_TS_LOAD_S", "2")))
if mode == "die_load":
    print("fake load fail", flush=True); sys.exit(2)
s = socket.socket(socket.AF_UNIX); s.bind(a["--socket"]); s.listen()
print("[teacher-server] warmup {\"sec\": 0.1}", flush=True)
def bye(*_):
    try: os.unlink(a["--socket"])
    except OSError: pass
    os._exit(0)
signal.signal(signal.SIGTERM, bye)
if mode == "die_after":
    time.sleep(float(os.environ.get("FAKE_TS_DIE_AFTER", "8"))); os._exit(9)
time.sleep(3600)
"""
FAKE_CARLA = r"""
import socket, sys, time
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", int(sys.argv[1]))); s.listen(); time.sleep(600)
"""
FAKE_EVAL = r"""
import json, os, sys, time
import xml.etree.ElementTree as ET
a = dict(x.split("=", 1) for x in sys.argv[1:] if x.startswith("--") and "=" in x)
cnt = os.environ["FAKE_COUNT"]
c = int(open(cnt).read()) if os.path.exists(cnt) else 0
open(cnt, "w").write(str(c + 1))
open(os.environ["FAKE_EVAL_PIDFILE"], "w").write(str(os.getpid()))
assert os.path.exists(os.environ["LAQ_TEACHER_SERVER_SOCKET"]), "socket env"
mode = os.environ.get("FAKE_EVAL_MODE", "ok")
if mode == "rc75":
    time.sleep(2); os._exit(75)
if mode == "long":
    time.sleep(120); sys.exit(0)
ids = [f"RouteScenario_{r.get('id')}_rep0" for r in ET.parse(a["--routes"]).getroot().iter("route")]
recs = [dict(route_id=i, status="Perfect", index=-1, infractions={}, scores=dict(score_route=100.0, score_penalty=1.0, score_composed=100.0),
             meta=dict(route_length=1.0, duration_game=1.0, duration_system=1.0)) for i in ids]
json.dump(dict(entry_status="Finished", eligible=True, sensors=[], values=[], labels=[],
               _checkpoint=dict(global_record={}, progress=[len(ids), len(ids)], records=recs)), open(a["--checkpoint"], "w"))
"""


def funcs(tag):
    out = subprocess.run(["sed", "-n", f"/^# >>> {tag}/,/^# <<< {tag}/p", SCRIPT], capture_output=True, text=True).stdout
    assert out.strip(), tag
    return out


def harness(tmp, name, body, env=None, port=42000):
    import xml.etree.ElementTree as ET
    T = os.path.join(tmp, name)
    for d in ("out/logs", "out/locks"):
        os.makedirs(os.path.join(T, d), exist_ok=True)
    for fn, src in (("fake_ts.py", FAKE_TS), ("fake_carla.py", FAKE_CARLA), ("fake_eval.py", FAKE_EVAL)):
        open(os.path.join(T, fn), "w").write(src)
    open(os.path.join(T, "fake_start.sh"), "w").write(f'setsid nohup python3 {T}/fake_carla.py $2 > $3 2>&1 < /dev/null &\necho $!\n')
    root = ET.parse(DEV10).getroot()
    new = ET.Element(root.tag, root.attrib)
    for r in list(root.iter("route"))[:2]:
        new.append(r)
    open(os.path.join(T, "routes.xml"), "w").write(ET.tostring(new, encoding="unicode"))
    sh = f"""set -u
R={R}
ts() {{ date '+%F %T'; }}
die() {{ echo "[$(ts)] [중단] $*" >&2; exit 1; }}
log() {{ echo "[$(ts)] $*"; }}
PY={sys.executable}; CKPT_TOOL={TOOL}; OUT={T}/out; LDIR={T}/out/logs; NT=n1; SET_TAG=t; NUM_SPLITS=1; DRYRUN=0
LOCK_DIR={T}/plocks; BASE_PORT={port}; BASE_TM_PORT={port + 20000}; PORT_STRIDE=200; PARALLEL=1; MAX_RESTARTS=3; SERVER_WAIT_S=20; GPU=9
START_CARLA={T}/fake_start.sh; EVALUATOR={T}/fake_eval.py; TEAM_AGENT=x; TEAM_CONFIG=x; MAP_LOAD_WAIT_S=0; SERVER_POLL_S=1
LAQ_TEACHER_FOLD=${{FOLD:-A}} RUN_NAME=r; GPU_LEDGER_DIR=$LEDGER; TS_GB=39; NEED_GB_PER_TASK=12; GPU_MARGIN_GB=2
gpu_mem_mib() {{ echo "${{FAKE_TOT:-143771}} ${{FAKE_USED:-10000}}"; }}
LAQ_TEACHER_MODEL=m LAQ_TEACHER_CACHE_ROOT=c LAQ_TEACHER_LAYER=18 LAQ_TEACHER_DTYPE=bf16 LAQ_TEACHER_ATTN=sdpa
TEACHER_MAX_WAIT=30 TEACHER_RC=75 TEACHER_SERVER_WAIT_S=${{TEACHER_SERVER_WAIT_S:-30}} TEACHER_SERVER_PY={T}/fake_ts.py
split_xml() {{ echo {T}/routes.xml; }}; split_ck() {{ echo {T}/out/ck.json; }}
declare -A SLOT_PID
cleanup() {{ for p in "${{SLOT_PID[@]}}"; do kill -TERM "$p" 2>/dev/null; done; wait; }}
{funcs("teacher funcs")}
{funcs("funcs")}
{body}
"""
    open(os.path.join(T, "h.sh"), "w").write(sh)
    e = dict(os.environ, LEDGER=os.path.join(tmp, "ledger"), FAKE_COUNT=os.path.join(T, "count"), FAKE_TS_PIDFILE=os.path.join(T, "ts.pid"),
             FAKE_EVAL_PIDFILE=os.path.join(T, "eval.pid"), **(env or {}))
    t0 = time.time()
    r = subprocess.run(["bash", os.path.join(T, "h.sh")], capture_output=True, text=True, env=e, timeout=300)
    calls = int(open(os.path.join(T, "count")).read()) if os.path.exists(os.path.join(T, "count")) else 0
    tsp = int(open(os.path.join(T, "ts.pid")).read()) if os.path.exists(os.path.join(T, "ts.pid")) else None
    evp = int(open(os.path.join(T, "eval.pid")).read()) if os.path.exists(os.path.join(T, "eval.pid")) else None
    return dict(T=T, log=r.stdout + r.stderr, rc=r.returncode, calls=calls, ts_pid=tsp, ev_pid=evp, sec=round(time.time() - t0, 1),
                mark=any(f.startswith("TEACHER_SERVER_FAILED_fold") for f in os.listdir(os.path.join(T, "out"))))   # 재검토: fold 별 표식


def alive(pid):
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
        st = open(f"/proc/{pid}/stat").read().split()[2]
        return st != "Z"
    except (OSError, FileNotFoundError):
        return False


def socks_left(log):
    m = re.search(r"소켓 (/tmp/laqts_\w+)/teacher.sock", log)
    return m and os.path.exists(m.group(1))


BODY_RUN = ('claim_out_fold; gpu_reserve 1; echo "LEDGER_LINES=$(wc -l < $GPU_LEDGER_DIR/gpu$GPU.ledger)"; '
            'start_teacher_server; echo "TS_PG=$TS_PG"; run_split 0 0; echo "RS_RC=$?"')


def ledger_lines(tmp):
    f = os.path.join(tmp, "ledger", "gpu9.ledger")
    return [l for l in open(f).read().splitlines() if l.strip()] if os.path.exists(f) else []

with tempfile.TemporaryDirectory(prefix="ts_script_", dir=os.environ.get("TMPDIR")) as tmp:
    print("(S1) 정상", flush=True)
    h = harness(tmp, "S1", BODY_RUN, port=42000)
    check("run_split rc 0·평가기 1 회", "RS_RC=0" in h["log"] and h["calls"] == 1, f"calls {h['calls']} rc {h['rc']}")
    check("셸 종료 뒤 교사 서버 프로세스 없음(EXIT 트랩, PGID)", not alive(h["ts_pid"]) and "교사 서버 그룹" in h["log"] and "정리됨" in h["log"])
    check("소켓 폴더 삭제", not socks_left(h["log"]))
    check("표식 없음·셸 rc 0", not h["mark"] and h["rc"] == 0, f"rc {h['rc']}")
    m = re.search(r"pid=pgid (\d+)", h["log"])
    check("(재검토) TS_PG = 띄운 서버 PID(즉시 잡음)", m and int(m.group(1)) == h["ts_pid"], f"{m and m.group(1)} vs {h['ts_pid']}")
    check("(재검토) 실행 중 장부 1 줄 → 끝나면 내 줄 반납(0 줄)", "LEDGER_LINES=1" in h["log"] and ledger_lines(tmp) == [] and "예약 반납" in h["log"],
          str(ledger_lines(tmp)))

    print("(S2) 평가 중 교사 서버 그룹 소멸", flush=True)
    h = harness(tmp, "S2", BODY_RUN, dict(FAKE_TS_MODE="die_after", FAKE_TS_DIE_AFTER="20", FAKE_EVAL_MODE="long"), port=42400)
    check("run_split rc 3·평가기 호출 1 회(재시작 없음)", "RS_RC=3" in h["log"] and h["calls"] == 1, f"calls {h['calls']}")
    check("평가기(자기 PID) 종료됨·120 s 기다리지 않음", not alive(h["ev_pid"]) and h["sec"] < 75, f"{h['sec']} s")
    check("[중단][교사 서버] 로그 + 표식 파일", "[중단][교사 서버]" in h["log"] and h["mark"])
    print("    " + "\n    ".join(l for l in h["log"].splitlines() if "교사 서버" in l)[:1500])

    print("(S3) 평가기 rc 75(클라이언트 치명 종료)", flush=True)
    h = harness(tmp, "S3", BODY_RUN, dict(FAKE_EVAL_MODE="rc75"), port=42800)
    check("run_split rc 3·평가기 1 회·표식", "RS_RC=3" in h["log"] and h["calls"] == 1 and h["mark"] and "rc 75" in h["log"], f"calls {h['calls']}")
    check("셸 종료 뒤 서버 정리", not alive(h["ts_pid"]) and not socks_left(h["log"]))

    print("(S4) 서버 기동 뒤 die", flush=True)
    h = harness(tmp, "S4", 'start_teacher_server; echo "TS_PG=$TS_PG"; die "시험용 중단"; echo NOT_REACHED', port=43200)
    check("셸 rc 1·이후 줄 안 감", h["rc"] == 1 and "NOT_REACHED" not in h["log"])
    check("EXIT 트랩이 서버 PGID 정리·소켓 폴더 삭제", not alive(h["ts_pid"]) and not socks_left(h["log"]) and "정리됨" in h["log"])

    print("(S5) 서버 적재 중 종료", flush=True)
    h = harness(tmp, "S5", 'start_teacher_server; echo NOT_REACHED', dict(FAKE_TS_MODE="die_load"), port=43600)
    check("die(rc 1)·'적재·예열 중 종료됨'", h["rc"] == 1 and "적재·예열 중 종료됨" in h["log"] and "NOT_REACHED" not in h["log"]
          and h["sec"] < 30, f"{h['sec']} s")
    check("소켓 폴더 삭제", not socks_left(h["log"]))

    print("(S6) 이전 실패 표식", flush=True)
    os.makedirs(os.path.join(tmp, "S6", "out"), exist_ok=True)
    open(os.path.join(tmp, "S6", "out", "TEACHER_SERVER_FAILED_foldA"), "w").write("x\n")
    h = harness(tmp, "S6", 'start_teacher_server; echo NOT_REACHED', port=44000)
    check("서버 안 띄우고 die", h["rc"] == 1 and h["ts_pid"] is None and "실패 표식" in h["log"])

    # ---------------- 재검토 추가
    import threading
    print("(S8) 두 fold 동시(같은 GPU 장부): fold A 서버가 평가 중 죽음, fold B 정상", flush=True)
    res = {}

    def run_fold(fold, env, port):
        e2 = dict(env, FOLD=fold)
        res[fold] = harness(tmp, f"S8{fold}", BODY_RUN + '; sleep 2', e2, port=port)
    ths = [threading.Thread(target=run_fold, args=("A", dict(FAKE_TS_MODE="die_after", FAKE_TS_DIE_AFTER="20", FAKE_EVAL_MODE="long"), 45000)),
           threading.Thread(target=run_fold, args=("B", dict(FAKE_TS_LOAD_S="4"), 45400))]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    A, B = res["A"], res["B"]
    mA = os.path.exists(os.path.join(A["T"], "out", "TEACHER_SERVER_FAILED_foldA"))
    check("fold A: rc 3·표식 TEACHER_SERVER_FAILED_foldA(자기 폴더)", "RS_RC=3" in A["log"] and mA)
    check("fold B: rc 0·표식 없음(A 실패에 안 멈춤)", "RS_RC=0" in B["log"] and B["rc"] == 0
          and not any(f.startswith("TEACHER_SERVER_FAILED") for f in os.listdir(os.path.join(B["T"], "out"))), B["log"][-300:])
    check("두 fold 장부 동시 예약(둘째 실행이 본 줄 수 2)", "LEDGER_LINES=2" in A["log"] + B["log"], f"A {re.findall('LEDGER_LINES=.', A['log'])} B {re.findall('LEDGER_LINES=.', B['log'])}")
    check("둘 다 끝난 뒤 장부 비어 있음·서버 둘 다 없음", ledger_lines(tmp) == [] and not alive(A["ts_pid"]) and not alive(B["ts_pid"]), str(ledger_lines(tmp)))

    print("(S9) 장부 과잉 할당 거부 / 죽은 줄 정리", flush=True)
    holder = subprocess.Popen(["sleep", "300"])
    st = open(f"/proc/{holder.pid}/stat").read().rsplit(") ", 1)[1].split()[19]
    os.makedirs(os.path.join(tmp, "ledger"), exist_ok=True)
    open(os.path.join(tmp, "ledger", "gpu9.ledger"), "w").write(f"{holder.pid} {st} {100 * 1024} 10000 other_run\n999999 1 {80 * 1024} 0 dead_run\n")
    h = harness(tmp, "S9a", 'claim_out_fold; gpu_reserve 1; echo NOT_REACHED', port=46000)
    check("다른 실행 예약 100 GiB + 내 51 GiB > 용량 → die·서버 안 띄움", h["rc"] == 1 and "예약 부족" in h["log"] and "NOT_REACHED" not in h["log"]
          and h["ts_pid"] is None, re.sub(r".*(예약 부족[^\n]*).*", r"\1", h["log"], flags=re.S)[:300])
    check("죽은 실행 줄(999999)은 정리, 산 줄은 유지", [l.split()[0] for l in ledger_lines(tmp)] == [str(holder.pid)], str(ledger_lines(tmp)))
    holder.kill(); holder.wait()
    h = harness(tmp, "S9b", 'claim_out_fold; gpu_reserve 2; echo "RES=$GPU_RES_MIB"', port=46400)
    check("그 실행이 끝나면 같은 요청 통과(예약 63 GiB), 끝나면 반납", "RES=64512" in h["log"] and ledger_lines(tmp) == [], h["log"][-200:])

    print("(S10) 다른 fold 가 쓰던 결과 폴더", flush=True)
    os.makedirs(os.path.join(tmp, "S10", "out"), exist_ok=True)
    open(os.path.join(tmp, "S10", "out", "TEACHER_FOLD"), "w").write("A\n")
    h = harness(tmp, "S10", 'claim_out_fold; echo NOT_REACHED', dict(FOLD="B"), port=46800)
    check("fold B 가 fold A 폴더 → die", h["rc"] == 1 and "fold A 가 쓰고" in h["log"] and "NOT_REACHED" not in h["log"])

    print("(S7) 실제 클라이언트 build() 치명 종료", flush=True)
    team = os.path.join(LB, "team_code")
    sock = os.path.join(tmp, "s7.sock")
    FAKE_PROTO = r"""
import os, sys
sys.path.insert(0, %r)
from multiprocessing.connection import Listener
import laq_teacher_client_b2d_20261118 as C
mode = sys.argv[2]
L = Listener(sys.argv[1], family="AF_UNIX", authkey=b"k7")
info = dict(proto=C.PROTO, fold="A", model_dir=os.path.realpath(%r), layer=18 if mode != "layer" else 17, dtype="bf16", attn="sdpa",
            gen_batch=16, fwd_batch=4, cache_check=dict(ok=True), pid=os.getpid(), pad_mode="replica", max_wait=30.0)
c = L.accept()
m = c.recv(); c.send(dict(ok=True, info=info))
if mode == "eof":
    m = c.recv(); c.close()
import time; time.sleep(2)
""" % (team, tmp)
    open(os.path.join(tmp, "fake_proto.py"), "w").write(FAKE_PROTO)
    CLIENT = r"""
import os, sys
sys.path.insert(0, %r)
from PIL import Image
import laq_teacher_client_b2d_20261118 as C
t = C.build("cpu")
print("BUILT", flush=True)
im = [Image.new("RGB", (16, 9))] * 6
t(1.0, cams=im, cams_prev=im, prev_available=True, tick_data=dict(command=4, pos=[0.0, 0.0], target_xy=[0.0, 10.0], compass=0.0), ego=(0.0, 0.0, 0.0))
print("CALLED", flush=True)
""" % team
    open(os.path.join(tmp, "client.py"), "w").write(CLIENT)

    def run_client(mode, fatal="1"):
        mk = os.path.join(tmp, f"fatal_{mode}_{fatal}.jsonl")
        sp = None
        if mode != "nosrv":
            if os.path.exists(sock):
                os.unlink(sock)
            sp = subprocess.Popen([sys.executable, os.path.join(tmp, "fake_proto.py"), sock, mode], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            for _ in range(50):
                if os.path.exists(sock):
                    break
                time.sleep(0.1)
        env = dict(os.environ, LAQ_TEACHER_SERVER_SOCKET=sock, LAQ_TEACHER_FOLD="A", LAQ_TEACHER_MODEL=tmp, LAQ_TEACHER_SERVER_AUTHKEY="k7",
                   LAQ_TEACHER_CONNECT_TIMEOUT_S="3", LAQ_TEACHER_FATAL_EXIT=fatal, LAQ_TEACHER_FATAL_MARKER=mk, CUDA_VISIBLE_DEVICES="")
        r = subprocess.run([sys.executable, os.path.join(tmp, "client.py")], capture_output=True, text=True, env=env, timeout=120)
        if sp:
            sp.kill(); sp.wait()
        recs = [json.loads(l) for l in open(mk)] if os.path.exists(mk) else []
        return r, recs

    for mode, what in (("nosrv", "서버 없음(연결 시한 3 s)"), ("layer", "hello layer 17 ≠ 18"), ("eof", "추론 중 연결 끊김")):
        r, recs = run_client(mode)
        check(f"{what}: rc 75·치명 기록 1 줄·예외 traceback 없음", r.returncode == 75 and len(recs) == 1 and "Traceback" not in r.stderr,
              f"rc {r.returncode} rec {recs[0]['error'][:100] if recs else None}" + ("" if r.returncode == 75 else " stderr " + r.stderr[-250:].replace(chr(10), " | ")))
    r, recs = run_client("layer", fatal="0")
    check("LAQ_TEACHER_FATAL_EXIT=0: 예외(TeacherServerError)·rc 1·기록 없음", r.returncode == 1 and "TeacherServerError" in r.stderr and not recs,
          f"rc {r.returncode}")

print(f"\n[결과] FAIL {len(FAIL)}: {FAIL}" if FAIL else "\n[결과] 모두 PASS")
sys.exit(1 if FAIL else 0)

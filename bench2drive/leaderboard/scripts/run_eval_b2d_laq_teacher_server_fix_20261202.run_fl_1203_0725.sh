#!/bin/bash
# 수정(2026-12-02): 새 파일 — run_eval_b2d_laq_teacher_server_fix_20261130.sh(sha256 4d3eaa6055a3…)의 사본(원본·실행 중 사본 무변경).
#   바뀐 곳은 '# 수정(2026-12-02)' 표시, 보호 장치의 '남의 GPU 프로세스' 판정 오검출 원인 수정 한 가지:
#   원인: is_b2d_proc 가 /proc/<pid>/cmdline 만 봤다. 끝나는 중인 우리 프로세스(경로를 다 돈 평가기, stop_server 가 TERM 한
#   CarlaUE4-Linux-Shipping)는 커널 do_exit 에서 exit_mm(주소 공간 해제 → cmdline 이 빈 문자열) 뒤 exit_files(/dev/nvidia* 닫기 →
#   CUDA/Vulkan 문맥 해제, 수 초~30 s)가 오므로 그동안 nvidia-smi 에는 남고 cmdline 은 비어 '남의 것'으로 판정됐다
#   (12-01 23:12 s7 평가기 종료 → s6 중단, 12-02 07:02 s4 평가기 종료 → s1·s2·s3 중단; 로그의 pid 목록이 빈 것은 기록 때 다시 조회해서).
#   수정: cmdline 이 비면 끝나는 중에도 남는 /proc/<pid>/stat·comm 으로 판정 — 이 실행기($$)의 자손(평가기·교사 서버) 또는 comm CarlaUE4*.
#   /proc/<pid> 가 이미 없으면 2 s 뒤 nvidia-smi 를 다시 봐서 여전히 목록에 있으면(식별 불가) 남의 것으로 본다.
#   남의 것으로 판정한 pid 는 판정 시점의 상세(comm·ppid·상태·cmdline)를 $OUT/FOREIGN_GPU_PROC.detail 에 남기고 로그도 그 내용을 쓴다.
# 수정(2026-11-30): 새 파일 — run_eval_b2d_laq_teacher_server_20261126.sh(sha256 d4fcea5a…61ff)의 사본(원본 무변경). 에이전트 수정 선택·220 실행용
#   (docs/b2d_agent_fix_20261130.md). 바뀐 곳은 '# 수정(2026-11-30)' 표시:
#   (1) 보호 장치(평가 중 SERVER_POLL_S 마다, 그리고 CARLA·새 조각 기동 전): STOP 파일($CTRL_DIR/STOP) → 자기 평가기·CARLA 정리, rc 6(재개 가능);
#       자기 로그의 VK_ERROR_DEVICE_LOST → 정리, $OUT/DEVICE_LOST, rc 4; 내 GPU 에 B2D 평가 프로세스(평가기·교사 서버·CARLA)가 아닌
#       연산 프로세스(학습 등)가 보이면 → CARLA 즉시 정리, $OUT/FOREIGN_GPU_PROC, rc 5. 보호 장치로 멈추면 재시작·집계 안 함.
#   (2) 기본 에이전트 = hipad_b2d_laq_teacher_fixlog_agent_20261130.py(원 교사 에이전트 + 디코더 수정 진단 기록; 원 디코더면 기록 없음).
#   (3) 사용자 xml 도 경로 수를 EXPECT 로 잡아 부분집합 집계(--subset).
# 수정(2026-11-26): 새 파일 — run_eval_b2d_laq_teacher_server_20261118.sh(sha256 e1a5d87f…48af)의 사본. 원본은 fold A 가 쓰던 실행기라 편집하지 않는다.
#   fold A·B 공용(fold·GPU·포트·결과 폴더는 지금처럼 환경변수로; GPU1 은 B2D_ALLOW_GPU=1). 바뀐 곳은 '# 수정(2026-11-26)' 표시, 세 가지:
#   (1) 교사 서버 = laq_teacher_server_b2d_20261126.py(토크나이저 스레드 경합 "Already borrowed" 수정판, fold A 11-26 03:32 중단 원인).
#       사전 점검의 서버 모듈 import 도 같은 파일로.
#   (2) cleanup() 의 인자 없는 'wait' 가 조각 서브셸뿐 아니라 교사 서버(이 셸의 백그라운드 자식)까지 기다려, 교사 실패로 중단할 때
#       실행기가 영원히 멈추고 EXIT 트랩(서버 종료·GPU 장부 반납)이 돌지 않았다(11-26 03:32 뒤 실행기 1979404·서버 1979521 이 GPU2 39 GB 를
#       쥔 채 남음). → 조각 서브셸 PID 만 기다린다.
#   (3) 사전 점검이 서버 파일에 tok_lock 수정이 들어 있는지 확인한다.
# 수정(2026-11-18, 검토): 새 파일 — 교사 서버 판. 원본 run_eval_b2d_laq_teacher_e3_nuim.sh(sha256 c50c3bd6…)에 사전 실행 사본
#   run_eval_b2d_laq_teacher_dryrun_20261118.sh 의 두 변경(OUT_ROOT, CPU 상한)을 더한 것을 바탕으로, 에이전트 안 교사(laq_teacher_builder_b2d)
#   대신 실행 전체가 함께 쓰는 교사 서버 1 개(laq_teacher_server_b2d_20261118.py, 같은 GPU)와 클라이언트(laq_teacher_client_b2d_20261118)를 쓴다.
#   바뀐 곳은 모두 '# 수정(2026-11-18, 검토)' 표시. 요지(docs/b2d_teacher_server_20261118.md §6):
#   (1) 교사 서버를 setsid(자기 프로세스 그룹)로 띄우고 소켓이 생길 때까지(서버는 소켓을 열기 전 16 행 예열로 최대 메모리를 이미 잡음)
#       기다린 뒤에 GPU 여유 메모리를 잰다 → NEED_GB_PER_TASK 는 에이전트(학생 ≈ 1.3 GiB)+CARLA(≤ 9 GB) 몫 12 GB.
#   (2) EXIT 트랩: 서버 기동 뒤 어떤 die·정상 종료·INT/TERM 이든 서버를 자기 PGID 로 TERM(30 s 뒤 KILL)하고 소켓·소켓 폴더를 지운다.
#   (3) 평가 중 교사 서버 감시: 서버 그룹이 사라지거나 에이전트가 교사 오류로 rc 75 로 끝나면(클라이언트가 경로 기록 전에 프로세스째 종료)
#       자기 평가기 PID 를 끝내고 [중단][교사 서버] 를 크게 남기고 $OUT/TEACHER_SERVER_FAILED 표식을 쓴 뒤 재시작·집계 없이 전체 rc 3 으로 끝낸다.
#   (4) 시한: 클라이언트 LAQ_TEACHER_TIMEOUT_S=540 < 평가기 에이전트 감시 600 s(--timeout 기본값, 이 스크립트는 넘기지 않음).
# 수정(2026-11-18, 재검토): (5) fold 마다 따로: 기본 RUN_NAME 에 fold 를 넣고(…_server_fold<A|B>), 결과 폴더에 fold 를 적어 다른 fold 가 같은 폴더를 쓰면 거부,
#       실패 표식도 fold 별(TEACHER_SERVER_FAILED_fold<F>) — fold A 실패가 fold B 를 멈추지 않는다.
#   (6) GPU 예약 장부: $GPU_LEDGER_DIR/gpu<N>.ledger(flock)에 실행마다 예약량(교사 서버 TS_GB + 동시 경로 × NEED_GB_PER_TASK)을 적고,
#       서버 기동 전에 [총량 − 여유 GPU_MARGIN_GB − 장부 밖 사용량 − 다른 실행 예약 합] ≥ 내 예약 인지 확인, EXIT 때 내 줄을 지운다.
#       H200 1 장(140.4 GiB) 기준 용량: 교사 서버 2 개(2 × 39 = 78) + 경로 합 5 개(5 × 12 = 60) = 138 ≤ 140.4 − 2. 그보다 많으면 fold 를 다른 GPU 로.
#   (7) 교사 서버 PID 를 띄운 즉시 TS_PG 로 잡는다(PGID 확인은 뒤에) — EXIT 트랩이 처음부터 서버를 안다.
#   (8) HIPAD_DAF_DETERMINISTIC=1 고정(NAVSIM 과 같은 결정적 평가: 학생 변형 집약 순전파를 고정 순서 확장으로). 사전 점검이 $PY = 3.10 과,
#       에이전트와 같은 경로(config plugin_dir import)로 결정적 확장 .so 가 실제로 적재되는지 확인하고 그 경로를 로그에 남긴다.
# (아래는 사전 실행 사본의 머리말 그대로)
# 수정(2026-11-18): 새 파일 — 사전 실행용 사본. 원본 run_eval_b2d_laq_teacher_e3_nuim.sh 에 제안 diff(docs/b2d_closedloop_watchdog_20261118.diff:
#   서버 감시 + NEED_GB_PER_TASK 50)를 적용한 run_eval_b2d_laq_teacher_e3_nuim.proposed_20261118.sh 와 같고, 다음 두 가지만 더했다:
#   (1) 결과 폴더를 OUT_ROOT 로 바꿀 수 있다(기본은 원본과 같은 evaluation/$RUN_NAME). (2) CPU 스레드 상한 OMP/MKL/OPENBLAS = 4.
# 수정(2026-11-09): 새 파일 — B2D 폐쇄루프(CARLA 0.9.15) 실행 스크립트: 교사 에이전트 + E3·nuImages·E2 학생(stage2 test_e3_nuim).
#   옛 run_evaluation_b2d_laq.sh(옛 CARLA 경로·GPU1·옛 에이전트·옛 config)는 그대로 두고 새로 만든다.
#   ⚠ 폐쇄루프 평가 기동은 사용자 승인 사항(CLAUDE.md). 먼저 DRYRUN=1 로 점검만 할 것(CARLA·GPU 를 쓰지 않음).
#
#   구성: CARLA 서버(start_carla_gpu.sh, -graphicsadapter=$GPU, 이 호스트는 adapter 번호 = nvidia-smi 번호 — 11-04 확인)
#         + leaderboard_evaluator(HiP-AD 사본 — 미리 띄운 서버에 접속하는 판) + 에이전트 hipad_b2d_laq_teacher_agent.py
#         + 교사 빌더 LAQ_TEACHER_BUILDER=laq_teacher_builder_b2d:build (병합 교사, 캐시 _meta 대조).
#   파이썬 = hipad_bw(hipad_env.sh) + carla cp310 모듈(/home1/irteam/data-vol1/carla/pylib_cp310). cwd = 저장소(config plugin_dir 상대경로).
#   경로 집합: ROUTE_SET=dev10(10 경로, 먼저) → b2d220(220 경로; dev10 완료 표식이 있어야 시작, FORCE_220=1 로만 우회).
#   220 분할: NUM_SPLITS=N 이면 경로 순서대로 연속 N 조각(s<k>of<N>.xml), SPLITS="0 3 5" 로 이번에 돌릴 조각 지정(기본 전부),
#             PARALLEL=P 개를 동시에(각각 CARLA 서버 1 개 + 에이전트 1 개). 조각별 checkpoint json 으로 재개(RESUME).
#   포트: 슬롯 s 의 시작 후보 = BASE_PORT + 200·s (RPC P, 스트리밍 P+1, 보조 P+2), TM = BASE_TM_PORT + 200·s.
#         후보가 사용 중(ss -ltn)이거나 다른 실행이 잠갔으면(flock $LOCK_DIR/carla_port_P.lock) +200 씩 옮긴다. 평가기도 TM 포트는 find_free_port 로 다시 고른다.
#   서버·평가기 충돌(시뮬레이터 crash) 시: 서버 프로세스 그룹 TERM(30 s 뒤 KILL)·포트 해제 확인 → 새 서버 → 같은 checkpoint 로 재개.
#   수정(2026-11-18): 평가 중 CARLA 서버 그룹이 죽으면(예: VK_ERROR_DEVICE_LOST) 평가기는 접속 재시도(600 s × 20 회 ≈ 3.3 h)로 멈춰 있으므로
#     5 s 마다 서버 그룹 생존을 확인해, 사라지면 평가기를 TERM(20 s 뒤 KILL)하고 위 재시작 규칙으로 넘긴다(SERVER_POLL_S).
#     재시작 전 b2d_ckpt_tool.py prep: checkpoint 백업(logs/n<N>/*.ckpt_before_<실행시각>_try<a>.json — 덮어쓰일 기록 보존) +
#     평가기가 재개 대상으로 보지 않는 'Agent couldn't be set up'·'sensors were invalid' 경로로 progress 되돌림(건너뛰기 방지, *.resume.log).
#     MAX_RESTARTS = 진전(최종 기록 수 증가) 없는 재시작 허용 횟수. 같은 RUN_NAME·조각 동시 실행은 flock(locks/)으로 막는다.
#   결과: evaluation/$RUN_NAME/<set>/{routes,ckpt,logs}/n<N>/ (조각 수별), save/, score_n<N>/. 집계는 이번 NUM_SPLITS 조각 0..N-1 의
#     checkpoint 만 복사해 읽는다(tools/eval_b2d_laq_closedloop.py, 분모 = 경로 수 고정, 기반시설 실패가 있으면 점수 안 냄; 실패 시 DONE 안 씀).
#     AGG_ONLY=1 = 실행 없이 집계만.
#
#   예상 소요(추정, 미측정 — 첫 Dev10 에서 다시 잴 것):
#     경로당 시뮬레이션 ≈ 60–100 s(1,200–2,000 틱). 교사 = 0.5 s 마다 HF generate 547 토큰 + 2 차 순전파 ≈ 9.4 s/호출(NAVSIM 같은 경로 H200 배치 1 실측,
#     docs/latency/navsim_idle_20261105.md §1b; 복제 배치 16 은 문법 처리 ×16 으로 ≈ 11 s 추정) → 120–200 호출 ≈ 20–37 분.
#     렌더링 6 캠 1.31 FPS(GPU2 공유 실측) → 15–25 분. 학생 ≈ 0.1 s/틱 → 2–4 분. 합 ≈ 40–65 분/경로.
#     Dev10 ≈ 7–11 h(PARALLEL=1) / ≈ 3–5 h(PARALLEL=3). 220 ≈ 6–10 일(PARALLEL=1) / ≈ 2.5–4 일(PARALLEL=3–4; 렌더링·교사가 같은 GPU 를 나눠 써 선형 단축 아님).
set -u
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
ts() { date '+%F %T'; }
die() { echo "[$(ts)] [중단] $*" >&2; exit 1; }
log() { echo "[$(ts)] $*"; }
gpu_mem_mib() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d ','; }   # 수정(2026-11-18, 재검토): GPU 예약 장부용(시험은 가짜로 바꿈)

# ---------------------------------------------------------------- 변수
ROUTE_SET=${ROUTE_SET:-dev10}                     # dev10 | b2d220 | <routes xml 경로>
GPU=${GPU:-2}                                     # B2D 전용 GPU2(CLAUDE.md 배정)
# RUN_NAME 은 아래 LAQ_TEACHER_FOLD 뒤에서 정한다   # 수정(2026-11-18, 재검토)
CFG=${CFG:-$R/configs/b2d/v2_teacher/stage2/test_e3_nuim.py}
CKPT=${CKPT:-$R/results/hipad_b2d_laq_v2_teacher_stage2_e3_nuim/iter_176064_ema.pth}   # 체크포인트는 아직 없음 — 변수로 바꿔 쓴다
export LAQ_TEACHER_FOLD=${LAQ_TEACHER_FOLD:-}    # A|B (필수 — 폐쇄루프 교사 fold 는 사용자 결정 B-C12(b))
RUN_NAME=${RUN_NAME:-hipad_b2d_laq_v2_teacher_stage2_e3_nuim_server_fold${LAQ_TEACHER_FOLD}}   # 수정(2026-11-18, 재검토): fold 별 기본 이름(두 fold 동시 실행 시 OUT·LDIR·표식·잠금 분리)
export LAQ_TEACHER_MODEL=${LAQ_TEACHER_MODEL:-${LAQ_TEACHER_FOLD:+$R/results/vla_teacher/b2d/b2d_merged_fold${LAQ_TEACHER_FOLD}_qa}}
export LAQ_TEACHER_LAYER=${LAQ_TEACHER_LAYER:-18}
export LAQ_TEACHER_DTYPE=${LAQ_TEACHER_DTYPE:-bf16}
export LAQ_TEACHER_ATTN=${LAQ_TEACHER_ATTN:-sdpa}
export LAQ_TEACHER_CACHE_ROOT=${LAQ_TEACHER_CACHE_ROOT:-$R/data/bench2drive/laq_cache}
export LAQ_TEACHER_GEN_BATCH=${LAQ_TEACHER_GEN_BATCH:-}   # 비우면 캐시 _meta 의 batch(캐시와 같은 배치 크기로 복제)
export LAQ_TEACHER_FWD_BATCH=${LAQ_TEACHER_FWD_BATCH:-}
export LAQ_TEACHER_BUILDER=laq_teacher_client_b2d_20261118:build   # 수정(2026-11-18, 검토): 에이전트 안 교사 대신 서버 클라이언트
export LAQ_TEACHER_TIMEOUT_S=${LAQ_TEACHER_TIMEOUT_S:-540}           # 수정(2026-11-18, 검토): 요청 1 회 시한 < 평가기 에이전트 감시 600 s
export LAQ_TEACHER_CONNECT_TIMEOUT_S=${LAQ_TEACHER_CONNECT_TIMEOUT_S:-120}  # 수정(2026-11-18, 검토): 서버는 평가기보다 먼저 떠 있으므로 짧게
export LAQ_TEACHER_FATAL_EXIT=1                                     # 수정(2026-11-18, 검토): 교사 오류 → 에이전트 프로세스 rc 75(경로 기록 안 남김)
TEACHER_RC=75                                                       # 수정(2026-11-18, 검토): 클라이언트 FATAL_RC 와 같아야 함
TEACHER_SERVER_WAIT_S=${TEACHER_SERVER_WAIT_S:-900}                 # 수정(2026-11-18, 검토): 서버 적재+예열 대기 한도(실측 적재 ≈ 1 분 + 예열 ≈ 1 분)
TEACHER_SERVER_PY=$R/bench2drive/leaderboard/team_code/laq_teacher_server_b2d_20261126.py   # 수정(2026-11-18, 검토) # 수정(2026-11-26): 토크나이저 경합 수정판
TS_GB=${TS_GB:-39}                                                  # 수정(2026-11-18, 재검토): 교사 서버 예약(실측 최대 예약 37.93 GiB + CUDA 문맥)
GPU_MARGIN_GB=${GPU_MARGIN_GB:-2}                                   # 수정(2026-11-18, 재검토): GPU 총량에서 남겨 둘 여유
GPU_LEDGER_DIR=${GPU_LEDGER_DIR:-/tmp/claude-500/b2d_gpu_ledger}    # 수정(2026-11-18, 재검토): 실행 간 공유 GPU 예약 장부(flock)
export HIPAD_DAF_DETERMINISTIC=1                                    # 수정(2026-11-18, 재검토): 결정적 평가(학생 변형 집약 순전파 고정 순서, NAVSIM 과 같은 규약)
TEACHER_MAX_WAIT=${TEACHER_MAX_WAIT:-30}                            # 수정(2026-11-18, 검토): 서버 배치 모으기 대기(s)
NUM_SPLITS=${NUM_SPLITS:-1}
SPLITS=${SPLITS:-all}
PARALLEL=${PARALLEL:-1}
BASE_PORT=${BASE_PORT:-30000}
BASE_TM_PORT=${BASE_TM_PORT:-50000}
PORT_STRIDE=200
NEED_GB_PER_TASK=${NEED_GB_PER_TASK:-12}          # 수정(2026-11-18, 검토): 50 → 12. 교사(≈ 38 GB)는 서버 1 개로 빠졌고 여유 메모리는 서버 예열 뒤에 잰다. 학생 에이전트 예약 1.33 GiB(실측) + CARLA ≤ 9 GB
MAX_RESTARTS=${MAX_RESTARTS:-5}
SERVER_WAIT_S=${SERVER_WAIT_S:-300}
FORCE_220=${FORCE_220:-0}
DRYRUN=${DRYRUN:-0}                               # 1 = 점검만(CARLA·GPU 안 씀, 결과는 임시 폴더)
CARLA_ROOT_0915=/home1/irteam/data-vol1/carla/CARLA_0.9.15
CARLA_PYLIB=/home1/irteam/data-vol1/carla/pylib_cp310
START_CARLA=/home1/irteam/data-vol1/carla/tools/start_carla_gpu.sh
LOCK_DIR=${LOCK_DIR:-/home1/irteam/data-vol1/carla/.port_locks}
DEV10_XML=/home1/irteam/data-vol1/src/Bench2Drive/leaderboard/data/drivetransformer_bench2drive_dev10.xml
B2D220_XML=$R/bench2drive/leaderboard/data/bench2drive220.xml
TEAM_AGENT=${TEAM_AGENT:-$R/bench2drive/leaderboard/team_code/hipad_b2d_laq_teacher_fixlog_agent_20261130.py}   # 수정(2026-11-30)
CTRL_DIR=${CTRL_DIR:-$R/results/b2d_agent_fix_20261130}   # 수정(2026-11-30): STOP 위치   # 수정(2026-11-20): 주차 래퍼 에이전트 등으로 바꿀 수 있게 환경변수 허용(기본 종전과 같음)
EVALUATOR=$R/bench2drive/leaderboard/leaderboard/leaderboard_evaluator.py

CKPT_TOOL=$R/bench2drive/leaderboard/scripts/b2d_ckpt_tool.py
AGG_ONLY=${AGG_ONLY:-0}                           # 1 = 실행 없이 집계만(이미 끝난 조각들; DRYRUN=1 과 함께면 DRY_DIR 안에서)

# ---------------------------------------------------------------- 점검(조건이 안 되면 진행하지 않음)
case "$GPU" in
    2) ;;
    0) [ "${HIPAD_ALLOW_GPU0:-0}" = 1 ] || die "GPU0 은 공용 — HIPAD_ALLOW_GPU0=1 일 때만" ;;
    *) [ "${B2D_ALLOW_GPU:-}" = "$GPU" ] || die "GPU$GPU 는 B2D 배정이 아님(B2D=GPU2). 꼭 써야 하면 B2D_ALLOW_GPU=$GPU (사용자 확인 뒤)" ;;
esac
case "$LAQ_TEACHER_FOLD" in A|B) ;; *) die "LAQ_TEACHER_FOLD=A|B 를 정해야 한다(폐쇄루프 교사 fold — 결정 B-C12(b))" ;; esac
[ -f "$CFG" ] || die "config 없음: $CFG"
for v in "$CFG" "$CKPT" "$RUN_NAME"; do case "$v" in *+*) die "'+' 가 든 경로/이름은 쓸 수 없다(TEAM_CONFIG 구분자): $v" ;; esac; done
case "$ROUTE_SET" in
    dev10) XML=$DEV10_XML; SET_TAG=dev10; EXPECT=10 ;;
    b2d220) XML=$B2D220_XML; SET_TAG=b2d220; EXPECT=220 ;;
    *.xml) XML=$ROUTE_SET; SET_TAG=custom_$(basename "$ROUTE_SET" .xml); EXPECT=$(grep -c '<route ' "$ROUTE_SET" 2>/dev/null) ;;   # 수정(2026-11-30)
    *) die "ROUTE_SET=$ROUTE_SET (dev10 | b2d220 | <xml>)" ;;
esac
[ -f "$XML" ] || die "경로 파일 없음: $XML"
[[ "$NUM_SPLITS" =~ ^[1-9][0-9]*$ ]] && [[ "$PARALLEL" =~ ^[1-9][0-9]*$ ]] && [[ "$MAX_RESTARTS" =~ ^[0-9]+$ ]] \
    || die "NUM_SPLITS·PARALLEL 은 양의 정수, MAX_RESTARTS 는 0 이상 정수"
# 교사 캐시 대조: 기본은 필수. LAQ_TEACHER_CACHE_ROOT=none 이면 빌더가 대조를 생략(경고)한다 — 스크립트도 같은 뜻으로 허용(비권장).
cache_ok=1
if [ "$LAQ_TEACHER_CACHE_ROOT" = none ]; then
    log "[경고] LAQ_TEACHER_CACHE_ROOT=none — 교사 캐시 _meta 대조 생략(학습 캐시와 설정 불일치를 못 잡음, 스모크 전용)"
elif [ ! -d "$LAQ_TEACHER_CACHE_ROOT/context" ]; then
    cache_ok=0
fi
if [ "$DRYRUN" = 1 ]; then
    OUT=${DRY_DIR:-$(mktemp -d -t b2d_cl_dry_XXXX)}/$RUN_NAME/$SET_TAG
    log "DRYRUN — 결과 폴더 대신 $OUT (evaluation/ 는 건드리지 않음)"
    [ -f "$CKPT" ] || log "[경고] 학생 체크포인트 없음: $CKPT (DRYRUN 이라 계속)"
    [ -f "$LAQ_TEACHER_MODEL/teacher_meta.json" ] || log "[경고] 병합 교사 없음: $LAQ_TEACHER_MODEL (DRYRUN 이라 계속)"
    [ $cache_ok = 1 ] || log "[경고] 교사 캐시 없음: $LAQ_TEACHER_CACHE_ROOT (DRYRUN 이라 계속)"
else
    OUT=${OUT_ROOT:-$R/evaluation/$RUN_NAME}/$SET_TAG   # 수정(2026-11-18): OUT_ROOT 지정 가능
    if [ "$AGG_ONLY" != 1 ]; then
        [ -f "$CKPT" ] || die "학생 체크포인트 없음: $CKPT"
        [ -f "$LAQ_TEACHER_MODEL/teacher_meta.json" ] || die "병합 교사 없음: $LAQ_TEACHER_MODEL"
        [ $cache_ok = 1 ] || die "교사 캐시 없음: $LAQ_TEACHER_CACHE_ROOT/context (_meta 대조용). 대조 없이 쓰려면 LAQ_TEACHER_CACHE_ROOT=none — 비권장"
        [ -f "$START_CARLA" ] || die "CARLA 기동 스크립트 없음: $START_CARLA"
        [ -x "$CARLA_ROOT_0915/CarlaUE4.sh" ] || die "CARLA 0.9.15 없음: $CARLA_ROOT_0915"
    fi
fi
if [ "$SET_TAG" = b2d220 ] && [ "$FORCE_220" != 1 ] && [ "$AGG_ONLY" != 1 ]; then
    [ -f "$R/evaluation/$RUN_NAME/dev10/DONE" ] || [ "$DRYRUN" = 1 ] \
        || die "Dev10 완료 표식 없음($R/evaluation/$RUN_NAME/dev10/DONE) — ROUTE_SET=dev10 을 먼저(우회는 FORCE_220=1)"
fi

# 실행 환경(hipad_bw + carla cp310). hipad_env.sh 는 cd 를 저장소로 한다.
source /home1/irteam/data-vol1/hipad_env.sh
cd "$R" || die "cd $R"
PY=$(command -v python)
export CARLA_ROOT=$CARLA_ROOT_0915
export PYTHONPATH=$CARLA_PYLIB:$CARLA_ROOT/PythonAPI/carla:$R/bench2drive/leaderboard:$R/bench2drive/leaderboard/team_code:$R/bench2drive/scenario_runner:$R${PYTHONPATH:+:$PYTHONPATH}
export SCENARIO_RUNNER_ROOT=$R/bench2drive/scenario_runner LEADERBOARD_ROOT=$R/bench2drive/leaderboard CHALLENGE_TRACK_CODENAME=SENSORS
export IS_BENCH2DRIVE=True PLANNER_TYPE=traj OPENBLAS_CORETYPE=SkylakeX TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}   # 수정(2026-11-18): CPU 상한
export CUDA_DEVICE_ORDER=PCI_BUS_ID              # CUDA 번호 = nvidia-smi 번호(= CARLA -graphicsadapter 번호)
TEAM_CONFIG="$CFG+$CKPT+$RUN_NAME"

# 조각 수마다 하위 폴더(n<N>) — 다른 NUM_SPLITS 로 돌린 checkpoint 와 섞여 집계되지 않게.
NT=n$NUM_SPLITS
RDIR=$OUT/routes/$NT CDIR=$OUT/ckpt/$NT LDIR=$OUT/logs/$NT
mkdir -p "$RDIR" "$CDIR" "$LDIR" "$OUT/save" "$OUT/locks" || die "mkdir $OUT"
split_xml() { echo "$RDIR/${SET_TAG}_s$1of$NUM_SPLITS.xml"; }
split_ck()  { echo "$CDIR/${SET_TAG}_s$1of$NUM_SPLITS.json"; }
ALL_K=($(seq 0 $((NUM_SPLITS - 1))))             # 숫자 순서(glob 사전순 s10 < s2 문제를 피함)
ALL_XML=(); for k in "${ALL_K[@]}"; do ALL_XML+=("$(split_xml "$k")"); done

# ---------------------------------------------------------------- 경로 분할(연속 조각, 재실행 시 같은 내용인지 확인)
CUDA_VISIBLE_DEVICES="" "$PY" - "$XML" "$NUM_SPLITS" "$RDIR" "$SET_TAG" "${EXPECT:-0}" <<'EOF' || die "경로 분할 실패"
import os, sys
import xml.etree.ElementTree as ET
xml, n, out, tag, expect = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5])
tree = ET.parse(xml)
root = tree.getroot()
routes = list(root.iter("route"))
ids = [r.get("id") for r in routes]
if len(set(ids)) != len(ids):
    sys.exit(f"route id 중복: {xml}")
if expect and len(ids) != expect:
    sys.exit(f"{xml}: 경로 {len(ids)} != 기대 {expect}")
if n > len(routes):
    sys.exit(f"NUM_SPLITS {n} > 경로 수 {len(routes)}")
b = [len(routes) * k // n for k in range(n + 1)]
seen = []
for k in range(n):
    new = ET.Element(root.tag, root.attrib)
    for r in routes[b[k]:b[k + 1]]:
        new.append(r)
    data = ET.tostring(new, encoding="unicode")
    p = os.path.join(out, f"{tag}_s{k}of{n}.xml")
    if os.path.exists(p):
        if open(p).read() != data:
            sys.exit(f"{p} 가 이미 있고 내용이 다르다(분할을 바꾸면 재개 checkpoint 와 어긋남) — 새 RUN_NAME 을 쓰거나 직접 확인")
    else:
        open(p + ".tmp", "w").write(data); os.replace(p + ".tmp", p)
    seen += [r.get("id") for r in routes[b[k]:b[k + 1]]]
if seen != ids:
    sys.exit("분할 합집합 ≠ 원본")
print(f"[분할] {xml}: {len(ids)} 경로 → {n} 조각 {[b[k + 1] - b[k] for k in range(n)]}")
EOF

# ---------------------------------------------------------------- 사전 점검(파이썬 import·config·경로 파싱, CPU)
PRE_LOG="$LDIR/preflight_$(date +%Y%m%d_%H%M%S).log"
TEACHER_RC=$TEACHER_RC CUDA_VISIBLE_DEVICES="" "$PY" - "$CFG" "$XML" "${ALL_XML[@]}" > "$PRE_LOG" 2>&1 <<'EOF'   # 수정(2026-11-18, 검토): TEACHER_RC 전달

import sys
cfg_path, xml, splits = sys.argv[1], sys.argv[2], sys.argv[3:]
import carla
print(f"[점검] carla {carla.__file__}")
import leaderboard.leaderboard_evaluator  # noqa: F401
from leaderboard.utils.route_parser import RouteParser
cfgs = RouteParser.parse_routes_file(xml, "")
print(f"[점검] 경로 파싱 {len(cfgs)} (마을 {sorted({str(c.town) for c in cfgs})})")
parts = [[c.name for c in RouteParser.parse_routes_file(x, "")] for x in splits]
assert sum(parts, []) == [c.name for c in cfgs], "분할 xml 을 평가기 파서로 읽은 경로 합(조각 번호 순) ≠ 원본"
print(f"[점검] 분할 xml {len(splits)} 개(조각 0..{len(splits) - 1} 순)를 평가기 파서로 읽음: {[len(q) for q in parts]}")
import hipad_b2d_laq_teacher_agent as A  # noqa: F401  (기반 에이전트·mmcv·torch import 포함)
import hipad_b2d_laq_teacher_fixlog_agent_20261130 as AF  # noqa: F401  수정(2026-11-30)
print(f"[점검] 진단 기록 에이전트 import OK ({AF.get_entry_point()})")
import laq_teacher_builder_b2d as TB
TB._mods()
import importlib, os  # 수정(2026-11-18, 검토): 클라이언트 모듈·진입점도 확인
_m, _f = os.environ["LAQ_TEACHER_BUILDER"].split(":")
CL = importlib.import_module(_m); assert callable(getattr(CL, _f)), os.environ["LAQ_TEACHER_BUILDER"]
assert CL.FATAL_RC == int(os.environ["TEACHER_RC"]), (CL.FATAL_RC, os.environ["TEACHER_RC"])
import laq_teacher_server_b2d_20261126 as SV   # 수정(2026-11-26): 수정판 서버
assert "tok_lock" in SV.BatchedTeacherB2D.__init__.__code__.co_names, "서버에 토크나이저 잠금 없음"   # 수정(2026-11-26)
assert SV.PROTO == CL.PROTO, (SV.PROTO, CL.PROTO)
print(f"[점검] 에이전트·교사 빌더 import OK ({A.get_entry_point()}, 교사 클라이언트 {CL.__file__}, 서버 {SV.__file__}, 프로토콜 {CL.PROTO})")
from mmcv import Config
cfg = Config.fromfile(cfg_path)
dec = cfg.model.head.onedecoder_head
assert dec.get("num_stream_groups") == 1, f"num_stream_groups {dec.get('num_stream_groups')} != 1 (폐쇄루프 뱅크와 불가)"
e2 = dec.get("ego_input_embed")
assert e2 is not None and int(e2["in_dims"]) == 4, f"E2 ego_input_embed {e2}"
assert any(p["type"] == "Collect" for p in cfg.inference_only_pipeline), "inference_only_pipeline 없음"
print(f"[점검] config OK: E2 {e2}, num_stream_groups 1, fp16 {cfg.get('fp16')}")
print(f"[점검] 계획 디코더 {dict(dec.plan_decoder)}")   # 수정(2026-11-30)
# 수정(2026-11-18, 재검토): 파이썬 3.10 + 결정적 DAF 확장이 에이전트와 같은 import 경로(config plugin_dir)로 실제 적재되는지
assert sys.version_info[:2] == (3, 10), f"python {sys.version_info[:3]} != 3.10 ({sys.executable})"
assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1", "HIPAD_DAF_DETERMINISTIC != 1"
_pm = ".".join(os.path.dirname(cfg.plugin_dir).split("/"))   # hipad_b2d_agent.setup 과 같은 모듈 이름 만들기
importlib.import_module(_pm)
_daf = sys.modules[_pm + ".ops.deformable_aggregation"]
_fwd = _daf._daf_det_forward()
assert _daf._daf_det_ext is not None and callable(_fwd)
print(f"[점검] python {sys.version.split()[0]} ({sys.executable}); 결정적 DAF 스위치 {os.environ['HIPAD_DAF_DETERMINISTIC']}, "
      f"연산 모듈 {_daf.__file__}, 결정적 확장 {_daf._daf_det_ext.__file__}")
EOF
pre_rc=$?
grep -E "^\[점검\]|Error|Traceback|assert" "$PRE_LOG"
[ $pre_rc = 0 ] || die "사전 점검 실패(rc $pre_rc) — $PRE_LOG"

# ---------------------------------------------------------------- 조각 목록·포트·checkpoint 도구
if [ "$SPLITS" = all ]; then SPL=("${ALL_K[@]}"); else SPL=($SPLITS); fi
for k in "${SPL[@]}"; do [[ "$k" =~ ^[0-9]+$ ]] && [ "$k" -lt "$NUM_SPLITS" ] || die "SPLITS 의 $k 가 범위 밖(0..$((NUM_SPLITS - 1)))"; done
declare -A SLOT_PID
cleanup() {   # 조각 서브셸에 TERM → 각 서브셸 trap 이 자기 평가기와 자기 CARLA 프로세스 그룹만 끝낸다
    for p in "${SLOT_PID[@]}"; do kill -TERM "$p" 2>/dev/null; done
    for p in "${SLOT_PID[@]}"; do wait "$p" 2>/dev/null; done   # 수정(2026-11-26): 인자 없는 wait 는 교사 서버(백그라운드 자식)까지 기다려 영원히 멈췄다 — 조각 서브셸만
}
trap 'cleanup; exit 130' INT TERM

# >>> teacher funcs  수정(2026-11-18, 검토): 교사 서버 — 기동·정리(EXIT 트랩, 주 셸에서만)·생존 확인
#   (tools/verify_b2d/test_run_script_teacher_server_b2d_20261118.py 가 이 구간과 '# >>> funcs' 구간을 떼어 가짜 서버·평가기로 시험한다)
MAIN_PID=$BASHPID
TS_PG= TS_SOCK_DIR= TS_SOCK=
TS_FAIL_MARK=$OUT/TEACHER_SERVER_FAILED_fold$LAQ_TEACHER_FOLD   # 수정(2026-11-18, 재검토): fold 별 표식
claim_out_fold() {   # 수정(2026-11-18, 재검토): 결과 폴더 하나 = fold 하나. 다른 fold 가 이미 쓴 폴더면 거부
    local f=$OUT/TEACHER_FOLD
    if [ -e "$f" ]; then
        [ "$(cat "$f")" = "$LAQ_TEACHER_FOLD" ] || die "결과 폴더 $OUT 는 fold $(cat "$f") 가 쓰고 있다(지금 fold $LAQ_TEACHER_FOLD) — RUN_NAME/OUT_ROOT 를 fold 별로"
    else
        echo "$LAQ_TEACHER_FOLD" > "$f" || die "쓰기 실패 $f"
    fi
}
# GPU 예약 장부 — 줄 형식: <주 셸 pid> <그 pid 시작 시각(/proc stat 22 번째)> <예약 MiB> <장부 밖 사용량 MiB> <이름>
GPU_RES_MIB=
pid_start() { [ -r "/proc/$1/stat" ] && sed 's/.*) //' "/proc/$1/stat" | awk '{print $20}'; }
gpu_reserve() {   # $1 동시 경로 수
    local npr=$1   # 아래 'set --' 가 위치 인자를 덮으므로 먼저 보관
    mkdir -p "$GPU_LEDGER_DIR" && chmod 700 "$GPU_LEDGER_DIR" 2>/dev/null
    local led=$GPU_LEDGER_DIR/gpu$GPU.ledger need=$(( (TS_GB + NEED_GB_PER_TASK * npr) * 1024 )) me st tot used others=0 frec=0 fnow foreign avail l
    me=$MAIN_PID; st=$(pid_start "$me")
    exec 7>"$GPU_LEDGER_DIR/gpu$GPU.lock"; flock -w 120 7 || die "GPU 장부 잠금 120 s 대기 실패"
    touch "$led"; : > "$led.tmp"
    while read -r l; do   # 살아 있는 실행 줄만 남김(pid 재사용은 시작 시각으로 구분)
        set -- $l; [ $# -ge 5 ] || continue
        [ "$(pid_start "$1")" = "$2" ] && [ "$1" != "$me" ] || continue
        echo "$l" >> "$led.tmp"; others=$((others + $3)); [ "$4" -gt "$frec" ] && frec=$4
    done < "$led"
    read -r tot used < <(gpu_mem_mib)
    fnow=$(( used - others )); [ $fnow -lt 0 ] && fnow=0
    if [ -s "$led.tmp" ]; then foreign=$(( fnow > frec ? fnow : frec )); else foreign=$used; fi
    avail=$(( tot - GPU_MARGIN_GB * 1024 - foreign - others ))
    if [ $need -gt $avail ]; then
        mv "$led.tmp" "$led"; exec 7>&-
        die "GPU$GPU 예약 부족: 필요 $((need / 1024)) GiB(교사 서버 $TS_GB + 경로 $npr × $NEED_GB_PER_TASK) > 남은 $((avail / 1024)) GiB (총 $((tot / 1024)) − 여유 $GPU_MARGIN_GB − 장부 밖 $((foreign / 1024)) − 다른 실행 예약 $((others / 1024))). H200 1 장 = 교사 서버 2 + 경로 합 5 까지 — 나머지 fold 는 다른 GPU 로(장부 $led)"
    fi
    echo "$me $st $need $foreign ${RUN_NAME}_fold$LAQ_TEACHER_FOLD" >> "$led.tmp"; mv "$led.tmp" "$led"
    exec 7>&-
    GPU_RES_MIB=$need
    log "GPU$GPU 예약 $((need / 1024)) GiB (남은 $(( (avail - need) / 1024 )) GiB, 다른 실행 예약 $((others / 1024)), 장부 밖 $((foreign / 1024))) — $led"
}
gpu_release() {   # 내 줄만 지움(주 셸에서만)
    [ "$BASHPID" = "$MAIN_PID" ] && [ -n "$GPU_RES_MIB" ] || return 0
    local led=$GPU_LEDGER_DIR/gpu$GPU.ledger
    ( flock -w 60 7 || exit 1; grep -v "^$MAIN_PID " "$led" > "$led.tmp"; mv "$led.tmp" "$led" ) 7>"$GPU_LEDGER_DIR/gpu$GPU.lock" \
        && echo "[$(ts)] GPU$GPU 예약 반납($((GPU_RES_MIB / 1024)) GiB)" >&2
    GPU_RES_MIB=
}
stop_teacher_server() {   # 자기 PGID 만: TERM → 30 s 안에 안 사라지면 KILL. 소켓 파일·폴더 삭제.
    [ "$BASHPID" = "$MAIN_PID" ] || return 0      # 조각 서브셸(백그라운드)에서는 하지 않음
    if [ -n "$TS_PG" ]; then
        local w=0
        kill -TERM -- -"$TS_PG" 2>/dev/null
        while kill -0 -- -"$TS_PG" 2>/dev/null; do
            sleep 1; w=$((w + 1))
            [ $w -ge 30 ] && { echo "[$(ts)] 교사 서버 그룹 $TS_PG 가 30 s 뒤에도 남음 — KILL" >&2; kill -KILL -- -"$TS_PG" 2>/dev/null; sleep 2; break; }
        done
        kill -0 -- -"$TS_PG" 2>/dev/null && echo "[$(ts)] [경고] 교사 서버 그룹 $TS_PG KILL 뒤에도 남음" >&2 \
            || echo "[$(ts)] 교사 서버 그룹 $TS_PG 정리됨" >&2
        TS_PG=
    fi
    [ -n "$TS_SOCK" ] && rm -f "$TS_SOCK"
    [ -n "$TS_SOCK_DIR" ] && rmdir "$TS_SOCK_DIR" 2>/dev/null
    TS_SOCK= TS_SOCK_DIR=
}
trap 'stop_teacher_server; gpu_release' EXIT   # 수정(2026-11-18, 재검토): 예약 반납 추가
teacher_alive() { [ -n "$TS_PG" ] && kill -0 -- -"$TS_PG" 2>/dev/null; }
teacher_failed() {   # $1 사유 — 크게 남기고 표식 파일(집계·DONE 은 이 표식이 있으면 하지 않음)
    echo "[$(ts)] [중단][교사 서버] $1" | tee -a "$TS_FAIL_MARK" >&2
    echo "  ↳ 교사 없이 경로를 채점하지 않는다. 서버 로그 ${TS_LOG:-?}, 클라이언트 치명 기록 ${LAQ_TEACHER_FATAL_MARKER:-?}" | tee -a "$TS_FAIL_MARK" >&2
}
start_teacher_server() {
    [ -e "$TS_FAIL_MARK" ] && die "이전 교사 서버 실패 표식 $TS_FAIL_MARK 가 있다 — 원인 확인 후 직접 지우고 다시(재개 checkpoint 에 그 시도의 기록이 있는지도 확인)"
    TS_SOCK_DIR=$(mktemp -d /tmp/laqts_XXXXXX) || die "소켓 폴더 생성 실패"
    chmod 700 "$TS_SOCK_DIR"; TS_SOCK=$TS_SOCK_DIR/teacher.sock      # AF_UNIX 경로 108 자 한도 — $OUT 아래는 길어서 /tmp 짧은 경로
    TS_LOG=$LDIR/teacher_server_$(date +%Y%m%d_%H%M%S)
    export LAQ_TEACHER_FATAL_MARKER=$TS_LOG.client_fatal.jsonl
    export LAQ_TEACHER_SERVER_AUTHKEY=${LAQ_TEACHER_SERVER_AUTHKEY:-$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')}   # 실행마다 새 인증키
    local ca=(--fold "$LAQ_TEACHER_FOLD" --model "$LAQ_TEACHER_MODEL" --socket "$TS_SOCK" --cache_root "$LAQ_TEACHER_CACHE_ROOT"
              --layer "$LAQ_TEACHER_LAYER" --dtype "$LAQ_TEACHER_DTYPE" --attn "$LAQ_TEACHER_ATTN" --max_wait "$TEACHER_MAX_WAIT"
              --max_batch "${TEACHER_MAX_BATCH:-0}" --log "$TS_LOG.jsonl")
    CUDA_VISIBLE_DEVICES=$GPU setsid nohup "$PY" "$TEACHER_SERVER_PY" "${ca[@]}" \
        > "$TS_LOG.log" 2>&1 < /dev/null &
    TS_PG=$!   # 수정(2026-11-18, 재검토): 띄운 즉시 PID 를 PGID 로 잡는다(이 셸은 작업 제어가 없어 자식이 그룹 장이 아니므로 setsid 는 fork 없이 새 세션 = 자기 PID)
    local sp=$TS_PG w=0 pg
    sleep 1
    pg=$(ps -o pgid= -p "$sp" 2>/dev/null | tr -d ' ')
    if [ -n "$pg" ] && [ "$pg" != "$sp" ]; then   # 확인: 다르면 자기 PID 만 끝내고 중단
        kill -TERM "$sp" 2>/dev/null; TS_PG=; die "교사 서버 PGID $pg != PID $sp — 자기 PID 에 TERM, 로그 $TS_LOG.log"
    fi
    log "교사 서버 기동 pid=pgid $TS_PG (GPU$GPU, fold $LAQ_TEACHER_FOLD, 소켓 $TS_SOCK, 로그 $TS_LOG.log) — 적재·예열 대기(최대 ${TEACHER_SERVER_WAIT_S}s)"
    until [ -S "$TS_SOCK" ]; do
        teacher_alive || { tail -20 "$TS_LOG.log" >&2; die "교사 서버가 적재·예열 중 종료됨 — $TS_LOG.log"; }
        sleep 5; w=$((w + 5))
        [ $w -ge "$TEACHER_SERVER_WAIT_S" ] && die "교사 서버 소켓이 ${TEACHER_SERVER_WAIT_S}s 안에 안 생김 — $TS_LOG.log (EXIT 트랩이 서버를 끝냄)"
    done
    log "교사 서버 준비(${w}s): $(grep -m1 '\[teacher-server\] warmup' "$TS_LOG.log")"
    export LAQ_TEACHER_SERVER_SOCKET=$TS_SOCK
}
# <<< teacher funcs

# >>> guard funcs  수정(2026-11-30) / 수정(2026-12-02): 끝나는 중인 우리 프로세스 판정
GUARD_MAIN_PID=$$   # 수정(2026-12-02): 실행기 최상위 셸(조각 서브셸에서도 $$ 는 이 값) — 자손 판정 기준
B2D_CMD_RE="leaderboard_evaluator\.py|laq_teacher_server_b2d|CarlaUE4"
proc_stat4() {   # 수정(2026-12-02): $1 pid → "상태 ppid pgrp session"(끝나는 중·좀비도 읽힘), 없으면 rc 1
    local s; s=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
    s=${s##*) }; set -- $s; echo "$1 $2 $3 $4"
}
is_desc_of_main() {   # 수정(2026-12-02): $1 pid 가 GUARD_MAIN_PID 의 자손인가(ppid 사슬, 최대 64 단)
    local p=$1 n=0 st
    while [ -n "$p" ] && [ "$p" -gt 1 ] && [ $n -lt 64 ]; do
        [ "$p" = "$GUARD_MAIN_PID" ] && return 0
        st=$(proc_stat4 "$p") || return 1; set -- $st; p=$2; n=$((n + 1))
    done
    return 1
}
is_b2d_proc() {   # 우리 B2D 평가 프로세스(평가기·교사 서버·CARLA)인가 — 명령줄로 판단
    local c cm   # 수정(2026-12-02)
    c=$(tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null)   # 수정(2026-12-02)
    if [ -n "$c" ]; then echo "$c" | grep -Eq "$B2D_CMD_RE"; return; fi   # 수정(2026-12-02): 살아 있는 프로세스 — 종전과 같은 판정
    # 수정(2026-12-02): cmdline 이 비었다 = 커널 스레드가 아니면 exit_mm 이 끝난(끝나는 중·좀비) 프로세스. stat·comm 은 회수 전까지 남는다.
    cm=$(cat "/proc/$1/comm" 2>/dev/null) || return 1
    case "$cm" in CarlaUE4*) return 0 ;; esac            # 수정(2026-12-02): CARLA 본체(comm 'CarlaUE4-Linux-', 15 자 절단)
    is_desc_of_main "$1"                                  # 수정(2026-12-02): 이 실행기의 평가기·교사 서버(comm 'python')
}
describe_pid() {   # 수정(2026-12-02): 판정 시점 상세 — pid(comm, 상태, ppid, pgid, sid, cmdline 앞 120 자)
    local st cm c; st=$(proc_stat4 "$1") || { echo "$1(/proc 없음)"; return; }
    cm=$(cat "/proc/$1/comm" 2>/dev/null); c=$(tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null | cut -c1-120)
    set -- "$1" $st; echo "$1(comm=$cm st=$2 ppid=$3 pgid=$4 sid=$5 cmd='${c:-<빈>}')"
}
gpu_apps_on_mine() {   # 수정(2026-12-02): 내 GPU 의 연산 프로세스 pid 목록
    local u p g; u=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader | head -1)
    nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | tr -d ' ' | while IFS=, read -r p g; do
        [ "$g" = "$u" ] && echo "$p"
    done
}
foreign_on_gpu() {
    local p gone="" now   # 수정(2026-12-02)
    for p in $(gpu_apps_on_mine); do   # 수정(2026-12-02)
        if [ ! -e "/proc/$p" ]; then gone="$gone $p"; continue; fi   # 수정(2026-12-02): 조회와 읽기 사이에 회수됨 → 아래서 다시 확인
        is_b2d_proc "$p" || echo "$p"
    done
    if [ -n "$gone" ]; then   # 수정(2026-12-02): 2 s 뒤에도 목록에 있는데 /proc 에 없으면 식별 불가 → 남의 것으로 본다
        sleep 2; now=" $(gpu_apps_on_mine | tr '\n' ' ') "
        for p in $gone; do case "$now" in *" $p "*) [ -e "/proc/$p" ] || echo "$p" ;; esac; done
    fi
}
vk_lost_count() { grep -l "VK_ERROR_DEVICE_LOST" "$LDIR"/*.carla_try*.log "$LDIR"/*.eval.log 2>/dev/null | wc -l; }
guard_check() {   # 0 계속, 6 STOP, 4 DEVICE_LOST, 5 남의 GPU 프로세스
    [ -f "$CTRL_DIR/STOP" ] && { echo 6; return; }
    [ "$(vk_lost_count)" -gt 0 ] && { echo 4; return; }
    local f   # 수정(2026-12-02)
    if [ "$DRYRUN" != 1 ]; then   # 수정(2026-12-02): 판정한 그 시점의 상세를 남긴다(기록 때 다시 조회하면 이미 사라져 빈 목록이 됨)
        f=$(foreign_on_gpu)
        [ -n "$f" ] && { echo "[$(date '+%F %T')] $(for p in $f; do describe_pid "$p"; done | tr '\n' ' ')" >> "$OUT/FOREIGN_GPU_PROC.detail"; echo 5; return; }
    fi
    echo 0
}
# <<< guard funcs
# >>> funcs (tools/verify_b2d/test_run_script_ckpt_b2d.py 가 이 구간을 그대로 떼어 가짜 서버·평가기로 시험한다)
port_busy() { ss -ltnH 2>/dev/null | awk '{print $4}' | grep -Eq "[:.]($1|$(($1 + 1))|$(($1 + 2))|$2)\$"; }
ck_tool() { CUDA_VISIBLE_DEVICES="" "$PY" "$CKPT_TOOL" "$@"; }
PORT_FREE_WAIT_S=${PORT_FREE_WAIT_S:-120}
MAP_LOAD_WAIT_S=${MAP_LOAD_WAIT_S:-20}
SIM_FAIL_LIMIT=${SIM_FAIL_LIMIT:-3}       # 같은 경로 연속 'Simulation crashed' 이 횟수면 그 조각 중단(서버 일시 문제 여지를 둠)
AGENT_FAIL_LIMIT=${AGENT_FAIL_LIMIT:-2}   # 같은 경로 연속 'Agent crashed'·'Agent couldn't be set up' 이 횟수면 중단(에이전트 쪽은 재시작으로 잘 안 풀림)
SERVER_POLL_S=${SERVER_POLL_S:-5}        # 수정(2026-11-18): 평가 중 CARLA 서버 그룹 생존 확인 주기(초)

stop_server() {  # $1 PGID(비면 kill 생략) $2 RPC 포트 $3 TM 포트 — TERM → 30 s 안에 그룹이 안 사라지면 KILL → 포트 해제 확인(항상, 최대 PORT_FREE_WAIT_S)
    local pg=$1 w=0
    if [ -n "$pg" ]; then
        kill -TERM -- -"$pg" 2>/dev/null
        while kill -0 -- -"$pg" 2>/dev/null; do
            sleep 1; w=$((w + 1))
            if [ $w -ge 30 ]; then log "서버 그룹 $pg 가 30 s 뒤에도 남음 — KILL"; kill -KILL -- -"$pg" 2>/dev/null; sleep 3; break; fi
        done
        kill -0 -- -"$pg" 2>/dev/null && log "[경고] 서버 그룹 $pg KILL 뒤에도 남음"
    fi
    w=0
    while port_busy "$2" "$3"; do
        [ $w = 0 ] && log "포트 $2(+1,+2)/TM $3 사용 중 — 해제 대기(최대 ${PORT_FREE_WAIT_S}s)"
        sleep 2; w=$((w + 2))
        [ $w -ge "$PORT_FREE_WAIT_S" ] && { log "[중단] 포트 $2(+1,+2)/TM $3 이 ${PORT_FREE_WAIT_S}s 뒤에도 사용 중 — ss -ltnp 로 확인"; return 1; }
    done
    return 0
}

run_split() {  # $1 조각 번호, $2 슬롯 — 서버 기동·평가·재시작. 자기 서버 프로세스 그룹만 죽인다.
    local k=$1 slot=$2 P TMP j=0
    local xml ck L
    xml=$(split_xml "$k"); ck=$(split_ck "$k"); L="$LDIR/${SET_TAG}_s${k}of${NUM_SPLITS}"
    # 같은 RUN_NAME·조각 동시 실행 방지(fd 8; 서버·평가기에는 넘기지 않음)
    exec 8>"$OUT/locks/${NT}_s$k.lock"
    flock -n 8 || { log "[s$k] 같은 RUN_NAME·조각($OUT, $NT s$k)이 이미 실행 중 — 중단"; return 1; }
    while :; do   # 포트 + 잠금(fd 9)
        P=$((BASE_PORT + PORT_STRIDE * (slot + j))); TMP=$((BASE_TM_PORT + PORT_STRIDE * (slot + j)))
        [ $j -gt 50 ] && { log "[s$k] 빈 포트 없음"; return 1; }
        if [ "$DRYRUN" = 1 ]; then port_busy $P $TMP || break
        else
            mkdir -p "$LOCK_DIR"; exec 9>"$LOCK_DIR/carla_port_$P.lock"
            if flock -n 9 && ! port_busy $P $TMP; then break; fi
            exec 9>&-
        fi
        j=$((j + PARALLEL))
    done
    log "[s$k] 포트 RPC $P(+1,+2) TM $TMP, 경로 $(grep -c '<route ' "$xml"), checkpoint $ck"
    if [ "$DRYRUN" = 1 ]; then log "[s$k] DRYRUN — 서버·평가기 기동 안 함"; return 0; fi
    local a=0 noprog=0 st pg= epid= rc ok0 ok1 bk pp prc cur_fail rep rid kind key n lim
    local rts; rts=$(date +%Y%m%d_%H%M%S)   # 백업 이름에 실행 시각 — 다음 실행이 이전 백업을 덮어쓰지 않게
    local -A streak=() nstreak=()           # "route_id 종류" → 연속 기반시설 실패 횟수(바로 앞 시도까지)
    trap '[ -n "$epid" ] && kill -TERM "$epid" 2>/dev/null; [ -n "$pg" ] && kill -KILL -- -"$pg" 2>/dev/null; exit 143' TERM INT
    while :; do
        # 재시작 전(가장 먼저): 원본 바이트 보존(파싱 전) + 평가기가 건너뛸 기반시설 실패 경로로 progress 되돌림(바꾼 내용은 로그)
        bk="$L.ckpt_before_${rts}_try$a.json"; pp="$L.ckpt_prepped_${rts}_try$a.json"
        ck_tool prep "$ck" "$bk" 2>&1 | tee -a "$L.resume.log"; prc=${PIPESTATUS[0]}
        [ "$prc" = 0 ] || { log "[s$k][중단] checkpoint prep 실패(rc $prc; 잘린/깨진 json?) — 평가기 안 띄움. 원본 바이트 $bk, 로그 $L.resume.log"; return 1; }
        st=$(ck_tool state "$ck" 2>>"$L.resume.log") || { log "[s$k][중단] checkpoint 읽기 실패($ck) — 평가기 안 띄움, $L.resume.log 확인"; return 1; }
        [ "$st" = done ] && { log "[s$k] 완료"; return 0; }
        [ $noprog -gt "$MAX_RESTARTS" ] && break
        rm -f "$pp"; [ -f "$ck" ] && cp "$ck" "$pp"
        ok0=$(ck_tool ok "$ck" 2>>"$L.resume.log")
        [[ "$ok0" =~ ^[0-9]+$ ]] || { log "[s$k][중단] 최종 기록 수(ok0)를 못 읽음('$ok0') — 평가기 안 띄움"; return 1; }
        log "[s$k] 시도 $a(진전 없는 재시작 $noprog/$MAX_RESTARTS): $st"
        stop_server "" $P $TMP || return 1   # 기동 전: 포트가 비었는지 항상 확인(다른 프로세스가 잡았으면 대기, 안 풀리면 중단)
        GUARD_RC=$(guard_check); [ "$GUARD_RC" = 0 ] || { log "[s$k] 보호 장치 rc $GUARD_RC — CARLA 기동 안 함"; return "$GUARD_RC"; }   # 수정(2026-11-30)
        pg=$(bash "$START_CARLA" "$GPU" "$P" "$L.carla_try$a.log" 8>&- 9>&-) || { log "[s$k] CARLA 기동 실패"; pg=; noprog=$((noprog + 1)); a=$((a + 1)); sleep 30; continue; }
        local w=0; until (exec 3<>/dev/tcp/127.0.0.1/$P) 2>/dev/null; do
            sleep 5; w=$((w + 5)); [ $w -ge "$SERVER_WAIT_S" ] && break
        done
        if [ $w -ge "$SERVER_WAIT_S" ]; then
            log "[s$k] CARLA 포트 $P 가 ${SERVER_WAIT_S}s 안에 안 열림 — 서버 종료 후 재시도"
            stop_server "$pg" $P $TMP || return 1; pg=; noprog=$((noprog + 1)); a=$((a + 1)); continue
        fi
        sleep "$MAP_LOAD_WAIT_S"   # 맵 적재 여유(업스트림 evaluator 의 기동 후 대기와 같은 용도)
        ROUTES="$xml" SAVE_PATH="$OUT/save" CHECKPOINT_ENDPOINT="$ck" ROUTES_SUBSET="${SET_TAG}_s${k}" \
        LAQ_TEACHER_LOG="$L.teacher.jsonl" CUDA_VISIBLE_DEVICES=$GPU \
            "$PY" "$EVALUATOR" --routes="$xml" --repetitions=1 --track=SENSORS --checkpoint="$ck" \
            --debug-checkpoint="$L.live.txt" --agent="$TEAM_AGENT" --agent-config="$TEAM_CONFIG" --debug=0 --record= \
            --resume=True --port=$P --traffic-manager-port=$TMP --gpu-rank=$GPU >> "$L.eval.log" 2>&1 8>&- 9>&- &
        epid=$!  # 수정(2026-11-18): 원래 같은 줄의 앞부분(감시 루프를 넣으려고 나눔)
        # 수정(2026-11-18): 서버 감시 — 평가기가 도는 동안 CARLA 서버 그룹이 사라지면 평가기를 끝내 이 시도를 마친다(재시작 규칙으로).
        local tdead=0   # 수정(2026-11-18, 검토)
        local gnow=0   # 수정(2026-11-30)
        while kill -0 "$epid" 2>/dev/null; do  # 수정(2026-11-18)
            gnow=$(guard_check)   # 수정(2026-11-30): STOP·VK·남의 GPU 프로세스
            if [ "$gnow" != 0 ]; then   # 수정(2026-11-30)
                log "[s$k][보호] rc $gnow (6 STOP, 4 VK_ERROR_DEVICE_LOST, 5 남의 GPU 프로세스 $([ "$gnow" = 5 ] && tail -1 "$OUT/FOREIGN_GPU_PROC.detail" 2>/dev/null)) — 자기 평가기 $epid·CARLA 그룹 $pg 정리"   # 수정(2026-11-30) # 수정(2026-12-02): 판정 시점 상세
                kill -TERM "$epid" 2>/dev/null   # 수정(2026-11-30)
                [ "$gnow" = 6 ] || { [ -n "$pg" ] && kill -KILL -- -"$pg" 2>/dev/null; }   # 수정(2026-11-30): 4·5 는 CARLA 즉시 정리
                local wg=0; while kill -0 "$epid" 2>/dev/null && [ $wg -lt 20 ]; do sleep 1; wg=$((wg + 1)); done   # 수정(2026-11-30)
                kill -0 "$epid" 2>/dev/null && kill -KILL "$epid" 2>/dev/null   # 수정(2026-11-30)
                break   # 수정(2026-11-30)
            fi   # 수정(2026-11-30)
            if ! teacher_alive; then   # 수정(2026-11-18, 검토): 교사 서버 그룹 소멸 → 자기 평가기 종료, 재시작 없이 실패
                tdead=1
                log "[s$k][중단][교사 서버] 교사 서버 그룹 $TS_PG 가 평가 중 사라짐 — 평가기 $epid TERM(경로 채점 안 함)"
                kill -TERM "$epid" 2>/dev/null
                local wt=0; while kill -0 "$epid" 2>/dev/null && [ $wt -lt 20 ]; do sleep 1; wt=$((wt + 1)); done
                kill -0 "$epid" 2>/dev/null && { log "[s$k] 평가기 $epid 가 20 s 뒤에도 남음 — KILL"; kill -KILL "$epid" 2>/dev/null; }
                break
            fi
            if [ -n "$pg" ] && ! kill -0 -- -"$pg" 2>/dev/null; then  # 수정(2026-11-18): 서버 프로세스 그룹 소멸(빈 PGID 는 판정 안 함 — 검토 반영)
                log "[s$k] CARLA 서버 그룹 $pg 가 평가 중 종료됨(서버 로그 $L.carla_try$a.log) — 평가기 $epid TERM"  # 수정(2026-11-18)
                echo "[$(date '+%F %T')] 시도 $a: 평가 중 서버 그룹 $pg 종료 → 평가기 종료" >> "$L.resume.log"  # 수정(2026-11-18)
                kill -TERM "$epid" 2>/dev/null  # 수정(2026-11-18): 자기 평가기 PID 만
                local wk=0; while kill -0 "$epid" 2>/dev/null && [ $wk -lt 20 ]; do sleep 1; wk=$((wk + 1)); done  # 수정(2026-11-18)
                kill -0 "$epid" 2>/dev/null && { log "[s$k] 평가기 $epid 가 20 s 뒤에도 남음 — KILL"; kill -KILL "$epid" 2>/dev/null; }  # 수정(2026-11-18)
                break  # 수정(2026-11-18)
            fi  # 수정(2026-11-18)
            sleep "$SERVER_POLL_S"  # 수정(2026-11-18)
        done  # 수정(2026-11-18)
        wait "$epid"; rc=$?; epid=  # 수정(2026-11-18): 원래 'wait "$epid"; rc=$?; epid=' 와 같은 뜻(감시 루프 뒤로 옮김)
        log "[s$k] 평가기 종료 rc=$rc — 서버 그룹 $pg 종료"
        stop_server "$pg" $P $TMP || return 1; pg=
        if [ "$gnow" != 0 ]; then   # 수정(2026-11-30): 보호 장치로 끝낸 시도 — 재시작 안 함
            [ "$gnow" = 4 ] && echo "$(date '+%F %T') s$k 시도 $a" >> "$OUT/DEVICE_LOST"
            [ "$gnow" = 5 ] && echo "$(date '+%F %T') s$k 시도 $a" >> "$OUT/FOREIGN_GPU_PROC"
            echo "[$(date '+%F %T')] 시도 $a: 보호 장치 rc $gnow 로 중단(재개는 같은 명령, 진행 중 경로는 처음부터)" >> "$L.resume.log"
            return "$gnow"
        fi
        if [ $tdead = 1 ] || [ "$rc" = "$TEACHER_RC" ] || ! teacher_alive; then   # 수정(2026-11-18, 검토): 교사 실패 → 재시작·집계 없이 중단
            teacher_failed "조각 s$k 시도 $a: 평가기 rc $rc, 서버 생존 $(teacher_alive && echo 예 || echo 아니오) (평가기 로그 $L.eval.log)"
            local tf; tf=$(ck_tool fails "$pp" "$ck" 2>>"$L.resume.log")
            [ -n "$tf" ] && teacher_failed "이 시도에서 checkpoint 에 남은 기반시설 실패 기록(교사 실패 때문일 수 있음 — 재개 전 확인·제거): $(echo $tf)"
            echo "[$(date '+%F %T')] 시도 $a: 교사 서버 실패로 중단(rc $rc)" >> "$L.resume.log"
            return 3
        fi
        ck_tool diff "$bk" "$ck" 2>&1 | tee -a "$L.overwritten.log"
        # 같은 경로가 연속 시도에서 기반시설 실패면 재시작으로 안 풀리는 원인 — 한도: Simulation crashed 3 회, Agent crashed·Agent couldn't be set up(·센서 무효) 2 회
        cur_fail=$(ck_tool fails "$pp" "$ck" 2>>"$L.resume.log") || { log "[s$k][중단] checkpoint 읽기 실패(시도 뒤) — $L.resume.log"; return 1; }
        nstreak=(); rep=
        while read -r rid kind; do
            [ -n "$rid" ] || continue
            key="$rid $kind"; n=$(( ${streak[$key]:-0} + 1 )); nstreak[$key]=$n
            if [ "$kind" = sim ]; then lim=$SIM_FAIL_LIMIT; else lim=$AGENT_FAIL_LIMIT; fi
            [ "$n" -ge "$lim" ] && rep="$rep $rid($kind ${n}회)"
        done <<< "$cur_fail"
        streak=(); for key in "${!nstreak[@]}"; do streak[$key]=${nstreak[$key]}; done
        if [ -n "$rep" ]; then
            log "[s$k][중단] 같은 경로가 연속 기반시설 실패 한도 도달:$rep (한도 sim $SIM_FAIL_LIMIT·agent $AGENT_FAIL_LIMIT; 상태는 $ck, 원인은 $L.eval.log 의 해당 경로 traceback) — 원인 수정 전 재시작 안 함(건너뛰지 않음)"
            echo "[$(date '+%F %T')] 연속 기반시설 실패로 중단:$rep (시도 $a)" >> "$L.resume.log"
            return 1
        fi
        [ -n "$cur_fail" ] && log "[s$k] 이번 시도 기반시설 실패: $(echo $cur_fail)"
        ok1=$(ck_tool ok "$ck" 2>>"$L.resume.log")
        [[ "$ok1" =~ ^[0-9]+$ ]] || { log "[s$k][중단] 최종 기록 수(ok1)를 못 읽음('$ok1') — $L.resume.log"; return 1; }
        if [ "$ok1" -gt "$ok0" ]; then log "[s$k] 최종 기록 $ok0 → $ok1"; else noprog=$((noprog + 1)); log "[s$k] 진전 없음(최종 기록 $ok1) — 진전 없는 재시작 $noprog"; fi
        a=$((a + 1))
    done
    log "[s$k] 진전 없는 재시작 $MAX_RESTARTS 회 초과, 미완료: $st — 로그 $L.eval.log·$L.resume.log 확인(건너뛰지 않음, 집계 안 함)"; return 1
}
# <<< funcs

rc_all=0
if [ "$AGG_ONLY" != 1 ]; then
    # ------------------------------------------------------------ GPU 메모리
    if [ "$DRYRUN" != 1 ]; then
        claim_out_fold   # 수정(2026-11-18, 재검토)
        gpu_reserve $(( ${#SPL[@]} < PARALLEL ? ${#SPL[@]} : PARALLEL ))   # 수정(2026-11-18, 재검토): 서버 기동 전 장부 예약(동시 fold 과잉 할당 방지)
        start_teacher_server   # 수정(2026-11-18, 검토): 서버 적재·예열(최대 메모리 예약)을 마친 뒤에 여유 메모리를 잰다
        read -r tot used < <(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d ',')
        free_gb=$(( (tot - used) / 1024 ))
        np=$(( ${#SPL[@]} < PARALLEL ? ${#SPL[@]} : PARALLEL ))
        [ "$free_gb" -ge $((NEED_GB_PER_TASK * np)) ] || die "GPU$GPU 여유 ${free_gb} GiB < 필요 $((NEED_GB_PER_TASK * np)) GiB (동시 $np × $NEED_GB_PER_TASK) — 다른 작업 확인(nvidia-smi)"
        log "GPU$GPU 여유 ${free_gb} GiB(교사 서버 적재 뒤), 동시 $np"   # 수정(2026-11-18, 검토)
    fi
    log "시작: $SET_TAG ($XML) 조각 ${SPL[*]} / $NUM_SPLITS, 동시 $PARALLEL, GPU$GPU, 학생 $CKPT, 교사 $LAQ_TEACHER_MODEL(fold $LAQ_TEACHER_FOLD, layer $LAQ_TEACHER_LAYER), 결과 $OUT, HIPAD_DAF_DETERMINISTIC=$HIPAD_DAF_DETERMINISTIC"   # 수정(2026-11-18, 재검토)
    for k in "${SPL[@]}"; do
        while :; do   # 빈 슬롯 찾기
            GUARD_RC=$(guard_check); [ "$GUARD_RC" = 0 ] || { log "보호 장치 rc $GUARD_RC — 새 조각 안 띄움"; cleanup; exit "$GUARD_RC"; }   # 수정(2026-11-30)
            if [ "$DRYRUN" != 1 ] && { [ -e "$TS_FAIL_MARK" ] || ! teacher_alive; }; then   # 수정(2026-11-18, 검토): 교사 실패면 새 조각을 띄우지 않음
                teacher_alive || teacher_failed "새 조각 s$k 기동 전 교사 서버 그룹 $TS_PG 없음"
                cleanup; exit 3
            fi
            for s in $(seq 0 $((PARALLEL - 1))); do
                p=${SLOT_PID[$s]:-}
                if [ -z "$p" ] || ! kill -0 "$p" 2>/dev/null; then
                    [ -n "$p" ] && { wait "$p"; r=$?; [ $r = 0 ] || rc_all=$r; [ $r -ge 4 ] && [ $r -le 6 ] && { log "조각 보호 장치 rc $r — 정리"; cleanup; exit $r; }; }   # 수정(2026-11-30)
                    run_split "$k" "$s" & SLOT_PID[$s]=$!; break 2
                fi
            done
            sleep 10
        done
        [ "$DRYRUN" = 1 ] || sleep 30   # 서버 동시 기동을 피함
    done
    for s in "${!SLOT_PID[@]}"; do wait "${SLOT_PID[$s]}"; r=$?; [ $r = 0 ] || { rc_all=1; [ $r -ge 4 ] && [ $r -le 6 ] && rc_all=$r; }; done   # 수정(2026-11-30)
    GUARD_RC=$(guard_check); [ "$GUARD_RC" = 0 ] || { log "보호 장치 rc $GUARD_RC — 집계 안 함"; exit "$GUARD_RC"; }   # 수정(2026-11-30)
    if [ "$DRYRUN" != 1 ] && [ -e "$TS_FAIL_MARK" ]; then   # 수정(2026-11-18, 검토): 교사 실패가 있었으면 집계하지 않고 rc 3
        log "[중단][교사 서버] 실행 중 교사 서버 실패 — 집계·DONE 안 씀. $TS_FAIL_MARK 확인"; exit 3
    fi
    [ "$DRYRUN" = 1 ] || { stop_teacher_server; gpu_release; }   # 수정(2026-11-18, 재검토): 예약 반납 # 수정(2026-11-18, 검토): 평가가 끝났으면 집계 전에 서버 GPU 메모리 반납
    [ "$DRYRUN" = 1 ] && { log "DRYRUN 끝(rc $rc_all) — 결과 폴더 $OUT"; exit $rc_all; }
fi

# ---------------------------------------------------------------- 집계(전 조각 완료일 때만, 이번 NUM_SPLITS 의 조각 0..N-1 파일만)
all_done=1
for k in "${ALL_K[@]}"; do
    st=$(ck_tool state "$(split_ck "$k")"); [ "$st" = done ] || { all_done=0; log "[집계] 조각 s$k 미완료: $st"; }
done
if [ $all_done = 1 ] && [ -n "$EXPECT" ]; then
    AGG=$OUT/score_$NT
    rm -rf "$AGG.tmp"; mkdir -p "$AGG.tmp" || die "mkdir $AGG.tmp"
    for k in "${ALL_K[@]}"; do cp "$(split_ck "$k")" "$AGG.tmp/" || die "복사 실패 s$k"; done
    sub=; [ "$EXPECT" != 220 ] && sub=--subset
    set -o pipefail
    "$PY" tools/eval_b2d_laq_closedloop.py "$AGG.tmp" --expect "$EXPECT" $sub --write-merged 2>&1 | tee "$AGG.tmp/score.txt"
    agg_rc=$?
    set +o pipefail
    if [ $agg_rc = 0 ]; then
        rm -rf "$AGG"; mv "$AGG.tmp" "$AGG"; cp "$AGG/score.txt" "$OUT/score.txt"
        log "집계 OK — $AGG (조각 ${#ALL_K[@]} 개 파일만)"
        [ "$SET_TAG" = b2d220 ] || { date '+%F %T' > "$OUT/DONE"; log "완료 표식 $OUT/DONE"; }   # 수정(2026-11-30): dev10·사용자 xml
    else
        log "[집계 실패] rc $agg_rc — 점수·DONE 을 쓰지 않음(내용 $AGG.tmp/score.txt)"
        rc_all=1
    fi
else
    log "미완료 조각 있음 또는 사용자 xml — 집계 생략. 남은 조각을 SPLITS 로 다시 돌릴 것"
    [ $all_done = 1 ] || rc_all=1
fi
exit $rc_all

#!/bin/bash
# 보고서용 시험 묶음 (sv 컨테이너 안). 결과 → report/test_report/results/<태그>/
#   bash report/test_report/run_tests.sh <정책 폴더 이름> [태그]
#   정책: rl/runs_v6/<이름>/model.zip (이름의 +모듈 로 환경 옵션 결정). MODEL_ZIP=경로 면 그 파일을 그 자리에 복사.
#   환경 변수: N=50 CARLA=1 LOAD=0 EPS=5 SITES=3 DENSE=1 PID=0 MAP=/root/autoware_data/maps/Kookmin_carla_3d_v2
set -e
cd /workspace/sv; export TZ=Asia/Seoul
NAME=$1; TAG=${2:-$1}; [ -z "$NAME" ] && { echo "usage: run_tests.sh <정책 이름> [태그]"; exit 1; }
R=report/test_report/results/$TAG; mkdir -p $R
if [ -n "$MODEL_ZIP" ]; then mkdir -p rl/runs_v6/$NAME; cp "$MODEL_ZIP" rl/runs_v6/$NAME/model.zip; fi
[ -f rl/runs_v6/$NAME/model.zip ] || { echo "모델 없음: rl/runs_v6/$NAME/model.zip"; exit 1; }
SETS=base; [ "${DENSE:-1}" = 1 ] && SETS=base,dense
python3 - <<PY
import json, hashlib, time
json.dump(dict(policy="$NAME", tag="$TAG", date=time.strftime("%Y-%m-%d %H:%M"), md5=hashlib.md5(open("rl/runs_v6/$NAME/model.zip","rb").read()).hexdigest()[:12],
               n=${N:-50}, sets="$SETS", carla=${CARLA:-1}, eps=${EPS:-5}, sites=${SITES:-3}), open("$R/meta.json","w"), indent=1)
PY
echo "== 2D ($SETS, N=${N:-50})"
python3 rl/eval_suite.py --policy $NAME --out $R --n ${N:-50} --sets $SETS | tee $R/eval2d.log
if [ "${PID:-0}" = 1 ]; then mkdir -p report/test_report/results/pid; python3 rl/eval_suite.py --policy pid --out report/test_report/results/pid --n ${N:-50} --sets $SETS > report/test_report/results/pid/eval2d.log; fi
if [ "${CARLA:-1}" = 1 ]; then
  # 지점별 실행 + CARLA 자동 재시작 (carla_run.sh). LOAD=1 이면 시작 전에 월드를 다시 불러옴
  [ "${LOAD:-0}" = 1 ] && python3 scripts/load_kookmin_world.py --map ${MAP:-/root/autoware_data/maps/Kookmin_carla_3d_v2}
  echo "== CARLA 기본"; bash report/test_report/carla_run.sh $TAG hybrid30c:$NAME carla
  [ "${DENSE:-1}" = 1 ] && { echo "== CARLA dense"; bash report/test_report/carla_run.sh $TAG hybrid30c:$NAME carla_dense --dense; }
  if [ "${PID:-0}" = 1 ]; then bash report/test_report/carla_run.sh pid base carla; [ "${DENSE:-1}" = 1 ] && bash report/test_report/carla_run.sh pid base carla_dense --dense; fi
fi
chown -R 1000:1000 report/test_report/results 2>/dev/null || true
echo "done → $R"

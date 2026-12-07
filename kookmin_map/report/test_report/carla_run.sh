#!/bin/bash
# CARLA 폐루프 시험 한 세트 (sv 컨테이너): 지점마다 따로 돌리고, CARLA 가 죽으면(세그폴트 관찰) 다시 띄워 월드를 불러온 뒤 그 지점부터 이어 한다.
#   bash report/test_report/carla_run.sh <태그> <정책: hybrid30c:<폴더> | base> <carla|carla_dense> [--dense]
#   결과: report/test_report/results/<태그>/<세트>/site<k>/*.csv  (이미 끝난 지점은 건너뜀)
cd /workspace/sv; R=report/test_report/results; export TZ=Asia/Seoul
EPS=${EPS:-5}; SITES=${SITES:-3}; MAP=${MAP:-/root/autoware_data/maps/Kookmin_carla_3d_v2}
alive() { python3 -c "import carla; c=carla.Client('localhost',2100); c.set_timeout(15); c.get_world()" >/dev/null 2>&1; }
restart() {
  ps aux | grep "[C]arlaUE4-Linux" | awk '{print $2}' | xargs -r kill; sleep 5
  WINDOW=${WINDOW:-1} bash scripts/start_carla2100.sh
  for i in $(seq 1 60); do ss -ltn | grep -q 2100 && break; sleep 3; done; sleep 15
  python3 scripts/load_kookmin_world.py --map $MAP >> logs/deco_load.log 2>&1
}
done_site() { [ -n "$(ls $1/*.csv 2>/dev/null)" ] && [ "$(cat $1/*.csv | grep -vc policy)" -ge $((8 * EPS)) ]; }
mkdir -p $R/$1
for k in $(seq 0 $((SITES - 1))); do
  d=$R/$1/$3/site$k; done_site $d && continue
  for try in 1 2 3; do
    alive || restart
    python3 rl/carla_rl_eval.py --policies $2 --perc --shield 0.55 --eps $EPS --sites $SITES $4 --site_only $k --out $d >> $R/$1/$3.log 2>&1
    done_site $d && break
    echo "[carla_run] $1 $3 site$k 실패 (시도 $try) → CARLA 재시작" >> $R/$1/$3.log; restart
  done
done

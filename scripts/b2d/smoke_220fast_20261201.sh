#!/bin/bash
# 수정(2026-12-01): 새 파일 — 220 단계 하네스 개선 스모크(사전 등록 docs/b2d_agent_fix_20261130.md §7.2). 두 줄 대기열이 220 직전에 부른다.
#   smoke_220fast_20261201.sh <GPU(1|3)> <출력 폴더>  → rc 0 통과 / 1 불통과(원 하네스로 220) / 2 기반 오류(원 하네스로 220)
#   CARLA 서버를 세 번 띄운다(각 1 회 쓰고 자기 PGID 만 종료): base(원 기동 스크립트 + BEV) ×2, fast(관전 뷰 축소 기동 + BEV 없음) ×1.
#   GPU 는 1·3 만. 연산 프로세스가 있으면(남의 작업) 시작하지 않는다(rc 2). VK_ERROR_DEVICE_LOST 가 서버 로그에 보이면 rc 2.
set -u
G=$1 OUTD=$2
case "$G" in 1|3) ;; *) echo "GPU$G 불허(1·3 만)"; exit 2 ;; esac
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || exit 2
cd "$R" || exit 2
mkdir -p "$OUTD"
u=$(nvidia-smi -i "$G" --query-gpu=uuid --format=csv,noheader | head -1)
[ "$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c "$u")" = 0 ] || { echo "GPU$G 에 연산 프로세스 — 스모크 안 함"; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=""   # 클라이언트는 GPU 를 쓰지 않는다
PORT=${SMOKE_PORT:-38000}
one() {   # one <이름> <variant> <기동 스크립트>
    local name=$1 var=$2 st=$3 pg w=0 rc
    while ss -ltnH | awk '{print $4}' | grep -Eq "[:.]($PORT|$((PORT + 1))|$((PORT + 2)))\$"; do PORT=$((PORT + 10)); done
    pg=$(bash "$st" "$G" "$PORT" "$OUTD/$name.carla.log") || return 2
    until (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null; do sleep 5; w=$((w + 5)); [ $w -ge 300 ] && break; done
    if [ $w -ge 300 ]; then kill -TERM -- -"$pg" 2>/dev/null; sleep 10; kill -KILL -- -"$pg" 2>/dev/null; echo "$name: 포트 안 열림"; return 2; fi
    sleep 20
    timeout 900 python "$R/tools/verify_b2d/smoke_cam_hash_220fast_20261201.py" --variant "$var" --port "$PORT" --out "$OUTD/$name" > "$OUTD/$name.client.log" 2>&1; rc=$?
    kill -TERM -- -"$pg" 2>/dev/null; for i in $(seq 30); do kill -0 -- -"$pg" 2>/dev/null || break; sleep 1; done; kill -KILL -- -"$pg" 2>/dev/null
    grep -q VK_ERROR_DEVICE_LOST "$OUTD/$name.carla.log" && { echo "$name: VK_ERROR_DEVICE_LOST"; return 2; }
    [ $rc = 0 ] || { echo "$name: 클라이언트 rc $rc ($OUTD/$name.client.log)"; return 2; }
    PORT=$((PORT + 10)); return 0
}
one base1 base /home1/irteam/data-vol1/carla/tools/start_carla_gpu.sh || exit 2
one fast fast "$R/scripts/b2d/start_carla_gpu_lowres_20261201.sh" || exit 2
one base2 base /home1/irteam/data-vol1/carla/tools/start_carla_gpu.sh || exit 2
python "$R/tools/verify_b2d/smoke_cam_hash_220fast_20261201.py" --compare --base1 "$OUTD/base1" --base2 "$OUTD/base2" --fast "$OUTD/fast" --result "$OUTD/compare.json"
rc=$?
rm -f "$OUTD"/base1/*.npy "$OUTD"/base2/*.npy "$OUTD"/fast/*.npy   # 비교 뒤 원 영상 배열은 지운다(해시·차이 통계는 compare.json)
exit $rc

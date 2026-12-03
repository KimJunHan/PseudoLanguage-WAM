# 수정(2026-12-03): HUGSIM 시뮬레이터 실행 환경(hugsim conda 환경 — 기존 환경과 분리). 사용: source 이 파일
ENV=/home1/irteam/data-vol1/anaconda3/envs/hugsim
export PATH=$ENV/shim:$ENV/bin:$PATH CUDA_HOME=$ENV
export LD_LIBRARY_PATH=$ENV/lib:/home1/irteam/data-vol1/sysdeps/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export HUGSIM_ROOT=/home1/irteam/data-vol1/src/HUGSIM
export PYTHONNOUSERSITE=1

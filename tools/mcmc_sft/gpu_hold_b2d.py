# 수정(2026-11-17): 사용자 요청 "B2D 덤프 병렬화" 검토 R1·R2 — 새 파일. GPU 에 작은 CUDA 문맥만 만들어 nvidia-smi 계산 프로세스로
#   보이게 하고, 풀림 파일(--release)이 생길 때까지(또는 SIGTERM) 그대로 쥐고 있는다. 계산은 하지 않는다.
#   목적: B2D MCMC SFT 체인(scripts/b2d/mcmc_sft_b2d_20261112.sh)은 GPU2 에 계산 프로세스가 0 개일 때만 덤프 단계로 들어간다.
#   병렬 덤프가 끝나고 검사가 통과해 .dump_done 이 생기기 전까지(실패하면 사람이 결정할 때까지) GPU2 가 비어 보이지 않게 한다.
"""사용: CUDA_VISIBLE_DEVICES=2 python tools/mcmc_sft/gpu_hold_b2d.py --release <file> [--poll 10]"""
import argparse
import os
import signal
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, help="이 파일이 생기면 놓고 끝낸다(예: <DUMP_DIR>/.dump_done)")
    ap.add_argument("--poll", type=float, default=10.0)
    a = ap.parse_args()
    import torch
    x = torch.zeros(1, device="cuda")     # CUDA 문맥 생성(≈ 500 MiB) — nvidia-smi compute-apps 에 이 PID 가 보인다
    torch.cuda.synchronize()
    print(f"[hold] pid {os.getpid()} GPU {os.environ.get('CUDA_VISIBLE_DEVICES')} 문맥 생성, 풀림 파일 {a.release}", flush=True)
    stop = {"sig": None}
    signal.signal(signal.SIGTERM, lambda s, f: stop.update(sig=s))
    while stop["sig"] is None and not os.path.exists(a.release):
        time.sleep(a.poll)
    del x
    print(f"[hold] 놓음({'SIGTERM' if stop['sig'] else '풀림 파일'})", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()

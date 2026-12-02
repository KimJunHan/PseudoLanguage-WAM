# 수정(2026-11-26 15:4x): main 결정(시험판 우선) — GPU3 의 투기 SFT B 를 멈춘 뒤 다시 띄우는 감시기(새 파일, migrate_sft_b_gpu0.py 대체).
"""B 는 15:42 에 step 40 에서 멈췄다(첫 저장점 step 500 전이라 저장 상태 없음 → 처음부터 다시; 멈춘 폴더는 spec_v2W_B_abort_s40 로 보존).
다시 띄우는 시점 = 아래 중 먼저 오는 것(60 초마다 확인, 띄우기 직전 다시 확인):
  (i)  GPU0: DN 관문·PCG v2 시험판 프로세스(run_pilot_v2.sh, dn_gate)가 없고 빈 메모리 ≥ 61 + 30 GB.
  (ii) GPU3: W/WA 시험판 실행기(run_wm_pilot.sh)가 끝났고 빈 메모리 ≥ 61 + 10 GB.
B 학습 프로세스가 이미 있으면(다른 경로로 띄워짐) 아무것도 하지 않고 끝낸다.
띄우기: 원래와 같은 명령(자료·seed·배치·lr 동일) + --resume(저장 상태가 있으면 이어 감 — 지금은 없음), 할당기 expandable_segments(수치 영향 없음).
확인(같은 seed·같은 자료 순서이므로 처음 step 들은 멈춘 판과 같은 계산): step 10·20·30·40 에서 멈춘 판(abort_s40) 기록과 loss·lr·epoch 비교 —
  lr 상대 차 ≤ 1e-9, epoch 같음, loss 상대 차 ≤ 2 %(다른 GPU 의 비결정 합산 차만 허용). 저장 상태에서 이어 가는 경우엔 손실 곡선 연속(직전 30 step 평균 ± max(3σ, 0.1)).
  불통과면 B 를 멈추고 보고(드라이버 v2e 는 학습·감시기가 모두 없으면 멈춘다).
기록: wm_full/migrate_B.log, migrate_B.json
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
O = ROOT / "results/teacher_world_model_20261126/wm_full"
RUN = O / "spec_v2W_B"
ABORT = O / "spec_v2W_B_abort_s40"
DATA = "results/teacher_world_model_20261126/wm_full/data_v2/train_B.jsonl"
NEED = 61.0
LOG = open(O / "migrate_B.log", "a")
REC = dict(stopped=dict(step=40, folder=str(ABORT), t="2026-11-26 15:42"))


def log(s):
    LOG.write(f"[{time.strftime('%m-%d %H:%M:%S')}] {s}\n"); LOG.flush()


def dump():
    json.dump(REC, open(O / "migrate_B.json", "w"), indent=1, default=str)


def free_gb(g):
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits", "-i", str(g)],
                       capture_output=True, text=True, check=True).stdout.split(",")
    return (int(o[1]) - int(o[0])) / 1024


def ps_args():
    return subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout


def b_running():
    return any("train_wm_sft.py" in l and "train_B.jsonl" in l and "data_v2" in l for l in ps_args().splitlines())


def choose():
    ps = ps_args()
    if not any(k in ps for k in ("run_pilot_v2.sh", "dn_gate")) and free_gb(0) >= NEED + 30:
        return 0
    if "run_wm_pilot.sh" not in ps and free_gb(3) >= NEED + 10:
        return 3
    return None


def logs(d):
    p = d / "train_log.jsonl"
    return {r["step"]: r for r in map(json.loads, open(p))} if p.exists() else {}


def main():
    log("B 재기동 감시 시작 — (i) GPU0 조건 또는 (ii) GPU3 조건 중 먼저")
    dump()
    while True:
        if b_running():
            log("B 학습이 이미 돌고 있음 — 감시기 끝"); REC["result"] = "already_running"; dump(); return
        if (RUN / "final/done.json").exists():
            log("B 완료 표시 있음 — 끝"); return
        g = choose()
        if g is not None:
            time.sleep(20)
            if choose() == g and not b_running():
                break
        time.sleep(60)
    resume = (RUN / "latest/state.pt").exists()
    fr = free_gb(g)
    env = dict(os.environ, PYTHONPATH=".", TOKENIZERS_PARALLELISM="false", CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(g),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    cmd = [sys.executable, "tools/teacher_world_model/wm_pilot/train_wm_sft.py", "--data", DATA, "--out", str(RUN.relative_to(ROOT)),
           "--workers", "8", "--save_every", "500"] + (["--resume"] if resume else [])
    RUN.mkdir(exist_ok=True)
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(str(RUN) + ".train.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
    REC["launch"] = dict(gpu=g, pid=p.pid, resume=resume, free_gb_before=fr, t=time.strftime("%F %T"), cmd=cmd); dump()
    log(f"B 기동 GPU{g} PID {p.pid} (저장 상태에서 이어 감={resume}, 빈 메모리 {fr:.1f} GB)")
    ref = logs(ABORT)
    targets = [10, 20, 30, 40] if not resume else None
    while True:
        if p.poll() is not None:
            log(f"B 가 확인 전에 끝남 rc={p.returncode}"); REC["result"] = "died"; dump(); return
        cur = logs(RUN)
        if targets is None:
            st0 = json.load(open(sorted(RUN.glob("train_meta_resume*.json"))[-1]))["resumed_from_step"] if list(RUN.glob("train_meta_resume*.json")) else None
            if st0 is not None and (st0 + 10) in cur:
                break
        elif all(t in cur for t in targets):
            break
        time.sleep(60)
    ok, why, cmp = True, [], []
    if targets:
        for t in targets:
            a, b = cur[t], ref.get(t)
            if b is None:
                continue
            c = dict(step=t, loss_new=a["loss"], loss_abort=b["loss"], loss_rel=abs(a["loss"] - b["loss"]) / abs(b["loss"]),
                     lr_rel=abs(a["lr"] - b["lr"]) / max(abs(b["lr"]), 1e-30), epoch_same=a["epoch"] == b["epoch"], s_per_step=a["s_per_step"])
            cmp.append(c)
            if c["lr_rel"] > 1e-9 or not c["epoch_same"] or c["loss_rel"] > 0.02:
                ok = False; why.append(f"step {t} 불일치 {c}")
    else:
        import statistics as stt
        prev = [r["loss"] for s, r in sorted(cur.items()) if st0 - 30 <= s <= st0]
        first = cur[st0 + 10]["loss"]
        if prev:
            mu, sd = stt.mean(prev), (stt.pstdev(prev) if len(prev) > 1 else 0.0)
            cmp.append(dict(prev_mean=mu, prev_sd=sd, first=first))
            if abs(first - mu) > max(3 * sd, 0.1):
                ok = False; why.append("재개 첫 손실이 곡선에서 튐")
    REC.update(compare=cmp, verify_ok=ok, verify_reason="; ".join(why) or "통과"); dump()
    log(f"확인 {'통과' if ok else '불통과'}: {REC['verify_reason']} | {cmp}")
    if not ok:
        os.killpg(p.pid, signal.SIGTERM); p.wait(); log("B 멈춤 — 원인 조사 필요(드라이버 v2e 는 학습·감시기가 없으면 멈추고 보고)")
        REC["result"] = "verify_fail"; dump(); return
    REC["result"] = "running"; dump()
    log(f"B GPU{g} 에서 계속(PID {p.pid}) — 감시기 끝")


if __name__ == "__main__":
    main()

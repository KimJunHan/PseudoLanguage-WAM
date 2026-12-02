# 수정(2026-11-26 15:5x): main 지시 (a) — 투기 SFT B(spec_v2W_B)를 GPU3 → GPU0 으로 옮긴다(새 파일).
"""절차:
  1) 기다림: GPU0 의 DN 관문·PCG v2 시험판 프로세스(run_pilot_v2.sh, dn_gate)가 끝나고, GPU0 빈 메모리 ≥ 61 + 30 GB(작업자 최대 + 사용자 여유 규칙).
     그 사이 B 가 GPU3 에서 끝나면(final/done.json) 옮기지 않고 끝냄. 남은 step < 300 이어도 옮기지 않음(이득 없음).
  2) 준비: spec_v2W_B/latest/state.pt(step S) → spec_v2W_B_g0/latest/ 로 복사, train_meta.json·step ≤ S 의 train_log 줄 복사.
     복원될 상태(step·epoch·에폭 안 배치 수·스케줄러 last_epoch·lr·옵티마이저 step 수·RNG 해시)를 기록.
  3) 띄우기 직전 빈 메모리 다시 확인 → GPU0 에서 같은 명령 + --resume(같은 자료·seed·배치; 할당기만 expandable_segments — 수치 영향 없음).
  4) 확인(GPU3 사본은 계속 돈다 — 같은 step 을 두 GPU 가 계산하므로 직접 비교):
     - g0 의 train_meta_resume{S}.json 에 resumed_from_step == S
     - step S+10, S+20 에서 g0 와 GPU3 사본의 epoch 같음, lr 상대 차 ≤ 1e-9(스케줄러 복원), loss 상대 차 ≤ 2 %(같은 자료 순서·RNG — 다른 GPU 의
       비결정 합산 차만 허용), 그리고 g0 의 S+10 손실이 GPU3 의 S−30..S 손실 평균 ± max(3σ, 0.1) 안(곡선 연속).
  5) 통과 → GPU3 사본(PID)을 끝내고 끝난 것 확인 → spec_v2W_B 를 spec_v2W_B_gpu3_to<마지막 step> 로 이름 바꾸고 spec_v2W_B → spec_v2W_B_g0 링크
     (드라이버 run_wm_full_v2d.sh 가 그 경로의 final/done.json 을 본다). 불통과 → g0 사본을 끝내고 GPU3 그대로(기록).
기록: results/teacher_world_model_20261126/wm_full/migrate_B.log, migrate_B.json
"""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
O = ROOT / "results/teacher_world_model_20261126/wm_full"
SRC, DST = O / "spec_v2W_B", O / "spec_v2W_B_g0"
DATA = "results/teacher_world_model_20261126/wm_full/data_v2/train_B.jsonl"
BUSY = ["run_pilot_v2.sh", "dn_gate"]
NEED, HEAD = 61.0, 30.0
LOG = open(O / "migrate_B.log", "a")
REC = {}


def log(s):
    LOG.write(f"[{time.strftime('%m-%d %H:%M:%S')}] {s}\n"); LOG.flush()


def dump():
    json.dump(REC, open(O / "migrate_B.json", "w"), indent=1, default=str)


def free_gb(g):
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits", "-i", str(g)],
                       capture_output=True, text=True, check=True).stdout.split(",")
    return (int(o[1]) - int(o[0])) / 1024


def busy():
    ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    return [k for k in BUSY if k in ps]


def trainer_pids(out):
    """--out <out> 인 학습 주 프로세스(부모가 같은 학습이 아닌 것)."""
    res = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
            if not any(c.endswith(b"train_wm_sft.py") for c in cmd):
                continue
            if cmd[cmd.index(b"--out") + 1].decode().rstrip("/") not in (str(out), str(out.relative_to(ROOT))):
                continue
            ppid = int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1])
            pc = open(f"/proc/{ppid}/cmdline", "rb").read()
            if b"train_wm_sft.py" in pc:
                continue
            res.append(int(pid))
        except (OSError, ValueError, IndexError):
            continue
    return res


def logs(d):
    p = d / "train_log.jsonl"
    return {r["step"]: r for r in map(json.loads, open(p))} if p.exists() else {}


def main():
    total = json.load(open(SRC / "train_meta.json"))["total_steps"]
    log("시작 — GPU0 비기를 기다림")
    while True:
        if (SRC / "final/done.json").exists():
            log("B 가 GPU3 에서 끝남 — 옮기지 않음"); REC["result"] = "not_needed"; dump(); return
        b = busy(); fr = free_gb(0)
        if not b and fr >= NEED + HEAD:
            break
        time.sleep(120)
    st = torch.load(SRC / "latest/state.pt", map_location="cpu", weights_only=False)
    S = st["step"]
    if total - S < 300:
        log(f"남은 step {total - S} < 300 — 옮기지 않음"); REC["result"] = "not_worth"; dump(); return
    REC["restored"] = dict(step=S, epoch=st["epoch"], bie=st["bie"], sched_last_epoch=st["sched"].get("last_epoch"),
                           sched_last_lr=st["sched"].get("_last_lr"),
                           opt_step=sorted({float(v["step"]) for v in st["opt"]["state"].values() if "step" in v}),
                           rng_sha=hashlib.sha256(st["rng"].numpy().tobytes()).hexdigest()[:16],
                           cuda_rng_sha=hashlib.sha256(st["cuda_rng"].numpy().tobytes()).hexdigest()[:16])
    del st
    log(f"복원 상태 {REC['restored']}")
    if DST.exists():
        raise SystemExit(f"{DST} 가 이미 있다 — 손으로 확인")
    (DST / "latest").mkdir(parents=True)
    shutil.copy2(SRC / "latest/state.pt", DST / "latest/state.pt")
    shutil.copy2(SRC / "train_meta.json", DST / "train_meta.json")
    with open(DST / "train_log.jsonl", "w") as f:
        for l in open(SRC / "train_log.jsonl"):
            if json.loads(l)["step"] <= S:
                f.write(l)
    chk = torch.load(DST / "latest/state.pt", map_location="cpu", weights_only=False)["step"]
    if chk != S:
        raise SystemExit(f"복사본 step {chk} != {S}")
    fr = free_gb(0); b = busy()
    if b or fr < NEED + HEAD:
        log(f"띄우기 직전 조건 깨짐(busy {b}, free {fr:.1f}) — 복사본 지우고 처음부터"); shutil.rmtree(DST); return main()
    env = dict(os.environ, PYTHONPATH=".", TOKENIZERS_PARALLELISM="false", CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    cmd = [sys.executable, "tools/teacher_world_model/wm_pilot/train_wm_sft.py", "--data", DATA, "--out", str(DST.relative_to(ROOT)),
           "--workers", "8", "--save_every", "500", "--resume"]
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(str(DST) + ".train.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
    REC.update(launch=dict(pid=p.pid, S=S, free_gb_before=fr, cmd=cmd, t=time.strftime("%F %T"))); dump()
    log(f"GPU0 재개 기동 PID {p.pid} (S={S}, 빈 메모리 {fr:.1f} GB)")
    # 확인
    targets = [S + 10, S + 20]
    while True:
        if p.poll() is not None:
            log(f"GPU0 사본이 확인 전에 끝남 rc={p.returncode} — GPU3 그대로"); REC["result"] = "g0_died"; dump(); return
        g0, g3 = logs(DST), logs(SRC)
        if all(t in g0 for t in targets) and all(t in g3 for t in targets):
            break
        if (SRC / "final/done.json").exists() and not all(t in g3 for t in targets):
            break
        time.sleep(60)
    rm = DST / f"train_meta_resume{S}.json"
    ok, why = True, []
    if not rm.exists() or json.load(open(rm)).get("resumed_from_step") != S:
        ok = False; why.append("resumed_from_step 불일치")
    cmp = []
    for t in targets:
        a, b = g0.get(t), g3.get(t)
        if a is None or b is None:
            ok = False; why.append(f"step {t} 기록 없음"); continue
        c = dict(step=t, loss_g0=a["loss"], loss_g3=b["loss"], lr_g0=a["lr"], lr_g3=b["lr"], epoch_g0=a["epoch"], epoch_g3=b["epoch"],
                 gnorm_g0=a["gnorm"], gnorm_g3=b["gnorm"], s_per_step_g0=a["s_per_step"])
        c["loss_rel"] = abs(a["loss"] - b["loss"]) / abs(b["loss"]); c["lr_rel"] = abs(a["lr"] - b["lr"]) / max(abs(b["lr"]), 1e-30)
        cmp.append(c)
        if a["epoch"] != b["epoch"]:
            ok = False; why.append(f"step {t} epoch 다름")
        if c["lr_rel"] > 1e-9:
            ok = False; why.append(f"step {t} lr 다름 {c['lr_rel']:.2e}")
        if c["loss_rel"] > 0.02:
            ok = False; why.append(f"step {t} loss 차 {c['loss_rel']:.2%}")
    prev = [g3[s]["loss"] for s in sorted(g3) if S - 30 <= s <= S]
    if prev and (S + 10) in g0:
        import statistics as stt
        mu = stt.mean(prev); sd = stt.pstdev(prev) if len(prev) > 1 else 0.0
        REC["continuity"] = dict(prev_steps=len(prev), prev_mean=mu, prev_sd=sd, g0_first=g0[S + 10]["loss"])
        if abs(g0[S + 10]["loss"] - mu) > max(3 * sd, 0.1):
            ok = False; why.append("재개 첫 손실이 곡선에서 튐")
    REC["compare"] = cmp; REC["verify_ok"] = ok; REC["verify_reason"] = "; ".join(why) or "통과"; dump()
    log(f"확인 {'통과' if ok else '불통과'}: {REC['verify_reason']} | {cmp}")
    if not ok:
        p.send_signal(signal.SIGTERM); p.wait(); log("GPU0 사본 끝냄 — GPU3 그대로(spec_v2W_B_g0 폴더는 기록으로 남김)")
        REC["result"] = "verify_fail_kept_gpu3"; dump(); return
    pids = trainer_pids(SRC)
    REC["killed_gpu3_pids"] = pids
    for pid in pids:
        os.kill(pid, signal.SIGTERM)
    for _ in range(120):
        if not trainer_pids(SRC):
            break
        time.sleep(5)
    if trainer_pids(SRC):
        log("GPU3 사본이 안 끝남 — 이름 바꾸기 보류, 손으로 확인"); REC["result"] = "gpu3_kill_pending"; dump(); return
    last = max(logs(SRC)) if logs(SRC) else S
    arch = O / f"spec_v2W_B_gpu3_to{last}"
    os.rename(SRC, arch); os.symlink(DST.name, SRC)
    log(f"GPU3 사본 {pids} 끝냄(마지막 기록 step {last}) → {arch.name}, spec_v2W_B → spec_v2W_B_g0 링크. GPU0 학습 계속(PID {p.pid})")
    REC["result"] = "migrated"; REC["archived"] = str(arch); dump()


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# 수정(2026-11-09): B2D 1단계(학생, E3+nuImages 초기화) 기울기·손실 감시 — 새 파일(사용자 결정 B2D-c). 로그 읽기 전용, 경보만.
#   왜: NAVSIM 1단계는 iter ≈4450~5400 에서 기울기 폭증 → 발산했고(docs/navsim_s1_divergence_20261109.md), 그 사실을 학습이 한참
#       지난 뒤 알았다. B2D 1단계도 같은 레시피이므로 시작부터 같은 사전 기준으로 지켜보고, 기준을 넘으면 바로 기록·경보한다.
#   기준(NAVSIM 검증 §7 의 사전 고정 기준을 그대로 — results/diag_navsim_s1_div_20261109/tools/judge.py·step_windows.py):
#     창 = optimizer step 200 개(1gpu: 누적 4 → 800 iter, ddp2: 누적 2 → 400 iter; 둘 다 step 당 64 표본).
#     (1) 창의 기울기 norm(unscale 후·clip 전) 중앙값 ≤ 25   (2) 창 최대 ≤ 100
#     (3) 손실 단조 악화 없음: 창 평균 total loss 가 4 창 연속 오르지 않고(연속 증가 < 3), 마지막 창 평균 ≤ 첫 창 평균.
#     warmup(500 step) 이 끝난 창부터 판정한다(그 전 창은 참고 출력만 — NAVSIM V5 처음부터 런도 초기 중앙값 43 → 25 로 내려왔다).
#   즉시 경보(창을 기다리지 않음): 손실·기울기 비유한(NaN/inf), 로그 한 줄의 grad_norm > 100, 로그가 STALE_MIN 분 넘게 멈춤.
#   주의(NAVSIM 과 다른 점): B2D 체인에는 step 별 기록 훅(diag_rank*.jsonl)이 없어 mmcv log.json 의 50 iter 평균 grad_norm 을 쓴다.
#     → 평균이라 단발 튐이 희석된다. 기준 (2) 는 NAVSIM 보다 약하게 걸린다(경보가 나면 실제 step 최대는 그보다 크다).
#   하지 않는 것: 프로세스 정지·재기동·파일 수정(results/<S1> 안에는 아무것도 쓰지 않음). 출력은 감시 로그와 경보 파일뿐.
#   사용(승인 뒤; 체인이 1단계를 시작하기 전에 띄워도 된다 — 방식 파일·log.json 이 생길 때까지 기다린다):
#     setsid nohup python scripts/b2d/watch_s1_grad_20261109.py > /dev/null 2>&1 < /dev/null &
#     점검: python scripts/b2d/watch_s1_grad_20261109.py --once [--log <log.json> --cum 4 --warmup_steps 500]
#   출력: results/b2d_s1_watch_20261109.log (창 표·판정), 경보 시 results/b2d_s1_watch_20261109.ALERT (경보 줄 누적).
import argparse
import glob
import json
import math
import os
import statistics
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODE_FILE = "results/.b2d_v2_e3_nuim_s1_mode"
S1_BASE = "hipad_b2d_laq_v2_teacher_stage1_e3_nuim"
MODES = {  # 방식 → (폴더, 누적 iter, max_iters) — config 와 맞는지는 시작 때 확인(--check_cfg)
    "1gpu": (S1_BASE, 4, 176064, "configs/b2d/v2_teacher/stage1/train_e3_nuim.py"),
    "ddp2": (S1_BASE + "_ddp2", 2, 88032, "configs/b2d/v2_teacher/stage1/train_e3_nuim_ddp2.py"),
}
WIN_STEPS, MED_MAX, MAX_MAX, INC_MAX = 200, 25.0, 100.0, 3
OUT_LOG = "results/b2d_s1_watch_20261109.log"
ALERT = "results/b2d_s1_watch_20261109.ALERT"


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def read_log(p):
    rows = []
    with open(p) as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue   # 쓰는 중인 마지막 줄
            if d.get("mode") == "train" and "iter" in d:
                rows.append(d)
    return rows


def judge(rows, cum, warmup_steps, max_iter_prev=0):
    """창 표·판정·즉시 경보. rows = log.json train 줄(여러 파일이면 이어 붙인 것, iter 는 누적 번호)."""
    alerts = []
    for d in rows:
        if d["iter"] <= max_iter_prev:
            continue
        L, g = d.get("loss"), d.get("grad_norm")
        if not finite(L) or (g is not None and not finite(g)):
            alerts.append(f"iter {d['iter']}: 비유한 loss={L} grad_norm={g}")
        elif g is not None and g > MAX_MAX:
            alerts.append(f"iter {d['iter']}: 로그 grad_norm(50 iter 평균) {g:.1f} > {MAX_MAX:.0f}")
    win_it = WIN_STEPS * cum
    last = max((d["iter"] for d in rows), default=0)
    tab = []
    for a in range(0, last + 1, win_it):
        w = [d for d in rows if a < d["iter"] <= a + win_it]
        g = [d["grad_norm"] for d in w if finite(d.get("grad_norm"))]
        L = [d["loss"] for d in w if finite(d.get("loss"))]
        if len(g) < max(1, (win_it // 50) // 2) or not L:   # 창의 절반 이상 기록이 있어야 판정
            continue
        box = statistics.mean(d["det_loss_box"] for d in w if finite(d.get("det_loss_box"))) if any(
            finite(d.get("det_loss_box")) for d in w) else float("nan")
        tab.append(dict(step0=a // cum, it0=a, med=statistics.median(g), mx=max(g), loss=statistics.mean(L), box=box,
                        n=len(g), judged=(a // cum) >= warmup_steps))
    J = [r for r in tab if r["judged"]]
    inc = maxinc = 0
    for i in range(1, len(J)):
        inc = inc + 1 if J[i]["loss"] > J[i - 1]["loss"] else 0
        maxinc = max(maxinc, inc)
    c1 = all(r["med"] <= MED_MAX for r in J)
    c2 = all(r["mx"] <= MAX_MAX for r in J)
    c3 = (maxinc < INC_MAX and J[-1]["loss"] <= J[0]["loss"]) if len(J) >= 2 else True
    for r in J:
        if r["med"] > MED_MAX or r["mx"] > MAX_MAX:
            alerts.append(f"창 step {r['step0']}-{r['step0'] + WIN_STEPS - 1}: 기울기 중앙값 {r['med']:.1f}(≤{MED_MAX:.0f}) "
                          f"최대 {r['mx']:.1f}(≤{MAX_MAX:.0f}) — 기준 (1)/(2) 불통과")
    if len(J) >= 2 and not c3:
        alerts.append(f"손실 기준 (3) 불통과: 연속 증가 최대 {maxinc}(<{INC_MAX}), 첫 창 {J[0]['loss']:.3f} / 마지막 창 {J[-1]['loss']:.3f}")
    return tab, (c1, c2, c3, maxinc), alerts, last


def fmt_table(tab):
    out = [f"{'step':>13s} {'iter':>9s} {'gn_med':>7s} {'gn_max':>8s} {'n':>3s} {'box':>6s} {'loss':>7s}"]
    for r in tab:
        flag = "" if (r["med"] <= MED_MAX and r["mx"] <= MAX_MAX) else "  <-- med>25 or max>100"
        out.append(f"{r['step0']:6d}-{r['step0'] + WIN_STEPS - 1:6d} {r['it0']:9d} {r['med']:7.1f} {r['mx']:8.1f} {r['n']:3d} "
                   f"{r['box']:6.2f} {r['loss']:7.3f}{flag if r['judged'] else '  (warmup, 참고)'}")
    return "\n".join(out)


def logs_of(wd):
    return sorted(glob.glob(os.path.join(wd, "*.log.json")))   # 이름 = 시작 시각 → 재개 순서


def merged_rows(wd):
    """재개하면 log.json 이 새로 생긴다 — 이어 붙이되 같은 iter 는 나중 파일 값."""
    by = {}
    for p in logs_of(wd):
        for d in read_log(p):
            by[d["iter"]] = d
    return [by[k] for k in sorted(by)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="한 번 판정·출력하고 종료(감시 로그·경보 파일 쓰지 않음)")
    ap.add_argument("--log", default=None, help="--once 시험용: 판정할 log.json(또는 work_dir) 직접 지정")
    ap.add_argument("--cum", type=int, default=None, help="--log 시험용 누적 iter")
    ap.add_argument("--warmup_steps", type=int, default=500)
    ap.add_argument("--poll_s", type=int, default=600)
    ap.add_argument("--stale_min", type=int, default=60)
    a = ap.parse_args()
    os.chdir(REPO)

    def emit(msg, alert=False):
        line = f"[{time.strftime('%F %T')}] {msg}"
        print(line, flush=True)
        if a.once:
            return
        with open(OUT_LOG, "a") as f:
            f.write(line + "\n")
        if alert:
            with open(ALERT, "a") as f:
                f.write(line + "\n")

    if a.log:   # 시험 모드
        rows = merged_rows(a.log) if os.path.isdir(a.log) else read_log(a.log)
        tab, (c1, c2, c3, mi), alerts, last = judge(rows, a.cum or 4, a.warmup_steps)
        print(fmt_table(tab))
        print(f"last iter {last} | (1) 중앙값≤25 {c1} | (2) 최대≤100 {c2} | (3) 손실 단조 악화 없음 {c3}(연속 증가 최대 {mi}) "
              f"=> {'PASS' if c1 and c2 and c3 else 'FAIL'} | 경보 {len(alerts)} 건")
        for x in alerts[:20]:
            print("  경보:", x)
        return 0

    seen_alert, prev_last, prev_change = set(), 0, time.time()
    emit(f"=== B2D 1단계 감시 시작 PID {os.getpid()} (읽기 전용, 창 {WIN_STEPS} step, 기준 중앙값≤{MED_MAX:.0f}·최대≤{MAX_MAX:.0f}·"
         f"손실 연속 증가<{INC_MAX}, warmup {a.warmup_steps} step 뒤 판정) ===")
    while True:
        if not os.path.isfile(MODE_FILE):
            if a.once:
                emit(f"방식 파일 없음({MODE_FILE}) — 1단계 아직 시작 전. 종료(--once)")
                return 0
            time.sleep(a.poll_s)
            continue
        mode = open(MODE_FILE).read().strip()
        if mode not in MODES:
            emit(f"[경보] {MODE_FILE} 내용 '{mode}' (1gpu|ddp2 기대) — 감시 종료", alert=True)
            return 1
        name, cum, m1, _ = MODES[mode]
        wd = os.path.join("results", name)
        rows = merged_rows(wd) if os.path.isdir(wd) else []
        if not rows:
            if a.once:
                emit(f"{wd} 에 log.json 학습 줄 없음 — 종료(--once)")
                return 0
            time.sleep(a.poll_s)
            continue
        tab, (c1, c2, c3, mi), alerts, last = judge(rows, cum, a.warmup_steps)
        now = time.time()
        if last != prev_last:
            prev_last, prev_change = last, now
            emit(f"{wd} ({mode}, 누적 {cum}) iter {last}/{m1} = step {last // cum} | 판정 창 {sum(r['judged'] for r in tab)}: "
                 f"(1) {c1} (2) {c2} (3) {c3}(연속 증가 최대 {mi}) | 최근 창 "
                 + (f"중앙값 {tab[-1]['med']:.1f} 최대 {tab[-1]['mx']:.1f} loss {tab[-1]['loss']:.3f} box {tab[-1]['box']:.2f}" if tab else "없음"))
        new = [x for x in alerts if x not in seen_alert]
        for x in new:
            emit(f"[경보] {x}", alert=True)
        seen_alert.update(new)
        if new and tab:
            emit("창 표:\n" + fmt_table(tab))
        done = os.path.isfile(os.path.join(wd, f"iter_{m1}.pth"))
        if not done and (now - prev_change) / 60 > a.stale_min:
            key = f"stale@{prev_last}"
            if key not in seen_alert:
                seen_alert.add(key)
                emit(f"[경보] log.json 이 {a.stale_min} 분 넘게 늘지 않음(마지막 iter {prev_last}) — 학습 정지·재시작 여부 확인", alert=True)
        if a.once or done:
            emit(("1단계 완료(iter_%d.pth) — " % m1 if done else "") + "최종 창 표:\n" + fmt_table(tab))
            emit(f"=== 감시 종료: 판정 {'PASS' if c1 and c2 and c3 else 'FAIL'} (경보 {len(seen_alert)} 건) ===")
            return 0
        time.sleep(a.poll_s)


if __name__ == "__main__":
    sys.exit(main())

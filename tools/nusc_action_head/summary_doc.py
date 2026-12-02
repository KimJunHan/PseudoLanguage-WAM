# 신규(2026-12-02): 행동 토큰 출력(v2) 세 데이터셋 요약 문서 생성 — docs/action_head_summary_20261202.md (판정 json 만 읽음, 계산·선택 없음).
"""사용자 결정(12-02 13시대): 주행 = 계획 출력, 행동 토큰 = 보고하는 모델 출력. 판정이 끝난 데이터셋만 채우고 나머지는 '판정 대기'로 둔다.
사용: python tools/nusc_action_head/summary_doc.py  (→ 문서 덮어쓰기, 모든 판정이 있으면 'ALL_DONE' 출력)"""
import json
import os
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
J = dict(nusc=os.path.join(ROOT, "results/nusc_action_head_v2_20261202/judge.json"),
         navsim=os.path.join(ROOT, "results/navsim_action_head_20261202/judge.json"),
         b2d=os.path.join(ROOT, "results/b2d_action_head_20261202/judge.json"))
OUT = os.path.join(ROOT, "docs/action_head_summary_20261202.md")


def ms(v):
    v = np.asarray(v, float); return f"{v.mean():.4f} ± {v.std():.4f}"


def arm_rows(d, arms, plan_rows):
    A = d["arms"]; L = []
    for a, lab in arms:
        l2 = [A[f"{a}{s}"]["L2"][-1] for s in range(3)]; c = [100 * A[f"{a}{s}"]["col"][-1] for s in range(3)]
        acc = [100 * A[f"{a}{s}"]["acc"] for s in range(3)] if "acc" in A[f"{a}0"] else None
        h = [np.mean([A[f"{a}{s}"]["L2"][i] for s in range(3)]) for i in range(3)]
        L.append(f"| {lab} | {h[0]:.3f} / {h[1]:.3f} / {h[2]:.3f} | {ms(l2)} | {ms(c)} | {ms(acc) if acc else '—'} |")
    for key, lab in plan_rows:
        if key in A or f"{key}0" in A:
            ks = [key] if key in A else [f"{key}{s}" for s in range(3)]
            l2 = [A[k]["L2"][-1] for k in ks]; c = [100 * A[k]["col"][-1] for k in ks]
            h = [np.mean([A[k]["L2"][i] for k in ks]) for i in range(3)]
            L.append(f"| {lab} | {h[0]:.3f} / {h[1]:.3f} / {h[2]:.3f} | {ms(l2)} | {ms(c)} | — |")
    return L


def deltas(d):
    b = d["boot"]
    return [f"- 교사 귀속: ΔL2(G−S) 시드별 {np.round(d['dL2_G_S'], 4).tolist()} (장면 부트스트랩 99.17 % 상한 {b['L2_GS']['upper']:+.4f}), "
            f"ΔL2(G−O) {np.round(d['dL2_G_O'], 4).tolist()} (상한 {b['L2_GO']['upper']:+.4f}); Δacc(G−O) {np.round(100 * np.array(d['dacc_G_O']), 2).tolist()} %p; "
            f"Δcol(G−O) {np.round(100 * np.array(d['dcol_G_O']), 4).tolist()} %p.",
            f"- 계획 출력 대비(행동 출력 − 계획): ΔL2 {np.round(d['report_dL2_G_vs_plan'], 4).tolist()} (부트스트랩 [{b['L2_GB']['lower']:+.4f}, {b['L2_GB']['upper']:+.4f}]), "
            f"Δcol {np.round(100 * np.array(d['report_dcol_G_vs_plan']), 4).tolist()} %p.",
            f"- 판정(완화 규칙 — 행동 토큰을 보고 출력으로 채택): **{'ADOPT' if d['ADOPT'] else '불채택'}**."]


def main():
    L = ["# 행동 토큰 출력(v2) — 세 데이터셋 요약 (논문용, 2026-12-02)", "",
         f"> 자동 생성 `tools/nusc_action_head/summary_doc.py` ({time.strftime('%F %T')}). 판정 json 만 옮겨 적는다(계산·선택 없음).",
         "", "## 역할(사용자 결정 12-02 13시대)", "",
         "- \"계획 출력으로 주행하고 행동 토큰은 출력으로 보고하자.\" → **주행 = 계획 출력**(nuScenes 교사 재선택 머리, NAVSIM 현재 최종 91.08/36.03 파이프라인, B2D 현재 계획 → PID).",
         "- 행동 토큰(교사 Action 어휘, 0.5 s 조각 + 조각별 연속 보정, forward_stop 복호 — `docs/action_head_v2_20261202.md`)은 **모델이 함께 내는 출력**이며 자기 지표로 보고한다.",
         "  계획 표 수치를 행동 출력 수치로 바꾸지 않는다. B2D 폐쇄 루프에 행동 복호를 넣는 실험은 하지 않는다.",
         "- 군: G = 실제 교사 행동 은닉 토큰, S = 장면(로그·경로) 안 섞은 교사 토큰, O = 교사 경로 없음. 값은 3 시드 평균 ± 표준편차.", ""]
    done = 0
    # nuScenes
    L += ["## nuScenes (val 5,119, SparseDrive 평가기, L2 1/2/3 s 누적 평균)", ""]
    if os.path.exists(J["nusc"]):
        d = json.load(open(J["nusc"])); done += 1
        L += ["| | L2 1/2/3 s (m) | L2 avg (m) | 충돌 avg (%) | top-1 토큰 정확도 (%) |", "|---|---|---|---|---|"]
        L += arm_rows(d, [("G", "행동 출력 G"), ("S", "행동 출력 S(섞기)"), ("O", "행동 출력 O(끔)")],
                      [("B", "**계획 출력(주행, 재선택 머리)**"), ("P", "원 배포 계획(MCMC SFT)"), ("GTtok_v2", "정답 토큰 v2 복호(표현 바닥)")])
        L += [""] + deltas(d) + [f"- 근거 `results/nusc_action_head_v2_20261202/judge.json` (판정 {d['time']}, val 두 번째 사용 — v1 은 `results/nusc_action_head_20261202/`).", ""]
    else:
        L += ["판정 대기.", ""]
    # NAVSIM
    L += ["## NAVSIM (navtest 12,146 · navhard 5,912, 공식 devkit EPDMS)", ""]
    if os.path.exists(J["navsim"]):
        d = json.load(open(J["navsim"])); done += 1
        L += ["| | navtest EPDMS | navhard EPDMS | navtest 토큰 정확도 (%) | navtest 복호 L2 avg (m, 교사 프레임) |", "|---|---|---|---|---|"]
        for a, lab in (("G", "행동 출력 G"), ("S", "행동 출력 S"), ("O", "행동 출력 O")):
            nt = [d["navtest"][f"{a}{s}"] for s in range(3)]; nh = [d["navhard"][f"{a}{s}"] for s in range(3)]
            ac = [100 * d["diag"][f"navtest_{a}{s}"]["acc"] for s in range(3)]; l2 = [d["diag"][f"navtest_{a}{s}"]["L2"][-1] for s in range(3)]
            L.append(f"| {lab} | {np.mean(nt):.2f} ± {np.std(nt):.2f} | {np.mean(nh):.2f} ± {np.std(nh):.2f} | {ms(ac)} | {ms(l2)} |")
        L.append("| **계획 출력(주행, 현재 최종)** | 91.08 | 36.03 | — | — |")
        b = d["boot_navtest"]
        L += ["", f"- ΔEPDMS navtest G−S {np.round(d['dEPDMS_navtest_G_S'], 2).tolist()} (로그 부트스트랩 하한 {b['GS']['lower']:+.2f}), "
              f"G−O {np.round(d['dEPDMS_navtest_G_O'], 2).tolist()} (하한 {b['GO']['lower']:+.2f}); navhard G−S {np.round(d['dEPDMS_navhard_G_S'], 2).tolist()}, G−O {np.round(d['dEPDMS_navhard_G_O'], 2).tolist()}.",
              f"- 판정(완화 규칙): **{'ADOPT' if d['ADOPT'] else '불채택'}**. 근거 `results/navsim_action_head_20261202/judge.json` ({d['time']}).", ""]
    else:
        L += ["판정 대기(navtrain 전수 기록 → select/final → 채점 체인 진행 중).", ""]
    # B2D
    L += ["## Bench2Drive (개방 루프 val 키프레임, ST-P3 L2·충돌)", ""]
    if os.path.exists(J["b2d"]):
        d = json.load(open(J["b2d"])); done += 1
        L += ["| | L2 1/2/3 s (m) | L2 avg (m) | 충돌 avg (%) | top-1 토큰 정확도 (%) |", "|---|---|---|---|---|"]
        L += arm_rows(d, [("G", "행동 출력 G"), ("S", "행동 출력 S"), ("O", "행동 출력 O")],
                      [("B", "**계획 출력(주행, GRPO full_s0)**"), ("SFT", "SFT 계획")])
        L += [""] + deltas(d) + [f"- 시드 = 머리 초기화 시드 0/1/2(학생 full_s0 하나). 근거 `results/b2d_action_head_20261202/judge.json` ({d['time']}).", ""]
    else:
        L += ["판정 대기(기록 → prep → select/final → judge 체인 진행 중).", ""]
    open(OUT, "w").write("\n".join(L) + "\n")
    print("ALL_DONE" if done == 3 else f"{done}/3", flush=True)


if __name__ == "__main__":
    main()

# 수정(2026-12-03): 교사 mfhead — 새 파일. judge json → 표(markdown). 사용: python tools/teacher_mfhead/table_mfhead.py <judge.json> > <md>
import json
import sys

J = json.load(open(sys.argv[1]))
NAME = {"head": "mfhead(교사 18 층 + 다중 프레임 머리)", "cur": "현 교사 텍스트 답(캐시)", "cam": "카메라 학생", "cam_radar": "카메라+레이더 토큰",
        "cam_lidar": "카메라+LiDAR 토큰"}


def f(x, k="mae"):
    if not x or x.get("n", 0) == 0:
        return "–"
    return f"{x[k]:.2f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}] (n {x['n']})"


def nm(s):
    if "@" in s:
        t, th = s.split("@")
        return f"{NAME[t]} @ {th}"
    return NAME[s]


print(f"# 교사 mfhead val 판정 (n 프레임 {J['n_frames']}, 사전 등록 sha {J['prereg_sha'][:12]}…)\n")
print("## 자기 짝 지표(행마다 물체 집합 다름)\n")
print("| 행 | 프레임당 보고 | P | R | 거리 MAE 전체 | 거리 MAE 작은 물체 | 시선 속도 MAE 이동 | 시선 속도 MAE 정지 |")
print("|---|---|---|---|---|---|---|---|")
for s, r in J["own_rows"].items():
    E = r["E"]
    print(f"| {nm(s)} | {E['per_frame']:.1f} | {E['precision']:.3f} [{E['precision_ci'][0]:.3f}, {E['precision_ci'][1]:.3f}] | "
          f"{E['recall']:.3f} [{E['recall_ci'][0]:.3f}, {E['recall_ci'][1]:.3f}] | {f(r['D'])} | {f(r['D_small'])} | {f(r['S_moving'])} | {f(r['S_static'])} |")
print("\n## 관문(머리 − 현 교사 텍스트, 공통 물체 짝, 장면 부트스트랩 95 % CI)\n")
e = J["E_head_vs_cur"]
print(f"- 재현율 Δ {e['d_recall']['delta']:+.3f} [{e['d_recall']['ci'][0]:+.3f}, {e['d_recall']['ci'][1]:+.3f}]")
print(f"- 정밀도 Δ {e['d_precision']['delta']:+.3f} [{e['d_precision']['ci'][0]:+.3f}, {e['d_precision']['ci'][1]:+.3f}] (비열등 문턱 −0.02)")
for k, lab in (("D", "거리 MAE"), ("S_moving", "이동 시선 속도 MAE")):
    x = J[k]
    if x.get("n", 0):
        print(f"- {lab}: 머리 {x['mae_a']:.2f} / 텍스트 {x['mae_b']:.2f}, Δ {x['delta']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}] (n {x['n']})")
v = J["verdict_head"]
print(f"- 판정: 개선 {v['improved']} · 정밀도 비열등 {v['NI_precision']} → **{'PASS' if v['PASS'] else 'FAIL'}**")
print(f"- 융합 목표(보고): 머리 이동 속도 MAE {J['fusion_targets']['head_moving_speed_mae']:.2f} m/s, ≤ 0.44 {J['fusion_targets']['le_0_44']}, ≤ 0.30 {J['fusion_targets']['le_0_30']}")
print("\n## 머리 vs 센서 모델(공통 물체 짝, 보고)\n")
print("| 비교 행 | 같은 재현율 | ΔR | ΔP | 거리 MAE 머리 / 모델 | 이동 속도 MAE 머리 / 모델 | 정지 속도 MAE 머리 / 모델 |")
print("|---|---|---|---|---|---|---|")
for s, c in J["paired_vs_students"].items():
    def pm(x):
        return f"{x['mae_a']:.2f} / {x['mae_b']:.2f} (n {x['n']})" if x.get("n", 0) else "–"
    print(f"| {nm(s)} | {c['equal_recall']} | {c['d_recall_head_minus']['delta']:+.3f} | {c['d_precision_head_minus']['delta']:+.3f} | "
          f"{pm(c['D'])} | {pm(c['S_moving'])} | {pm(c['S_static'])} |")

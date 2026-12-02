# 수정(2026-11-25): spat-2m(조향 경로) 이탈의 원인 분해 — 새 파일. 설계 docs/b2d_grpo_lateral_v2_20261125.md §1.
#   results.pkl 의 plan_modes(= anchor_refer ("spat","2m") 묶음의 48 모드 누적 궤적, plan_decoder.select 의 _vis_modes)와
#   plan_mode_probs(같은 묶음 선택 점수 softmax)만 쓴다. 새 추론 없음(CPU).
"""사용: python tools/b2d/grpo_lateral_v2/diag_spat_drift.py extract <results.pkl> --out <npz>
        python tools/b2d/grpo_lateral_v2/diag_spat_drift.py decompose --ref <sft.npz> --new <new.npz> [--new2 ...] --gt <gt_val.npz> --out <json>

분해(유효 ∧ GT 호 길이 ≥ 1 m 프레임, D = GT 경로 횡 거리 평균, b2d_reward_lateral.lateral_dists):
  ΔD = D(new, s_new) − D(ref, s_ref)
     = [D(new, s_new) − D(new, s_ref)]   (a) 선택 변화(새 모델 회귀 위에서)
     + [D(new, s_ref) − D(ref, s_ref)]   (b) 같은 모드의 회귀 이동
  반대 순서도 함께: [D(ref, s_new) − D(ref, s_ref)] + [D(new, s_new) − D(ref, s_new)].
  모드 번호와 무관한 분해: ΔD = Δ선택 손해(D 선택 − min_q D) + Δ모드 집합 최솟값 — 선택 분포가 거의 평평해(SFT 1 위 확률 중앙값 0.022 ≈ 1/48)
  모드 번호 일치율이 5 % 뿐이라, 번호 기준 두 순서 분해는 상호작용이 커서(순서에 따라 부호가 바뀜) 판단에는 이 분해를 쓴다.
  더해 48 모드 평균 D(회귀 전체 이동), 모드 일치율, 오라클(48 중 최소 D), plan_spat_2m = plan_modes[argmax] 확인.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "grpo_lateral"))


def cmd_extract(a):
    from summarize_openloop_plan import load
    res = load(a.results)
    modes = np.stack([np.asarray(r["img_bbox"]["plan_modes"], np.float32) for r in res])
    probs = np.stack([np.asarray(r["img_bbox"]["plan_mode_probs"], np.float32) for r in res])
    spat = np.stack([np.asarray(r["img_bbox"]["plan_spat_2m"], np.float32) for r in res])
    temp = np.stack([np.asarray(r["img_bbox"]["plan_temp_2hz"], np.float32) for r in res])
    sel = probs.argmax(1)
    err = float(np.abs(modes[np.arange(len(sel)), sel] - spat).max())
    if err > 1e-5:
        raise SystemExit(f"plan_spat_2m ≠ plan_modes[argmax] (최대 차 {err}) — plan_modes 가 선택 묶음이 아니다")
    tmp = str(a.out)[:-4] + ".tmp.npz" if str(a.out).endswith(".npz") else str(a.out) + ".tmp.npz"   # 수정(2026-11-25): 검토 B — 원자적 쓰기
    np.savez(tmp, modes=modes, probs=probs, spat=spat, temp=temp, sel=sel, results=str(Path(a.results).resolve()))
    os.replace(tmp, a.out)
    print(f"{a.results}: N {len(res)}, plan_spat_2m = plan_modes[argmax] 확인(최대 차 {err:.2e})")


def cmd_decompose(a):
    import b2d_reward_lateral as RL
    z = np.load(a.gt)
    GT, VAL = z["GT"], z["VAL"]
    R = dict(np.load(a.ref))          # NpzFile 색인은 매번 배열 전체를 다시 읽는다 → 한 번에 메모리로
    out = {}
    for nm, p in [("new", a.new)] + ([("new2", a.new2)] if a.new2 else []):
        Nz = dict(np.load(p))
        rows = []
        for i in np.flatnonzero(VAL):
            gp = RL.GTPath(GT[i])
            if gp.stationary:                          # GT 호 길이 < 1 m (lateral_openloop_b2d 의 S_MOVE 와 같은 문턱)
                continue
            sr, sn = int(R["sel"][i]), int(Nz["sel"][i])
            # 한 프레임의 GT 경로는 한 번만 만들고 48 모드 × 6 점을 한꺼번에 잰다(값은 lateral_dists 와 같음)
            dm_r = gp.dists(np.asarray(R["modes"][i], np.float64).reshape(-1, 2))[0].reshape(48, -1).mean(1)
            dm_n = gp.dists(np.asarray(Nz["modes"][i], np.float64).reshape(-1, 2))[0].reshape(48, -1).mean(1)
            dt_r = float(gp.dists(np.asarray(R["temp"][i], np.float64))[0].mean())
            dt_n = float(gp.dists(np.asarray(Nz["temp"][i], np.float64))[0].mean())
            rows.append((sr == sn, dm_r[sr], dm_n[sn], dm_n[sr], dm_r[sn], dm_r.mean(), dm_n.mean(), dm_r.min(), dm_n.min(),
                         float(np.abs(Nz["modes"][i, sr] - R["modes"][i, sr]).max()), dt_r, dt_n,
                         int(np.argmin(dm_r)) == sr, int(np.argmin(dm_n)) == sn))
        A = np.asarray(rows, np.float64)
        same = A[:, 0] > 0
        o = dict(n=len(A), mode_agree=float(same.mean()),
                 D_ref_deployed=float(A[:, 1].mean()), D_new_deployed=float(A[:, 2].mean()),
                 delta_total=float(A[:, 2].mean() - A[:, 1].mean()),
                 order1_a_selection=float((A[:, 2] - A[:, 3]).mean()), order1_b_regression=float((A[:, 3] - A[:, 1]).mean()),
                 order2_a_selection=float((A[:, 4] - A[:, 1]).mean()), order2_b_regression=float((A[:, 2] - A[:, 4]).mean()),
                 same_mode_frames=dict(n=int(same.sum()), D_ref=float(A[same, 1].mean()), D_new=float(A[same, 2].mean()),
                                       temp_D_ref=float(A[same, 10].mean()), temp_D_new=float(A[same, 11].mean())),
                 diff_mode_frames=dict(n=int((~same).sum()), D_ref=float(A[~same, 1].mean()), D_new=float(A[~same, 2].mean()),
                                       D_new_on_ref_mode=float(A[~same, 3].mean()), D_ref_on_new_mode=float(A[~same, 4].mean())),
                 D48_mean_ref=float(A[:, 5].mean()), D48_mean_new=float(A[:, 6].mean()),
                 oracle_ref=float(A[:, 7].mean()), oracle_new=float(A[:, 8].mean()),
                 # 모드 번호와 무관한 분해: ΔD = Δ(선택 손해 = D 선택 − D 최솟값) + Δ(모드 집합 최솟값)
                 sel_regret_ref=float((A[:, 1] - A[:, 7]).mean()), sel_regret_new=float((A[:, 2] - A[:, 8]).mean()),
                 delta_sel_regret=float((A[:, 2] - A[:, 8]).mean() - (A[:, 1] - A[:, 7]).mean()),
                 delta_oracle=float(A[:, 8].mean() - A[:, 7].mean()),
                 sel_is_oracle_ref=float(A[:, 12].mean()), sel_is_oracle_new=float(A[:, 13].mean()),
                 reg_maxdiff_on_ref_mode_median=float(np.median(A[:, 9])),
                 temp_D_ref=float(A[:, 10].mean()), temp_D_new=float(A[:, 11].mean()),
                 new=str(p), ref=str(a.ref))
        out[nm] = o
        print(nm, json.dumps(o, ensure_ascii=False, indent=1))
    tmp = Path(str(a.out) + ".tmp"); tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1)); tmp.replace(a.out)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract"); e.add_argument("results"); e.add_argument("--out", required=True)
    d = sp.add_parser("decompose"); d.add_argument("--ref", required=True); d.add_argument("--new", required=True)
    d.add_argument("--new2", default=None); d.add_argument("--gt", required=True); d.add_argument("--out", required=True)
    a = ap.parse_args()
    {"extract": cmd_extract, "decompose": cmd_decompose}[a.cmd](a)


if __name__ == "__main__":
    main()

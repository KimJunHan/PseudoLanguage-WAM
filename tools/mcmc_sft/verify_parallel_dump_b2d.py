# 수정(2026-11-17): 사용자 요청 "B2D MCMC SFT 덤프 병렬화(내용 불변)" — 새 파일. dump_plan_modes_b2d.py --parallel 산출물 검사·비교.
"""병렬 덤프 검사 / 두 덤프 비교.

1) 검사(--dump D): 덤프 전체를 load_dump(완료 필수: 샤드 수·색인 0..N-1 연속·box_counts 합)로 읽고, 샤드 k(>0)마다
   병렬 워커가 남긴 예열 기록(shard_k.warm.npz: 색인 s0-W..s0-1 의 modes·raw_logits·plan, 빈 뱅크에서 시작)을 샤드 k-1 에
   실제로 들어간 같은 색인 값과 비교한다. 예열 끝 프레임(s0-1)의 차 = 샤드 k 시작 시점 뱅크 상태가 순차 덤프와 얼마나 같은지의 척도.
   덤프 자체가 비결정이라(결정적 커널을 쓰지 않음 — 순차 덤프 두 번도 표본마다 다르다: 스모크 실측 plan 평균 차 ≈ 1.6 cm,
   선택 모드 불일치 ≈ 4.8 %, 최대 ≈ 1.1 m) 표본별 0 차를 요구할 수 없다. 그래서 모든 샤드의 예열 끝 --tail 프레임을 모아
   plan 평균 차 > --tol_mean(m), 선택 모드 불일치율 > --tol_sel, 또는 어느 프레임이든 plan 차 > --tol_gross(m) 이면 실패(rc 1).
   기본값은 순차 대 순차 기준선의 약 2 배(평균 0.03 m, 불일치 0.08)와 평가 대조 기준(--ref_gross_tol 2.0 m)이다.
   par.json 이 없는 샤드(체인의 순차 덤프가 쓴 샤드)는 순차 계산이라 검사 대상이 아니다 — 개수만 보고한다.
   남은 임시 파일(*.tmp<PID>*, 순차 원본의 *.tmp.npz/*.state.pt.tmp)·claim 은 쓰는 프로세스가 살아 있으면 실패, 죽었으면 지우고 보고한다.
2) 비교(--dump D --ref R [--ref2 R2]): 겹치는 색인에서 데이터 필드(모델과 무관)는 완전 일치를 요구하고, 모델 필드(modes, raw_logits, plan, sel,
   metric)는 차이 통계를 낸다(비결정 커널 때문에 순차 덤프끼리도 0 이 아니다). 통계는 D 의 샤드 시작 직후 10 프레임 / 나머지로도 나눈다.
   --ref2(두 번째 순차 덤프)를 주면 같은 구역의 R2 대 R 차를 비결정 기준선으로 재고, D 대 R 의 구역별 plan 평균 차가
   max(2 × 기준선, 기준선 + 0.02 m) 를, 선택 불일치율이 max(2 × 기준선, 기준선 + 0.05) 를 넘으면 실패한다(스모크 검증용).
사용: PYTHONPATH=. python tools/mcmc_sft/verify_parallel_dump_b2d.py --dump <dir> [--ref <dir>] [--allow_incomplete] [--out report.json]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dump_plan_modes_b2d import load_dump, shard_path  # noqa: E402

DATA_KEYS = ("idx", "token", "folder", "frame_idx", "timestamp", "gt_disp", "gt_traj", "gt_mask", "ego_status", "cmd", "valid",
             "box_counts")
MODEL_KEYS = ("modes", "raw_logits", "plan", "metric")


def diff_stats(x, y):
    d = np.abs(x.astype(np.float64) - y.astype(np.float64)).reshape(len(x), -1).max(1)
    return {"max": float(d.max()) if len(d) else 0.0, "mean": float(d.mean()) if len(d) else 0.0,
            "p99": float(np.percentile(d, 99)) if len(d) else 0.0, "n_gt_1e-5": int((d > 1e-5).sum()),
            "n_gt_1cm": int((d > 0.01).sum()), "n_gt_10cm": int((d > 0.1).sum()), "n": int(len(d))}


def region_masks(dump, idx):
    """D 의 manifest 샤드 기준: 샤드(0 제외) 시작 직후 10 프레임 / 나머지."""
    pos = np.full(len(idx), 10 ** 6)
    for s0, s1 in dump["manifest"]["shards"][1:]:
        m = (idx >= s0) & (idx < s1)
        pos[m] = idx[m] - s0
    return {"first10_after_shard_start": pos < 10, "rest": pos >= 10}


def region_stats(a, b, pa, pb, masks):
    out = {}
    for lab, m in masks.items():
        dp = np.abs(a["plan"][pa][m].astype(np.float64) - b["plan"][pb][m]).reshape(int(m.sum()), -1).max(1)
        out[lab] = {"n": int(m.sum()), "plan_mean": float(dp.mean()) if len(dp) else 0.0,
                    "plan_p99": float(np.percentile(dp, 99)) if len(dp) else 0.0,
                    "sel_disagree_rate": float((a["sel"][pa][m] != b["sel"][pb][m]).mean()) if len(dp) else 0.0}
    return out


def compare(a, b, region_ref=None):
    ia, ib = a["idx"], b["idx"]
    common, pa, pb = np.intersect1d(ia, ib, return_indices=True)
    rep = {"n_common": int(len(common)), "data_mismatch": []}
    if region_ref is not None:
        rep["regions"] = region_stats(a, b, pa, pb, region_masks(region_ref, common))
    for k in DATA_KEYS:
        if not np.array_equal(a[k][pa], b[k][pb]):
            rep["data_mismatch"].append(k)
    for j, (x, y) in enumerate(zip(pa, pb)):
        if not (np.array_equal(a["boxes"][x], b["boxes"][y]) and np.array_equal(a["attr"][x], b["attr"][y])):
            rep["data_mismatch"].append(f"boxes/attr@{int(common[j])}"); break
    for k in MODEL_KEYS:
        rep[k] = diff_stats(a[k][pa], b[k][pb])
    rep["sel_agree"] = float((a["sel"][pa] == b["sel"][pb]).mean()) if len(pa) else 1.0
    rep["sel_agree_n_diff"] = int((a["sel"][pa] != b["sel"][pb]).sum())
    return rep


def check_warm(d, dump, tail, tol_mean, tol_sel, tol_gross):
    man = dump["manifest"]
    shards = [tuple(s) for s in man["shards"]]
    pos = {int(i): j for j, i in enumerate(dump["idx"])}
    rep = {"shards": len(shards), "par_shards": 0, "seq_shards": 0, "warmup_frames": set(), "per_shard": {}, "fail": []}
    all_dp, all_dis = [], []
    for k, (s0, s1) in enumerate(shards):
        pj = os.path.join(d, f"shard_{k:04d}.par.json")
        if not os.path.exists(pj):
            rep["seq_shards"] += 1
            continue
        rep["par_shards"] += 1
        p = json.load(open(pj))
        if tuple(p["range"]) != (s0, s1):
            rep["fail"].append(f"샤드 {k}: par.json 범위 {p['range']} != manifest {(s0, s1)}")
        rep["warmup_frames"].add(int(p["warmup_frames"]))
        if k == 0:
            continue
        wz = np.load(os.path.join(d, f"shard_{k:04d}.warm.npz"))
        widx = wz["idx"]
        exp_w0 = max(0, s0 - int(p["warmup_frames"]))
        if not np.array_equal(widx, np.arange(exp_w0, s0)):
            rep["fail"].append(f"샤드 {k}: 예열 색인 {widx[:1]}..{widx[-1:]} != {exp_w0}..{s0 - 1}")
            continue
        if len(widx) == 0:
            rep["fail"].append(f"샤드 {k}: 예열 0 프레임 — 뱅크 상태 수렴 검사 불가")
            continue
        sel = slice(max(0, len(widx) - tail), len(widx))
        j = np.array([pos[int(i)] for i in widx[sel]])
        dp = np.abs(wz["plan"][sel].astype(np.float64) - dump["plan"][j]).reshape(len(j), -1).max(1)
        dm = np.abs(wz["modes"][sel].astype(np.float64) - dump["modes"][j]).reshape(len(j), -1).max(1)
        dl = np.abs(wz["raw_logits"][sel].astype(np.float64) - dump["raw_logits"][j]).reshape(len(j), -1).max(1)
        sel_dis = int((wz["raw_logits"][sel].argmax(1) != dump["raw_logits"][j].argmax(1)).sum())
        rep["per_shard"][k] = {"tail": int(len(j)), "plan_max": float(dp.max()), "plan_last": float(dp[-1]),
                               "modes_max": float(dm.max()), "logit_max": float(dl.max()), "sel_disagree": sel_dis}
        all_dp.append(dp); all_dis.append(wz["raw_logits"][sel].argmax(1) != dump["raw_logits"][j].argmax(1))
    if all_dp:
        dp, dis = np.concatenate(all_dp), np.concatenate(all_dis)
        rep["tail_all"] = {"n": int(len(dp)), "plan_mean": float(dp.mean()), "plan_p99": float(np.percentile(dp, 99)),
                           "plan_max": float(dp.max()), "sel_disagree_rate": float(dis.mean())}
        if dp.mean() > tol_mean or dis.mean() > tol_sel or dp.max() > tol_gross:
            rep["fail"].append(f"예열 끝 {len(dp)} 프레임: plan 평균 차 {dp.mean():.4f} m (허용 {tol_mean}), 선택 불일치율 "
                               f"{dis.mean():.3f} (허용 {tol_sel}), 최대 {dp.max():.3f} m (허용 {tol_gross})")
    rep["warmup_frames"] = sorted(rep["warmup_frames"])
    if len(rep["warmup_frames"]) > 1:
        rep["fail"].append(f"샤드마다 warmup_frames 가 다르다 {rep['warmup_frames']}")
    rep["cleaned"], live = clean_leftovers(d)
    if live:
        rep["fail"].append(f"살아 있는 프로세스의 claim/임시 파일 {live[:5]} — 덤프가 아직 쓰는 중")
    return rep


def proc_start(pid):
    try:
        t = open(f"/proc/{pid}/stat").read()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return t[t.rindex(")") + 2:].split()[19]


def seq_dump_running(d):
    """같은 --out 으로 도는 덤프 프로세스(순차 원본 포함)가 있는지 /proc cmdline 으로 본다."""
    rd = os.path.realpath(d)
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            cl = open(f"/proc/{p}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        if any(x.endswith(b"dump_plan_modes_b2d.py") for x in cl) and b"--out" in cl:
            o = cl[cl.index(b"--out") + 1].decode()
            if os.path.realpath(o if os.path.isabs(o) else os.path.join(os.readlink(f"/proc/{p}/cwd"), o)) == rd:
                return True
    return False


def clean_leftovers(d):
    """죽은 쓰기 프로세스가 남긴 임시 파일·claim 은 지우고, 살아 있는 쪽 것은 목록으로 돌려준다."""
    import re
    cleaned, live = [], []
    for f in sorted(glob.glob(os.path.join(d, "*.tmp*"))):
        m = re.search(r"\.tmp(\d+)", os.path.basename(f))
        if m:
            alive = proc_start(int(m.group(1))) is not None
        else:                      # 순차 원본의 *.tmp.npz / *.state.pt.tmp (PID 없음)
            alive = seq_dump_running(d)
        if alive:
            live.append(f)
        else:
            os.unlink(f); cleaned.append(os.path.basename(f))
    for f in sorted(glob.glob(os.path.join(d, "*.claim"))):
        c = open(f).read().split()
        if len(c) >= 3 and proc_start(int(c[1])) == c[2]:
            live.append(f)
        else:
            os.unlink(f); cleaned.append(os.path.basename(f))
    return cleaned, live


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--ref", default=None, help="비교할 다른 덤프(겹치는 색인)")
    ap.add_argument("--ref2", default=None, help="두 번째 순차 덤프 — --ref 와의 차를 비결정 기준선으로 써서 구역별 판정")
    ap.add_argument("--allow_incomplete", action="store_true", help="스모크 비교 전용: 없는 샤드 허용")
    ap.add_argument("--tail", type=int, default=20, help="예열 끝 몇 프레임을 비교할지")
    ap.add_argument("--tol_mean", type=float, default=0.03, help="예열 끝 프레임 plan 평균 차 허용(m)")
    ap.add_argument("--tol_sel", type=float, default=0.08, help="예열 끝 프레임 선택 모드 불일치율 허용")
    ap.add_argument("--tol_gross", type=float, default=2.0, help="예열 끝 프레임 plan 최대 차 허용(m)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dump = load_dump(a.dump, require_complete=not a.allow_incomplete)
    rep = {"dump": a.dump, "n": int(len(dump["idx"]))}
    fail = []
    if a.ref:
        ref = load_dump(a.ref, require_complete=not a.allow_incomplete)
        rep["vs_ref"] = compare(dump, ref, region_ref=dump)
        rep["vs_ref"]["ref"] = a.ref
        if a.ref2:
            rep["ref2_vs_ref"] = compare(load_dump(a.ref2, require_complete=not a.allow_incomplete), ref, region_ref=dump)
            for lab, r in rep["vs_ref"]["regions"].items():
                fl = rep["ref2_vs_ref"]["regions"][lab]
                lim_p = max(2 * fl["plan_mean"], fl["plan_mean"] + 0.02)
                lim_s = max(2 * fl["sel_disagree_rate"], fl["sel_disagree_rate"] + 0.05)
                r["limit_plan_mean"], r["limit_sel"] = lim_p, lim_s
                if r["plan_mean"] > lim_p or r["sel_disagree_rate"] > lim_s:
                    fail.append(f"{lab}: plan 평균 차 {r['plan_mean']:.4f} (한도 {lim_p:.4f}), 선택 불일치 "
                                f"{r['sel_disagree_rate']:.3f} (한도 {lim_s:.3f}) — 순차 대 순차 기준선 대비 초과")
    rep["warm"] = check_warm(a.dump, dump, a.tail, a.tol_mean, a.tol_sel, a.tol_gross)
    fail += rep["warm"]["fail"]
    if a.ref and rep["vs_ref"]["data_mismatch"]:
        fail.append(f"데이터 필드 불일치 {rep['vs_ref']['data_mismatch']}")
    rep["ok"] = not fail
    s = json.dumps(rep, indent=1, ensure_ascii=False, default=str)
    if a.out:
        open(a.out, "w").write(s)
    print(s)
    if fail:
        print("[실패]", fail)
        sys.exit(1)
    print("[통과]", a.dump)


if __name__ == "__main__":
    main()

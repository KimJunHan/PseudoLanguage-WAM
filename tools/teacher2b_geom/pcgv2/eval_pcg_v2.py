# 수정(2026-11-26): tools/teacher_geom_pilot/eval_pcg.py 의 사본 — PCG v2 형식(pcg_common_v2)·v2 자료 경로만 바꿈(그 밖 동일). 원본은 건드리지 않음.
# 수정(2026-11-25): 사용자 지시 "교사 기하 개선 사전 시험" — 새 파일. 사전 등록 판정 규칙 계산(CPU, GT 는 채점에만).
"""평가 집합 E = train 부분집합(장면 4 번째마다) ∩ train.B 장면(3,816 표본) — fold A 로만 학습한 교사에게 미학습, nuScenes val 미사용.
규칙(docs/teacher_geometry_pilot_20261125.md §3, 측정 전 고정 — 2026-11-25 독립 검토 2 회 반영판, §7 기록)
  GT      : valid_flag ∧ 10 클래스 ∧ BEV ≤ 50 m
  학생 놓침(주): 2 m 안에 학생 상자(클래스 무관, 점수 ≥ 0.05)가 하나도 없는 GT — 학생 쿼리가 근처에 없는 '위치 놓침'
  학생 놓침(보조, 보고만): 점수 ≥ 0.3·같은 클래스·2 m 탐욕 1:1 에 안 짝지어진 GT (§4 정의)
  교사    : 3D 중심 BEV, 클래스 무관 2 m 탐욕 1:1
  대조    : 표본 i 대신 E 안 (i + k·n//11) mod n 번째(k = 1..10, 같은 장면이면 다음 표본) 교사 답 — 10 개 평균
  규칙 1  : Δ = 교사가 찾은 위치 놓침 비율 − 대조 평균. 장면 붓스트랩 1,000 회 95 % 구간. 통과 = Δ ≥ 0.10 그리고 하한 ≥ 0.05
  규칙 2  : 부분집단 = GT 클래스 × 거리(0–15/15–30/30–50), 2 m 둘 다 짝 ≥ 100 (K 개). 중심 오차 차(교사 − 학생) 평균,
            장면 붓스트랩 20,000 회, 양측 α = 0.05/(2K)(두 갈래 Bonferroni). 통과 = 상한 < 0 그리고 차 ≤ −max(0.05 m, 0.2·학생 평균)
            그리고 4 m 짝으로 다시 재도 상한 < 0(2 m 절단이 교사 꼬리를 더 많이 자르는 편향 점검)
  보호 조건(통과의 필요조건): 병합 뒤 교사 물체/표본 ≤ 1.5 × GT(10 클래스·LiDAR ≥ 1·55 m)/표본, 정밀도@2 m ≥ 0.41(현 교사 값),
            생성 상한 도달 행 ≤ 1 %
  규칙 1b : 학생 상자(점수 ≥ 0.05)는 2 m 안에 있으나 0.3·같은 클래스 짝은 없는 GT(확인 신호 몫)에서 같은 Δ. 통과 = Δ ≥ 0.05 ∧ 하한 ≥ 0.03
  종합    : 보호 조건 ∧ (규칙 1 ∨ 규칙 1b ∨ 규칙 2)
입력 교사 형식
  --pcg <gen.jsonl>  PCG 교사 생성 / --pcg_labels SFT 정답 자체(오라클) / --old 현 교사(8 칸)
"""
import argparse
import io
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]  # 수정: 사본 위치가 한 단계 깊음
sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot"))
sys.path.insert(0, str(ROOT / "tools/vla_teacher"))
sys.path.insert(0, str(ROOT / "tools/teacher2b_geom/pcgv2"))
import pcg_common_v2 as P  # noqa: E402  # 수정(2026-11-26): v2 형식(개수 먼저·u 순서)

CLASSES = P.CLASSES
DBINS = ["0-15", "15-30", "30-50"]


class _CPU(pickle.Unpickler):
    # 프로젝트가 만든 로컬 추론 결과(results.pkl)만 읽는다(§4 스크립트와 같은 로더).
    def find_class(self, m, n):
        if m == "torch.storage" and n == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu")
        return super().find_class(m, n)


def greedy(d, thr):
    pairs = []
    if d.size == 0:
        return pairs
    ui, uj = set(), set()
    for f in np.argsort(d, axis=None, kind="stable"):
        i, j = np.unravel_index(f, d.shape)
        if d[i, j] > thr:
            break
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); pairs.append((int(i), int(j)))
    return pairs


def load_rows(path):
    return [json.loads(l) for l in open(path)]


def teacher_from_pcg(eval_rows, gen=None):
    """반환 token → (cls (N,), xyz (N,3)), 통계. gen=None 이면 SFT 정답(오라클)."""
    gmap = {}
    if gen is not None:
        for r in gen:
            k = (r["token"], r["cam"])
            if k in gmap:
                raise RuntimeError(f"생성 중복 {k}")
            gmap[k] = r
    per = defaultdict(list)
    st = dict(rows=0, bad_lines=0, objs=0, hit_max=0, missing_rows=0)
    for r in eval_rows:
        cam = dict(cam_intrinsic=r["K"], sensor2lidar_rotation=r["s2l_R"], sensor2lidar_translation=r["s2l_t"])
        if gen is None:
            text = r["answer"]
        else:
            g = gmap.get((r["token"], r["cam"]))
            if g is None:
                st["missing_rows"] += 1
                continue
            text = g["gen_text"]; st["hit_max"] += int(bool(g.get("hit_max")))
        objs, bad = P.parse_answer(text)
        st["rows"] += 1; st["bad_lines"] += bad; st["objs"] += len(objs)
        per[r["token"]].append(([o["cls"] for o in objs], P.lift(objs, cam)))
    if gen is not None:
        want = {(r["token"], r["cam"]) for r in eval_rows}
        st["extra_rows"] = sum(k not in want for k in gmap)
        if st["extra_rows"]:
            raise RuntimeError(f"평가 목록에 없는 생성 행 {st['extra_rows']} 개")
    if st["missing_rows"]:
        raise RuntimeError(f"생성이 없는 (표본, 캠) {st['missing_rows']} 개 — 생성이 끝나지 않았다")
    out = {t: P.merge_cams(v) for t, v in per.items()}
    st["objs_after_merge_per_sample"] = float(np.mean([len(v[0]) for v in out.values()]))
    return out, st


def teacher_from_old(tokens):
    import common_v2 as C
    want = set(tokens); out = {}
    for f in ("teacher_A.jsonl", "teacher_B.jsonl"):
        for line in open(ROOT / "data/nuscenes/laq_cache/_index" / f):
            r = json.loads(line)
            if r["token"] in want:
                if r["teacher"] != "A":
                    raise RuntimeError(f"{r['token']}: train.B 표본인데 교사 {r['teacher']} (fold 규칙 위반)")
                ob = C.parse_answer(r["gen_text"])["objects"]
                cls = np.array([o["name"] for o in ob])
                xyz = np.array([[o["lat"], o["lon"], 0.0] for o in ob], np.float64).reshape(-1, 3)
                out[r["token"]] = (cls, xyz)
    if set(out) != want:
        raise RuntimeError(f"현 교사 답 없음 {len(want - set(out))}")
    return out, dict(objs_per_sample=float(np.mean([len(v[0]) for v in out.values()])))


R1_DELTA, R1_LO = 0.10, 0.05    # 규칙 1(위치 놓침) — 2026-11-25 현 교사(Δ −0.003)·오라클(0.577) 측정 뒤, PCG 생성 채점 전 고정(§3)
R1B_DELTA, R1B_LO = 0.05, 0.03  # 규칙 1b(확인 신호: 학생 저점수 상자는 있으나 0.3 짝 실패) — 같은 시점 고정
N_CTRL = 10
S_LOW = 0.05


def control_maps(infos):
    n = len(infos); out = []
    for k in range(1, N_CTRL + 1):
        m = {}
        for i, info in enumerate(infos):
            j = (i + k * n // (N_CTRL + 1)) % n
            while infos[j]["scene_token"] == info["scene_token"]:
                j = (j + 1) % n
            m[info["token"]] = infos[j]["token"]
        out.append(m)
    return out


def tmatch(gb, idx, teacher_entry, thr):
    cls, xyz = teacher_entry
    if not len(cls) or not len(idx):
        return {}
    d = np.linalg.norm(gb[idx, None, :2] - xyz[None, :, :2], axis=2)
    return {int(idx[i]): float(d[i, j]) for i, j in greedy(d, thr)}


def per_object(infos, res, teacher, ctrls):
    rows = []
    for info, r in zip(infos, res):
        gb = info["gt_boxes"]; gn = info["gt_names"]
        idx = np.where(info["valid_flag"] & np.isin(gn, CLASSES) & (np.linalg.norm(gb[:, :2], axis=1) <= 50))[0]
        if not len(idx):
            continue
        p = r["img_bbox"]
        pb_all = p["boxes_3d"].numpy(); ps = p["scores_3d"].numpy(); pl_all = p["labels_3d"].numpy()
        # 위치 놓침: 클래스 무관 점수 ≥ S_LOW 상자가 2 m 안에 없음(존재 검사)
        low = pb_all[ps >= S_LOW]
        near = (np.linalg.norm(gb[idx, None, :2] - low[None, :, :2], axis=2) <= 2.0).any(1) if len(low) else np.zeros(len(idx), bool)
        k = ps >= 0.3
        pb, pl = pb_all[k], pl_all[k]
        sm, sm4 = {}, {}
        for c in np.unique(gn[idx]):
            gi = idx[gn[idx] == c]; pj = np.where(pl == CLASSES.index(c))[0]
            if len(pj):
                d = np.linalg.norm(gb[gi, None, :2] - pb[None, pj, :2], axis=2)
                for i, j in greedy(d, 2.0):
                    sm[int(gi[i])] = float(d[i, j])
                for i, j in greedy(d, 4.0):
                    sm4[int(gi[i])] = float(d[i, j])
        tm = tmatch(gb, idx, teacher[info["token"]], 2.0)
        tm4 = tmatch(gb, idx, teacher[info["token"]], 4.0)
        cms = [tmatch(gb, idx, teacher[c[info["token"]]], 2.0) for c in ctrls]
        for q, j in enumerate(idx):
            dist = float(np.linalg.norm(gb[j, :2]))
            rows.append(dict(scene=info["scene_token"], cls=str(gn[j]), dbin=0 if dist < 15 else (1 if dist < 30 else 2),
                             s=sm.get(int(j)), s4=sm4.get(int(j)), t=tm.get(int(j)), t4=tm4.get(int(j)),
                             near=bool(near[q]), c=float(np.mean([int(j) in cm for cm in cms]))))
    return rows


def guards(infos, teacher, st):
    n_gt55, n_t, n_hit = 0, 0, 0
    for info in infos:
        gb = info["gt_boxes"]; gn = info["gt_names"]
        g = np.where(np.isin(gn, CLASSES) & (info["num_lidar_pts"] >= 1))[0]
        n_gt55 += int((np.linalg.norm(gb[g, :2], axis=1) <= 55).sum())
        cls, xyz = teacher[info["token"]]
        n_t += len(cls)
        if len(cls) and len(g):
            n_hit += int((np.linalg.norm(xyz[:, None, :2] - gb[None, g, :2], axis=2).min(1) <= 2.0).sum())
    n = len(infos)
    obj_ratio = (n_t / n) / (n_gt55 / n)
    prec = n_hit / max(n_t, 1)
    hit_frac = st.get("hit_max", 0) / max(st.get("rows", 1), 1)
    return dict(teacher_obj_per_sample=n_t / n, gt55_per_sample=n_gt55 / n, obj_ratio=obj_ratio, precision_at2m=prec,
                hit_max_frac=hit_frac, pass_=bool(obj_ratio <= 1.5 and prec >= 0.41 and hit_frac <= 0.01))


def polar(infos, teacher):
    """교사 ↔ GT(모든 클래스, valid, ≤55 m) 탐욕 짝(문턱 max(3 m, 0.3·거리)) 의 방위각·거리 오차(거리 구간별 중앙값)."""
    acc = defaultdict(list)
    for info in infos:
        cls, xyz = teacher[info["token"]]
        gb = info["gt_boxes"]
        idx = np.where(info["valid_flag"] & np.isin(info["gt_names"], CLASSES) & (np.linalg.norm(gb[:, :2], axis=1) <= 55))[0]
        if not len(cls) or not len(idx):
            continue
        G = gb[idx, :2]; T = xyz[:, :2]
        d = np.linalg.norm(G[:, None] - T[None], axis=2)
        r = np.linalg.norm(G, axis=1)
        ok = d <= np.maximum(3.0, 0.3 * r)[:, None]
        dd = np.where(ok, d, np.inf)
        for i, j in greedy(dd, 1e9):
            be = abs((np.degrees(np.arctan2(T[j, 0], T[j, 1])) - np.degrees(np.arctan2(G[i, 0], G[i, 1])) + 180) % 360 - 180)
            re = float(np.linalg.norm(T[j]) - r[i])
            b = "0-10" if r[i] < 10 else ("10-20" if r[i] < 20 else ("20-30" if r[i] < 30 else "30-55"))
            for k in ("all", b):
                acc[k].append((be, re, r[i]))
    out = {}
    for k, v in acc.items():
        v = np.array(v)
        out[k] = dict(n=len(v), bearing_deg_med=float(np.median(v[:, 0])), range_abs_med=float(np.median(np.abs(v[:, 1]))),
                      range_signed_med=float(np.median(v[:, 1])), range_rel_med=float(np.median(np.abs(v[:, 1]) / np.maximum(v[:, 2], 1))))
    return out


def _boot_idx(S, n, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, S, (n, S))


def judge(rows, n_arms=2):
    scenes = sorted({r["scene"] for r in rows}); sid = {s: i for i, s in enumerate(scenes)}; S = len(scenes)
    B1 = _boot_idx(S, 1000, 0)
    out = dict(n_gt=len(rows))
    tot = len(rows)
    out["teacher_recall"] = sum(r["t"] is not None for r in rows) / tot
    out["control_recall"] = sum(r["c"] for r in rows) / tot
    out["student_recall_0.3"] = sum(r["s"] is not None for r in rows) / tot
    out["student_near_0.05"] = sum(r["near"] for r in rows) / tot
    for b in range(3):
        rb = [r for r in rows if r["dbin"] == b]
        out[f"teacher_recall_{DBINS[b]}"] = sum(r["t"] is not None for r in rb) / max(len(rb), 1)

    def rule1(miss, tag):
        sc = np.array([sid[r["scene"]] for r in miss], int)
        m_s = np.bincount(sc, minlength=S).astype(float)
        t_s = np.bincount(sc, weights=[float(r["t"] is not None) for r in miss], minlength=S)
        c_s = np.bincount(sc, weights=[r["c"] for r in miss], minlength=S)
        M = m_s[B1].sum(1)
        if (M == 0).any():
            raise RuntimeError("붓스트랩 표본에 놓침 0 — 추정 불가")
        bd = (t_s[B1].sum(1) - c_s[B1].sum(1)) / M
        lo, hi = np.percentile(bd, [2.5, 97.5])
        d = dict(def_=tag, n_miss=int(m_s.sum()), teacher_only=float(t_s.sum() / m_s.sum()),
                 control_only=float(c_s.sum() / m_s.sum()), delta=float((t_s.sum() - c_s.sum()) / m_s.sum()),
                 ci95=[float(lo), float(hi)], per_scene=dict(m=m_s.tolist(), t=t_s.tolist(), c=c_s.tolist()))
        for b in range(3):
            mb = [r for r in miss if r["dbin"] == b]
            d[f"n_miss_{DBINS[b]}"] = len(mb)
            d[f"teacher_only_{DBINS[b]}"] = sum(r["t"] is not None for r in mb) / max(len(mb), 1)
            d[f"control_only_{DBINS[b]}"] = sum(r["c"] for r in mb) / max(len(mb), 1)
        return d
    r1 = rule1([r for r in rows if not r["near"]], f"no student box (any class, score>={S_LOW}) within 2 m")
    r1["pass_"] = None if R1_DELTA is None else bool(r1["delta"] >= R1_DELTA and r1["ci95"][0] >= R1_LO)
    out["rule1"] = r1
    r1b = rule1([r for r in rows if r["near"] and r["s"] is None],
                f"student box (any class, score>={S_LOW}) within 2 m but no >=0.3 class-aware 2 m match (confirmation)")
    r1b["pass_"] = bool(r1b["delta"] >= R1B_DELTA and r1b["ci95"][0] >= R1B_LO)
    out["rule1b"] = r1b
    out["rule1_secondary_s03"] = rule1([r for r in rows if r["s"] is None], "student >=0.3 class-aware 2 m 1:1 unmatched (report only)")
    out["scenes"] = scenes
    # 규칙 2
    groups = {}
    for c in CLASSES:
        for b in range(3):
            g = [r for r in rows if r["cls"] == c and r["dbin"] == b and r["s"] is not None and r["t"] is not None]
            if len(g) >= 100:
                groups[f"{c}|{DBINS[b]}"] = g
    K = max(len(groups), 1); alpha = 0.05 / (n_arms * K)
    B2 = _boot_idx(S, 20000, 1)

    def boot_ci(g, a_key, b_key):
        dt = np.array([r[a_key] - r[b_key] for r in g]); s_ = np.array([sid[r["scene"]] for r in g])
        Sd = np.bincount(s_, weights=dt, minlength=S); N = np.bincount(s_, minlength=S).astype(float)
        nn = N[B2].sum(1)
        if (nn == 0).any():
            raise RuntimeError(f"붓스트랩 표본에 부분집단 물체 0 ({int((nn == 0).sum())} 회)")
        bm = Sd[B2].sum(1) / nn
        lo, hi = np.percentile(bm, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        return float(dt.mean()), float(lo), float(hi), len(g)
    r2 = dict(K=len(groups), alpha=alpha, n_boot=20000, groups={})
    any_pass = False
    for k, g in groups.items():
        diff, lo, hi, n = boot_ci(g, "t", "s")
        smean = float(np.mean([r["s"] for r in g]))
        g4 = [r for r in rows if f"{r['cls']}|{DBINS[r['dbin']]}" == k and r["s4"] is not None and r["t4"] is not None]
        d4, lo4, hi4, n4 = boot_ci(g4, "t4", "s4")
        floor = -max(0.05, 0.2 * smean)
        ok = bool(hi < 0 and diff <= floor and hi4 < 0)
        any_pass |= ok
        r2["groups"][k] = dict(n=n, teacher=float(np.mean([r["t"] for r in g])), student=smean, diff=diff, ci=[lo, hi],
                               floor=floor, n4=n4, diff4=d4, ci4=[lo4, hi4], pass_=ok)
    r2["pass_"] = any_pass
    out["rule2"] = r2
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pcg"); g.add_argument("--pcg_labels", action="store_true"); g.add_argument("--old", action="store_true")
    ap.add_argument("--eval_rows", default="results/teacher2b_geom_20261126/pcgv2/data/eval_trainsubB.jsonl")
    ap.add_argument("--infos", default="results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl")
    ap.add_argument("--pred", default="results/lang_distill_study_20261125/trainsub_s1_e3nuim/results.pkl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows_e = load_rows(ROOT / a.eval_rows)
    toks = list(dict.fromkeys(r["token"] for r in rows_e))
    allinfo = pickle.load(open(ROOT / a.infos, "rb"))["infos"]
    allres = _CPU(open(ROOT / a.pred, "rb")).load()
    assert len(allinfo) == len(allres)
    pos = {i["token"]: k for k, i in enumerate(allinfo)}
    infos = [allinfo[pos[t]] for t in toks]; res = [allres[pos[t]] for t in toks]
    if a.old:
        teacher, st = teacher_from_old(toks); src = "old_teacher_8slot"
    elif a.pcg_labels:
        teacher, st = teacher_from_pcg(rows_e, None); src = "pcg_sft_labels_oracle"
    else:
        pth = Path(a.pcg) if Path(a.pcg).is_absolute() else ROOT / a.pcg
        teacher, st = teacher_from_pcg(rows_e, load_rows(pth)); src = a.pcg
    if set(teacher) != set(toks):
        raise RuntimeError(f"교사 표본 수 {len(teacher)} ≠ 평가 표본 {len(toks)}")
    rows = per_object(infos, res, teacher, control_maps(infos))
    out = dict(source=src, n_samples=len(toks), n_scenes=len({i["scene_token"] for i in infos}), teacher_stats=st,
               note="results.pkl 은 token 이 없어 infos 순서(길이 검사)로 맞춘다 — §4 와 같은 방식")
    out.update(judge(rows))
    out["guards"] = guards(infos, teacher, st)
    out["PASS"] = bool(out["guards"]["pass_"] and (out["rule1"]["pass_"] or out["rule1b"]["pass_"] or out["rule2"]["pass_"]))
    out["polar"] = polar(infos, teacher)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    brief = {k: out[k] for k in ("source", "n_samples", "teacher_stats", "teacher_recall", "control_recall", "student_recall_0.3",
                                 "student_near_0.05", "guards", "PASS")}
    print(json.dumps(brief, indent=1))
    pr = lambda d: {k: v for k, v in d.items() if k != "per_scene"}  # noqa: E731
    print("rule1", json.dumps(pr(out["rule1"])))
    print("rule1b", json.dumps(pr(out["rule1b"])))
    print("rule1_secondary", json.dumps(pr(out["rule1_secondary_s03"])))
    print("rule2", json.dumps({k: v for k, v in out["rule2"].items() if k != "groups"}))
    for k, v in out["rule2"]["groups"].items():
        print("  ", k, v)
    print("polar", json.dumps(out["polar"]))


if __name__ == "__main__":
    main()

# 수정(2026-12-02): 새 파일 — 개선 교사(MF-PCG 형식 생성 jsonl) → 선별 도구가 읽는 교사 기하 npz + 보정 json. CPU.
#   키·좌표 규약 = data/nuscenes/laq_cache/geom/teacher_geom_calib_20261201.npz(현 v2 교사)와 같다(라이다 x 오른쪽·y 전방, 8 칸).
#   소비자: tools/nusc_ggs_rerank/ggs_field.teacher_field, tools/teacher_gauss_future/future_field, tools/teacher_splat_diff/field (무수정).
"""변환 규칙(설계 docs/teacher_staged_rollout_20261202.md §2.3, 사전 등록 부록에 고정):
  물체  = eval_mf.load_gen(카메라별 파싱·c,d+보정 복원·1.5 m 병합)의 'direct' 목록 → 라이다 원점 거리 순 8 개(현 npz 8 칸·oracle_geom 과 같은 규칙).
  x,y   = 교사 복원 위치(obj[0:2] = obj_xy_cal; v2 의 HGB 잔차 보정은 v2 오차에 맞춘 것이라 쓰지 않는다).
  L,W   = 클래스별 중앙값(현 v2 교사 답 npz 의 유효 칸 — 교사 유래, GT 아님). 방위 = 속력 ≥ 1 m/s 면 교사 속도 방향, 아니면 미상(0,0 → 등방).
  속도  = 교사 v_direct(없으면 0). 1/2/3 s 변위 = v·t(등속; MF-PCG 형식에 미래 답이 없음).
  확신도 obj_conf = 클래스 × 거리 구간(0/10/20/30 m) P(같은 클래스 GT 2 m 안) 라플라스 표, 장면 2 겹 교차 적합(tgc scene_fold), obj_conf_table = 전체 적합.
  지도  = 현 v2 교사 지도 답 그대로 복사(MF-PCG 에 지도 답 없음 — 모든 군·섞기에서 같은 출처).
  보정 json = 현 보정 json 복사 후 sig_r·sig_t·sig_fut 만 이 교사 답으로 다시 맞춤(calib_teacher_geom_nusc.py 와 같은 식: 4 m 안 최근접 같은 클래스 GT 의
              반경·접선 잔차 robust_std → fit_ab, 미래 rms 증가 → sig_fut). GT 는 train 표본의 것만(이 집합은 전부 train)."""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in ("tools/teacher_geom_accuracy", "tools/navsim/ggs", "tools/teacher_geom_calib"):
    sys.path.insert(0, os.path.join(ROOT, p))
CUR = os.path.join(ROOT, "data/nuscenes/laq_cache/geom/teacher_geom_calib_20261201.npz")
CUR_CALIB = os.path.join(ROOT, "results/ggs_nusc_20261201/calib_teacher_geom_nusc.json")
K = 8
MOVE_HD = 1.0


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def gt_of(info, det):
    nm = np.asarray(info["gt_names"]); keep = np.array([c in det for c in nm], bool)
    b = np.asarray(info["gt_boxes"])[keep]; c = np.array([det.index(s) for s in nm[keep]], int)
    f = np.cumsum(np.asarray(info["gt_agent_fut_trajs"], float)[keep].reshape(len(b), -1, 2), 1)
    fm = np.asarray(info["gt_agent_fut_masks"])[keep].reshape(len(b), -1)
    return b, c, f, fm


def build(gen, tokens, out_npz, out_calib, arm, src_note):
    import tga_common as G
    import eval_mf as EM
    from calib_teacher_geom import EDGES, fit_ab, robust_std   # NAVSIM·nuScenes 보정과 같은 함수(읽기만)
    import tgc_common as TC
    cur = np.load(CUR, allow_pickle=True); meta0 = json.loads(str(cur["meta"])); det = meta0["det_classes"]
    cpos = {t: i for i, t in enumerate(cur["tokens"])}
    # 클래스별 크기 중앙값(현 교사 답, 유효 칸)
    ov = cur["obj_valid"]; oc = cur["obj_cls"]
    size = np.zeros((len(det), 2), np.float32)
    for k in range(len(det)):
        m = ov & (oc == k)
        size[k] = np.median(cur["obj"][..., 2][m]), np.median(cur["obj"][..., 3][m])
    infos = G.load_infos(); by = {i["token"]: i for i in infos}; chain = G.prev_chain(infos)
    te, st = EM.load_gen(gen, set(tokens), chain)
    n = len(tokens)
    obj = np.zeros((n, K, 13), np.float32); val = np.zeros((n, K), bool); cls = np.full((n, K), -1, np.int8); vel = np.zeros((n, K, 2), np.float32)
    nobj_all = []
    for i, t in enumerate(tokens):
        L = [o for o in te["direct"][t] if o["cls"] in det]
        if len(L) != len(te["direct"][t]):
            raise RuntimeError(f"{t}: 알 수 없는 클래스")
        nobj_all.append(len(L))
        L = sorted(L, key=lambda o: math.hypot(o["x"], o["y"]))[:K]
        for k, o in enumerate(L):
            c = det.index(o["cls"]); v = np.array(o["v"] if o["v"] is not None else (0.0, 0.0), float); sp = float(np.hypot(*v))
            hd = v / sp if sp >= MOVE_HD else np.zeros(2)
            obj[i, k, :13] = [o["x"], o["y"], size[c, 0], size[c, 1], hd[0], hd[1], sp, *(v * 1), *(v * 2), *(v * 3)]
            val[i, k] = True; cls[i, k] = c; vel[i, k] = v
    if not np.isfinite(obj).all():
        raise RuntimeError("비유한 교사 기하")
    # 짝: 각 교사 물체의 최근접 같은 클래스 GT
    rec = []   # (i, k, cls, r, d, res_r, res_t, scene_fold)
    fut = {s: [] for s in range(4)}
    for i, t in enumerate(tokens):
        b, c, f, fm = gt_of(by[t], det); fd = TC.scene_fold(by[t]["scene_token"])
        for k in np.where(val[i])[0]:
            p = obj[i, k, :2].astype(float); r = float(np.linalg.norm(p)); m = np.where(c == cls[i, k])[0]
            if len(m) == 0:
                rec.append((i, k, cls[i, k], r, np.inf, np.nan, np.nan, fd)); continue
            dd = np.linalg.norm(b[m, :2] - p, axis=1); j = m[int(dd.argmin())]; d = float(dd.min())
            u = p / max(r, 1e-3); w = np.array([-u[1], u[0]]); res = b[j, :2] - p
            rec.append((i, k, cls[i, k], r, d, float(res @ u), float(res @ w), fd))
            if d < 2.0:
                fut[0].append(float(np.linalg.norm(res)))
                for s in (1, 2, 3):
                    if fm[j, :2 * s].all():
                        fut[s].append(float(np.linalg.norm(b[j, :2] + f[j, 2 * s - 1] - (p + vel[i, k] * s))))
    R = np.array(rec, dtype=float)
    ii, kk, cc, rr, dd = R[:, 0].astype(int), R[:, 1].astype(int), R[:, 2].astype(int), R[:, 3], R[:, 4]
    fold = R[:, 7].astype(int)
    rb = np.clip(np.searchsorted(EDGES[1:-1], rr, side="right"), 0, len(EDGES) - 2)
    hit = dd < 2.0

    def table(mask):
        T = np.zeros((len(det), len(EDGES) - 1))
        for a in range(len(det)):
            for q in range(len(EDGES) - 1):
                m = mask & (cc == a) & (rb == q)
                T[a, q] = (hit[m].sum() + 1) / (m.sum() + 2)
        return T
    full = table(np.ones(len(R), bool)); Tf = [table(fold == 1), table(fold == 0)]   # 겹 0 에는 겹 1 로 적합한 표
    conf = np.zeros((n, K), np.float32); conf_t = np.zeros((n, K), np.float32)
    conf[ii, kk] = np.array([Tf[f][a, q] for f, a, q in zip(fold, cc, rb)]); conf_t[ii, kk] = full[cc, rb]
    g4 = dd < 4.0; rc = np.array([5.0, 15.0, 25.0, 40.0]); sdr = np.full(4, np.nan); sdt = np.full(4, np.nan); nb = np.zeros(4)
    for q in range(4):
        m = g4 & (rb == q); nb[q] = m.sum(); sdr[q] = robust_std(R[m, 5]); sdt[q] = robust_std(R[m, 6])
    rms = [math.sqrt(np.mean(np.square(fut[s]))) if fut[s] else float("nan") for s in range(4)]
    cs = [max(0.0, rms[s] ** 2 - rms[0] ** 2) / s ** 2 for s in (1, 2, 3) if np.isfinite(rms[s])]
    cal = json.load(open(CUR_CALIB))
    cal["calib"].update(sig_r=fit_ab(rc, sdr, nb), sig_t=fit_ab(rc, sdt, nb), sig_fut=float(math.sqrt(np.mean(cs) / 2.0)) if cs else 0.5)
    cal["staged_rollout"] = dict(arm=arm, gen=os.path.relpath(gen, ROOT), gen_sha256=sha256(gen), n_tokens=n, n_obj=int(val.sum()),
                                 prec2m=float(hit.mean()), prec4m=float(g4.mean()), bin_n=nb.tolist(), bin_sd_r=sdr.tolist(), bin_sd_t=sdt.tolist(),
                                 fut_rms=rms, note="sig_r·sig_t·sig_fut 만 이 교사 답으로 재적합, 나머지(z·높이·지도) = 현 보정 복사")
    rows = np.array([cpos[t] for t in tokens])
    meta = dict(meta0); meta.update(staged_rollout=dict(arm=arm, src=src_note, gen=os.path.relpath(gen, ROOT), gen_sha256=sha256(gen),
                                                        format=st, n_obj_before_8=dict(mean=float(np.mean(nobj_all)), gt8=float(np.mean(np.array(nobj_all) > K))),
                                                        size_median_from="현 v2 교사 npz", map_from="현 v2 교사 npz",
                                                        doc="docs/teacher_staged_rollout_20261202.md"))
    tmp = out_npz + ".tmp.npz"
    np.savez(tmp, tokens=np.array(tokens), obj=obj, obj_valid=val, map=cur["map"][rows], map_valid=cur["map_valid"][rows],
             obj_conf=conf, obj_conf_table=conf_t, obj_vel=vel, obj_vel_bidir=vel, obj_vel_notrack=vel, obj_vel_text=vel,
             obj_xy_cal=obj[..., 0:2].copy(), obj_track_npts=val.astype(np.float32), obj_cls=cls, obj_oof=np.ones(n, bool),
             meta=json.dumps(meta, ensure_ascii=False))
    os.replace(tmp, out_npz)
    json.dump(cal, open(out_calib, "w"), indent=1, ensure_ascii=False)
    s = dict(npz=out_npz, npz_sha256=sha256(out_npz), calib=out_calib, calib_sha256=sha256(out_calib), **cal["staged_rollout"])
    print(json.dumps(s, ensure_ascii=False))
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True); ap.add_argument("--tokens", required=True, help="json 목록 파일 또는 token_sets.json:<키>")
    ap.add_argument("--out", required=True); ap.add_argument("--arm", required=True); ap.add_argument("--note", default="")
    a = ap.parse_args()
    if ":" in a.tokens:
        f, k = a.tokens.split(":"); toks = json.load(open(f))[k]
    else:
        toks = json.load(open(a.tokens))
    build(a.gen, toks, a.out + ".npz", a.out + "_calib.json", a.arm, a.note)

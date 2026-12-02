# 신규(2026-12-02 19시대, 1 h 무응답 → 권장안): TGF-P3b — TP 확률 가중·TP 중심 학습 + 교사 이동/정지 판별로 속도 보정 관문.
#   사전 등록 docs/teacher_gaussian_p3b_20261202.md. P3(p3_refiner.py, 무수정·실행 중)의 특징 파일(feat.npz)을 그대로 읽는다(같은 특징 정의).
"""명령
  fit <res_dir> <seed_tag> <arm> <seed>  (GPU 1 장) → <OUT>/p3b/<seed_tag>_<arm>/eval_dir/{results.pkl, meta.json}
교사 기하 교체: P3 특징을 TGF_TEACHER_GEOM 으로 다시 만든 뒤 TGF_OUT 을 그 폴더로(P3 와 같은 규약).
"""
import json, os, pickle, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from tools.teacher_gauss_future import p3_refiner as P3  # noqa: E402

OUT = P3.OUT
GATE_W = 0.05      # 교사 가중 합 Σw 가 이 이상일 때만 교사가 '이동/정지를 말한다'(사전 등록 고정)
# P3 교사 특징 열(p3_refiner.teacher_feats): 0 누적 불투명도, 1..10 클래스 가중(합 = Σw), 13 이동 가중 Σw·mov
C_CLS = slice(1, 11); C_MOV = 13
NS = 21            # 학생 특징 수(앞쪽)


def tp_model(score, cls_oh, tp, fit_rows):
    """TP 확률 = 로지스틱(logit(점수), 클래스 원-핫) — 학습 겹에서만 적합(sklearn, L2 C = 1)."""
    from sklearn.linear_model import LogisticRegression
    s = np.clip(score, 1e-4, 1 - 1e-4)
    X = np.concatenate([np.log(s / (1 - s))[:, None], cls_oh], 1)
    m = LogisticRegression(C=1.0, max_iter=1000).fit(X[fit_rows], tp[fit_rows])
    return m.predict_proba(X)[:, 1]


def cmd_fit(res_dir, tag, arm, seed):
    import torch
    src = os.path.join(OUT, "p3", f"{tag}_{arm}", "feat.npz")
    z = dict(np.load(src, allow_pickle=True))
    d = os.path.join(OUT, "p3b", f"{tag}_{arm}"); os.makedirs(d, exist_ok=True)
    c = np.concatenate([z["stu"], z["tea"]], 1).astype(np.float32)
    res = (z["x0"] - z["x1"]).astype(np.float32); tp = z["tp"].astype(bool)
    score = z["stu"][:, 10]; cls_oh = z["stu"][:, 11:21]   # 학생 특징: xy 2, z 1, log 크기 3, sin/cos 2, 속도 2, 점수 1, 클래스 10
    sw = z["tea"][:, C_CLS].sum(1); mov = np.where(sw > 0, z["tea"][:, C_MOV] / np.maximum(sw, 1e-9), 0.0)
    gate_v = sw >= GATE_W                                   # 교사가 이 상자의 이동/정지를 말함 → 속도 보정 허용
    yhat = np.zeros_like(res); ptp = np.zeros(len(res)); info = {}
    for k in range(2):
        tr = z["fold"] != k; te = z["fold"] == k
        ptp_k = tp_model(score, cls_oh, tp, tr); ptp[te] = ptp_k[te]
        trt = tr & tp                                       # TP 만으로 학습
        sig = res[trt].std(0) + 1e-3
        mu_c, sd_c = c[trt].mean(0), np.maximum(c[trt].std(0), 1e-2)
        nz = lambda a: np.clip((a - mu_c) / sd_c, -10, 10).astype(np.float32)  # noqa: E731
        print(f"[p3b {tag} {arm} s{seed}] 겹 {k}: TP 학습 {trt.sum()} 상자, σ {np.round(sig, 3)}, 속도 관문 열림 {gate_v[te].mean():.3f}", flush=True)
        net = P3.train_mf(nz(c[trt]), res[trt] / sig, seed, "cuda")
        yhat[te] = P3.predict(net, nz(c[te]), "cuda") * sig
    dlt = yhat * ptp[:, None]                               # TP 확률 가중
    dlt[~gate_v, 2:4] = 0.0                                 # 교사가 이동/정지를 말하지 않으면 속도는 그대로
    e = lambda a, s: float(np.linalg.norm(a[tp][:, s], axis=1).mean())   # noqa: E731
    info.update(ctr_before=e(res, slice(0, 2)), ctr_after=e(res - dlt, slice(0, 2)), vel_before=e(res, slice(2, 4)),
                vel_after=e(res - dlt, slice(2, 4)), gate_open=float(gate_v.mean()), ptp_mean_tp=float(ptp[tp].mean()), ptp_mean_fp=float(ptp[~tp].mean()),
                teacher_moving_frac_open=float((mov[gate_v] >= 0.5).mean()) if gate_v.any() else 0.0)
    print(f"[p3b {tag} {arm}] OOF TP 중심 {info['ctr_before']:.4f}→{info['ctr_after']:.4f} 속도 {info['vel_before']:.4f}→{info['vel_after']:.4f} (진단)", flush=True)
    R = pickle.load(open(os.path.join(res_dir, "results.pkl"), "rb"))   # 프로젝트 내부 추론 결과(신뢰)
    for si in np.unique(z["si"]):
        m = z["si"] == si; bb = R[si]["img_bbox"]["boxes_3d"]; ix = torch.as_tensor(z["bi"][m])
        dd = torch.as_tensor(dlt[m], dtype=bb.dtype)
        bb[ix, 0:2] += dd[:, 0:2]; bb[ix, 7:9] += dd[:, 2:4]
    ed = os.path.join(d, "eval_dir"); os.makedirs(ed, exist_ok=True)
    pickle.dump(R, open(os.path.join(ed, "results.pkl"), "wb"))
    m = json.load(open(os.path.join(res_dir, "meta.json"))); m["p3b"] = dict(arm=arm, seed=seed, hp=P3.HP, gate_w=GATE_W, feat=src, **info)
    json.dump(m, open(os.path.join(ed, "meta.json"), "w"), indent=1)
    json.dump(info, open(os.path.join(d, "fit_info.json"), "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    assert a[0] == "fit"
    cmd_fit(a[1], a[2], a[3], int(a[4]))

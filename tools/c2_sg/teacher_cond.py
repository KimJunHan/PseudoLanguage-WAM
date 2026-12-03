# 신규(2026-12-03): C2-SG 교사 조건 — 표본마다 교사(Qwen2-VL-2B) 은닉 토큰 12 개 + 교사 기하 칸 20 개(속도·변위 제외).
"""근거(docs/ablation_teacher_2fold_20261203.md §6): 교사 기하는 20 m 안 위치·크기 사전으로만 쓸모 있고 속도·변위는 정보가 거의 없다
(반경 속도 오차 1.43 m/s > 전부 정지 1.22). 그래서
  토큰 = context·map·plan·action 폴더 평균 4 개 + detection 칸 8 개(각 21 토큰 평균); tracking·motion 폴더는 넣지 않는다.
  기하 칸 = ggs_field.teacher_field 의 물체 8 + 지도 12 칸에서 [x/50, y/50, L/10, W/10, hx, hy, 방위 유효, conf, r/50, 위치 σ/5, 지도 여부]
            (속도 |v|/10·이동 여부 열은 버린다). 존재·불투명도는 학생이 정한다(교사 conf 는 조건 특징일 뿐).
산출 results/c2_sg_20261203/teacher_cond.npz: tokens (N,) tok (N,12,256) f16, geo (N,20,11) f32, kind (N,20) i64, valid (N,20) bool
행 순서 = data_s{s}.npz 의 tokens(시드 공통; 다르면 sg.py 가 멈춘다).
사용: CUDA_VISIBLE_DEVICES="" python tools/c2_sg/teacher_cond.py
"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
RW = "results/nusc_teacher_rerank_20261201"


def main():
    os.chdir(ROOT)
    from tools.nusc_ggs_rerank import ggs_field as GF
    tokens = np.load(f"{RW}/prep_s0_train.npz")["tokens"]
    trow = np.load(f"{RW}/prep_s0_train.npz")["trow"]
    meta = np.load(f"{RW}/teacher/meta.npz")
    seg = meta["seg"]; fol = list(meta["folders"])
    if not (meta["tokens"][trow] == tokens).all():
        raise RuntimeError("교사 행 번호 불일치")
    mm = np.memmap(f"{RW}/teacher/tok_pca256.f16", np.float16, "r", shape=(len(meta["tokens"]), 601, 256))
    N = len(tokens); tok = np.zeros((N, 12, 256), np.float16)
    keep = [fol.index(f) for f in ("context", "map", "plan", "action")]
    di = fol.index("detection")
    for b0 in range(0, N, 1024):
        r = trow[b0:b0 + 1024]
        o = np.argsort(r); x = np.asarray(mm[r[o]], np.float32); x = x[np.argsort(o)]
        parts = [x[:, seg[k]:seg[k + 1]].mean(1, keepdims=True) for k in keep]
        det = x[:, seg[di]:seg[di + 1]]
        if det.shape[1] != 168:
            raise RuntimeError("detection 토큰 수")
        parts.append(det.reshape(len(r), 8, 21, 256).mean(2))
        tok[b0:b0 + len(r)] = np.concatenate(parts, 1).astype(np.float16)
    f = GF.teacher_field(list(tokens))
    g = f["geom"]; m = f["mean0"]
    sig = np.sqrt(np.clip(np.trace(f["cov0"], axis1=-2, axis2=-1), 0, None))
    geo = np.stack([m[..., 0] / 50, m[..., 1] / 50, g[..., 0], g[..., 1], g[..., 3], g[..., 4], g[..., 5], g[..., 6] * (g[..., 9] == 0),
                    g[..., 7], np.minimum(sig / 5, 4.0), g[..., 9]], -1).astype(np.float32)
    geo[~f["valid"]] = 0
    if not np.isfinite(geo).all() or not np.isfinite(tok.astype(np.float32)).all():
        raise RuntimeError("비유한 교사 조건")
    np.savez("results/c2_sg_20261203/teacher_cond.npz", tokens=tokens, tok=tok, geo=geo, kind=f["kind"], valid=f["valid"])
    print("teacher_cond", tok.shape, geo.shape, "유효 칸 평균", f["valid"].sum(1).mean())


if __name__ == "__main__":
    main()

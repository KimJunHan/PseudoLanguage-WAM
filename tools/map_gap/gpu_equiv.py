# 수정(2026-12-01): 사용자 결정 "R1 + C1 — 짧은 스모크" — 새 파일. 배선 검사(GPU 스모크 단계에서만 부른다).
"""(1) mk  : B 체크포인트로 R1-0 / G-0 체크포인트를 만든다.
        R1-0 = B 가중치 + GeoDetMapAttention 의 out_proj 가중치·편향 0 → 추가 어텐션 출력 0(잔차만) → B 와 비트 동일해야 한다.
        G-0  = B 가중치 + geo_tau 가중치·편향 0 → 편향 0 → 지도 행은 SDPA(bf16) 로 다시 계산한 같은 어텐션 → B 와 커널 차이만큼만 달라야 한다.
   사용: python tools/map_gap/gpu_equiv.py mk <B ckpt> <R1 smoke ckpt> <G smoke ckpt> <out_dir>
(2) cmp : 두 results.pkl(tools/nusc_trainsub_eval.py infer --max-samples) 의 모든 텐서·수치 최대 차이
   사용: python tools/map_gap/gpu_equiv.py cmp <a/results.pkl> <b/results.pkl> --exact | --tol <x>"""
import pickle
import sys

import numpy as np
import torch


def mk(b, r1, g, out):
    import os
    os.makedirs(out, exist_ok=True)
    B = torch.load(b, map_location="cpu")
    sb = B["state_dict"]
    for src, name, zero_pre in ((r1, "R1zero", ("geo_detmap_layers",)), (g, "Gzero", ("qwen_token_attn.geo_tau",))):
        S = torch.load(src, map_location="cpu")["state_dict"]
        new = dict(sb)
        extra = [k for k in S if k not in sb]
        if not extra or not all(any(z in k for z in zero_pre) for k in extra):
            sys.exit(f"{name}: 새 키 {extra[:5]}")
        for k in extra:
            v = S[k].clone()
            if name == "R1zero":
                if ".mha.out_proj." in k:
                    v.zero_()
            else:
                v.zero_()
            new[k] = v
        torch.save(dict(state_dict=new, meta=dict(src_b=b, src=src, rule=name)), f"{out}/{name}.pth")
        print(f"{name}: B 키 {len(sb)} + 새 키 {len(extra)} → {out}/{name}.pth")


def walk(a, b, path, acc):
    if torch.is_tensor(a) or isinstance(a, np.ndarray):
        a = torch.as_tensor(np.asarray(a.cpu() if torch.is_tensor(a) else a))
        b = torch.as_tensor(np.asarray(b.cpu() if torch.is_tensor(b) else b))
        if a.shape != b.shape:
            acc.append((path, float("inf"), "모양"))
            return
        if a.numel() == 0:
            return
        if a.dtype == torch.bool or not a.is_floating_point():
            acc.append((path, float((a != b).sum()), "불일치 수"))
        else:
            acc.append((path, float((a.double() - b.double()).abs().max()), "최대차"))
    elif isinstance(a, dict):
        if set(a) != set(b):
            acc.append((path, float("inf"), f"키 {sorted(set(a) ^ set(b))[:5]}"))
            return
        for k in a:
            walk(a[k], b[k], f"{path}.{k}", acc)
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            acc.append((path, float("inf"), "길이"))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", acc)
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        acc.append((path, abs(float(a) - float(b)), "수치"))
    else:
        if a != b:
            acc.append((path, float("inf"), "값"))


def cmp(pa, pb, exact, tol):
    A, B = pickle.load(open(pa, "rb")), pickle.load(open(pb, "rb"))
    acc = []
    walk(A, B, "r", acc)
    worst = max(acc, key=lambda x: x[1]) if acc else ("", 0.0, "")
    mp = [x for x in acc if "map" in x[0].lower()]
    wm = max(mp, key=lambda x: x[1]) if mp else ("", 0.0, "")
    print(f"비교 {len(acc)} 항목, 최대 {worst}, 지도 최대 {wm}")
    if exact and worst[1] != 0.0:
        sys.exit("비트 동일이어야 하는데 다르다")
    if tol is not None and wm[1] > tol:
        sys.exit(f"지도 출력 차이 {wm[1]} > 허용 {tol}")
    print("통과")


if __name__ == "__main__":
    if sys.argv[1] == "mk":
        mk(*sys.argv[2:6])
    elif sys.argv[1] == "cmp":
        ex = "--exact" in sys.argv
        tol = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else None
        cmp(sys.argv[2], sys.argv[3], ex, tol)

# 수정(2026-11-10): 사용자 결정 "인지 고정" — 새 파일. 체크포인트의 동결(인지) 키가 기준(1단계 EMA)과 비트 동일한지 CPU 로 검사.
"""사용(저장소 루트, PYTHONPATH=.):
  python tools/check_frozen_ckpt.py ckpt <학습 config> <체크포인트> [--ref <기준 체크포인트>]
      config 의 custom_hooks 안 FreezeParamsHook 설정(trainable_regex·trainable_ops)과 operation_order 로 학습 대상 정규식을 만들고
      (학습 훅과 같은 함수 build_trainable_regex), 걸리지 않는 체크포인트 키 전부(파라미터 + BN 버퍼)가 기준과 비트 동일한지 본다.
      --ref 기본값 = 훅의 ref_checkpoint. 다르면 종료 코드 1.
  python tools/check_frozen_ckpt.py cfg-pair <config A> <config B>
      두 config 의 FreezeParamsHook 설정(priority 포함)이 같은지(2단계·SFT config 동결 집합 일치 검사).
"""
import argparse
import sys

import torch


def freeze_cfg(path):
    from mmcv import Config
    c = Config.fromfile(path)
    hs = [h for h in c.get("custom_hooks", []) if h["type"] == "FreezeParamsHook"]
    if len(hs) != 1:
        sys.exit(f"{path}: FreezeParamsHook 이 정확히 1 개가 아니다({len(hs)})")
    return c, hs[0]


def cmd_ckpt(cfg_path, ckpt, ref):
    from mmdet3d_plugin.apis.freeze_params_hook import build_trainable_regex
    c, h = freeze_cfg(cfg_path)
    rx = build_trainable_regex(h["trainable_regex"], list(c.model.head.onedecoder_head.operation_order), h.get("trainable_ops"))
    ref = ref or h["ref_checkpoint"]
    a = torch.load(ckpt, map_location="cpu"); a = a.get("state_dict", a)
    b = torch.load(ref, map_location="cpu"); b = b.get("state_dict", b)
    alias = tuple(h.get("frozen_alias_prefixes", ()))  # 공유 모듈 별칭(학습 정규식에 걸려도 동결 텐서) — FreezeParamsHook 과 같은 목록
    frozen = [k for k in a if not rx.search(k) or (alias and k.startswith(alias))]
    bad = []
    for k in frozen:
        if k not in b:
            bad.append(f"{k}: 기준에 없다")
        elif a[k].dtype != b[k].dtype or a[k].shape != b[k].shape or not torch.equal(a[k], b[k]):
            d = (a[k].double() - b[k].double()).abs().max().item() if a[k].shape == b[k].shape else float("nan")
            bad.append(f"{k}: 다르다(최대차 {d:.3e})")
    n_el = sum(a[k].numel() for k in frozen)
    n_tr = sum(v.numel() for k, v in a.items() if k not in set(frozen))
    print(f"[check_frozen_ckpt] {ckpt} vs {ref}: 동결 키 {len(frozen)} 개({n_el:,} 원소), 학습 대상 키 {len(a) - len(frozen)} 개({n_tr:,} 원소)")
    if bad:
        print(f"[실패] {len(bad)} 건: {bad[:20]}")
        sys.exit(1)
    print("[OK] 동결 키 전부 기준과 비트 동일")


def cmd_pair(pa, pb):
    _, ha = freeze_cfg(pa)
    _, hb = freeze_cfg(pb)
    if dict(ha) != dict(hb):
        sys.exit(f"[실패] FreezeParamsHook 설정이 다르다:\n  {pa}: {dict(ha)}\n  {pb}: {dict(hb)}")
    print("[OK] FreezeParamsHook 설정 동일")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ckpt", "cfg-pair"])
    ap.add_argument("args", nargs=2)
    ap.add_argument("--ref", default=None)
    o = ap.parse_args()
    if o.mode == "ckpt":
        cmd_ckpt(o.args[0], o.args[1], o.ref)
    else:
        cmd_pair(o.args[0], o.args[1])

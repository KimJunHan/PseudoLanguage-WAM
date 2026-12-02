# 수정(2026-11-26): 사용자 결정 "통합 세계 모델 교사 캐시 → 학생 재학습" — wm_objects 0 패딩이 학생 교차 어텐션에서 실제로
#   가려지는지 실제 캐시 표본으로 확인하는 GPU 검사(학습 아님, 수 초). 새 파일. 실패하면 종료 코드 1.
"""검사 (config = configs/nuscenes/wmv2/stage1/train_ddp4.py 의 qwen_token_attn 설정 그대로, 게이트만 1 로 둬 A 가 출력에 나오게):
  1) 마스크 경로(flash varlen, key_padding_mask) 출력 == 표본별로 패딩 토큰을 잘라낸 마스크 없는 경로 출력 (bf16 허용 오차)
  2) 역전파: 패딩 위치 qwen_hidden 의 기울기가 정확히 0, 나머지는 유한
  3) 물체 0 개 표본(wm 구간 마스크 전부 0)도 1)·2) 를 만족(다른 7 폴더 토큰이 있어 빈 행 없음)
  4) 지도 확산 보정기 교사 K/V 마스크(map_diffusion/refiner.py teacher_kv) 극성: kpm = ~mask (True = 무시)
표본 선택: wm_objects/_index.jsonl 에서 물체 수가 서로 다른 표본(0 개 포함 가능)을 고른다 — 캐시가 일부만 있어도 있는 파일만 쓴다."""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_root", default="data/nuscenes/laq_cache_wm")
    ap.add_argument("--config", default="configs/nuscenes/wmv2/stage1/train_ddp4.py")
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    assert torch.cuda.is_available(), "GPU 필요"
    from mmcv import Config
    from projects.mmdet3d_plugin.models.decoder.language_fusion.qwen_token_attn import QwenTokenAttn
    from projects.mmdet3d_plugin.models.encoder.vl_tokens_cache.loading import LoadTeacherCacheNusc, TEACHER_CACHE_FOLDERS_EXT
    cfg = Config.fromfile(a.config)
    ld_cfg = [s for s in cfg.data.train.pipeline if s["type"] == "LoadTeacherCacheNusc"][0].copy()
    ld_cfg.pop("type"); ld_cfg["cache_root"] = a.cache_root
    loader = LoadTeacherCacheNusc(**ld_cfg)
    # 표본: 물체 수가 다른 것 + 물체 0 개(있으면). 파일이 있는 것만.
    rows = [json.loads(l) for l in open(os.path.join(a.cache_root, "wm_objects", "_index.jsonl")) if l.strip()]
    rows = [r for r in rows if os.path.exists(os.path.join(a.cache_root, "wm_objects", f"{r['token']}.pt"))]
    assert rows, "wm_objects 파일이 하나도 없다"
    zero = [r for r in rows if r["n_objects"] == 0][:1]
    rest = sorted(rows, key=lambda r: -r["n_objects"])
    pick = zero + [rest[i * max(len(rest) // a.n, 1)] for i in range(a.n - len(zero))]
    toks = [r["token"] for r in pick]
    outs = [loader(dict(token=t)) for t in toks]
    H = torch.cat([o["qwen_hidden"].data for o in outs]).cuda()              # (B, L, 1536) bf16
    M = torch.cat([o["qwen_mask"].data for o in outs]).cuda()                # (B, L) uint8
    T = torch.cat([o["qwen_type"].data for o in outs]).cuda()                # (B, L)
    wm = T[0] == TEACHER_CACHE_FOLDERS_EXT.index("wm_objects")
    print("표본 물체 수", [r["n_objects"] for r in pick], "wm 구간 마스크 합", M[:, wm].sum(1).tolist(), "L", H.shape[1])
    q_cfg = cfg.model.head.onedecoder_head.qwen_token_attn.copy(); q_cfg.pop("type")
    torch.manual_seed(0)
    qta = QwenTokenAttn(**q_cfg).cuda().eval()
    with torch.no_grad():
        qta.gate.fill_(1.0)
        qta.token_type_embed.normal_(0, 0.1)
    B, N = H.shape[0], 1100
    query = torch.randn(B, N, 256, device="cuda")
    ok = True
    if bool(M.bool().all()):
        print("[FAIL] 고른 표본에 패딩이 없다 — 마스크 경로 검사 불가"); sys.exit(1)
    Hg = H.clone().requires_grad_(True)
    out = qta(query, Hg, M, layer_idx=0, qwen_type=T)
    ref = torch.cat([qta(query[i:i + 1], H[i:i + 1, M[i].bool()], M[i:i + 1, M[i].bool()], layer_idx=0, qwen_type=T[i:i + 1, M[i].bool()])
                     for i in range(B)])
    d = (out - ref).abs().max().item(); sc = (ref - query).abs().max().item()
    good = d <= 2e-2 * max(sc, 1.0)
    print(f"[{'OK' if good else 'FAIL'}] 1) 마스크 경로 == 패딩 제거 경로: max|Δ| {d:.3e} (A 크기 {sc:.3e})"); ok &= good
    out.square().mean().backward()
    g = Hg.grad
    pad = ~M.bool()
    good = bool((g[pad] == 0).all()) and bool(torch.isfinite(g).all()) and float(g[~pad].abs().sum()) > 0
    print(f"[{'OK' if good else 'FAIL'}] 2) 패딩 위치 기울기 0(최대 {g[pad].abs().max().item():.1e}), 유효 위치 기울기 유한·0 아님"); ok &= good
    if zero:
        i0 = 0
        good = int(M[i0, wm].sum()) == 0 and bool(torch.isfinite(out[i0]).all())
        print(f"[{'OK' if good else 'FAIL'}] 3) 물체 0 개 표본 출력 유한·wm 마스크 0"); ok &= good
    else:
        print("[참고] 3) 물체 0 개 표본이 아직 캐시에 없다 — 1)·2) 만 확인")
    from projects.mmdet3d_plugin.models.decoder.map_diffusion import refiner as R
    src = open(R.__file__).read()
    good = "else ~qwen_mask.bool()" in src
    print(f"[{'OK' if good else 'FAIL'}] 4) 지도 확산 보정기 kpm = ~mask (nn.MultiheadAttention True = 무시)"); ok &= good
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

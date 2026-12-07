# 교사 문맥 경로 학습 없는 시각 토큰 축소 — 언어 모델(18 층)에 들어가는 영상 토큰 수를 줄이고, 출력은 원래 길이로 되돌린다(학생 입력 모양 유지).
#   논문에서 가져온 것(재학습 없음):
#     temporal (SMVP, 여러 시점 영상 중복 가지치기): 같은 카메라의 직전 프레임(t−1 s) 토큰이 현재 프레임 같은 자리 토큰과 cos > tau 이면 버리고,
#               출력은 현재 프레임 토큰의 은닉을 복사한다(정지 배경·하늘·도로처럼 변하지 않은 곳).
#     merge    (HiSC, 계층 군집): 영상마다 이분 매칭(ToMe 식)을 여러 번 반복해 비슷한 토큰을 크기 가중 평균으로 합친다(라운드마다 군집이 커지는 계층 군집).
#               합친 토큰의 위치는 대표(B 쪽) 토큰의 M-RoPE 3D 위치를 그대로 쓰고, 출력은 군집 구성원 모두에 대표의 은닉을 복사한다(unmerge).
#     geom     (Geo3DPruner, 기하 사전): 카메라 보정상 수평선(B2D 카메라 pitch 0 → 영상 가운데 줄) 위쪽 하늘 영역 토큰에 합치기 점수 가산 beta·w(행)
#               → 하늘 쪽이 먼저 합쳐지고 도로·물체 쪽은 늦게 합쳐진다. 신호등이 있는 수평선 바로 위는 가중이 0 에 가깝다(제곱 감쇠).
#   언어 모델은 축소된 수열을 원래 위치(position_ids)로 인과 순전파한다. 텍스트 토큰은 절대 건드리지 않는다.
import torch
import torch.nn.functional as F


def image_blocks(ids, grids, IMG, merge=2):
    """영상별 토큰 위치(원래 수열 기준)와 병합 후 격자(hm, wm)."""
    idx = (ids[0] == IMG).nonzero().squeeze(1)
    out, o = [], 0
    for g in grids.tolist():
        t, h, w = g
        hm, wm = h // merge, w // merge
        n = t * hm * wm
        out.append((idx[o:o + n], hm, wm))
        o += n
    assert o == idx.numel(), (o, idx.numel())
    return out


@torch.no_grad()
def plan(ids, emb, grids, IMG, n_prev=0, tau=None, ratio=0.0, beta=0.0, rounds_max=8):
    """→ (keep 원래 위치 인덱스(정렬), emb_red (1, K, D), src (P,) 원래 토큰 → 축소 수열 인덱스, 통계 dict).
    n_prev: 영상 목록 앞쪽 n_prev 장이 직전 프레임, 다음 n_prev 장이 같은 카메라의 현재 프레임(bench_context 기하와 같은 순서)."""
    dev = emb.device
    P = ids.shape[1]
    x = emb[0].float().clone()
    alive = torch.ones(P, dtype=torch.bool, device=dev)
    tgt = torch.arange(P, device=dev)
    size = torch.ones(P, device=dev)
    blocks = image_blocks(ids, grids, IMG)
    st = dict(P=P, img=sum(b[0].numel() for b in blocks), temporal=0, merged=0)
    if tau is not None and n_prev > 0:
        for c in range(n_prev):
            bp, bc = blocks[c][0], blocks[c + n_prev][0]
            if bp.numel() != bc.numel():
                continue
            m = F.cosine_similarity(x[bp], x[bc], dim=-1) > tau
            tgt[bp[m]] = bc[m]; alive[bp[m]] = False; st["temporal"] += int(m.sum())
    if ratio > 0:
        for bi, (bidx, hm, wm) in enumerate(blocks):
            local = torch.arange(bidx.numel(), device=dev)
            row = (local % (hm * wm)) // wm
            sky = ((hm / 2 - row.float()) / (hm / 2)).clamp(0, 1) ** 2        # 수평선(가운데 줄) 위 하늘 가중, 위로 갈수록 1
            cur = bidx[alive[bidx]]
            skyP = torch.zeros(P, device=dev); skyP[bidx] = sky
            r_total = int(ratio * cur.numel())
            removed, rounds = 0, 0
            while removed < r_total and cur.numel() >= 4 and rounds < rounds_max:
                A, B = cur[0::2], cur[1::2]
                xa, xb = F.normalize(x[A], dim=-1), F.normalize(x[B], dim=-1)
                sim = xa @ xb.T
                best, j = sim.max(dim=1)
                if beta > 0:
                    best = best + beta * skyP[A]
                k = min(r_total - removed, A.numel() // 2 if rounds < rounds_max - 1 else A.numel())
                sel = best.topk(k).indices
                a, b = A[sel], B[j[sel]]
                # 크기 가중 평균으로 B 에 합침(여러 A 가 같은 B 로 갈 수 있음)
                num = torch.zeros_like(x).index_add_(0, b, x[a] * size[a, None])
                den = torch.zeros(P, device=dev).index_add_(0, b, size[a])
                ub = torch.unique(b)
                x[ub] = (x[ub] * size[ub, None] + num[ub]) / (size[ub] + den[ub])[:, None]
                size[ub] += den[ub]
                tgt[a] = b; alive[a] = False
                removed += k; rounds += 1
                cur = cur[alive[cur]]
            st["merged"] += removed
    for _ in range(32):                                               # 연쇄(A→B→C) 해소
        nt = tgt[tgt]
        if torch.equal(nt, tgt):
            break
        tgt = nt
    keep = alive.nonzero().squeeze(1)
    remap = torch.full((P,), -1, dtype=torch.long, device=dev)
    remap[keep] = torch.arange(keep.numel(), device=dev)
    src = remap[tgt]
    assert (src >= 0).all()
    st["K"] = int(keep.numel()); st["img_kept"] = st["img"] - st["temporal"] - st["merged"]
    return keep, x[keep].to(emb.dtype)[None], src, st


@torch.no_grad()
def reduced_context(E, ids, emb, pos, grids, **kw):
    """ContextEngine E 로 축소 순전파 → 원래 길이 (P, D) 은닉과 통계."""
    keep, emb_r, src, st = plan(ids, emb, grids, E.IMG, **kw)
    H = E._layers_fwd(emb_r, pos[:, :, keep])[0]
    return H[src], st

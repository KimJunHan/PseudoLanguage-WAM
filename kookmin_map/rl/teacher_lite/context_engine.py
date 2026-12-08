# 최종 모델(v4H 계열, 서버 12-03 경량화 A안)용 교사 문맥 엔진 — 답 생성 없이 Qwen 을 LAYER(18) 층까지 한 번만 순전파해 문맥 은닉을 낸다.
#   fast_engine.FastTeacherEngine 의 시각 경로(영상 해시 캐시 재사용 · 영상별 시각 인코더 CUDA 그래프 · 스레드 전처리)를 그대로 쓰고,
#   언어 모델은 (1) 19 층 이후를 아예 계산하지 않고(출력층·KV 캐시 없음) (2) 길이 구간(bucket)별 CUDA 그래프로 잡는다.
#   구간 길이까지 뒤쪽을 채움 토큰으로 늘려도 인과 마스크라 앞쪽(실제 토큰) 은닉은 바뀌지 않는다 → 그래프 하나로 길이가 조금씩 다른 프롬프트를 처리.
#   reghead(v4H 3D 회귀 머리)는 가중치가 오면 head=callable 로 붙인다(문맥 은닉 → 머리 출력). 지금은 없음.
#   검사: bench_context.py 가 HF 전체 언어 모델 순전파의 hidden_states[LAYER] 와 대조(cos·최대 차).
import collections
import time

import torch
from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_rotary_pos_emb_vision

from fast_engine import FastTeacherEngine, _VisGraph  # noqa: F401  (_VisGraph 는 vision() 이 씀)


class ContextEngine(FastTeacherEngine):
    def __init__(self, model, proc, layer=18, buckets=(1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192), graph=True,
                 vis_cache=48, vis_graph=True, threads=6, head=None, vis_batch=True, vis_tome=None, log=print):
        import collections
        import contextlib
        from concurrent.futures import ThreadPoolExecutor
        self.model, self.proc, self.tok, self.LAYER = model, proc, proc.tokenizer, int(layer)
        self.lm, self.embed = model.model, model.model.embed_tokens
        self.dev, self.dt = next(model.parameters()).device, next(model.parameters()).dtype
        self.IMG = self.tok.convert_tokens_to_ids("<|image_pad|>")
        self.merge = proc.image_processor.merge_size ** 2
        vis = model.visual
        self.vis_fwd = getattr(vis, "_laq_orig_forward", vis.forward)
        self.vcache, self.vcache_max = collections.OrderedDict(), int(vis_cache)
        self.tok_lock = contextlib.nullcontext()
        self.pool = ThreadPoolExecutor(max(1, int(threads)))
        self.vis_graph, self.vgraphs, self.stats = bool(vis_graph), {}, collections.Counter()
        self.layers = list(self.lm.layers[:self.LAYER])
        self.BUCKETS, self.use_graph, self.head = sorted(int(b) for b in buckets), bool(graph), head
        self.graphs = {}                                         # bucket 길이 → _CtxGraph (처음 쓸 때 캡처)
        self.vis_batch, self.vbgraphs = bool(vis_batch), {}       # (grid, n, tome) → _VisBatchGraph
        self.vis_tome = vis_tome                                  # None 또는 dict(start=층, r=층마다 지울 토큰 수): 시각 인코더 안 ToMe(학습 없음)
        self.log = log
        log(f"[ctx-engine] 층 {self.LAYER}/{len(self.lm.layers)} 만 계산, 그래프 {self.use_graph}, 구간 {self.BUCKETS}")

    @torch.no_grad()
    def vision(self, imgs, reuse=True):
        """vis_batch=False 면 FastTeacherEngine.vision(영상별 그래프). True 면 캐시에 없는 영상을 같은 grid 끼리 묶어 한 번에(flash SDPA, 마스크 없음)."""
        if not self.vis_batch:
            return FastTeacherEngine.vision(self, imgs, reuse)
        feats, grids = [None] * len(imgs), [None] * len(imgs)
        keys = list(self.pool.map(self._key, imgs))
        miss = []
        for i, k in enumerate(keys):
            hit = self.vcache.get(k) if reuse else None
            if hit is not None:
                self.vcache.move_to_end(k); feats[i], grids[i] = hit; self.stats["vis_hit"] += 1
            else:
                miss.append(i)
        if miss:
            ips = list(self.pool.map(lambda im: self.proc.image_processor(images=[im], return_tensors="pt"), [imgs[i] for i in miss]))
            groups = collections.defaultdict(list)
            for i, ip in zip(miss, ips):
                groups[tuple(int(x) for x in ip["image_grid_thw"][0].tolist())].append((i, ip))
            for g, items in groups.items():
                tm = tuple(sorted(self.vis_tome.items())) if self.vis_tome else None
                key = (g, len(items), tm)
                vg = self.vbgraphs.get(key)
                if vg is None:
                    vg = self.vbgraphs[key] = _VisBatchGraph(self, g, len(items), items[0][1]["pixel_values"].shape, self.vis_tome)
                for j, (_, ip) in enumerate(items):
                    vg.pv[j].copy_(ip["pixel_values"].to(self.dev, self.dt, non_blocking=True))
                vg.graph.replay()
                gg = torch.tensor(g, device=self.dev)
                for j, (i, _) in enumerate(items):
                    f = vg.out[j].clone(); feats[i], grids[i] = f, gg; self.vcache[keys[i]] = (f, gg); self.stats["vis_miss"] += 1
            while len(self.vcache) > self.vcache_max:
                self.vcache.popitem(last=False)
        return torch.cat(feats, 0), torch.stack(grids, 0)

    def _layers_fwd(self, h, pos):
        pe = self.lm.rotary_emb(h, pos)
        for layer in self.layers:
            h = layer(h, attention_mask=None, position_ids=pos, position_embeddings=pe)[0]   # sdpa: 마스크 없음 + q_len>1 → is_causal
        return h

    def embed_inputs(self, ids, feats, grids):
        am = torch.ones_like(ids)
        pos, _ = self.model.get_rope_index(ids, grids, None, am)
        emb = self.embed(ids)
        n_img = int((ids == self.IMG).sum())
        if n_img != feats.shape[0]:
            raise RuntimeError(f"영상 토큰 {n_img} != 시각 특징 {feats.shape[0]}")
        emb = emb.masked_scatter((ids == self.IMG)[..., None].expand_as(emb), feats.to(emb.dtype))
        return emb, pos

    @torch.no_grad()
    def context(self, emb, pos):
        P = emb.shape[1]
        if not self.use_graph:
            return self._layers_fwd(emb, pos)[0]
        B = next((b for b in self.BUCKETS if b >= P), None)
        if B is None:
            raise RuntimeError(f"프롬프트 {P} 토큰이 가장 큰 구간 {self.BUCKETS[-1]} 보다 길다")
        g = self.graphs.get(B)
        if g is None:
            t0 = time.time(); g = self.graphs[B] = _CtxGraph(self, B); self.log(f"[ctx-engine] 구간 {B} 그래프 캡처 {time.time() - t0:.1f}s")
        g.emb[:, :P].copy_(emb); g.emb[:, P:].zero_()
        g.pos[:, :, :P].copy_(pos)
        last = pos[:, :, P - 1:P]                                # 채움 자리 위치: 마지막 위치에서 1 씩 증가(결과에 영향 없음, 범위만 유지)
        g.pos[:, :, P:].copy_(last + torch.arange(1, B - P + 1, device=self.dev).view(1, 1, -1))
        g.graph.replay()
        return g.out[0, :P]

    @torch.no_grad()
    def run(self, imgs, prompt, reuse=True, reduce=None):
        """reduce = token_reduce.plan 인자(tau·ratio·beta·n_prev) 또는 None. imgs = PIL 목록, prompt = 채팅 템플릿 문자열 → dict(H=(P, D) LAYER 층 문맥 은닉, head=머리 출력 또는 None, 시간 ms)."""
        t0 = time.perf_counter()
        feats, grids = self.vision(imgs, reuse=reuse)
        ids = self.input_ids(prompt, grids)
        emb, pos = self.embed_inputs(ids, feats, grids)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        if reduce:                                                # token_reduce.py 학습 없는 토큰 축소(출력은 원래 길이), 예: dict(ratio=0.25)
            import token_reduce as TR
            H, _ = TR.reduced_context(self, ids, emb, pos, grids, **reduce)
        else:
            H = self.context(emb, pos)
        out = self.head(H) if self.head is not None else None
        torch.cuda.synchronize(); t2 = time.perf_counter()
        return dict(H=H, head=out, P=ids.shape[1], ids=ids[0], vis_ms=1000 * (t1 - t0), ctx_ms=1000 * (t2 - t1), total_ms=1000 * (t2 - t0))


class _CtxGraph:
    """길이 B 고정 버퍼(emb, pos) → LAYER 층 은닉 out 을 계산하는 CUDA 그래프."""

    def __init__(self, E, B):
        D = E.embed.weight.shape[1]
        self.emb = torch.zeros(1, B, D, dtype=E.dt, device=E.dev)
        self.pos = torch.arange(B, device=E.dev).view(1, 1, B).expand(3, 1, B).contiguous()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(2):
                E._layers_fwd(self.emb, self.pos)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.no_grad():
            self.out = E._layers_fwd(self.emb, self.pos)


class _VisBatchGraph:
    """같은 grid 영상 n 장을 배치 차원으로 묶은 시각 인코더 그래프. 영상마다 전체 주의(블록 대각 마스크 = 영상 내부 전체)라
    마스크 없이 (n, 머리, N, d) 로 SDPA → flash 커널. 수식은 원래 경로와 같고 커널만 다르다(비트 동일 아님, cos 로 검사)."""

    def __init__(self, E, g, n, shape, tome=None):
        vis = E.model.visual
        N = int(g[0] * g[1] * g[2])
        self.rot = vis.rot_pos_emb(torch.tensor([g], device=E.dev))          # (N, d/2) 영상 1 장 기준, 배치 공통
        self.pv = torch.zeros((n,) + tuple(shape), dtype=E.dt, device=E.dev)
        H = vis.blocks[0].attn.num_heads

        def attn(at, x):
            q, k, v = at.qkv(x).view(n, N, 3, H, -1).unbind(2)                # (n, N, H, d)
            q = apply_rotary_pos_emb_vision(q, self.rot); k = apply_rotary_pos_emb_vision(k, self.rot)
            o = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            return at.proj(o.transpose(1, 2).reshape(n, N, -1))

        def attn_b(at, x, rot):                                         # ToMe 뒤: 배치마다 다른 회전 위치 (n, T, d/2)
            T = x.shape[1]
            q, k, v = at.qkv(x).view(n, T, 3, H, -1).unbind(2)
            c, s_ = rot.cos(), rot.sin()
            c, s_ = torch.cat([c, c], -1)[:, :, None].float(), torch.cat([s_, s_], -1)[:, :, None].float()
            rh = lambda t: torch.cat([-t[..., t.shape[-1] // 2:], t[..., :t.shape[-1] // 2]], -1)
            q = (q.float() * c + rh(q.float()) * s_).to(x.dtype); k = (k.float() * c + rh(k.float()) * s_).to(x.dtype)
            o = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            return at.proj(o.transpose(1, 2).reshape(n, T, -1))

        start, r = (int(tome["start"]), int(tome["r"])) if tome else (len(vis.blocks), 0)

        def fn():
            h = vis.patch_embed(self.pv.view(n * shape[0], -1)).view(n, N, -1)
            rot = idx = size = None
            for li, blk in enumerate(vis.blocks):
                if getattr(blk, "_laq_skip", False):                    # 학습 없는 블록 가지치기(bench_quant visskipN): 잔차 그대로 통과
                    continue
                if li >= start and r > 0 and h.shape[1] > 2 * r:
                    if rot is None:
                        rot = self.rot[None].expand(n, -1, -1).contiguous()
                        idx = torch.arange(N, device=E.dev)[None].expand(n, -1).contiguous()
                        size = torch.ones(n, N, 1, device=E.dev, dtype=torch.float32)
                    h, rot, idx, size = _tome_step(h, rot, idx, size, r)
                if rot is None:
                    h = h + attn(blk.attn, blk.norm1(h))
                else:
                    h = h + attn_b(blk.attn, blk.norm1(h), rot)
                h = h + blk.mlp(blk.norm2(h))
            if idx is not None:                                         # 되돌리기(unmerge): 원래 토큰마다 자기 군집의 은닉
                h = h.gather(1, idx[..., None].expand(-1, -1, h.shape[-1]))
            return vis.merger(h.reshape(n * N, -1)).view(n, N // E.merge, -1)
        if getattr(E, "vis_compile", False):                            # 양자화(W8A8) 시각 인코더: 양자화·역양자화 융합(그래프 캡처 전에 컴파일)
            fn = torch.compile(fn, mode="max-autotune-no-cudagraphs", dynamic=False)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.no_grad():
            self.out = fn()


def _tome_step(h, rot, idx, size, r):
    """ToMe 이분 매칭 1 회(배치, 고정 모양 → CUDA 그래프 가능). h (n,T,C), rot (n,T,dr), idx (n,N) 원래 토큰 → 지금 자리, size (n,T,1)."""
    n, T, C = h.shape
    a, b = h[:, 0::2], h[:, 1::2]
    Ta, Tb = a.shape[1], b.shape[1]
    m = torch.nn.functional.normalize(a.float(), dim=-1) @ torch.nn.functional.normalize(b.float(), dim=-1).transpose(1, 2)
    best, j = m.max(-1)
    order = best.argsort(-1, descending=True)
    src_i = order[:, :r]
    keep_i = order[:, r:].sort(-1).values
    dst = j.gather(1, src_i)
    sa, sb = size[:, 0::2], size[:, 1::2]
    ex = lambda t, k: t[..., None].expand(-1, -1, k)
    bv = (b.float() * sb).scatter_add(1, ex(dst, C), (a.float() * sa).gather(1, ex(src_i, C)))
    sbn = sb.scatter_add(1, dst[..., None], sa.gather(1, src_i[..., None]))
    h2 = torch.cat([a.gather(1, ex(keep_i, C)), (bv / sbn).to(h.dtype)], 1)
    size2 = torch.cat([sa.gather(1, keep_i[..., None]), sbn], 1)
    ra, rb = rot[:, 0::2], rot[:, 1::2]
    rot2 = torch.cat([ra.gather(1, ex(keep_i, ra.shape[-1])), rb], 1)
    K = Ta - r
    dev = h.device
    npA = torch.empty(n, Ta, dtype=torch.long, device=dev)
    npA.scatter_(1, keep_i, torch.arange(K, device=dev)[None].expand(n, -1).contiguous())
    npA.scatter_(1, src_i, K + dst)
    newpos = torch.empty(n, T, dtype=torch.long, device=dev)
    newpos[:, 0::2] = npA
    newpos[:, 1::2] = K + torch.arange(Tb, device=dev)[None]
    return h2, rot2, newpos.gather(1, idx), size2

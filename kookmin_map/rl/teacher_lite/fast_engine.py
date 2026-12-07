# 교사(Qwen2-VL 병합 교사, B2D) 고속 추론 엔진 — bench_grammar.py 의 고속 경로를 서버에서 다시 쓸 수 있게 클래스로 묶음 + 시각 특징 재사용.
#   (1) 시각 특징 재사용: 에이전트는 0.5 s 마다 교사를 부르고, 입력 12 장 중 직전 6 장 = 직전 호출의 현재 6 장(같은 배열).
#       영상별 시각 인코더 출력(영상끼리 독립, patch_visual_per_image 와 같은 1 장씩 계산)을 영상 내용 해시로 캐시 → 새 6 장만 전처리·인코딩.
#       같은 영상이면 같은 계산이라 결과는 비트 동일(재사용하지 않는 경로와 대조 시험: bench_engine.py).
#   (2) prefill: 임베딩에 시각 특징을 직접 끼워 언어 모델만 1 회 순전파(어휘 로짓 생략), layer-18 hook 으로 문맥 은닉 수집.
#   (3) 디코드: 문법 상태를 CPU 에서 따라가며 강제 토큰 묶음(2 의 거듭제곱 크기 CUDA 그래프) + 허용 토큰 합집합 U 행만 출력층 계산.
#       정답 각 자리의 layer-18 은닉은 디코드 순전파에서 바로 모은다(2 차 전체 순전파 없음).
#   배치 1 계산이라 서버(배치 16 복제) 와 bf16 동률 뒤집힘으로 토큰이 약 4 % 다를 수 있다 — HF 배치 1↔2 차이(잡음 바닥)와 같은 수준.
import collections
import contextlib
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from transformers import StaticCache
from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb

ANS = 547


class FastTeacherEngine:
    def __init__(self, model, proc, grammar, layer=18, max_prompt=3100, compile=False, sizes=(1, 2, 4, 8, 16, 32, 64, 128, 256),
                 vis_cache=48, vis_graph=True, threads=6, tok_lock=None, log=print):
        self.model, self.proc, self.tok, self.G, self.LAYER = model, proc, proc.tokenizer, grammar, int(layer)
        self.lm, self.embed, cfg = model.model, model.model.embed_tokens, model.config
        self.dev = next(model.parameters()).device
        self.dt = next(model.parameters()).dtype
        self.IMG = self.tok.convert_tokens_to_ids("<|image_pad|>")
        self.merge = proc.image_processor.merge_size ** 2
        vis = model.visual
        self.vis_fwd = getattr(vis, "_laq_orig_forward", vis.forward)   # 영상 1 장 단위 원래 forward
        self.vcache = collections.OrderedDict()
        self.vcache_max = int(vis_cache)
        self.tok_lock = tok_lock or contextlib.nullcontext()   # 서버: 연결 스레드와 같은 토크나이저 잠금(HF fast tokenizer 동시 사용 금지)
        self.pool = ThreadPoolExecutor(max(1, int(threads)))       # 영상 해시·전처리(영상별 독립, GIL 해제 구간 많음)
        self.vis_graph = bool(vis_graph)
        self.vgraphs = {}                                          # grid (t,h,w) → 시각 인코더 1 장 CUDA 그래프
        self.stats = collections.Counter()
        G = grammar
        # 출력층 축소: 문법이 어느 상태에서든 허용할 수 있는 토큰 합집합 U
        U = sorted(set().union(*[set(x) for x in G.base]) | {G.fill, G.none})
        self.U_t = torch.tensor(U, dtype=torch.long, device=self.dev)
        self.pos_in_U = {t: i for i, t in enumerate(U)}
        self.W_U = model.lm_head.weight.detach()[self.U_t].contiguous()
        self.KEYIDX = {}
        self.MAXLEN = int(max_prompt) + ANS + 8
        self.cache = StaticCache(config=cfg, batch_size=1, max_cache_len=self.MAXLEN, device=self.dev, dtype=self.dt)
        self.cache.get_usable_length = lambda new_seq_length, layer_idx=0: 0
        self.cache.get_seq_length = lambda layer_idx=0: 0
        self.cap = {}
        self.hook = self.lm.layers[self.LAYER - 1].register_forward_hook(lambda m, i, o: self.cap.__setitem__("h", o[0]))
        self.NH, self.NKV = cfg.num_attention_heads, cfg.num_key_value_heads
        self.HD = cfg.hidden_size // cfg.num_attention_heads
        self.NREP, self.SCALE, self.MROPE = self.NH // self.NKV, self.HD ** -0.5, cfg.rope_scaling["mrope_section"]
        self.NEG = torch.finfo(torch.float32).min
        self.H_ans = torch.zeros(ANS + 256, cfg.hidden_size, dtype=self.dt, device=self.dev)
        self.start_buf = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.klen_buf = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.rd_buf = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.ar_max = torch.arange(self.MAXLEN, device=self.dev)
        self.compile = compile
        self.SIZES = sorted(int(x) for x in sizes)
        t0 = time.time()
        with torch.no_grad():
            self.chunks = {T: _Chunk(self, T) for T in self.SIZES}
            self.klen_buf.fill_(100); self.start_buf.fill_(0); self.rd_buf.fill_(0)   # 캡처용 임시 상태(prefill 이 cache.reset)
            for T in self.SIZES:
                self.chunks[T].capture()
        torch.cuda.synchronize()
        log(f"[fast-engine] |U|={len(U)} graphs {self.SIZES} capture {time.time() - t0:.1f}s compile={compile} MAXLEN={self.MAXLEN}")

    # ------------------------------------------------------------------ 시각 특징(영상별 캐시)
    @staticmethod
    def _key(im):
        return (im.size, hashlib.blake2b(im.tobytes(), digest_size=16).digest())

    @torch.no_grad()
    def vision(self, imgs, reuse=True):
        """PIL 영상 목록 → (특징 (N_tok, D) 이어 붙임, grid (n, 3)). 캐시에 있는 영상은 전처리·인코딩 생략."""
        feats, grids = [None] * len(imgs), [None] * len(imgs)
        keys = list(self.pool.map(self._key, imgs))
        miss = []
        for i, k in enumerate(keys):
            hit = self.vcache.get(k) if reuse else None
            if hit is not None:
                self.vcache.move_to_end(k)
                feats[i], grids[i] = hit
                self.stats["vis_hit"] += 1
            else:
                miss.append(i)
        if miss:
            # 영상 전처리는 영상별 독립(리사이즈·정규화·패치화) → 빠진 영상만 한 번에
            ips = list(self.pool.map(lambda im: self.proc.image_processor(images=[im], return_tensors="pt"), [imgs[i] for i in miss]))
            for i, ip in zip(miss, ips):
                p = ip["pixel_values"].to(self.dev, self.dt, non_blocking=True)
                gg = ip["image_grid_thw"][0].to(self.dev)
                f = self._encode(p, ip["image_grid_thw"][0]) if self.vis_graph else self.vis_fwd(p, grid_thw=gg[None])
                feats[i], grids[i] = f, gg
                self.vcache[keys[i]] = (f, gg)
                self.stats["vis_miss"] += 1
            while len(self.vcache) > self.vcache_max:
                self.vcache.popitem(last=False)
        return torch.cat(feats, 0), torch.stack(grids, 0)

    def _encode(self, p, g_cpu):
        """영상 1 장 시각 인코더를 grid 별 CUDA 그래프로(같은 커널·같은 순서 → vis_fwd 와 비트 동일, bench_engine 이 대조)."""
        key = tuple(int(x) for x in g_cpu.tolist())
        vg = self.vgraphs.get(key)
        if vg is None:
            vg = self.vgraphs[key] = _VisGraph(self, g_cpu, p.shape)
        vg.pv.copy_(p)
        vg.graph.replay()
        return vg.out.clone()

    def input_ids(self, prompt, grids):
        """Qwen2VLProcessor 와 같은 영상 자리 펼치기(<|image_pad|> 1 개 → grid.prod()/merge² 개) 후 토큰화."""
        parts = prompt.split("<|image_pad|>")
        if len(parts) - 1 != len(grids):
            raise ValueError(f"프롬프트 영상 자리 {len(parts) - 1} != 영상 {len(grids)}")
        n = [int(g.prod()) // self.merge for g in grids]
        text = parts[0] + "".join("<|image_pad|>" * k + p for k, p in zip(n, parts[1:]))
        with self.tok_lock:
            ids = self.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        return ids.to(self.dev)

    # ------------------------------------------------------------------ prefill / decode
    def prefill(self, ids, feats, grids):
        self.cache.reset()
        am = torch.ones_like(ids)
        pos, rd = self.model.get_rope_index(ids, grids, None, am)
        emb = self.embed(ids)
        m = (ids == self.IMG)[..., None].expand_as(emb)
        if int((ids == self.IMG).sum()) != feats.shape[0]:
            raise RuntimeError(f"영상 토큰 {int((ids == self.IMG).sum())} != 시각 특징 {feats.shape[0]}")
        emb = emb.masked_scatter(m, feats.to(emb.dtype))
        out = self.lm(input_ids=None, inputs_embeds=emb, attention_mask=am, position_ids=pos, past_key_values=self.cache,
                      use_cache=True, return_dict=True)
        del out
        return ids.shape[1], self.cap["h"][0].clone(), int(rd.view(-1)[0])

    def _run_chunk(self, toks, j, P):
        o, last = 0, None
        while o < len(toks):
            T = max(t for t in self.SIZES if t <= len(toks) - o)
            c = self.chunks[T]
            c.tok.copy_(torch.tensor(toks[o:o + T], device=self.dev)[None])
            self.start_buf.fill_(j + o)
            self.klen_buf.fill_(P + j + o)
            c.graph.replay()
            o += T
            last = c
        return last.logit

    def decode(self, P, rd):
        G = self.G
        self.rd_buf.fill_(rd)
        st = G.start()
        gen = []
        al = G.allowed_list(G.key(st))
        if len(al) != 1:
            raise RuntimeError("첫 자리가 강제가 아니다 — prefill 로짓 필요")
        nxt = al[0]
        n_rep = n_free = 0
        j = 0
        while j < ANS:
            toks = [nxt]
            G.step(st, nxt)
            gen.append(nxt)
            while len(gen) < ANS:                               # 이어지는 강제 자리 모으기
                al = G.allowed_list(G.key(st))
                if len(al) != 1:
                    break
                toks.append(al[0]); G.step(st, al[0]); gen.append(al[0])
            logit = self._run_chunk(toks, j, P)
            n_rep += 1
            j += len(toks)
            if j >= ANS:
                break
            al = G.allowed_list(G.key(st))
            idx = self.KEYIDX.get(G.key(st))
            if idx is None:
                idx = torch.tensor([self.pos_in_U[t] for t in al], device=self.dev)
                self.KEYIDX[G.key(st)] = idx
            nxt = int(self.U_t[idx[logit[idx].argmax()]])
            n_free += 1
        return gen, n_rep, n_free

    @torch.no_grad()
    def run(self, imgs, prompt, reuse=True):
        """imgs = 12 PIL(직전 6 → 현재 6), prompt = 채팅 템플릿 적용 문자열.
        반환: dict(ids=(P+547,) 전체 토큰, gen=정답 547 토큰 목록, H=(P+547, D) layer-18 은닉(GPU), P, 시간)."""
        t0 = time.time()
        feats, grids = self.vision(imgs, reuse=reuse)
        ids = self.input_ids(prompt, grids)
        torch.cuda.synchronize(); t1 = time.time()
        P, H_ctx, rd = self.prefill(ids, feats, grids)
        if P + ANS > self.MAXLEN - 8:
            raise RuntimeError(f"프롬프트 {P} 가 MAXLEN {self.MAXLEN} 를 넘는다(max_prompt 키울 것)")
        torch.cuda.synchronize(); t2 = time.time()
        gen, n_rep, n_free = self.decode(P, rd)
        torch.cuda.synchronize(); t3 = time.time()
        ok, bad = self.G.accepts(gen + [self.G.end])
        if not ok:
            raise RuntimeError(f"문법 위반 생성(자리 {bad})")
        H = torch.cat([H_ctx, self.H_ans[:ANS]], 0)
        full = torch.cat([ids[0], torch.tensor(gen, device=self.dev)])
        return dict(ids=full, gen=gen, H=H, P=P, n_chunks=n_rep, n_free=n_free,
                    vis_s=t1 - t0, prefill_s=t2 - t1, decode_s=t3 - t2, total_s=t3 - t0)


class _VisGraph:
    """Qwen2VisionTransformerPretrainedModel.forward 를 영상 1 장(고정 grid)에 대해 그대로 풀어 캡처.
    rot_pos_emb·cu_seqlens 는 grid 로 정해지므로 미리 계산(cu_seqlens 는 CPU 텐서 — sdpa 마스크 만들 때 슬라이스 값으로만 쓰여 동기화 없음)."""

    def __init__(self, E, g_cpu, shape):
        vis = E.model.visual
        g = g_cpu.to(E.dev)[None]
        self.rot = vis.rot_pos_emb(g)
        n = int(g_cpu.prod())
        self.cu = torch.tensor([0, n], dtype=torch.int32)
        self.pv = torch.zeros(shape, dtype=E.dt, device=E.dev)
        self.vis = vis

        def fn():
            h = vis.patch_embed(self.pv)
            for blk in vis.blocks:
                h = blk(h, cu_seqlens=self.cu, rotary_pos_emb=self.rot)
            return vis.merger(h)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = fn()


class _Chunk:
    """길이 T 다중 토큰 디코드 그래프. 입력 tok(T) → layer-18 은닉 H_ans[j:j+T], 마지막 자리 U 로짓."""

    def __init__(self, E, T):
        self.E, self.T = E, T
        self.tok = torch.zeros(1, T, dtype=torch.long, device=E.dev)
        self.ar = torch.arange(T, device=E.dev)
        self.logit = torch.zeros(len(E.U_t), dtype=torch.float32, device=E.dev)
        self.graph = None
        self.fn = torch.compile(self._step, mode="max-autotune-no-cudagraphs", dynamic=False) if E.compile else self._step

    def _layer(self, i, layer, h, pe, cp, mask):
        E, T, at = self.E, self.T, layer.self_attn
        x = layer.input_layernorm(h)
        q = at.q_proj(x).view(1, T, E.NH, E.HD).transpose(1, 2)
        k = at.k_proj(x).view(1, T, E.NKV, E.HD).transpose(1, 2)
        v = at.v_proj(x).view(1, T, E.NKV, E.HD).transpose(1, 2)
        cos, sin = pe
        q, k = apply_multimodal_rotary_pos_emb(q, k, cos, sin, E.MROPE)
        K, V = E.cache.update(k, v, i, {"sin": sin, "cos": cos, "cache_position": cp})
        qg = q.reshape(1, E.NKV, E.NREP * T, E.HD)
        sc = torch.matmul(qg.float(), K.float().transpose(-1, -2)) * E.SCALE
        sc = sc.view(1, E.NKV, E.NREP, T, E.MAXLEN) + mask
        pr = torch.softmax(sc, -1).view(1, E.NKV, E.NREP * T, E.MAXLEN)
        o = torch.matmul(pr, V.float()).to(V.dtype).view(1, E.NH, T, E.HD).transpose(1, 2).reshape(1, T, E.NH * E.HD)
        h = h + at.o_proj(o)
        return h + layer.mlp(layer.post_attention_layernorm(h))

    def _step(self):
        E = self.E
        cp = E.klen_buf + self.ar
        pos = (cp + E.rd_buf).view(1, 1, self.T).expand(3, 1, self.T)
        mask = torch.where(E.ar_max[None, :] <= cp[:, None], 0.0, E.NEG)
        h = E.embed(self.tok)
        pe = E.lm.rotary_emb(h, pos)
        for i, layer in enumerate(E.lm.layers):
            h = self._layer(i, layer, h, pe, cp, mask)
            if i == E.LAYER - 1:
                E.H_ans.index_copy_(0, E.start_buf + self.ar, h[0])
        hl = E.lm.norm(h[:, -1])
        self.logit.copy_((hl @ E.W_U.t()).float()[0])

    def capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.fn()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.fn()

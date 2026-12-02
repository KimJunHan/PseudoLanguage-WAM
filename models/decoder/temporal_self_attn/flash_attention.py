# 수정(2026-10-15): 경로 이동 models/attention.py → models/decoder/temporal_self_attn/flash_attention.py (소스 정리, 동작 동일).
#   gen_sineembed_for_position 은 models/common/layers.py 로 옮겼다.
# 수정(2026-11-19): HIPAD_ATTN_IMPL=sdpa — flash-attn 이 없는 플랫폼(Jetson Orin, ROS2 배포)용 torch SDPA 경로 추가.
#   기본값 "flash" 는 종전과 완전히 같은 코드가 돈다. flash_attn import 실패는 이제 import 시점이 아니라 flash 경로를
#   실제로 쓸 때 오류로 바뀐다(sdpa 만 쓰는 환경에서 모듈을 올릴 수 있게). 수치: 두 경로 모두 bf16 코어, 같은 softmax
#   배율(기본 1/sqrt(d))·같은 마스크 규약(key_padding_mask True = 유효 키). 커널이 달라 비트 동일은 아니다 — 차이는
#   tools/verify_ros2/attn_impl_compare.py 로 측정한다.
import os
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import linear
from torch.nn.init import xavier_uniform_, constant_

from mmcv.utils import deprecated_api_warning
from mmcv.runner import auto_fp16
from mmcv.runner.base_module import BaseModule
from mmcv.cnn.bricks.drop import build_dropout
from mmcv.cnn.bricks.registry import ATTENTION
import torch.utils.checkpoint as cp


from einops import rearrange
try:
    from flash_attn.flash_attn_interface import flash_attn_unpadded_kvpacked_func
    print('Use flash_attn_unpadded_kvpacked_func')
except Exception:  # 종전 bare except 와 같은 범위(깨진 휠의 OSError/RuntimeError 포함)
    try:
        from flash_attn.flash_attn_interface import  flash_attn_varlen_kvpacked_func as flash_attn_unpadded_kvpacked_func
        print('Use flash_attn_varlen_kvpacked_func')
    except Exception:  # 수정(2026-11-19): flash-attn 미설치·불량 — HIPAD_ATTN_IMPL=sdpa 일 때만 동작 가능(검토 지적: ImportError 외도 포함)
        flash_attn_unpadded_kvpacked_func = None
        print('flash_attn not available: only HIPAD_ATTN_IMPL=sdpa will work')
try:
    from flash_attn.bert_padding import unpad_input, pad_input, index_first_axis
except Exception:  # 수정(2026-11-19)
    unpad_input = pad_input = index_first_axis = None

_ATTN_IMPL_ENV = "HIPAD_ATTN_IMPL"  # 수정(2026-11-19)


def attn_impl():  # 수정(2026-11-19)
    """현재 어텐션 구현: "flash"(기본, 종전 동작) | "sdpa". 매 forward 마다 환경변수를 읽는다(같은 프로세스에서 두 경로를
    비교하는 시험용; 비용은 무시할 수준)."""
    v = os.environ.get(_ATTN_IMPL_ENV, "flash").strip().lower() or "flash"   # 빈 문자열 = 기본(검토 지적)
    if v not in ("flash", "sdpa"):
        raise ValueError(f"{_ATTN_IMPL_ENV}={v!r}: flash | sdpa")
    return v


def _in_projection_packed(q, k, v, w, b = None):
    w_q, w_k, w_v = w.chunk(3)
    if b is None:
        b_q = b_k = b_v = None
    else:
        b_q, b_k, b_v = b.chunk(3)
    return linear(q, w_q, b_q), linear(k, w_k, b_k), linear(v, w_v, b_v)


class FlashAttention(nn.Module):
    """Implement the scaled dot product attention with softmax.
    Arguments
    ---------
        softmax_scale: The temperature to use for the softmax attention.
                      (default: 1/sqrt(d_keys) where d_keys is computed at
                      runtime)
        attention_dropout: The dropout rate to apply to the attention
                           (default: 0.1)
    """
    def __init__(self, softmax_scale=None, attention_dropout=0.0, device=None, dtype=None):
        super().__init__()
        self.softmax_scale = softmax_scale
        self.dropout_p = attention_dropout
        self.fp16_enabled = True

    def forward(self, q, kv,
                causal=False,
                key_padding_mask=None):
        """Implements the multihead softmax attention.
        Arguments
        ---------
            q: The tensor containing the query. (B, T, H, D)
            kv: The tensor containing the key, and value. (B, S, 2, H, D)
            key_padding_mask: a bool tensor of shape (B, S)
        """
        # 수정: fp16 attention overflow(activation 25k~32k→65504 초과→inf→NaN, iter~41k) 원천차단.
        #      기존 @auto_fp16(fp16 강제, config fp16=None 무시) 제거. flash 커널은 fp32 미지원이므로
        #      bf16 사용 — bf16 은 fp32 와 동일 지수범위(max~3.4e38)라 activation 이 커져도 overflow 없음.
        #      projection(in/out_proj)은 상위 FlashMHA 에서 fp32 유지, 코어만 bf16. 입력 dtype 으로 출력 복원.
        in_dtype = q.dtype
        q = q.to(torch.bfloat16)
        kv = kv.to(torch.bfloat16)
        assert q.dtype in [torch.float16, torch.bfloat16] and kv.dtype in [torch.float16, torch.bfloat16]
        assert q.is_cuda and kv.is_cuda
        assert q.shape[0] == kv.shape[0] and q.shape[-2] == kv.shape[-2] and q.shape[-1] == kv.shape[-1]

        if attn_impl() == "sdpa":  # 수정(2026-11-19): flash-attn 없는 플랫폼용 경로(아래 flash 경로와 같은 입력 규약)
            return self._forward_sdpa(q, kv, causal, key_padding_mask).to(in_dtype), None
        if flash_attn_unpadded_kvpacked_func is None or unpad_input is None:  # 수정(2026-11-19)
            raise ImportError("flash_attn 이 설치되어 있지 않다. HIPAD_ATTN_IMPL=sdpa 로 torch SDPA 경로를 쓰거나 flash-attn 을 설치할 것")

        batch_size = q.shape[0]
        seqlen_q, seqlen_k = q.shape[1], kv.shape[1]
        if key_padding_mask is None:
            q, kv = rearrange(q, 'b s ... -> (b s) ...'), rearrange(kv, 'b s ... -> (b s) ...')
            max_sq, max_sk = seqlen_q, seqlen_k 
            cu_seqlens_q = torch.arange(0, (batch_size + 1) * seqlen_q, step=seqlen_q, dtype=torch.int32,
                                    device=q.device)
            cu_seqlens_k = torch.arange(0, (batch_size + 1) * seqlen_k, step=seqlen_k, dtype=torch.int32,
                                    device=kv.device)                    
            output = flash_attn_unpadded_kvpacked_func(
                q, kv, cu_seqlens_q, cu_seqlens_k, max_sq, max_sk,
                self.dropout_p if self.training else 0.0,
                softmax_scale=self.softmax_scale, causal=causal
            )
            output = rearrange(output, '(b s) ... -> b s ...', b=batch_size)
        else:
            nheads = kv.shape[-2]
            q = rearrange(q, 'b s ... -> (b s) ...')
            max_sq = seqlen_q
            cu_seqlens_q = torch.arange(0, (batch_size + 1) * seqlen_q, step=seqlen_q, dtype=torch.int32,
                                    device=q.device)
            x = rearrange(kv, 'b s two h d -> b s (two h d)')
            #수정(2026-08-11): flash-attn 2.8.3 의 unpad_input 은 5개 값을 반환한다
            #   (x_unpad, indices, cu_seqlens, max_seqlen, used_seqlens). 4개 언패킹은
            #   구버전 기준이라 ValueError 가 났다. 이 경로는 key_padding_mask 를 넘길 때만
            #   타는데, 지금까지 마스크를 쓴 호출이 없어 드러나지 않았다.
            #   버전 간 호환을 위해 앞 4개만 취한다.
            _unpad = unpad_input(x, key_padding_mask)
            x_unpad, indices, cu_seqlens_k, max_sk = _unpad[0], _unpad[1], _unpad[2], _unpad[3]
            x_unpad = rearrange(x_unpad, 'nnz (two h d) -> nnz two h d', two=2, h=nheads)
            output_unpad = flash_attn_unpadded_kvpacked_func(
                q, x_unpad, cu_seqlens_q, cu_seqlens_k, max_sq, max_sk,
                self.dropout_p if self.training else 0.0,
                softmax_scale=self.softmax_scale, causal=causal
            )
            output = rearrange(output_unpad, '(b s) ... -> b s ...', b=batch_size)

        return output.to(in_dtype), None  # 수정: bf16 코어 출력을 입력 dtype(fp32)로 복원

    def _forward_sdpa(self, q, kv, causal, key_padding_mask):  # 수정(2026-11-19): 새 메서드
        """torch.nn.functional.scaled_dot_product_attention 으로 같은 계산.
        q (B, T, H, D) bf16, kv (B, S, 2, H, D) bf16, key_padding_mask (B, S) bool/uint8 True = 유효 키(flash unpad_input 규약).
        반환 (B, T, H, D) bf16. softmax 배율 None 이면 SDPA 기본값 1/sqrt(D) = flash 기본값."""
        k, v = kv[:, :, 0], kv[:, :, 1]
        qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)        # (B, H, T, D)
        mask = None
        if key_padding_mask is not None:
            mask = key_padding_mask.to(device=q.device, dtype=torch.bool)[:, None, None, :]   # (B, 1, 1, S) True = attend
        if causal and key_padding_mask is not None:
            # flash 는 표본마다 패딩을 뺀 키 길이에 맞춰 오른쪽 아래 정렬한다 — 고정 (T, S) 마스크로는 같게 만들 수 없어 거부(현재 호출 없음)
            raise NotImplementedError("sdpa 경로: causal 과 key_padding_mask 동시 사용은 flash 와 같은 정렬을 보장할 수 없다")
        if causal:
            # flash-attn 2 의 causal 은 오른쪽 아래 정렬(T != S 이면 마지막 질의가 마지막 키를 본다). SDPA 의 is_causal 은 왼쪽 위 정렬이라
            # 명시 마스크 tril(diagonal = S - T) 로 flash 규약을 따른다(T == S 면 둘이 같다). 2026-11-19 검토 지적.
            T, S = q.shape[1], kv.shape[1]
            tri = torch.ones(T, S, dtype=torch.bool, device=q.device).tril(diagonal=S - T)[None, None]
            mask = tri if mask is None else (mask & tri)
        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask,
                                             dropout_p=self.dropout_p if self.training else 0.0,
                                             is_causal=False, scale=self.softmax_scale)
        return out.transpose(1, 2).contiguous()


class FlashMHA(nn.Module):

    def __init__(self, embed_dim, num_heads, bias=True, batch_first=True, attention_dropout=0.0,
                 causal=False, device=None, dtype=None, **kwargs) -> None:
        assert batch_first
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.embed_dim = embed_dim
        self.causal = causal
        self.bias = bias

        self.num_heads = num_heads
        assert self.embed_dim % num_heads == 0, "self.kdim must be divisible by num_heads"
        self.head_dim = self.embed_dim // num_heads
        assert self.head_dim % 8 == 0 and self.head_dim <= 128, "Only support head_dim <= 128 and divisible by 8"

        self.in_proj_weight = nn.Parameter(torch.empty((3 * embed_dim, embed_dim)))
        if bias:
            self.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dim))
        else:
            self.register_parameter('in_proj_bias', None)
        self.inner_attn = FlashAttention(attention_dropout=attention_dropout, **factory_kwargs)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        xavier_uniform_(self.in_proj_weight)
        if self.in_proj_bias is not None:
            constant_(self.in_proj_bias, 0.)
            constant_(self.out_proj.bias, 0.)
        
    def forward(self, q, k, v, key_padding_mask=None):
        """x: (batch, seqlen, hidden_dim) (where hidden_dim = num heads * head dim)
        key_padding_mask: bool tensor of shape (batch, seqlen)
        """
        q, k, v = _in_projection_packed(q, k, v, self.in_proj_weight, self.in_proj_bias)
        q = rearrange(q, 'b s (h d) -> b s h d', h=self.num_heads)
        k = rearrange(k, 'b s (h d) -> b s h d', h=self.num_heads)
        v = rearrange(v, 'b s (h d) -> b s h d', h=self.num_heads)
        kv = torch.stack([k, v], dim=2)
        
        context, attn_weights = self.inner_attn(q, kv, key_padding_mask=key_padding_mask, causal=self.causal)
        return self.out_proj(rearrange(context, 'b s h d -> b s (h d)')), attn_weights


@ATTENTION.register_module()
class MultiheadFlashAttention(BaseModule):
    """A wrapper for ``torch.nn.MultiheadAttention``.
    This module implements MultiheadAttention with identity connection,
    and positional encoding  is also passed as input.
    Args:
        embed_dims (int): The embedding dimension.
        num_heads (int): Parallel attention heads.
        attn_drop (float): A Dropout layer on attn_output_weights.
            Default: 0.0.
        proj_drop (float): A Dropout layer after `nn.MultiheadAttention`.
            Default: 0.0.
        dropout_layer (agent:`ConfigDict`): The dropout_layer used
            when adding the shortcut.
        init_cfg (agent:`mmcv.ConfigDict`): The Config for initialization.
            Default: None.
        batch_first (bool): When it is True,  Key, Query and Value are shape of
            (batch, n, embed_dim), otherwise (n, batch, embed_dim).
             Default to False.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 attn_drop=0.,
                 proj_drop=0.,
                 dropout_layer=dict(type='Dropout', drop_prob=0.),
                 init_cfg=None,
                 batch_first=True,
                 residual_mode=None,
                 **kwargs):
        super(MultiheadFlashAttention, self).__init__(init_cfg)
        if 'dropout' in kwargs:
            warnings.warn(
                'The arguments `dropout` in MultiheadAttention '
                'has been deprecated, now you can separately '
                'set `attn_drop`(float), proj_drop(float), '
                'and `dropout_layer`(dict) ', DeprecationWarning)
            attn_drop = kwargs['dropout']
            dropout_layer['drop_prob'] = kwargs.pop('dropout')

        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.batch_first = True
        self.attn = FlashMHA(
            embed_dim=embed_dims,
            num_heads=num_heads,
            attention_dropout=attn_drop,
            dtype=torch.bfloat16,  # 수정: fp16→bf16 (overflow 원천차단). 실제 core 캐스팅은 FlashAttention.forward 에서 수행
            device='cuda',
            **kwargs
        )
        self.residual_mode = residual_mode
        self.proj_drop = nn.Dropout(proj_drop)
        self.dropout_layer = build_dropout(
            dropout_layer) if dropout_layer else nn.Identity()

    @deprecated_api_warning({'residual': 'identity'},
                            cls_name='MultiheadAttention')
    def forward(self,
                query,
                key=None,
                value=None,
                identity=None,
                query_pos=None,
                key_pos=None,
                attn_mask=None,
                key_padding_mask=None,
                **kwargs):
        """Forward function for `MultiheadAttention`.
        **kwargs allow passing a more general data flow when combining
        with other operations in `transformerlayer`.
        Args:
            query (Tensor): The input query with shape [num_queries, bs,
                embed_dims] if self.batch_first is False, else
                [bs, num_queries embed_dims].
            key (Tensor): The key tensor with shape [num_keys, bs,
                embed_dims] if self.batch_first is False, else
                [bs, num_keys, embed_dims] .
                If None, the ``query`` will be used. Defaults to None.
            value (Tensor): The value tensor with same shape as `key`.
                Same in `nn.MultiheadAttention.forward`. Defaults to None.
                If None, the `key` will be used.
            identity (Tensor): This tensor, with the same shape as x,
                will be used for the identity link.
                If None, `x` will be used. Defaults to None.
            query_pos (Tensor): The positional encoding for query, with
                the same shape as `x`. If not None, it will
                be added to `x` before forward function. Defaults to None.
            key_pos (Tensor): The positional encoding for `key`, with the
                same shape as `key`. Defaults to None. If not None, it will
                be added to `key` before forward function. If None, and
                `query_pos` has the same shape as `key`, then `query_pos`
                will be used for `key_pos`. Defaults to None.
            attn_mask (Tensor): ByteTensor mask with shape [num_queries,
                num_keys]. Same in `nn.MultiheadAttention.forward`.
                Defaults to None.
            key_padding_mask (Tensor): ByteTensor with shape [bs, num_keys].
                Defaults to None.
        Returns:
            Tensor: forwarded results with shape
            [num_queries, bs, embed_dims]
            if self.batch_first is False, else
            [bs, num_queries embed_dims].
        """
        assert attn_mask is None, 'attn mask not supported now.'
        if key is None:
            key = query
        if value is None:
            value = key
        if identity is None:
            identity = query
        if key_pos is None:
            if query_pos is not None:
                # use query_pos if key_pos is not available
                if query_pos.shape == key.shape:
                    key_pos = query_pos
                else:
                    warnings.warn(f'position encoding of key is'
                                  f'missing in {self.__class__.__name__}.')
        if query_pos is not None:
            query = query + query_pos
        if key_pos is not None:
            key = key + key_pos

        # The dataflow('key', 'query', 'value') of ``FlashAttention`` is (batch, num_query, embed_dims).
        if not self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)
        
        out = self.attn(
            q=query,
            k=key,
            v=value,
            key_padding_mask=key_padding_mask)[0]

        if not self.batch_first:
            out = out.transpose(0, 1)

        if self.residual_mode == 'concat':
            return torch.cat([identity, self.dropout_layer(self.proj_drop(out))], dim=2)

        return identity + self.dropout_layer(self.proj_drop(out))

import copy
from typing import Any, Optional, Tuple
import torch
from einops import rearrange

from llmfoundry.models.layers.attention import GroupedQueryAttention
from llmfoundry.layers_registry import attention_classes, attention_implementations
from llmfoundry.models.layers.layer_builders import build_fc, build_norm
from llmfoundry.models.layers.attention import is_flash_v2_installed, check_alibi_support, check_valid_inputs, _reset_is_causal
from llmfoundry.models.layers.norm import RMSNorm
import math
import torch.cuda.amp as amp
from llmfoundry.models.utils.config_defaults import fc_type_defaults

@attention_classes.register_class('grouped_query_attention_separete_qkv')
class GroupedQueryAttentionSepareteQKV(GroupedQueryAttention):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        kv_n_heads: int,
        attn_impl: str = 'flash',
        clip_qkv: Optional[float] = None,
        qk_ln: bool = False,
        qk_gn: bool = False,
        softmax_scale: Optional[float] = None,
        attn_pdrop: float = 0.0,
        norm_type: str = 'low_precision_layernorm',
        fc_type: Optional[dict[str, Any]] = None,
        device: Optional[str] = None,
        bias: bool = True,
        sliding_window_size: int = -1,
        qkv_fc_type: Optional[dict[str, Any]] = None,
        out_fc_type: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            kv_n_heads=kv_n_heads,
            attn_impl=attn_impl,
            clip_qkv=clip_qkv,
            qk_ln=qk_ln,
            qk_gn=qk_gn,
            softmax_scale=softmax_scale,
            attn_pdrop=attn_pdrop,
            norm_type=norm_type,
            fc_type=fc_type,
            device=device,
            bias=bias,
            sliding_window_size=sliding_window_size,
        )
        del self.Wqkv
        
        if fc_type is None:
            fc_type = copy.deepcopy(fc_type_defaults)
            fc_type['bias'] = bias
            fc_type['device'] = device

        fc_type_name = qkv_fc_type if qkv_fc_type is not None else fc_type['name']
        self.q_proj = build_fc(
            name=fc_type_name,
            in_features=d_model,
            out_features=self.head_dim * self.n_heads,
            fc_kwargs={
                'bias': False,
                'device': device,
            }
        )
        self.k_proj = build_fc(
            name=fc_type_name,
            in_features=d_model,
            out_features=self.kv_n_heads * self.head_dim,
            fc_kwargs={
                'bias': False,
                'device': device,
            }
        )
        self.v_proj = build_fc(
            name=fc_type_name,
            in_features=d_model,
            out_features=self.kv_n_heads * self.head_dim,
            fc_kwargs={
                'bias': False,
                'device': device,
            }
        )

        fc_type_name = out_fc_type if out_fc_type is not None else fc_type['name']
        self.out_proj = build_fc(
            name=fc_type_name,
            in_features=d_model,
            out_features=d_model,
            fc_kwargs={
                'bias': False,
                'device': device,
            }
        )

    def get_qkv(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query = self.q_proj(x)
        key = self.k_proj(x)
        value = self.v_proj(x)
        
        if self.qk_ln or self.qk_gn:
            q_shape, k_shape = query.shape, key.shape
            if self.qk_gn:
                b, s = query.shape[:2]
                query = query.view(b, s, self.n_heads, -1)
                key = key.view(b, s, self.kv_n_heads, -1)
            dtype = query.dtype
            query = self.q_ln(query).to(dtype).view(q_shape)
            key = self.k_ln(key).to(dtype).view(k_shape)
        
        return query, key, value

@attention_classes.register_class('slt_multihead_attention')
class SLTMultiHeadAttention(GroupedQueryAttention):
    def __init__(
       self,
       d_model: int,
       n_heads: int,
       attn_impl: str = 'default',
       qk_ln: bool = False,
       qk_gn: bool = False,
       softmax_scale: Optional[float] = None,
       attn_pdrop: float = 0.0,
       fc_type: Optional[dict[str, Any]] = None,
       norm_type: str = 'low_precision_layernorm',
       device: Optional[str] = None,
       bias: bool = True,
       sliding_window_size: int = -1,
       clip_qkv = None,
       qkv_fc_type: Optional[dict[str, Any]] = None,
       out_fc_type: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            kv_n_heads=n_heads,  # for MHA, same # heads as kv groups
            attn_impl=attn_impl,
            qk_ln=qk_ln,
            qk_gn=qk_gn,
            softmax_scale=softmax_scale,
            attn_pdrop=attn_pdrop,
            norm_type=norm_type,
            fc_type=fc_type,
            device=device,
            clip_qkv=clip_qkv,
            bias=bias,
            sliding_window_size=sliding_window_size, 
        )
        del self.Wqkv
        
        fc_type_name = qkv_fc_type
        self.q_proj = build_fc(
            name=fc_type_name,
            in_features=d_model,
            out_features=self.kv_n_heads * self.head_dim,
            fc_kwargs={
                'bias': False,
                'device': device,
            }
        )
        self.k_proj = build_fc(
            name=fc_type_name,
            in_features=d_model,
            out_features=self.kv_n_heads * self.head_dim,
            fc_kwargs={
                'bias': False,
                'device': device,
            }
        )
        self.v_proj = build_fc(
            name=fc_type_name,
            in_features=d_model,
            out_features=d_model,
            fc_kwargs={
                'bias': False,
                'device': device,
            }
        )

        if out_fc_type is not None:
            del self.out_proj
            self.out_proj = build_fc(
                name=out_fc_type,
                in_features=d_model,
                out_features=d_model,
                fc_kwargs={
                    'bias': False,
                    'device': device,
                }
            )

    def get_qkv(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query = self.q_proj(x)
        key = self.k_proj(x)
        value = self.v_proj(x)
        
        if self.qk_ln or self.qk_gn:
            q_shape, k_shape = query.shape, key.shape
            if self.qk_gn:
                b, s = query.shape[:2]
                query = query.view(b, s, self.n_heads, -1)
                key = key.view(b, s, self.kv_n_heads, -1)
            dtype = query.dtype
            query = self.q_ln(query).to(dtype).view(q_shape)
            key = self.k_ln(key).to(dtype).view(k_shape)
        
        return query, key, value

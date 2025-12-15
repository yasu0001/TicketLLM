from typing import Union, Optional, Any

import torch.nn as nn

from llmfoundry.models.layers.ffn import MPTGLU, resolve_ffn_act_fn
from llmfoundry.layers_registry import ffns_with_norm

class MPTGLUWNorm(MPTGLU):
    _has_norm = True

def build_mptgluwnorm(
    d_model: int,
    expansion_ratio: Union[int, float],
    fc_type: Optional[dict[str, Any]] = None,
    ffn_hidden_size: Optional[int] = None,
    ffn_act_fn: Optional[dict] = None,
    device: Optional[str] = None,
    bias: bool = True,
) -> nn.Module:
    return MPTGLUWNorm(
        d_model=d_model,
        expansion_ratio=expansion_ratio,
        fc_type=fc_type,
        act_fn=resolve_ffn_act_fn(ffn_act_fn),
        ffn_hidden_size=ffn_hidden_size,
        device=device,
        bias=bias,
    )

ffns_with_norm.register('mptgluwnorm', func=build_mptgluwnorm)
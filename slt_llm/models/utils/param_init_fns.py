# Copyright 2022 MosaicML LLM Foundry authors
# SPDX-License-Identifier: Apache-2.0

import math
import warnings
from collections.abc import Sequence
from copy import deepcopy
from functools import partial
from typing import Any, Callable, Optional, Tuple, Union

import torch
from torch import nn
from torch.distributed._tensor import DTensor

from llmfoundry.layers_registry import (
    fcs,
    module_init_fns,
    norms,
    param_init_fns,
)
from llmfoundry.models.layers.dmoe import GLU, MLP
from slt_llm.models.layers.attention import DiffMultiHeadAttention

try:
    import transformer_engine.pytorch as te
except:
    te = None

try:
    import megablocks
except:
    megablocks = None

from llmfoundry.models.utils import (
    generic_param_init_fn_
)

def modified_kaiming_normal_param_init_fn_(
    module: nn.Module,
    n_layers: int,
    d_model: Optional[int] = None,
    init_div_is_residual: Union[int, float, str, bool] = True,
    emb_init_std: Optional[float] = None,
    emb_init_uniform_lim: Optional[Union[Tuple[float, float], float]] = None,
    init_gain: float = 0,
    fan_mode: str = 'fan_in',
    init_nonlinearity: str = 'leaky_relu',
    **kwargs: Any,
) -> None:
    del kwargs  # unused, just to capture any extra args from the config

    kaiming_normal_ = partial(
        torch.nn.init.kaiming_normal_,
        a=init_gain,
        mode=fan_mode,
        nonlinearity=init_nonlinearity,
    )

    generic_param_init_fn_(
        module=module,
        init_fn_=kaiming_normal_,
        d_model=d_model,
        n_layers=n_layers,
        init_div_is_residual=init_div_is_residual,
        emb_init_std=emb_init_std,
        emb_init_uniform_lim=emb_init_uniform_lim,
    )
    
    ## Initialize special parameters
    special_param_init_fn_( 
        module=module,
        init_fn_=kaiming_normal_,
        n_layers=n_layers,
        d_model=d_model,
        init_div_is_residual=init_div_is_residual,
        emb_init_std=emb_init_std,
        emb_init_uniform_lim=emb_init_uniform_lim, 
    )
    
def modified_truncated_normal_param_init_fn_(
    module: nn.Module,
    n_layers: int,
    d_model: Optional[int] = None,
    init_div_is_residual: Union[int, float, str, bool] = True,
    emb_init_std: Optional[float] = None,
    emb_init_uniform_lim: Optional[Union[Tuple[float, float], float]] = None,
    init_gain: float = 0,
    fan_mode: str = 'fan_in',
    init_nonlinearity: str = 'leaky_relu',
    std=0.02,
    **kwargs: Any,
) -> None:
    del kwargs  # unused, just to capture any extra args from the config

    trunc_normal = partial(
        torch.nn.init.trunc_normal_,
        mean=0,
        std=std,
    )

    generic_param_init_fn_(
        module=module,
        init_fn_=trunc_normal,
        d_model=d_model,
        n_layers=n_layers,
        init_div_is_residual=init_div_is_residual,
        emb_init_std=emb_init_std,
        emb_init_uniform_lim=emb_init_uniform_lim,
    )
    
    ## Initialize special parameters
    special_param_init_fn_( 
        module=module,
        init_fn_=trunc_normal,
        n_layers=n_layers,
        d_model=d_model,
        init_div_is_residual=init_div_is_residual,
        emb_init_std=emb_init_std,
        emb_init_uniform_lim=emb_init_uniform_lim, 
    )

def special_param_init_fn_(
    module: nn.Module,
    init_fn_: Callable,
    n_layers: int,
    d_model: Optional[int] = None,
    init_div_is_residual: Union[int, float, str, bool] = True,
    emb_init_std: Optional[float] = None,
    emb_init_uniform_lim: Optional[Union[Tuple[float, float], float]] = None,
    **kwargs: Any,
):
    del kwargs  # unused, just to capture any extra args from the config
    
    # a value which defaults to math.sqrt(2 * cfg.n_layers)
    init_div_is_residual = init_div_is_residual

    if init_div_is_residual is False:
        # not used, for pyright
        div_is_residual = 1.0
    elif init_div_is_residual is True:
        div_is_residual = math.sqrt(2 * n_layers)
    elif isinstance(init_div_is_residual,
                    float) or isinstance(init_div_is_residual, int):
        div_is_residual = init_div_is_residual
    elif init_div_is_residual.isnumeric():
        # do not trust YAML parsing to always convert numbers to numbers
        div_is_residual = float(init_div_is_residual)
    else:
        # not used, for pyright
        div_is_residual = 1.0
        raise ValueError(
            f'Expected init_div_is_residual to be boolean or numeric, got {init_div_is_residual}',
        )

    if hasattr(module, 'special_init'):
        module.special_init(
            init_fn_=init_fn_,
        )
        if init_div_is_residual is not False and getattr(
            module,
            '_is_residual',
            False,
        ):
            with torch.no_grad():
                module.weight.div_(div_is_residual)  # type: ignore

def pass_init_fn_(
    module: nn.Module,
    *args, **kwargs 
):
    if isinstance(module, DiffMultiHeadAttention):
        return True

param_init_fns.register('modified_kaiming_normal', func=modified_kaiming_normal_param_init_fn_)
param_init_fns.register('modified_truncated_normal', func=modified_truncated_normal_param_init_fn_)
module_init_fns.register('pass_init', func=pass_init_fn_)
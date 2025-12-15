from typing import Optional
import warnings

import torch
from torch import nn
import torch.nn.functional as F
import math
from llmfoundry.models.layers.norm import RMSNorm

from torch.nn.init import _calculate_correct_fan, calculate_gain
from torch.autograd import Function

class SLTLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, sparsity=0.5, *args, **kwargs):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = None
        
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.score = nn.Parameter(torch.empty(out_features, in_features))
        
        self.weight.requires_grad = False

        self.register_buffer('sparsity', torch.Tensor([sparsity]))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Setting a=sqrt(5) in kaiming_uniform is the same as initializing with
        # uniform(-1/sqrt(in_features), 1/sqrt(in_features)). For details, see
        # https://github.com/pytorch/pytorch/issues/57109
        nn.init.kaiming_uniform_(self.score, a=math.sqrt(5))
        signed_kaiming_constant_(self.weight, a=math.sqrt(5))
    
    def forward(self, x: torch.Tensor):
        mask = GetSubnet.apply(self.score.abs(), self.sparsity, 1.0)
        weight = mask * self.weight
        return F.linear(x, weight, None)

class MSupLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, sparsity=0.5, *args, **kwargs):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = None
        
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.score = nn.Parameter(torch.empty(out_features, in_features))
        
        self.weight.requires_grad = False

        self.register_buffer('sparsity', torch.Tensor([sparsity]))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Setting a=sqrt(5) in kaiming_uniform is the same as initializing with
        # uniform(-1/sqrt(in_features), 1/sqrt(in_features)). For details, see
        # https://github.com/pytorch/pytorch/issues/57109
        nn.init.kaiming_uniform_(self.score, a=math.sqrt(5))
        signed_kaiming_constant_(self.weight, a=math.sqrt(5))
        with torch.no_grad():
            self.weight.data = self.weight.data * 0.5
    
    def forward(self, x: torch.Tensor):
        mask = GetSubnetMSup.apply(self.score.abs(), self.sparsity, self.sparsity.numel())
        weight = mask * self.weight
        return F.linear(x, weight, None)

class MSupLinear50_3(MSupLinear):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, *args, **kwargs):
        super().__init__(in_features, out_features, bias, sparsity=[0.5, 0.67, 0.83], *args, **kwargs)

class MSupLinear50_7(MSupLinear):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, *args, **kwargs):
        super().__init__(in_features, out_features, bias, sparsity=[0.5000, 0.5714, 0.6429, 0.7143, 0.7857, 0.8571, 0.9286], *args, **kwargs)

class SLTLinear50(SLTLinear):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, *args, **kwargs):
        super().__init__(in_features, out_features, bias, sparsity=0.5, *args, **kwargs)

class SLTLinear30(SLTLinear):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, *args, **kwargs):
        super().__init__(in_features, out_features, bias, sparsity=0.3, *args, **kwargs)

class SLTLinear70(SLTLinear):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, *args, **kwargs):
        super().__init__(in_features, out_features, bias, sparsity=0.7, *args, **kwargs)

class SLTLinear90(SLTLinear):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, *args, **kwargs):
        super().__init__(in_features, out_features, bias, sparsity=0.9, *args, **kwargs)

class SLTLinearWNorm(nn.Module):
    def __init__(self, in_features: int, out_features:int, bias:bool=False, sparsity:float=0.5, *args, **kwargs):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = None
        
        # initalize weight parameter
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.score = nn.Parameter(torch.empty(out_features, in_features))
        self.norm = RMSNorm(in_features)

        # disable weight gradient
        self.weight.requires_grad = False
        
        # bias is always False
        self.register_buffer('sparsity', torch.Tensor([sparsity]))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Setting a=sqrt(5) in kaiming_uniform is the same as initializing with
        # uniform(-1/sqrt(in_features), 1/sqrt(in_features)). For details, see
        # https://github.com/pytorch/pytorch/issues/57109
        nn.init.kaiming_uniform_(self.score, a=math.sqrt(5))
        signed_kaiming_constant_(self.weight, a=math.sqrt(5))
        with torch.no_grad():
            self.weight.data = self.weight.data * (1 - self.sparsity[0])

    def forward(self, x: torch.Tensor):
        x = self.norm(x)
        # apply mask
        mask = GetSubnet.apply(self.score.abs(), self.sparsity, 1.0)
        weight = mask * self.weight
        return F.linear(x, weight, None)

class MSupLinearWNorm(nn.Module):
    def __init__(self, in_features: int, out_features:int, bias:bool=False, sparsity:float=0.5, *args, **kwargs):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = None
        
        # initalize weight parameter
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.score = nn.Parameter(torch.empty(out_features, in_features))
        self.norm = RMSNorm(in_features)

        # disable weight gradient
        self.weight.requires_grad = False
        
        # bias is always False
        self.register_buffer('sparsity', torch.Tensor([sparsity]))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Setting a=sqrt(5) in kaiming_uniform is the same as initializing with
        # uniform(-1/sqrt(in_features), 1/sqrt(in_features)). For details, see
        # https://github.com/pytorch/pytorch/issues/57109
        nn.init.kaiming_uniform_(self.score, a=math.sqrt(5))
        signed_kaiming_constant_(self.weight, a=math.sqrt(5))
        with torch.no_grad():
            self.weight.data = self.weight.data * 0.5

    def forward(self, x: torch.Tensor):
        x = self.norm(x)
        # apply mask
        mask = GetSubnetMSup.apply(self.score.abs(), self.sparsity, self.sparsity.numel())
        weight = mask * self.weight
        return F.linear(x, weight, None)

class MSupLinearWNorm50_3(MSupLinearWNorm):
    def __init__(self, in_features: int, out_features:int, bias:bool=False, *args, **kwargs):
        super().__init__(in_features, out_features, bias, sparsity=[0.5, 0.67, 0.83], *args, **kwargs)

class MSupLinearWNorm50_7(MSupLinearWNorm):
    def __init__(self, in_features: int, out_features:int, bias:bool=False, *args, **kwargs):
        super().__init__(in_features, out_features, bias, sparsity=[0.5000, 0.5714, 0.6429, 0.7143, 0.7857, 0.8571, 0.9286], *args, **kwargs)

class SLTLinearWNorm50(SLTLinearWNorm):
    def __init__(self, in_features: int, out_features:int, bias:bool=False, *args, **kwargs):
        super().__init__(in_features, out_features, bias, sparsity=0.5, *args, **kwargs)

class SLTLinearWNorm70(SLTLinearWNorm):
    def __init__(self, in_features: int, out_features:int, bias:bool=False, *args, **kwargs):
        super().__init__(in_features, out_features, bias, sparsity=0.7, *args, **kwargs)

class SLTLinearWNorm90(SLTLinearWNorm):
    def __init__(self, in_features: int, out_features:int, bias:bool=False, *args, **kwargs):
        super().__init__(in_features, out_features, bias, sparsity=0.9, *args, **kwargs)

class SLTLinearWNorm30(SLTLinearWNorm):
    def __init__(self, in_features: int, out_features:int, bias:bool=False, *args, **kwargs):
        super().__init__(in_features, out_features, bias, sparsity=0.3, *args, **kwargs)

def percentile(t: torch.Tensor, q: torch.Tensor):
    k = (1 + torch.floor(q * (t.numel() - 1))).to(torch.long)
    
    sorted_t = t.view(-1).sort().values
    values = sorted_t[k]
    return values

class GetSubnet(Function):
    @staticmethod
    def forward(ctx, score, sparsity, scaling=1.0):
        zeros = torch.zeros_like(score)
        ones = torch.ones_like(score)
        kthvalue = percentile(score, sparsity).item()

        ctx._scaling = scaling
        return torch.where(
                score < kthvalue, zeros.to(score.device), ones.to(score.device)
            )

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx._scaling, None, None

class GetSubnetMSup(Function):
    @staticmethod
    def forward(ctx, score, sparsity, scaling=1.0):
        zeros = torch.zeros_like(score)
        ones = torch.ones_like(score)
        kthvalue = percentile(score, sparsity).squeeze()

        ctx._scaling = scaling
        out = torch.zeros_like(score)
        for ith in range(torch.numel(kthvalue)):
            out = out + torch.where(
                score < kthvalue[ith], zeros.to(score.device), ones.to(score.device)
            )
        return out

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx._scaling, None, None

def signed_kaiming_constant_(
    tensor: torch.Tensor,
    a: float = 0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    generator: Optional[torch.Generator] = None,
):
    r"""Fill the input `Tensor` with values using a Kaiming uniform distribution.

    The method is described in `Delving deep into rectifiers: Surpassing
    human-level performance on ImageNet classification` - He, K. et al. (2015).
    The resulting tensor will have values sampled from
    :math:`\mathcal{U}(-\text{bound}, \text{bound})` where

    .. math::
        \text{bound} = \text{gain} \times \sqrt{\frac{3}{\text{fan\_mode}}}

    Also known as He initialization.

    Args:
        tensor: an n-dimensional `torch.Tensor`
        a: the negative slope of the rectifier used after this layer (only
            used with ``'leaky_relu'``)
        mode: either ``'fan_in'`` (default) or ``'fan_out'``. Choosing ``'fan_in'``
            preserves the magnitude of the variance of the weights in the
            forward pass. Choosing ``'fan_out'`` preserves the magnitudes in the
            backwards pass.
        nonlinearity: the non-linear function (`nn.functional` name),
            recommended to use only with ``'relu'`` or ``'leaky_relu'`` (default).
        generator: the torch Generator to sample from (default: None)

    Examples:
        >>> w = torch.empty(3, 5)
        >>> nn.init.kaiming_uniform_(w, mode='fan_in', nonlinearity='relu')
    """
    if 0 in tensor.shape:
        warnings.warn("Initializing zero-element tensors is a no-op")
        return tensor
    fan = _calculate_correct_fan(tensor, mode)
    gain = calculate_gain(nonlinearity, a)
    std = gain / math.sqrt(fan)
    with torch.no_grad():
        _tensor = (torch.rand(tensor.shape, generator=generator) - 0.5).sign() * std
        return tensor.copy_(_tensor)
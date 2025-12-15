import torch
import torch.nn as nn
import torch.nn.functional as F
from llmfoundry.models.layers.norm import RMSNorm

from .utils import weight_quant, weight_quant2, weight_quant3, minmax_quant, fixedth_quant, fixedth_quant_optimized
import math

class BitSLTLinear(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer('sign', self.weight.sign().detach())
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.abs()
        # STE
        w_quant = w + (weight_quant(w) - w).detach()
        return  F.linear(x, w_quant * self.sign, bias=self.bias)

class BitSLTLinearWNorm(nn.Linear):
    def __init__(self, in_features, out_features, *args, **kwargs):
        super().__init__(in_features, out_features, *args, **kwargs)
        self.register_buffer('sign', self.weight.sign().detach())
        self.norm = RMSNorm(in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)

        w = self.weight.abs()
        # STE
        w_quant = w + (weight_quant(w) - w).detach()
        return  F.linear(x, w_quant * self.sign, bias=self.bias)

try:
    import transformer_engine.pytorch as te
    class BitSLTLinearTE(te.Linear):
        slc = 1.0
        def __init__(self, *args, **kwargs) -> None:
            assert kwargs.get('parameters_split', None) is None, "BitNetTE does not support parameters_split"
            super().__init__(*args, **kwargs)

            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()
            
            self.register_buffer('sign', self._weight.sign().detach())
            
            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (weight_quant(weight, self.slc) - weight).detach()) * self.sign

    class BitSLTLinear2TE(BitSLTLinearTE):
        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (weight_quant2(weight, self.slc) - weight).detach()) * self.sign

    class BitSLTLinear3TE(BitSLTLinearTE):
        @property
        def weight(self):
            weight = self._weight.abs()
            return (weight + (weight_quant3(weight, self.slc) - weight).detach()) * self.sign

    class BitSLTLinear3S0_1TE(BitSLTLinear3TE):
        slc = 0.1
    class BitSLTLinear3S1_5TE(BitSLTLinear3TE):
        slc = 1.5
    class BitSLTLinear3S2TE(BitSLTLinear3TE):
        slc = 2.0
    class BitSLTLinear3S3TE(BitSLTLinear3TE):
        slc = 3.0
    class BitSLTLinear2S0_1TE(BitSLTLinear2TE):
        slc = 0.1
    class BitSLTLinear2S1_5TE(BitSLTLinear2TE):
        slc = 1.5
    class BitSLTLinear2S2TE(BitSLTLinear2TE):
        slc = 2.0
    class BitSLTLinear2S3TE(BitSLTLinear2TE):
        slc = 3.0
    class BitSLTLinearS0_1TE(BitSLTLinearTE):
        slc = 0.1
    class BitSLTLinearS1_5TE(BitSLTLinearTE):
        slc = 1.5
    class BitSLTLinearS2TE(BitSLTLinearTE):
        slc = 2.0
    class BitSLTLinearS3TE(BitSLTLinearTE):
        slc = 3.0

### Other baseline models for threshold computation
    class MinMaxSLTLinearTE(te.Linear):
        def __init__(self, in_features, out_features, *args, **kwargs):
            super().__init__(in_features, out_features, *args, **kwargs)
            
            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()
            
            self.register_buffer('sign', self._weight.sign().detach())
            
            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (minmax_quant(weight) - weight).detach()) * self.sign

    class FixedTHSLTLinearTE(te.Linear):
        def __init__(self, in_features, out_features, *args, **kwargs):
            super().__init__(in_features, out_features, *args, **kwargs)

            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()
            
            self.register_buffer('sign', self._weight.sign().detach())
            self.register_buffer('threshold', torch.tensor(0.01))

            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (fixedth_quant_optimized(weight, self.threshold) - weight).detach()) * self.sign

    class FixedTHSLTLinear0005TE(te.Linear):
        def __init__(self, in_features, out_features, *args, **kwargs):
            super().__init__(in_features, out_features, *args, **kwargs)

            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()
            
            self.register_buffer('sign', self._weight.sign().detach())
            self.register_buffer('threshold', torch.tensor(0.005))

            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (fixedth_quant(weight, self.threshold) - weight).detach()) * self.sign
        
    class FixedTHSLTLinear00025TE(te.Linear):
        def __init__(self, in_features, out_features, *args, **kwargs):
            super().__init__(in_features, out_features, *args, **kwargs)

            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()
            
            self.register_buffer('sign', self._weight.sign().detach())
            self.register_buffer('threshold', torch.tensor(0.0025))

            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (fixedth_quant(weight, self.threshold) - weight).detach()) * self.sign
    
    class FixedTHSLTLinear002TE(te.Linear):
        def __init__(self, in_features, out_features, *args, **kwargs):
            super().__init__(in_features, out_features, *args, **kwargs)

            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()
            
            self.register_buffer('sign', self._weight.sign().detach())
            self.register_buffer('threshold', torch.tensor(0.02))

            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (fixedth_quant(weight, self.threshold) - weight).detach()) * self.sign
    
    class FixedTHSLTLinear004TE(te.Linear):
        def __init__(self, in_features, out_features, *args, **kwargs):
            super().__init__(in_features, out_features, *args, **kwargs)

            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()
            
            self.register_buffer('sign', self._weight.sign().detach())
            self.register_buffer('threshold', torch.tensor(0.04))

            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (fixedth_quant(weight, self.threshold) - weight).detach()) * self.sign
    
    class FixedTHSLTLinear008TE(te.Linear):
        def __init__(self, in_features, out_features, *args, **kwargs):
            super().__init__(in_features, out_features, *args, **kwargs)

            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()
            
            self.register_buffer('sign', self._weight.sign().detach())
            self.register_buffer('threshold', torch.tensor(0.08))

            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (fixedth_quant(weight, self.threshold) - weight).detach()) * self.sign
    
    class FixedTHSLTLinear016TE(te.Linear):
        def __init__(self, in_features, out_features, *args, **kwargs):
            super().__init__(in_features, out_features, *args, **kwargs)

            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()
            
            self.register_buffer('sign', self._weight.sign().detach())
            self.register_buffer('threshold', torch.tensor(0.16))

            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (fixedth_quant(weight, self.threshold) - weight).detach()) * self.sign

### Lienar projection with RMSNorm
    class BitSLTLinearRMSNormTE(te.LayerNormLinear):
        slc = 1.0
        def __init__(self, *args, **kwargs) -> None:
            assert kwargs.get('normalization', None)  is None
            kwargs['normalization'] = 'RMSNorm'
            super().__init__(*args, **kwargs)
            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()

            self.register_buffer('sign', self._weight.sign().detach())

            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (weight_quant(weight, self.slc) - weight).detach()) * self.sign

    class BitSLTLinear2RMSNormTE(BitSLTLinearRMSNormTE):
        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (weight_quant2(weight, self.slc) - weight).detach()) * self.sign
    
    class BitSLTLinear3RMSNormTE(BitSLTLinearRMSNormTE):
        @property
        def weight(self):
            weight = self._weight.abs()
            return (weight + (weight_quant3(weight, self.slc) - weight).detach()) * self.sign

    class BitSLTLinear3S0_1RMSNormTE(BitSLTLinear3RMSNormTE):
        slc = 0.1
    class BitSLTLinear3S1_5RMSNormTE(BitSLTLinear3RMSNormTE):
        slc = 1.5
    class BitSLTLinear3S2RMSNormTE(BitSLTLinear3RMSNormTE):
        slc = 2.0
    class BitSLTLinear3S3RMSNormTE(BitSLTLinear3RMSNormTE):
        slc = 3.0
    class BitSLTLinear2S0_1RMSNormTE(BitSLTLinear2RMSNormTE):
        slc = 0.1
    class BitSLTLinear2S1_5RMSNormTE(BitSLTLinear2RMSNormTE):
        slc = 1.5
    class BitSLTLinear2S2RMSNormTE(BitSLTLinear2RMSNormTE):
        slc = 2.0
    class BitSLTLinear2S3RMSNormTE(BitSLTLinear2RMSNormTE):
        slc = 3.0
    class BitSLTLinearS0_1RMSNormTE(BitSLTLinearRMSNormTE):
        slc = 0.1
    class BitSLTLinearS1_5RMSNormTE(BitSLTLinearRMSNormTE):
        slc = 1.5
    class BitSLTLinearS2RMSNormTE(BitSLTLinearRMSNormTE):
        slc = 2.0
    class BitSLTLinearS3RMSNormTE(BitSLTLinearRMSNormTE):
        slc = 3.0

### Other baseline models for threshold computation
    class MinMaxSLTLinearRMSNormTE(te.LayerNormLinear):
        def __init__(self, *args, **kwargs) -> None:
            assert kwargs.get('normalization', None)  is None
            kwargs['normalization'] = 'RMSNorm'
            super().__init__(*args, **kwargs)
            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()

            self.register_buffer('sign', self._weight.sign().detach())

            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (minmax_quant(weight) - weight).detach()) * self.sign

    class FixedTHSLTLinearRMSNormTE(te.LayerNormLinear):
        def __init__(self, *args, **kwargs) -> None:
            assert kwargs.get('normalization', None)  is None
            kwargs['normalization'] = 'RMSNorm'
            super().__init__(*args, **kwargs)
            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()

            self.register_buffer('sign', self._weight.sign().detach())
            self.register_buffer('threshold', torch.tensor(0.01))

            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (fixedth_quant_optimized(weight, self.threshold) - weight).detach()) * self.sign

    class FixedTHSLTLinear0005RMSNormTE(te.LayerNormLinear):
        def __init__(self, *args, **kwargs) -> None:
            assert kwargs.get('normalization', None)  is None
            kwargs['normalization'] = 'RMSNorm'
            super().__init__(*args, **kwargs)
            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()

            self.register_buffer('sign', self._weight.sign().detach())
            self.register_buffer('threshold', torch.tensor(0.005))

            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (fixedth_quant(weight, self.threshold) - weight).detach()) * self.sign

    class FixedTHSLTLinear00025RMSNormTE(te.LayerNormLinear):
        def __init__(self, *args, **kwargs) -> None:
            assert kwargs.get('normalization', None)  is None
            kwargs['normalization'] = 'RMSNorm'
            super().__init__(*args, **kwargs)
            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()

            self.register_buffer('sign', self._weight.sign().detach())
            self.register_buffer('threshold', torch.tensor(0.0025))

            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (fixedth_quant(weight, self.threshold) - weight).detach()) * self.sign

    class FixedTHSLTLinear002RMSNormTE(te.LayerNormLinear):
        def __init__(self, *args, **kwargs) -> None:
            assert kwargs.get('normalization', None)  is None
            kwargs['normalization'] = 'RMSNorm'
            super().__init__(*args, **kwargs)
            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()

            self.register_buffer('sign', self._weight.sign().detach())
            self.register_buffer('threshold', torch.tensor(0.02))

            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (fixedth_quant(weight, self.threshold) - weight).detach()) * self.sign

    class FixedTHSLTLinear004RMSNormTE(te.LayerNormLinear):
        def __init__(self, *args, **kwargs) -> None:
            assert kwargs.get('normalization', None)  is None
            kwargs['normalization'] = 'RMSNorm'
            super().__init__(*args, **kwargs)
            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()

            self.register_buffer('sign', self._weight.sign().detach())
            self.register_buffer('threshold', torch.tensor(0.04))

            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (fixedth_quant(weight, self.threshold) - weight).detach()) * self.sign

    class FixedTHSLTLinear008RMSNormTE(te.LayerNormLinear):
        def __init__(self, *args, **kwargs) -> None:
            assert kwargs.get('normalization', None)  is None
            kwargs['normalization'] = 'RMSNorm'
            super().__init__(*args, **kwargs)
            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()

            self.register_buffer('sign', self._weight.sign().detach())
            self.register_buffer('threshold', torch.tensor(0.08))

            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (fixedth_quant(weight, self.threshold) - weight).detach()) * self.sign

    class FixedTHSLTLinear016RMSNormTE(te.LayerNormLinear):
        def __init__(self, *args, **kwargs) -> None:
            assert kwargs.get('normalization', None)  is None
            kwargs['normalization'] = 'RMSNorm'
            super().__init__(*args, **kwargs)
            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()

            self.register_buffer('sign', self._weight.sign().detach())
            self.register_buffer('threshold', torch.tensor(0.16))

            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            weight = self._weight.abs()
            return (weight + (fixedth_quant(weight, self.threshold) - weight).detach()) * self.sign

except:
    pass
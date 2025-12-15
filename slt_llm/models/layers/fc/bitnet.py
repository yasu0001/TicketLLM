import torch
import torch.nn as nn
import torch.nn.functional as F

from llmfoundry.models.layers.norm import RMSNorm

from .utils import weight_quant, weight_quant2 

class BitLinear(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight

        # Straight Through Estimaotr
        w_quant = w + (weight_quant(w) - w).detach()
        return F.linear(x, w_quant, bias=self.bias)

class BitLinearWNorm(nn.Linear):
    def __init__(self, in_features, out_features, *args, **kwargs) -> None:
        super().__init__(in_features, out_features, *args, **kwargs)
        self.norm = RMSNorm(in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)

        w = self.weight

        # Straight Through Estimaotr
        w_quant = w + (weight_quant(w) - w).detach()
        return F.linear(x, w_quant, bias=self.bias)

try:
    import transformer_engine.pytorch as te
    class BitLinearTE(te.Linear):
        def __init__(self, *args, **kwargs) -> None:
            assert kwargs.get('parameters_split', None) is None, "BitNetTE does not support parameters_split"
            super().__init__(*args, **kwargs)

            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()
            
            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            return self._weight + (weight_quant(self._weight) - self._weight).detach()

    class BitLinearRMSNormTE(te.LayerNormLinear):
        def __init__(self, *args, **kwargs) -> None:
            assert kwargs.get('normalization', None)  is None
            kwargs['normalization'] = 'RMSNorm'
            super().__init__(*args, **kwargs)
            self._weight = nn.Parameter(torch.empty_like(self._parameters['weight']))
            self._weight.data = self._parameters['weight'].data.clone()
            
            # remove original weight
            del self._parameters['weight']
            assert self._weight.requires_grad

        @property 
        def weight(self):
            return self._weight + (weight_quant(self._weight) - self._weight).detach()

except:
    pass

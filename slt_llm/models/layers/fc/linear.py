import torch
import torch.nn as nn
import torch.nn.functional as F
from llmfoundry.models.layers.norm import RMSNorm
import math

class ModifiedLinear(nn.Linear):
    def __init__(self, *args, **kwargs):
        super(ModifiedLinear, self).__init__(*args, **kwargs)
        self.register_buffer('split', torch.empty_like(self.weight))

    def special_init(self, init_fn_):
        pass
            # _dist = torch.empty_like(self.weight)
            # init_fn_(_dist)
            # std = _dist.std()
            # _split = torch.rand_like(self.weight).view(-1)

            # scale = 1.5 
            # std_1 = std * math.sqrt(2 / (1 + scale**2))
            # std_2 = std_1 * scale

            # _weightd = self.weight.data.view(-1)
            # _split = _split.view(-1)

            # _weightd[_split < 0.5] = torch.normal(0, std_1, _weightd[_split < 0.5].shape)
            # _weightd[_split >= 0.5] = torch.normal(0, std_2, _weightd[_split >= 0.5].shape)

            # # check whether self.linear has split
            # self.split = _split.view(self.weight.shape)

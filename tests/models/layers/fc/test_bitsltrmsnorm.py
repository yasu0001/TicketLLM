import torch
from slt_llm.models.layers.fc import BitSLTLinearRMSNormTE, BitSLTLinearWNorm
from torch.distributed.checkpoint.state_dict import get_model_state_dict, StateDictOptions
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
import torch.distributed as dist
import os

def test_bitsltlinearrmsnorm():
    
    input = torch.randn(100, 100).cuda()
    source = BitSLTLinearRMSNormTE(100, 100, bias=False).cuda()
    ref = BitSLTLinearWNorm(100, 100, bias=False).cuda()
    
    source._weight.data = ref.weight.data.clone()
    source.sign = ref.sign.clone()
    
    output = source(input)
    output_ref = ref(input)
    assert torch.allclose(output, output_ref, atol=1e-4)

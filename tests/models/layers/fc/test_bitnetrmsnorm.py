import torch
from slt_llm.models.layers.fc import BitLinearRMSNormTE, BitLinearWNorm
from torch.distributed.checkpoint.state_dict import get_model_state_dict, StateDictOptions
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
import torch.distributed as dist
import os

def test_bitlinearrmsnorm():
    
    input = torch.randn(100, 100).cuda()
    source = BitLinearRMSNormTE(100, 100, bias=False).cuda()
    ref = BitLinearWNorm(100, 100, bias=False).cuda()
    
    source._weight.data = ref.weight.data.clone()
    
    output = source(input)
    output_ref = ref(input)
    assert torch.allclose(output, output_ref, atol=1e-4)

    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group(backend='nccl', rank=0, world_size=1)

    print(source._extra_state)
import slt_llm
from omegaconf import OmegaConf as om
from llmfoundry.models.layers.layer_builders import build_attention_layer
from slt_llm.models.layers.fc import BitSLTLinearRMSNormTE, BitSLTLinear2RMSNormTE
import torch

def test_sltmultiheadattention():
    test_atten_conf_path = 'tests/models/layers/fc/test_sltmultiheadattention.yaml'
    with open(test_atten_conf_path, 'r') as f:
        test_atten_conf = om.load(f)
    
    d_model = 512
    n_heads = 8
    atten_type = test_atten_conf['attn_type'] 
    atten_config = {
        k: v for k, v in test_atten_conf.items() if k !='attn_type'
    }
    device = 'cpu'
    no_bias = True

    attention = build_attention_layer(
        name=atten_type,
        attn_kwargs={
            'd_model': d_model,
            'n_heads': n_heads,
            'fc_type': atten_config['qkv_fc_type'],
            'device': device,
            'bias': not no_bias,
            **atten_config
        }
    )

    assert isinstance(attention.q_proj, BitSLTLinearRMSNormTE)
    assert isinstance(attention.out_proj, BitSLTLinear2RMSNormTE)

    input = torch.randn(2, 4, d_model)
    output = attention(input)
    assert output.shape == (2, 4, d_model)
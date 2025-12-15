import torch
from slt_llm.models.layers.fc.bitslt import MinMaxSLTLinearRMSNormTE, MinMaxSLTLinearTE, FixedTHSLTLinearTE, FixedTHSLTLinearRMSNormTE

from transformer_engine.pytorch import Linear, LayerNormLinear
from omegaconf import OmegaConf as om
from llmfoundry.utils.registry_utils import construct_from_registry
from llmfoundry.layers_registry import fcs

def test_fixedth_method():
    
    # test initialize threshold
    model = FixedTHSLTLinearTE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.threshold == 0.01
    
    weight = model.weight
    assert weight.shape == (512, 512)
    assert weight.round(decimals=5).unique().numel() == 3
    assert torch.sum(weight.abs() > 0) == torch.sum(weight.sign() == model.sign)

    # test forward
    input = torch.randn(16, 512).to('cuda')
    output = model(input)
    assert output.shape == (16, 512)

    # test whether mask is correctly calculated

    score = model._weight.abs()
    threshold = 0.01
    ones = torch.ones_like(score)
    zeros = torch.zeros_like(score) 
    mask = torch.where(score < threshold, zeros, ones) * 0.02
    assert torch.allclose(mask, weight.abs()), f"{mask[0, :100], weight.abs()[0, :100]}"
    

def test_minmax_method():
    
    # test initialize threshold
    model = MinMaxSLTLinearTE(
        in_features=512, out_features=512, bias=False,
    )

    weight = model.weight
    assert weight.shape == (512, 512)
    assert weight.round(decimals=5).unique().numel() == 3
    assert torch.sum(weight.abs() > 0) == torch.sum(weight.sign() == model.sign)

    # test forward
    input = torch.randn(16, 512).to('cuda')
    output = model(input)
    assert output.shape == (16, 512)

    # test whether mask is correctly calculated

    _max = model._weight.abs().max()
    assert weight.abs().max() == _max

def test_load_from_cfg():
    with open('/artic/y-okoshi/research/slt-llm/scripts/train/yamls/models/scaling/fixedth/s1.0.yaml', 'r') as f:
        cfg = om.load(f)
    
    assert cfg.model.fc_type in fcs
    linear = construct_from_registry(
       cfg.model.fc_type, fcs, kwargs={
           'in_features': 100,
           'out_features': 100,
           'bias': False,
       } 
    )
    assert type(linear) is FixedTHSLTLinearRMSNormTE
    assert isinstance(linear, LayerNormLinear)

    assert cfg.model.attn_config.qkv_fc_type in fcs 
    linear = construct_from_registry(
       cfg.model.attn_config.qkv_fc_type, fcs, kwargs={
           'in_features': 100,
           'out_features': 100,
           'bias': False,
       } 
    )
    assert type(linear) is FixedTHSLTLinearTE
    assert isinstance(linear, Linear)
 
    assert cfg.model.attn_config.out_fc_type == cfg.model.fc_type
    assert cfg.model.ffn_config.fc_type  == cfg.model.fc_type

    with open('/artic/y-okoshi/research/slt-llm/scripts/train/yamls/models/scaling/minmax/s1.0.yaml', 'r') as f:
        cfg = om.load(f)
    
    assert cfg.model.fc_type in fcs
    linear = construct_from_registry(
       cfg.model.fc_type, fcs, kwargs={
           'in_features': 100,
           'out_features': 100,
           'bias': False,
       } 
    )
    assert type(linear) is MinMaxSLTLinearRMSNormTE
    assert isinstance(linear, LayerNormLinear)

    assert cfg.model.attn_config.qkv_fc_type in fcs 
    linear = construct_from_registry(
       cfg.model.attn_config.qkv_fc_type, fcs, kwargs={
           'in_features': 100,
           'out_features': 100,
           'bias': False,
       } 
    )
    assert type(linear) is MinMaxSLTLinearTE
    assert isinstance(linear, Linear)
 
    assert cfg.model.attn_config.out_fc_type == cfg.model.fc_type
    assert cfg.model.ffn_config.fc_type  == cfg.model.fc_type
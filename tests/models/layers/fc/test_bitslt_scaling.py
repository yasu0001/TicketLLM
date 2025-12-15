from slt_llm.models.layers.fc.bitslt import (
        BitSLTLinearTE,
        BitSLTLinearS0_1TE,
        BitSLTLinearS1_5TE,
        BitSLTLinearS2TE,
        BitSLTLinearS3TE,
        BitSLTLinearRMSNormTE ,
        BitSLTLinearS0_1RMSNormTE,
        BitSLTLinearS1_5RMSNormTE,
        BitSLTLinearS2RMSNormTE,
        BitSLTLinearS3RMSNormTE,
        
        BitSLTLinear2TE,
        BitSLTLinear2RMSNormTE,
        BitSLTLinear2S0_1TE,
        BitSLTLinear2S1_5TE,
        BitSLTLinear2S2TE,
        BitSLTLinear2S3TE,
        BitSLTLinear2S0_1RMSNormTE,
        BitSLTLinear2S1_5RMSNormTE,
        BitSLTLinear2S2RMSNormTE,
        BitSLTLinear2S3RMSNormTE,
        
        BitSLTLinear3TE,
        BitSLTLinear3RMSNormTE,
        BitSLTLinear3S0_1TE,
        BitSLTLinear3S1_5TE,
        BitSLTLinear3S2TE,
        BitSLTLinear3S3TE,
        BitSLTLinear3S0_1RMSNormTE,
        BitSLTLinear3S1_5RMSNormTE,
        BitSLTLinear3S2RMSNormTE,
        BitSLTLinear3S3RMSNormTE,
    )

from slt_llm.models.layers.fc.slt import SLTLinear

from slt_llm.models.layers.fc.utils import weight_quant, weight_quant2, weight_quant3

import torch

def test_modules_quant():
    # test BitSLTLinearTE
    model = BitSLTLinearTE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 1.0
    assert model.weight.shape == (512, 512)
    assert model.weight.round(decimals=5).unique().numel() == 3
    reference = weight_quant(model._weight.abs(), model.slc)
    assert torch.allclose(model.weight, reference * model.sign)

    model = BitSLTLinearRMSNormTE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 1.0
    assert model.weight.shape == (512, 512)
    assert model.weight.round(decimals=5).unique().numel() == 3
    reference = weight_quant(model._weight.abs(), model.slc)
    assert torch.allclose(model.weight, reference * model.sign)
    
    model = BitSLTLinearS1_5TE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 1.5
    
    model = BitSLTLinearS0_1TE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 0.1

    model = BitSLTLinearS2TE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 2.0
    
    model = BitSLTLinearS3TE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 3.0
   
    model = BitSLTLinearS0_1RMSNormTE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 0.1
    
    model = BitSLTLinearS1_5RMSNormTE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 1.5
    
    model = BitSLTLinearS2RMSNormTE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 2.0
    
    model = BitSLTLinearS3RMSNormTE(
        in_features=512, out_features=512
    )
    assert model.slc == 3.0

def test_modules_quant2():
    
    model = BitSLTLinear2TE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 1.0
    assert model.weight.round(decimals=5).unique().numel() == 7
    reference = weight_quant2(model._weight.abs(), model.slc)
    assert torch.allclose(model.weight, reference * model.sign)
    
    model = BitSLTLinear2RMSNormTE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 1.0
    assert model.weight.round(decimals=5).unique().numel() == 7
    reference = weight_quant2(model._weight.abs(), model.slc)
    assert torch.allclose(model.weight, reference * model.sign)
   
    model = BitSLTLinear2S0_1TE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 0.1
    assert isinstance(model, BitSLTLinear2TE)
    model = BitSLTLinear2S1_5TE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 1.5
    assert isinstance(model, BitSLTLinear2TE)
    model = BitSLTLinear2S2TE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 2.0
    assert isinstance(model, BitSLTLinear2TE)
    model = BitSLTLinear2S3TE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 3.0
    assert isinstance(model, BitSLTLinear2TE)
    model = BitSLTLinear2S0_1RMSNormTE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 0.1
    assert isinstance(model, BitSLTLinear2RMSNormTE)
    model = BitSLTLinear2S1_5RMSNormTE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 1.5
    assert isinstance(model, BitSLTLinear2RMSNormTE)
    model = BitSLTLinear2S2RMSNormTE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 2.0
    assert isinstance(model, BitSLTLinear2RMSNormTE)
    model = BitSLTLinear2S3RMSNormTE(
        in_features=512, out_features=512, bias=False,
    )
    assert model.slc == 3.0
    assert isinstance(model, BitSLTLinear2RMSNormTE)

def test_modules_quant3():
    model = BitSLTLinear3TE(
        in_features=1024, out_features=1024, bias=False,
    )
    assert model.slc == 1.0
    assert model.weight.round(decimals=16).unique().numel() <= 15
    reference = weight_quant3(model._weight.abs(), model.slc)
    assert torch.allclose(model.weight, reference * model.sign)
    
    model = BitSLTLinear3RMSNormTE(
        in_features=1024, out_features=1024, bias=False,
    )
    assert model.slc == 1.0
    assert model.weight.round(decimals=16).unique().numel() <= 15
    reference = weight_quant3(model._weight.abs(), model.slc)
    assert torch.allclose(model.weight, reference * model.sign)

    model = BitSLTLinear3S0_1TE(
        in_features=1024, out_features=1024, bias=False,
    )
    assert model.slc == 0.1
    assert isinstance(model, BitSLTLinear3TE)
    model = BitSLTLinear3S1_5TE(
        in_features=1024, out_features=1024, bias=False,
    )
    assert model.slc == 1.5
    assert isinstance(model, BitSLTLinear3TE)
    model = BitSLTLinear3S2TE(
        in_features=1024, out_features=1024, bias=False,
    )
    assert model.slc == 2.0
    assert isinstance(model, BitSLTLinear3TE)
    model = BitSLTLinear3S3TE(
        in_features=1024, out_features=1024, bias=False,
    )
    assert model.slc == 3.0
    assert isinstance(model, BitSLTLinear3TE)
    model = BitSLTLinear3S0_1RMSNormTE(
        in_features=1024, out_features=1024, bias=False,
    )
    assert model.slc == 0.1
    assert isinstance(model, BitSLTLinear3RMSNormTE)
    model = BitSLTLinear3S1_5RMSNormTE(
        in_features=1024, out_features=1024, bias=False,
    )
    assert model.slc == 1.5
    assert isinstance(model, BitSLTLinear3RMSNormTE)
    model = BitSLTLinear3S2RMSNormTE(
        in_features=1024, out_features=1024, bias=False,
    )
    assert model.slc == 2.0
    assert isinstance(model, BitSLTLinear3RMSNormTE)
    model = BitSLTLinear3S3RMSNormTE(
        in_features=1024, out_features=1024, bias=False,
    )
    assert model.slc == 3.0
    assert isinstance(model, BitSLTLinear3RMSNormTE)    

def test_models_slt():
    module = SLTLinear(in_features=512, out_features=512, bias=False)
    
    assert not module.weight.requires_grad 
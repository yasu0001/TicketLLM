import pytest
import torch

from slt_llm.models.layers.fc.bitslt import BitSLTLinear, BitSLTLinear2LSQRMSNormTE, BitSLTLinear2ScaleRMSNormTE, BitSLTLinear2RMSNormTE, BitSLTLinear2Scale2RMSNormTE, BitSLTLinear2Uniform4RMSNormTE, FTSLTLinearRMSNormTE30, FTSLTLinearRMSNormTE50, FTSLTLinearRMSNormTE70
from slt_llm.models.layers.fc.utils import weight_quant, weight_quant3scale, weight_quant2scale2

# def test_bitsltlinear():

#     # define identity matrix
#     input = torch.eye(100, 100)

#     linear = BitSLTLinear(100, 100, bias=False)

#     output = linear(input)

#     assert output.shape == (100, 100)
#     assert torch.allclose(output, (weight_quant(linear.weight.abs()) * linear.sign).T)

# def testbitsltlinearte():
#     module = BitSLTLinear2LSQRMSNormTE(100, 100, bias=False).to('cuda:0')
#     weight = module.weight
#     print(weight[:10, :10])
#     print(module.scale) 
#     print(torch.sum(weight == 0)/weight.numel())
#     assert weight.shape == (100, 100)
#     assert torch.unique(weight).numel() == 7
    
# def testbitsltscalelinearte():
#     module = BitSLTLinear2ScaleRMSNormTE(100, 100, bias=False).to('cuda:0')
#     weight = module.weight
#     print(torch.sum(weight == 0) / weight.numel()) 
#     assert torch.unique(weight).numel() == 1
    
# def testbitslt3():
#     module = BitSLTLinear2Scale2RMSNormTE(100, 100, bias=False).to('cuda:0')
#     wq = module.weight
#     print(torch.sum(wq == 0) / wq.numel())
#     assert wq.shape == (100, 1)
    
def testuniform():
    model = BitSLTLinear2Uniform4RMSNormTE(100, 100, bias=False).to('cuda:0')
    assert model.sign.size() == model.weight.size()
    assert model.sign.unique().numel() == 8, f"{model.sign.unique()}"
    
def test_ftslt():
    s30 = FTSLTLinearRMSNormTE30(100, 100, bias=False).to('cuda:0')
    numel = int(0.7 * 100 * 100)
    assert torch.sum(s30.weight == 0) == numel
    
    s50 = FTSLTLinearRMSNormTE50(100, 100, bias=False).to('cuda:0')
    numel = int(0.5 * 100 * 100)
    assert torch.sum(s50.weight == 0) == numel, f"{torch.sum(s50.weight == 0)}, {numel}"
    
    s70 = FTSLTLinearRMSNormTE70(100, 100, bias=False).to('cuda:0')
    numel = int(0.3 * 100 * 100)
    assert torch.sum(s70.weight == 0) == numel

    
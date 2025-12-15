import torch
import transformer_engine.pytorch as te
from slt_llm.models.layers.fc import BitLinear, BitLinearTE
from slt_llm.models.layers.fc.utils import weight_quant

def test_bitlinear():
    # define identity matrix
    input = torch.eye(100, 100)

    linear = BitLinear(100, 100, bias=False)
    
    output = linear(input)
    
    assert output.shape == (100, 100)
    assert torch.allclose(output, weight_quant(linear.weight).T)

def test_bitnette():
    linear_te = BitLinearTE(100, 100, bias=False).cuda()
    linear = BitLinear(100, 100, bias=False).cuda()
    
    linear_te._weight.data = linear.weight.data.clone()
    
    input = torch.randn(100, 100).cuda()
    
    output = linear_te(input)
    output_ref = linear(input)
    
    assert torch.allclose(output, output_ref, atol=1e-4)
    
    # test parameters
    param_keys = set(linear_te.state_dict().keys())
    assert 'weight' not in param_keys
    assert '_weight' in param_keys
    
    # test backward
    output.sum().backward()
    output_ref.sum().backward()
    
    assert torch.allclose(linear_te._weight.grad, linear.weight.grad, atol=1e-4)

def test_linerte():
    linear = te.Linear(100, 100, bias=False)
    assert linear.weight.shape == (100, 100)
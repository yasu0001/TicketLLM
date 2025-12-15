import torch
from slt_llm.models.layers.fc.utils import weight_quant, weight_quant2

def test_weight_quant():
    # test quantization of weights
    w = torch.randn([100, 100])
    w = weight_quant(w)

    # check whether values are ternary
    assert w.shape == (100, 100)
    assert torch.unique(w).numel() == 3
   
    # test quantization of absolute weights 
    w = torch.rand([100, 100])
    w = weight_quant(w)
    print(torch.sum(w == 0)/w.numel())
    
    assert w.shape == (100, 100)
    assert torch.unique(w).numel() == 2

def test_weight_quant2():
    w = torch.randn([100, 100])
    w = weight_quant2(w) 
    
    assert w.shape == (100, 100) 
    assert torch.unique(w).numel()  == 7

    w = torch.randn([100, 100]).abs()
    w = weight_quant2(w)
    print(torch.sum(w == 0) / w.numel())
    assert w.shape == (100, 100)
    assert torch.unique(w).numel() == 4
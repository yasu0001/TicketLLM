from slt_llm.models.layers.fc.utils import weight_quant2_oc, weight_quant2_ic, asymmetric_quant, asymmetric_quant_bitnet, asymmetric_quant_average, asymmetric_quant_average2, odds_quant
import torch
from slt_llm.models.layers.fc.bitslt import BitSLTLinear2ICQRMSNormTE, BitSLTLinear2OCQRMSNormTE, AsymmetricLinear2WScaleRMSNormTE, AsymmetricLinear2BaseTE, AsymmetricLinear2BaseRMSNormTE
from llmfoundry.utils.builders import build_dataloader
from llmfoundry.models.mpt.modeling_mpt import ComposerMPTCausalLM

# def test_icq():
#     w = torch.randn(200, 100)

#     ## quantize with the diferent scales for each input channel
#     w_q = weight_quant2_ic(w)
#     assert torch.unique(w_q.round_(decimals=5)).numel() >= 8
#     for i in range(100):
#         _w = w_q[:, i]
#         assert torch.unique(_w.round_(decimals=5)).numel() < 8

# def test_ocq():
#     w = torch.randn(200, 100)

#     ## quantize with the diferent scales for each input channel
#     w_q = weight_quant2_oc(w)
#     assert torch.unique(w_q.round_(decimals=5)).numel() >= 8
#     for i in range(200):
#         _w = w_q[i, :]
#         assert torch.unique(_w.round_(decimals=5)).numel() < 8

# def test_linear_icq():
#     model = BitSLTLinear2ICQRMSNormTE(100, 200).to('cuda:0')
#     weight = model.weight
    
#     _weightorig = weight_quant2_ic(model._weight.abs()) * model.sign
    
#     assert torch.allclose(weight, _weightorig, atol=1e-3)
    
#     input = torch.randn(10, 100).to('cuda:0')
#     output = model(input)
#     assert output.shape == (10, 200)

# def test_linear_ocq():
#     model = BitSLTLinear2OCQRMSNormTE(100, 200).to('cuda:0')
#     weight = model.weight
    
#     _weightorig = weight_quant2_oc(model._weight.abs()) * model.sign
    
#     assert torch.allclose(weight, _weightorig, atol=1e-3)
    
#     input = torch.randn(10, 100).to('cuda:0')
#     output = model(input)
#     assert output.shape == (10, 200)

# def test_asymmetric_quant():
#     w = torch.randn(200, 100).to('cuda:0')
#     quant = asymmetric_quant(w)
#     avg = w.abs().mean().clamp_(min=1e-5).item()
    
#     values = torch.tensor([-1, 0, 2, 3]) * avg
#     values = values.to('cuda:0')
    
#     assert torch.allclose(torch.unique(quant), values, atol=1e-3), f"{torch.unique(quant)} != {values}"

# def test_asymmetric_quant_bitnet():
#     w = torch.randn(200, 100).to('cuda:0')
#     quant = asymmetric_quant_bitnet(w)
#     avg = w.abs().mean().clamp_(min=1e-5).item()
    
#     values = torch.tensor([-2, -1, 0, 1]) * avg
#     values = values.to('cuda:0')
    
#     assert torch.allclose(torch.unique(quant), values, atol=1e-3), f"{torch.unique(quant)} != {values}"

# def test_asymmetric_quant_average():
#     w = torch.randn(200, 100).to('cuda:0')
#     quant = asymmetric_quant_average(w)
#     avg = w.abs().mean().clamp_(min=1e-5).item()
    
#     values = torch.tensor([-2, -1, 0, 1.5]) * avg
#     values = values.to('cuda:0')
    
#     assert torch.allclose(torch.unique(quant), values, atol=1e-3), f"{torch.unique(quant)} != {values}"
    
# def test_asymmetric_quant_average2():
#     w = torch.randn(200, 100).to('cuda:0')
#     quant = asymmetric_quant_average2(w)
#     avg = w.abs().mean().clamp_(min=1e-5).item()

#     values = torch.tensor([-3, -1, 0, 2]) * avg
#     values = values.to('cuda:0')
#     assert torch.allclose(torch.unique(quant), values, atol=1e-3), f"{torch.unique(quant)}, {torch.unique(quant).shape}, {values}"

# def test_AsymmetricLinear2WScaleRMSNormTE():
#     model = AsymmetricLinear2WScaleRMSNormTE(100, 200).to('cuda:0')

#     sign_ref = torch.tensor([-1.5, -1, 1, 1.5]).to('cuda:0')
#     assert torch.unique(model.sign).numel() == sign_ref.numel(), f"{torch.unique(model.sign)} != {sign_ref}"
#     assert torch.allclose(torch.unique(model.sign), sign_ref, atol=1e-3), f"{torch.unique(model.sign)} != {sign_ref}"
    
#     quant = model.weight
#     mean = (model._weight / model.sign).abs().mean().clamp_(min=1e-5).item()
#     quant_ref = torch.tensor([-3, -2, -1.5, -1, 0, 1, 1.5, 2, 3]).to('cuda:0') * mean
#     assert torch.unique(quant.round(decimals=5)).numel() == quant_ref.numel(), f"{torch.unique(quant)} != {quant_ref}"
#     assert torch.allclose(torch.unique(quant), quant_ref, atol=1e-3), f"{torch.unique(quant)} != {quant_ref}"
    
def test_odds_quant():
    w = torch.randn(200, 200).to('cuda:0')
    mean = w.abs().mean().clamp_(min=1e-5).item()
    quant_ref = torch.tensor([-1.5, -0.5, 0.5, 1.5]).to('cuda:0') * mean
    quant = odds_quant(w)
    
    assert torch.unique(quant.round(decimals=5)).numel() == quant_ref.numel(), f"{torch.unique(quant)} != {quant_ref}"

from functools import partial
def test_asymmetric_linear2basete():
    model = AsymmetricLinear2BaseTE(100, 100).to('cuda:0')
    
    weight = model._weight.clone()
    
    model.special_init(partial(torch.nn.init.normal_, std=0.02))
    
    assert not torch.allclose(weight, model._weight, atol=1e-3)
    assert abs(model._weight.std().item() - 0.02) < 0.01
    
    model = AsymmetricLinear2BaseRMSNormTE(100, 100).to('cuda:0')
    model.special_init(partial(torch.nn.init.normal_, std=0.02))
    assert abs(model._weight.std().item() - 0.02) < 0.01
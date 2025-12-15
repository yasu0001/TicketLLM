import torch

# quent tensor into ternary tensor
def weight_quant(w: torch.Tensor, slc=1.0) -> torch.Tensor:
    scale = 1 / (slc * w.abs().mean().clamp_(min=1e-5))
    u = (w * scale).round().clamp_(-1, 1) / scale
    return u

def weight_quant2(w: torch.Tensor, slc=1.0) -> torch.Tensor:
    scale = 1 / (slc * w.abs().mean().clamp_(min=1e-5))
    u = (w * scale).round().clamp_(-3, 3) / scale
    return u

def weight_quant3(w: torch.Tensor, slc=1.0) -> torch.Tensor:
    scale = 1 / (slc * w.abs().mean().clamp_(min=1e-5))
    u = (w * scale).round().clamp_(-7, 7) / scale
    return u

def minmax_quant(w: torch.Tensor) -> torch.Tensor:
    scale = 1 / w.abs().max().clamp_(min=1e-5)
    u = (w * scale).round().clamp_(-1, 1) / scale
    return u

def fixedth_quant(w: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    scale = 1 / (threshold * 2)
    u = (w * scale).round().clamp_(-1, 1) / scale
    return u

def fixedth_quant_optimized(w: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    mask = (w.abs() > threshold).to(w.dtype)
    u = mask * w.sign() * threshold
    return u

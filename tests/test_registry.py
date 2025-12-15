from llmfoundry.registry import optimizers, schedulers
from llmfoundry.layers_registry import fcs
import slt_llm

def test_fc_registries_exist():
    assert fcs.find('torch')['module'] is not None
    assert fcs.find('bitsltlinear')['module'] is not None
    assert fcs.find('bitlinear')['module'] is not None

def test_optim_registers_exist():
    assert optimizers.find('adamw') is not None

def test_schedulers_exist():
    assert schedulers.find('twostagelinear_with_warmup') is not None

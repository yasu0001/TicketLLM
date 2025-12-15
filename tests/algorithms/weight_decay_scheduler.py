from typing import List

import pytest
from unittest.mock import Mock

import torch
import torch.nn as nn

from composer.core import State, Time, TimeUnit, Engine
from composer.core.event import Event
from composer.devices  import DeviceCPU, DeviceGPU
from composer.loggers import Logger
from composer.utils import ensure_tuple

from slt_llm.algorithms import WeightDecayScheduler
from slt_llm.algorithms.weight_decay_scheduler import apply_weight_decay_scheduler

_MAX_DURATION = '110ba'
_STEPS_PER_EPOCH = 110


@pytest.fixture
def dummy_state(request: pytest.FixtureRequest):
    model = nn.Linear(5, 5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=0.1)
    device = None
    for item in request.session.items:
        device = DeviceCPU(
        ) if item.get_closest_marker('gpu') is None else DeviceGPU()
        break
    assert device != None
    
    state = State(
        model=model,
        run_name='dummy_run_name',
        device=device,
        precision='fp32',
        optimizers=optimizer,
        rank_zero_seed=17,
        max_duration=_MAX_DURATION,
    )

    state.set_dataloader([None]*_STEPS_PER_EPOCH, 'train')

    return state

def test_apply_weight_decay_scheduler(
):
    model = nn.Linear(5, 5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=0.1)
    
    for group in optimizer.param_groups:
        if 'weight_decay' in group:
            assert group['weight_decay'] == 0.1
    
    apply_weight_decay_scheduler(optimizer)
    
    for group in optimizer.param_groups:
        if 'weight_decay' in group:
            assert group['weight_decay'] == 0.0

def test_weight_decay_scheduler(dummy_state: State):
    state = dummy_state
    state.algorithms = [WeightDecayScheduler(max_wd_iter=50)]
    
    logger = Mock()
    engine = Engine(state, logger)
    
    parsed_time = Time.from_timestring('10ba')
    state.timestamp = state.timestamp.copy(
        batch=parsed_time,
        epoch=Time(
           int(parsed_time) // int(state.dataloader_len),
           TimeUnit.EPOCH,
        )
    )
    
    engine.run_event(Event.AFTER_TRAIN_BATCH)    
    
    optimizers = ensure_tuple(state.optimizers)
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            if 'weight_decay' in group:
                assert group['weight_decay'] == 0.1

    parsed_time = Time.from_timestring('50ba')
    state.timestamp = state.timestamp.copy(
        batch=parsed_time,
        epoch=Time(
           int(parsed_time) // int(state.dataloader_len),
           TimeUnit.EPOCH,
        )
    )

    engine.run_event(Event.AFTER_TRAIN_BATCH)    
    
    optimizers = ensure_tuple(state.optimizers)
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            if 'weight_decay' in group:
                assert group['weight_decay'] == 0.0

from typing import List

import pytest
import torch
from composer.core import State, Time, TimeUnit
from composer.devices import DeviceCPU, DeviceGPU
from composer.optim.scheduler import ComposerScheduler

from slt_llm.optim.scheduler import TwoStageLinearWithWarmupScheduler

_MAX_DURATION = '110ba'
_STEPS_PER_EPOCH = 110


@pytest.fixture
def dummy_schedulers_state(request: pytest.FixtureRequest):
    device = None
    for item in request.session.items:
        device = DeviceCPU(
        ) if item.get_closest_marker('gpu') is None else DeviceGPU()
        break
    assert device != None
    state = State(
        model=torch.nn.Linear(5, 5),
        run_name='run_name',
        device=device,
        rank_zero_seed=17,
        max_duration=_MAX_DURATION,
    )
    state.set_dataloader([None] * _STEPS_PER_EPOCH, 'train')
    return state


@pytest.mark.parametrize(
    'scheduler,ssr,test_times,expected_lrs',
    [
        pytest.param(
            TwoStageLinearWithWarmupScheduler(
                t_warmup='10ba',
                t_stage='50ba',
                alpha_i=1.0,
                scale_m=0.5,
                alpha_f=0.0,
            ),
            1.0,
            ['0ba', '5ba', '10ba', '30ba', '50ba', '90ba', '110ba'],
            [0.0,   0.5,   1.0,    0.8,    0.6,     0.1,    0.0],
        ),
    ],
)
def test_scheduler_init(
    scheduler: ComposerScheduler,
    ssr: float,
    test_times: List[str],
    expected_lrs: List[float],
    dummy_schedulers_state: State,
):

    state = dummy_schedulers_state
    assert state.dataloader_len is not None
    assert state.max_duration is not None
    state.max_duration = Time(
        value=int(state.max_duration.value * ssr),
        unit=state.max_duration.unit,
    )
    for test_time, expected_lr in zip(test_times, expected_lrs):
        parsed_time = Time.from_timestring(test_time)
        assert parsed_time.unit in [TimeUnit.EPOCH, TimeUnit.BATCH]
        state.timestamp = state.timestamp.copy(
            batch=parsed_time,
            epoch=Time(
                int(parsed_time) // int(state.dataloader_len),
                TimeUnit.EPOCH,
            ),
        )
        lr = scheduler(state, ssr)
        assert lr == pytest.approx(expected_lr, abs=1e-3)

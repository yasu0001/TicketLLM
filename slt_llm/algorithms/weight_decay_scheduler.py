import logging
from typing import Optional, Union, Sequence

from composer.core import Algorithm, Event, State
from composer.loggers import Logger

from torch.optim import Optimizer
from composer.utils import ensure_tuple

log = logging.getLogger(__name__)

def apply_weight_decay_scheduler(
    optimizers: Optional[Union[Optimizer, Sequence[Optimizer]]]
    ):
    for optimizer in ensure_tuple(optimizers):
        for group in optimizer.param_groups:
            if 'weight_decay' in group:
                group['weight_decay'] = 0.0

class WeightDecayScheduler(Algorithm):
    # disable weight decay after max_wd_iter
    def __init__(self, max_wd_iter: int):
        self.max_wd_iter = max_wd_iter

    def match(self, event: Event, state: State) -> bool:
        return event == Event.AFTER_TRAIN_BATCH

    def apply(self, event: Event, state: State, logger: Logger) -> int | None:
        if state.timestamp.batch == self.max_wd_iter:
            apply_weight_decay_scheduler(
                state.optimizers,
            )
            log.info(f"Disabled weight decay after {self.max_wd_iter} iterations.")
            log.info(f"weight decay is updated to {ensure_tuple(state.optimizers)[0].param_groups[0]['weight_decay']}")

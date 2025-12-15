from llmfoundry.registry import algorithms
from .weight_decay_scheduler import WeightDecayScheduler

algorithms.register('weight_decay_scheduler', func=WeightDecayScheduler)

__all__ = ['WeightDecayScheduler']
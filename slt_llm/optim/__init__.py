from torch.optim import AdamW

from llmfoundry.registry import optimizers, schedulers

from .scheduler import TwoStageLinearWithWarmupScheduler

optimizers.register('adamw', func=AdamW)

schedulers.register('twostagelinear_with_warmup', func=TwoStageLinearWithWarmupScheduler)

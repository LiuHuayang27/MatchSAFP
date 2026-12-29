"""Learning rate schedulers."""
# Authors: Zilin Song


import math
import typing
from functools import partial


# Learning rate schedules. .........................................................................
def LinearWarmupCosineDecayLRSchedule(n_steps:      int, 
                                      warmup_steps: int, 
                                      warmup_lr: float, 
                                      ending_lr: float, 
                                      ) -> typing.Callable[[int], float]:
  """Learning rate schedule with linear warmup (up to `warmup_lr`) and cosine decay.
    
      Args: 
        n_epochs      (int):   The total number of training epochs.
        warmup_epochs (int):   The total number of warming up epochs.
        warmup_lr     (float): The max learning rate by the end of the warmup.
        ending_lr     (float): The ending learning rate.
  """
  def _linear_warmup_cosine_decay( i_step:       int, # i_epoch=0
                                  _n_steps:      int,
                                  _warmup_steps: int, 
                                  _warmup_lr: float, 
                                  _ending_lr: float, 
                                  ) -> float:
    _t_ratio, _t_warmup = float((i_step+1) / _n_steps), float(_warmup_steps / _n_steps)
    if _t_ratio <= _t_warmup:
      return _t_ratio / _t_warmup * _warmup_lr
    _cos_progress = math.cos(math.pi * (_t_ratio-_t_warmup) / (1.-_t_warmup)) # [-1., 1.]
    return (_warmup_lr-_ending_lr)*.5*(1.+_cos_progress) + _ending_lr
  assert warmup_steps < n_steps, 'Illegal `warmup_epochs` >= `n_epochs`.'
  return partial(_linear_warmup_cosine_decay,
                 _n_steps     =n_steps, 
                 _warmup_steps=warmup_steps, 
                 _warmup_lr   =warmup_lr, 
                 _ending_lr   =ending_lr, )


def CosineDecayLRSchedule(n_steps: int, init_lr: float) -> typing.Callable[[int], float]:
  """Learning rate schedule with cosine decay.
  
    Args:
      n_steps (int): The total number of training steps.
      init_lr (float): The initial learning rate.
  """
  def _cosine_decay( i_step:  int, 
                    _n_steps: int, 
                    _init_lr: float, 
                    ) -> float:
    assert i_step<=_n_steps, f"Check the training steps and the LR schedule: {i_step}/{n_steps}."
    return _init_lr*math.cos(7.*math.pi*i_step / 16./_n_steps)
  return partial(_cosine_decay, _n_steps=n_steps, _init_lr=init_lr)


LR_SCHEDULE = {'LinearWarmupCosineDecay': LinearWarmupCosineDecayLRSchedule, 
                           'CosineDecay':             CosineDecayLRSchedule, }
"""Peplearn models.

NOTE (Z.S., 2024/02/07)
  Variable annotations:
    `x`: the input tokens.
    `m`: the padding mask, 1-AAs, 0-PADs.
    `h`: the   principle hidden state.
    `g`: the alternative hidden state.
    `r`: the relative positional embedding.
    `a`: the absolute positional embedding.
"""
# Authors: Zilin Song.


import torch


# Tokenization functions. ..........................................................................
def create_padding_mask(x: torch.LongTensor, token_pad: int) -> torch.LongTensor:
  """Create the padding mask [B, L], 1-AAs, 0-PADs, from the input tokens [B, L]."""
  return (x!=token_pad).long()


def prepend_cls_token(x: torch.LongTensor, token_cls: int) -> torch.LongTensor:
  """Prepend the `token_cls` token to the input tokens [B, L], returns the [B, L+1] input tokens."""
  return torch.cat((token_cls*torch.ones((x.size(0), 1), device=x.device), x), dim=1).long()


# Default configs. .................................................................................
# gen configs.
DEFAULT_HIDDEN_DIM: int = 32
DEFAULT_HIDDEN_ACT: str = 'relu'
DEFAULT_DO_RATE: float = .2
DEFAULT_RN_EPS:  float = 1e-6
# mha configs.
DEFAULT_MHA_NUM_LAYERS:     int = 1
DEFAULT_MHA_NUM_HEADS:      int = 8
DEFAULT_MHA_FFN_HIDDEN_DIM: int = 256


from peplearn.net._config import NetCfg

from peplearn.net import loss
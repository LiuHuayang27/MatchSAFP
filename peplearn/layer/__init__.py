"""Layers.

NOTE (Z.S., 2024/02/01)
  Shape annotations (Note that `K = K_supp + K_query = B / N`):
    `B`: no. samples per batch.
    `L`: no. words per sample.
    `H`: no. attention heads.
    `F`: no. feature dim per head.
    `N`: `N`-way,  number of classes in a batched support+query set.
    `K`: `K`-shot, number of samples in a batched support+query set for each class.
    `K_supp`:  number of samples in a batched support set for each `N` class.
    `K_query`: number of samples in a batched   query set for each `N` class.
  Variable annotations:
    `x`: the input tokens.
    `m`: the padding mask, 1-AAs, 0-PADs.
    `h`: the   principle hidden state.
    `g`: the alternative hidden state.
    `r`: the relative positional embedding.
    `a`: the absolute positional embedding.
"""
# Authors: Zilin Song.


import typing

import torch


ACT2FN: dict[str, typing.Type[torch.nn.Module]] = {
  'gelu':    torch.nn.GELU, 
  'relu':    torch.nn.ReLU, 
  'tanh':    torch.nn.Tanh, 
  'sigmoid': torch.nn.Sigmoid, 
  'linear':  lambda: lambda _: _, }
"""Activation functions."""


from peplearn.layer import norm, attn, tina, emb
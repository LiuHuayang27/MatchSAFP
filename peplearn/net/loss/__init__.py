"""Loss/head modules."""
# Authors: Zilin Song.


import torch

import peplearn.layer as _l


class Neck(torch.nn.Module):
  """The neck projection layer."""

  def __init__(self, hidden_dim: int, hidden_act: str, rn_eps: float):
    """Create a neck projection layer.
    
      Args:
        hidden_dim (int):   The hidden dim, F.
        hidden_act (str):   The hidden activation.
        rn_eps     (float): The  eps to the RMSNorm layer.
    """
    torch.nn.Module.__init__(self)
    # layers.
    self.proj = torch.nn.Linear(in_features=hidden_dim, out_features=hidden_dim)
    self.act  = _l.ACT2FN[hidden_act]()
    self.rn   = _l.norm.RMSNorm(normalized_shape=hidden_dim, eps=rn_eps)

  def forward(self, h: torch.Tensor, m: torch.LongTensor) -> torch.Tensor:
    """The forward pass.
    
      Args:
        h (torch.Tensor):     The hidden state [B(, L), F].
        m (torch.LongTensor): The padding mask [B(, L)].

      Returns:
        h (torch.Tensor): The hidden state [B(, L), F].
    """
    h = self.proj(h)
    h = self.act (h)
    h = _l.norm.PadRMSNorm(h=h, m=m, rn=self.rn)
    return h

from peplearn.net.loss import utils, arm, tbc
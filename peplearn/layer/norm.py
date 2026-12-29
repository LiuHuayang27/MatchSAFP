"""Normalizations.

NOTE (Z.S., 2024/02/01)
  The RMSNorm reference:
  ```latex
  @InProceedings{zhang2019rmsnorm,
    title={Root Mean Square Layer Normalization},
    author={Zhang, Biao and Sennrich, Rico},
    booktitle = {Advances in Neural Information Processing Systems},
    year={2019}, }
  ```
"""


import torch


# Normalization layers. ............................................................................
class RMSNorm(torch.nn.Module):
  """The root mean square normalization layer."""

  def __init__(self, normalized_shape: int, eps: float):
    """Create a root mean square normalization layer.
    
      Args:
        normalized_shape (int):   The hidden dim.
        eps              (float): A value added to the denominator for numerical stability
    """
    torch.nn.Module.__init__(self)
    self.dim = int(normalized_shape)
    self.eps = float(eps)

    self.weight = torch.nn.Parameter(torch.ones(self.dim))
    self.register_parameter('weight', self.weight)
  
  def forward(self, h: torch.Tensor) -> torch.Tensor:
    """The forward pass."""
    h_normed = h * torch.rsqrt(torch.mean(h.pow(2), dim=-1, keepdim=True) + self.eps)
    return self.weight * h_normed
    

# Padding operations. ..............................................................................
def PadRMSNorm(h: torch.Tensor, m: torch.LongTensor, rn: RMSNorm) -> torch.Tensor:
  """Compute the RMS normalization with the padding tokens masked.
  
    Args:
      h  (torch.Tensor):     The hidden state, [B(, L), F].
      m  (torch.LongTensor): The padding mask, [B(, L)].
      rn (torch.nn.Module):  The RMSNorm implementation.

    Returns:
      h (torch.Tensor): [B(, L), F].
  """
  # [B(, L), F]*[B(, L), 1] -> [B(, L), F]
  return rn(h) * m.unsqueeze(-1)
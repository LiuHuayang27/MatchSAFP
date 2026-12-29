"""Noise augmentation."""
# Authors: Zilin Song


import torch


class FixedTinaEmbedding(torch.nn.Module):

  def __init__(self, embedding: torch.nn.Embedding, emb_scale: float, rng: torch.Generator):
    torch.nn.Module.__init__(self)
    # Freeze `embedding` parameters.
    self.emb = embedding
    for _, p in self.emb.named_parameters():
      p.requires_grad=False
    # Compute the noise bound.
    V, self.F = self.emb.weight.shape
    emb_w = self.emb.weight.clone().detach()  # [V, F]
    emb_d = torch.cdist(emb_w, emb_w)         # [V, V]
    emb_d = torch.masked_select(emb_d, ~torch.eye(V, device=emb_w.device).bool()).view(V, V-1)
    emb_dmin = torch.min(emb_d, dim=1)[0] * .5 * emb_scale # [V]
    self.emb_dmin = torch.nn.Parameter(emb_dmin, requires_grad=False)
    # RNG.
    self.rng = rng
  
  def _make_noise(self, x: torch.LongTensor):
    noise = torch.rand((*x.shape, self.F), generator=self.rng, device=x.device) # [B, L, F]
    noise_norm = noise / torch.norm(noise, dim=2).unsqueeze(2)                  # [B, L, F]
    noise_scale  = torch.rand(x.shape, generator=self.rng, device=x.device)     # [B, L]
    noise_scale *= torch.take(self.emb_dmin, x)                                 # [B, L]
    return noise_norm * noise_scale.unsqueeze(2)                                # [B, L, F]
  
  def forward(self, x: torch.LongTensor) -> torch.Tensor:
    h = self.emb(x)
    if self.training == True:
      h += self._make_noise(x=x)
    return h
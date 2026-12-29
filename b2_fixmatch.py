r"""FixMatch network."""
# Authors: Zilin Song.


import torch

import b1_transfer


# Training utils. ..................................................................................
FIXMATCH_TAU = .9
r"""FixMatch hyperparameters: the threshold for unsupervised labeling."""
FIXMATCH_U_WEIGHT = 1.
r"""FixMatch hyperparameters: the weights for the unsupervised loss."""


def fixmatch_p_label(h: torch.Tensor, thresh: float) -> tuple[torch.LongTensor, torch.LongTensor]:
  r"""Apply pseudo-labeling to the output of the weakly augmented embeddings."""
  prob = torch.nn.functional.softmax(h, dim=-1)
  pmax, label = torch.max(prob, dim=-1)
  mask = (pmax>thresh).long()
  return label.unsqueeze(1), mask.unsqueeze(1)


# Utils. ...........................................................................................
def get_fixmatch_net() -> torch.nn.Module:
  # weak augmentation.
  aug_config = b1_transfer.TransferCfg(backbone_name=1) # use dual pass MHA
  aug_config.aug_emb_scale = .3
  aug_config.aug_emb_apply = 'xn'
  # transfer net.
  net_config = b1_transfer.TransferCfg(backbone_name=1)
  net_config.aug_emb_scale = 1.
  net_config.aug_emb_apply = 'xn'
  return FixMatchNet(aug_config=aug_config, net_config=net_config)


class FixMatchNet(torch.nn.Module):
  r"""The net trained by FixMatch."""
  def __init__(self, aug_config: b1_transfer.TransferCfg, net_config: b1_transfer.TransferCfg):
    torch.nn.Module.__init__(self)
    self.aug = b1_transfer.BackboneAug (config=aug_config)
    self.net = b1_transfer.TransferNet1(config=net_config) # dual pass MHA 
    assert not self.net is None
  def forward(self, input: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    # unpack.
    x_l = input.get('x_l').to(next(self.parameters()).device) # [Bl, L]
    n_l = input.get('n_l').to(next(self.parameters()).device) # [Bl, 1]
    n_l = torch.cat((n_l, torch.zeros((x_l.size(0), x_l.size(1)-1), device=n_l.device)), dim=1).long() # [Bl, L]
    y_l = input.get('y_l').to(next(self.parameters()).device) # [Bl, 1]
    w_l = input.get('w_l').to(next(self.parameters()).device) # [Bl, 1]
    x_u = input.get('x_u').to(next(self.parameters()).device) # [Bu, 1]
    n_u = input.get('n_u').to(next(self.parameters()).device) # [Bu, 1]
    n_u = torch.cat((n_u, torch.zeros((x_u.size(0), x_u.size(1)-1), device=n_u.device)), dim=1).long() # [Bu, L]
    # fixmatch for p-labeling
    with torch.no_grad():
      _z_w, _m_w = self.aug.forward(x=x_u, n=n_u)
      _z_w       = self.net.fw_transfer(z=_z_w, m=_m_w)
      y_u, m_u = fixmatch_p_label(h=_z_w, thresh=FIXMATCH_TAU)
      split = (x_l.size(0), x_u.size(0))
      x = torch.concat((x_l, x_u), dim=0)
      n = torch.concat((n_l, n_u), dim=0)
      z, m = self.net.fw_pretrain(x=x, n=n)
    # forward.
    z = self.net.fw_transfer(z=z, m=m)
    z_l, z_u = torch.split(z, split_size_or_sections=split, dim=0)
    loss_l = torch.nn.functional.cross_entropy(z_l, y_l.squeeze(1), reduction='none')
    loss_u = torch.nn.functional.cross_entropy(z_u, y_u.squeeze(1), reduction='none')
    # reduction.
    loss_l = (loss_l*w_l.squeeze(1)).mean()
    loss_u = (loss_u*m_u.squeeze(1)).mean()
    return loss_l, loss_u
  def validate(self, x: torch.LongTensor, n: torch.LongTensor, y: torch.LongTensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.to(next(self.parameters()).device)
    n = n.to(next(self.parameters()).device)
    n = torch.cat((n, torch.zeros((x.size(0), x.size(1)-1), device=n.device)), dim=1).long()
    y = y.to(next(self.parameters()).device).squeeze(1)
    # infer.
    z   = self.net.forward(x=x, n=n)
    ce  = torch.nn.functional.cross_entropy(z, y, reduction='none')
    acc = ( torch.argmax(z, dim=-1).long()==y.long() ).sum() / y.size(0)
    return ce.mean(), acc
  @torch.no_grad
  def predict(self, x: torch.LongTensor, n: torch.LongTensor) -> tuple[torch.Tensor, torch.LongTensor]:
    x = x.to(next(self.parameters()).device)
    n = n.to(next(self.parameters()).device)
    n = torch.cat((n, torch.zeros((x.size(0), x.size(1)-1), device=n.device)), dim=1).long()
    # infer.
    z    = self.net.forward(x=x, n=n)
    prob = torch.softmax(z   , dim=-1)
    pred = torch.argmax (prob, dim=-1)
    return prob, pred
  def embedding(self, x: torch.LongTensor, n: torch.LongTensor) -> torch.Tensor:
    x = x.to(next(self.parameters()).device)
    n = n.to(next(self.parameters()).device)
    n = torch.cat((n, torch.zeros((x.size(0), x.size(1)-1), device=n.device)), dim=1).long()
    z = self.net.fw_embeding(x=x, n=n)
    return z

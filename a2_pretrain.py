r"""Pretraining network."""
# Authors: Zilin Song.


import copy
import typing

import torch

import peplearn.net      as _n
import peplearn.utils    as _u

import a1_backbone


def get_pretrain_net(backbone_name: typing.Literal[0, 1]) -> torch.nn.Module:
  netcfg = a1_backbone.BackboneCfg()
  netcfg.backbone_name = backbone_name
  return PretrainNet(config=netcfg)


class PretrainNet(torch.nn.Module):
  r"""The net trained on pretrain objectives."""
  def __init__(self, config: a1_backbone.BackboneCfg):
    torch.nn.Module.__init__(self)
    self.config   = copy.deepcopy(config)
    self.backbone = (a1_backbone.BackboneNet0(config=config) if config.backbone_name==0 else
                     a1_backbone.BackboneNet1(config=config) if config.backbone_name==1 else None)
    assert not self.backbone is None
    # TBC heads.
    self.tbc0 = _n.loss.tbc.TBCHead(hidden_dim=self.config.hidden_dim, do_rate=self.config.do_rate, token_pad=self.config.aa_token_pad, token_map=_u.token.AATYPE_POS_CHARGED)
    self.tbc1 = _n.loss.tbc.TBCHead(hidden_dim=self.config.hidden_dim, do_rate=self.config.do_rate, token_pad=self.config.aa_token_pad, token_map=_u.token.AATYPE_NEG_CHARGED)
    self.tbc2 = _n.loss.tbc.TBCHead(hidden_dim=self.config.hidden_dim, do_rate=self.config.do_rate, token_pad=self.config.aa_token_pad, token_map=_u.token.AATYPE_HYDROPHOBIC)
    self.tbc3 = _n.loss.tbc.TBCHead(hidden_dim=self.config.hidden_dim, do_rate=self.config.do_rate, token_pad=self.config.aa_token_pad, token_map=_u.token.AATYPE_ALIPHATIC  )
    self.tbc4 = _n.loss.tbc.TBCHead(hidden_dim=self.config.hidden_dim, do_rate=self.config.do_rate, token_pad=self.config.aa_token_pad, token_map=_u.token.AATYPE_AROMATIC   )
    self.tbc5 = _n.loss.tbc.TBCHead(hidden_dim=self.config.hidden_dim, do_rate=self.config.do_rate, token_pad=self.config.aa_token_pad, token_map=_u.token.AATYPE_POLAR      )
    # REC head.
    self.rec_do   = torch.nn.Dropout(p=self.config.do_rate)
    self.rec_proj = torch.nn.Linear(in_features=self.config.hidden_dim, out_features=self.config.hidden_dim, bias=False)
    # MIC head.
    self.mic_do   = torch.nn.Dropout(p=self.config.do_rate)
    self.mic_proj = torch.nn.Linear(in_features=(self.config.max_length+1)*self.config.hidden_dim, out_features=2, bias=False)
  def fw_tbc(self, z: torch.Tensor, x: torch.LongTensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    loss_tbc0, _ = self.tbc0.forward(h_tok=z, x_tok=x)
    loss_tbc1, _ = self.tbc1.forward(h_tok=z, x_tok=x)
    loss_tbc2, _ = self.tbc2.forward(h_tok=z, x_tok=x)
    loss_tbc3, _ = self.tbc3.forward(h_tok=z, x_tok=x)
    loss_tbc4, _ = self.tbc4.forward(h_tok=z, x_tok=x)
    loss_tbc5, _ = self.tbc5.forward(h_tok=z, x_tok=x)
    return loss_tbc0, loss_tbc1, loss_tbc2, loss_tbc3, loss_tbc4, loss_tbc5
  def fw_rec(self, z: torch.Tensor, z_emb: torch.Tensor, m: torch.LongTensor) -> torch.Tensor:
    m_idx = m.view(-1).nonzero().view(-1)
    z_rec = self.rec_do  .forward(z)
    z_rec = self.rec_proj.forward(z_rec)
    z_rec = z_rec.view(-1, z_rec.size(-1)).index_select(dim=0, index=m_idx)
    z_emb = z_emb.view(-1, z_emb.size(-1)).index_select(dim=0, index=m_idx)
    loss_rec = torch.sum((z_rec-z_emb)**2., dim=-1)
    return loss_rec
  def fw_mic(self, z: torch.Tensor, y: torch.LongTensor) -> torch.Tensor:
    z_mic = self.mic_do  .forward(z.view(z.size(0), -1).contiguous())
    z_mic = self.mic_proj.forward(z_mic)
    loss_mic = torch.nn.functional.nll_loss(torch.nn.functional.log_softmax(z_mic, dim=-1), y, reduction='none')
    return loss_mic
  def forward(self, input: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, dict[str, torch.Tensor]]]:
    # unpack.
    y = input.get('y').to(next(self.parameters()).device).squeeze(1)  # [B, ]
    w = input.get('w').to(next(self.parameters()).device).squeeze(1)  # [B, ]
    x = input.get('x').to(next(self.parameters()).device)             # [B, L]
    n = input.get('n').to(next(self.parameters()).device)             # [B, 1]
    n = torch.cat((n, torch.zeros((x.size(0), x.size(1)-1), device=n.device)), dim=1).long() # [B, L]
    # embed.
    z_emb, z, m = self.backbone.forward   (x    =x, n    =n)
    z, m        = self.backbone.to_out_emb(z_out=z, m_out=m)
    z_emb       = self.backbone.to_rec_obj(z_emb=z_emb)
    # head.
    loss_tbc0, loss_tbc1, loss_tbc2, loss_tbc3, loss_tbc4, loss_tbc5 = self.fw_tbc(z=z[:, 1:, :], x=x)
    loss_rec = self.fw_rec(z=z, z_emb=z_emb, m=m)
    loss_mic = self.fw_mic(z=z, y=y)
    # pack.
    loss_tbc0 =  loss_tbc0  .mean()
    loss_tbc1 =  loss_tbc1  .mean()
    loss_tbc2 =  loss_tbc2  .mean()
    loss_tbc3 =  loss_tbc3  .mean()
    loss_tbc4 =  loss_tbc4  .mean()
    loss_tbc5 =  loss_tbc5  .mean()
    loss_rec  =  loss_rec   .mean()
    loss_mic  = (loss_mic*w).mean()
    loss_tot  = torch.stack((
      loss_tbc0, 
      loss_tbc1, 
      loss_tbc2, 
      loss_tbc3, 
      loss_tbc4, 
      loss_tbc5, 
      loss_rec, 
      loss_mic, )).sum()
    return loss_tot, dict(loss=dict(mic =loss_mic .detach().clone(), 
                                    rec =loss_rec .detach().clone(), 
                                    tbc0=loss_tbc0.detach().clone(), 
                                    tbc1=loss_tbc1.detach().clone(), 
                                    tbc2=loss_tbc2.detach().clone(), 
                                    tbc3=loss_tbc3.detach().clone(), 
                                    tbc4=loss_tbc4.detach().clone(), 
                                    tbc5=loss_tbc5.detach().clone(), 
                                    tot =loss_tot .detach().clone(), ), )
  @torch.no_grad
  def embedding(self, x: torch.LongTensor, n: torch.LongTensor) -> torch.Tensor:
    x = x.to(next(self.parameters()).device)
    n = n.to(next(self.parameters()).device)
    n = torch.cat((n, torch.zeros((x.size(0), x.size(1)-1), device=n.device)), dim=1).long() # [B, L]
    _, z, m = self.backbone.forward   (x    =x, n    =n)
    z, m    = self.backbone.to_out_emb(z_out=z, m_out=m)
    return z
  @torch.no_grad
  def predict(self, x: torch.LongTensor, n: torch.LongTensor) -> tuple[torch.Tensor, torch.LongTensor]:
    z     = self.embedding(x=x, n=n)
    z_mic = self.mic_do  .forward(z.view(z.size(0), -1).contiguous())
    z_mic = self.mic_proj.forward(z_mic)
    prob = torch.softmax(z_mic, dim=-1)
    pred = torch.argmax (prob, dim=-1)
    return prob, pred
  

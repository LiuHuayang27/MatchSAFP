r"""The Transfer nets."""
# Authors: Zilin Song.


import copy
import typing
import torch

import peplearn.net   as _n
import peplearn.layer as _l

import a1_backbone
import a2_pretrain


# Configs. .........................................................................................
class TransferCfg(_n.NetCfg):
  r"""The transfer model configurations."""
  def __init__(self, backbone_name: typing.Literal[0, 1]):
    # backbone configs.
    self.pretrain_net_dir = f"./net_pretrain{backbone_name}/pretrain{backbone_name}_final.torch"
    self.pretrain_cfg_dir = f"./net_pretrain{backbone_name}/pretrain{backbone_name}_config.pkl"
    self.pretrain = a1_backbone.BackboneCfg.from_pkl(pickle_file=self.pretrain_cfg_dir)
    # augmentation configs.
    self.aug_emb_apply = 'xn'  # 'xna'
    self.aug_emb_scale = 1.
  def create_net(self):
    raise NotImplementedError('Do not call.')


# Nets. ............................................................................................
class BackboneAug(torch.nn.Module):
  r"""The MHA backbone augmentation."""
  def __init__(self, config: TransferCfg):
    torch.nn.Module.__init__(self)
    self.config = copy.deepcopy(config)
    # augmentations.
    pretrain = a2_pretrain.PretrainNet(config=self.config.pretrain)
    pretrain.load_state_dict(torch.load(self.config.pretrain_net_dir, weights_only=True), strict=True)
    backbone: typing.Union[a1_backbone.BackboneNet0, a1_backbone.BackboneNet1] = pretrain.backbone
    if 'x' in self.config.aug_emb_apply:
      backbone.emb_x = _l.tina.FixedTinaEmbedding(embedding=backbone.emb_x, emb_scale=self.config.aug_emb_scale, rng=None)
    if 'n' in self.config.aug_emb_apply:
      backbone.emb_n = _l.tina.FixedTinaEmbedding(embedding=backbone.emb_n, emb_scale=self.config.aug_emb_scale, rng=None)
    if 'a' in self.config.aug_emb_apply:
      backbone.emb_a = _l.tina.FixedTinaEmbedding(embedding=backbone.emb_a, emb_scale=self.config.aug_emb_scale, rng=None)
    for _, param in backbone.named_parameters():
      param.requires_grad = False
    self.emb = backbone
  def forward(self, x: torch.LongTensor, n: torch.LongTensor) -> typing.Union[tuple[      torch.    Tensor, torch.LongTensor], 
                                                                              tuple[tuple[torch.    Tensor, torch.    Tensor], 
                                                                                    tuple[torch.LongTensor, torch.LongTensor], ]]:
    z, m = self.emb.fw_embed(x=x, n=n)
    z, m = self.emb.fw_stack(z=z, m=m)
    return z, m


class TransferNet0(torch.nn.Module):
  r"""The MHA transfer net."""
  def __init__(self, config: TransferCfg):
    torch.nn.Module.__init__(self)
    self.config = copy.deepcopy(config)
    # layers.
    self.pretrain_emb = BackboneAug(config=self.config)
    self.transfer_emb = _l.attn.MHAStack(hidden_dim=self.config.pretrain.hidden_dim,
                                         num_layers=self.config.pretrain.mha_num_layers,
                                         num_heads =self.config.pretrain.mha_num_heads , 
                                         do_rate   =self.config.pretrain.do_rate, 
                                         ffn_hidden_dim=self.config.pretrain.mha_ffn_hidden_dim, 
                                         ffn_hidden_act=self.config.pretrain.hidden_act, 
                                         res_do_rate=self.config.pretrain.do_rate, 
                                         res_rn_eps =self.config.pretrain.rn_eps, )
    self.out_do  = torch.nn.Dropout(p=self.config.pretrain.do_rate)
    self.out_cls = torch.nn.Linear(in_features=self.config.pretrain.hidden_dim*(self.config.pretrain.max_length+1), out_features=2, bias=False)
  def fw_pretrain(self, x: torch.LongTensor, n: torch.LongTensor) -> tuple[torch.Tensor, torch.LongTensor]:
    z, m = self.pretrain_emb.forward(x=x, n=n)
    return z, m
  def fw_transfer(self, z: torch.Tensor, m: torch.LongTensor) -> torch.Tensor:
    z = self.transfer_emb.forward(h=z, m=m)
    z = self.out_do .forward(z.view(z.size(0), -1).contiguous())
    z = self.out_cls.forward(z)
    return z
  def fw_embeding(self, x: torch.LongTensor, n: torch.LongTensor) -> torch.Tensor:
    z, m = self.pretrain_emb.forward(x=x, n=n)
    z    = self.transfer_emb.forward(h=z, m=m)
    return z
  def forward(self, x: torch.LongTensor, n: torch.LongTensor) -> torch.Tensor:
    z, m = self.fw_pretrain(x=x, n=n)
    z    = self.fw_transfer(z=z, m=m)
    return z


class TransferNet1(torch.nn.Module):
  r"""The dual passage MHA transfer net."""
  def __init__(self, config: TransferCfg):
    torch.nn.Module.__init__(self)
    self.config = copy.deepcopy(config)
    # layers.
    self.pretrain_emb = BackboneAug(config=self.config)
    self.transfer_emb = _l.attn.DualPassMHAStack(hidden_dim=self.config.pretrain.hidden_dim, 
                                                 num_layers=self.config.pretrain.mha_num_layers,
                                                 num_heads =self.config.pretrain.mha_num_heads , 
                                                 do_rate_h =self.config.pretrain.do_rate, 
                                                 do_rate_g =self.config.pretrain.do_rate, 
                                                 ffn_hidden_dim=self.config.pretrain.mha_ffn_hidden_dim, 
                                                 ffn_hidden_act=self.config.pretrain.hidden_act, 
                                                 res_do_rate=self.config.pretrain.do_rate, 
                                                 res_rn_eps =self.config.pretrain.rn_eps, )
    self.out_do  = torch.nn.Dropout(p=self.config.pretrain.do_rate)
    self.out_cls = torch.nn.Linear(in_features=self.config.pretrain.hidden_dim*(self.config.pretrain.max_length+1), out_features=2, bias=False)
  def fw_pretrain(self, x: torch.LongTensor, n: torch.LongTensor) -> tuple[tuple[torch.    Tensor, torch.    Tensor], 
                                                                           tuple[torch.LongTensor, torch.LongTensor]]:
    z, m = self.pretrain_emb.forward(x=x, n=n)
    return z, m
  def fw_transfer(self, z: tuple[torch.    Tensor, torch.    Tensor], 
                        m: tuple[torch.LongTensor, torch.LongTensor], 
                  ) -> torch.Tensor:
    (z_h, z_g), (m_h, m_g) = z, m
    z_h, z_g = self.transfer_emb.forward(h=z_h, m_h=m_h, g=z_g, m_g=m_g)
    z: torch.Tensor = torch.cat((z_g[:, :1, :], z_h), dim=1)
    z = z.view(z.size(0), -1).contiguous()
    z = self.out_do .forward(z)
    z = self.out_cls.forward(z)
    return z
  def fw_embeding(self, x: torch.LongTensor, n: torch.LongTensor) -> torch.Tensor:
    (z_h, z_g), (m_h, m_g) = self.pretrain_emb.forward(x=x, n=n)
    (z_h, z_g)             = self.transfer_emb.forward(h=z_h, m_h=m_h, g=z_g, m_g=m_g)
    z: torch.Tensor = torch.cat((z_g[:, :1, :], z_h), dim=1)
    z = z.view(z.size(0), -1).contiguous()
    return z
  def forward(self, x: torch.LongTensor, n: torch.LongTensor) -> torch.Tensor:
    z, m = self.fw_pretrain(x=x, n=n)
    z    = self.fw_transfer(z=z, m=m)
    return z

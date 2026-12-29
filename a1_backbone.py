r"""The backbone nets."""
# Authors: Zilin Song.


import copy
import torch

import peplearn.net   as _n
import peplearn.layer as _l
import peplearn.utils as _u


# Configs. .........................................................................................
MAXLEN = 15


class BackboneCfg(_n.NetCfg):
  r"""The pretrain model configurations."""
  def __init__(self):
    # net types.
    self.backbone_name = None
    # tokens.
    self.aa_token_dict = copy.deepcopy(_u.token.create_token_dict(_u.token.AAS))
    self.aa_num_tokens = len(self.aa_token_dict.keys())
    self.aa_token_pad  = self.aa_token_dict.get(_u.token.PAD)
    self.nt_token_dict = copy.deepcopy(_u.token.create_token_dict(_u.token.NTERMINALS))
    self.nt_num_tokens = len(self.nt_token_dict.keys())
    self.nt_token_pad  = self.nt_token_dict.get(_u.token.PAD)
    # models.
    self.hidden_dim = _n.DEFAULT_HIDDEN_DIM
    self.hidden_act = _n.DEFAULT_HIDDEN_ACT
    self.max_length = MAXLEN
    self.do_rate    = _n.DEFAULT_DO_RATE
    self.rn_eps     = _n.DEFAULT_RN_EPS
    self.mha_num_layers     = _n.DEFAULT_MHA_NUM_LAYERS
    self.mha_num_heads      = _n.DEFAULT_MHA_NUM_HEADS
    self.mha_ffn_hidden_dim = _n.DEFAULT_MHA_FFN_HIDDEN_DIM
  def create_net(self) -> torch.nn.Module:
    raise NotImplementedError('Do not call.')


# Nets. ............................................................................................
class BackboneNet0(torch.nn.Module):
  r"""The MHA backbone."""
  def __init__(self, config: BackboneCfg):
    torch.nn.Module.__init__(self)
    self.config = copy.deepcopy(config)
    # layers - embedding.
    self.emb_x = torch.nn.Embedding(num_embeddings=self.config.aa_num_tokens, embedding_dim=self.config.hidden_dim, padding_idx=self.config.aa_token_pad)
    self.emb_n = torch.nn.Embedding(num_embeddings=self.config.nt_num_tokens, embedding_dim=self.config.hidden_dim, padding_idx=self.config.nt_token_pad)
    self.emb_a = torch.nn.Embedding(num_embeddings=self.config.max_length+1 , embedding_dim=self.config.hidden_dim)
    self. do_z = torch.nn.Dropout(p=self.config.do_rate)
    self. rn_z = _l.norm.RMSNorm(normalized_shape=self.config.hidden_dim, eps=self.config.rn_eps)
    # layers - attention.
    self.attn_stack = _l.attn.MHAStack(hidden_dim=self.config.hidden_dim, 
                                       num_layers=self.config.mha_num_layers, 
                                       num_heads =self.config.mha_num_heads, 
                                       do_rate   =self.config.do_rate, 
                                       ffn_hidden_dim=self.config.mha_ffn_hidden_dim, 
                                       ffn_hidden_act=self.config.        hidden_act, 
                                       res_do_rate=self.config.do_rate, 
                                       res_rn_eps =self.config.rn_eps, )
  def fw_embed(self, x: torch.LongTensor, n: torch.LongTensor) -> tuple[torch.Tensor, torch.LongTensor]:
    # AA sequences.
    m_h = _n.create_padding_mask(x=x, token_pad=self.config.aa_token_pad)
    z_h = self.emb_x.forward(x)
    # N terminals.
    m_g = _n.create_padding_mask(x=n, token_pad=self.config.nt_token_pad)
    z_g = self.emb_n.forward(n)
    # hidden states.
    z = torch.cat((z_g[:, :1, :], z_h), dim=1)  # [B, L+1, H]
    m = torch.cat((m_g[:, :1   ], m_h), dim=1)  # [B, L+1]
    return z, m
  def fw_stack(self, z: torch.Tensor, m: torch.LongTensor) -> tuple[torch.Tensor, torch.LongTensor]:
    # Input.
    a = torch.arange(z.size(1), device=z.device).repeat(z.size(0), 1) # [B, L+1]
    z = z + self.emb_a.forward(a)
    z = self.do_z.forward(z)
    z = _l.norm.PadRMSNorm(h=z, m=m, rn=self.rn_z)
    # Stack.
    z = self.attn_stack.forward(h=z, m=m)
    return z, m
  def to_rec_obj(self, z_emb: torch.Tensor) -> torch.Tensor: return z_emb
  def to_out_emb(self, z_out: torch.Tensor, m_out: torch.LongTensor) -> tuple[torch.Tensor, torch.LongTensor]: return z_out, m_out
  def forward(self, x: torch.LongTensor, n: torch.LongTensor) -> tuple[torch.Tensor, torch.Tensor, torch.LongTensor]:
    z_emb, m = self.fw_embed(x=x    , n=n)
    z_out, m = self.fw_stack(z=z_emb, m=m)
    return z_emb, z_out, m


class BackboneNet1(torch.nn.Module):
  r"""The dual passage MHA backbone."""
  def __init__(self, config: BackboneCfg):
    torch.nn.Module.__init__(self)
    self.config = copy.deepcopy(config)
    # layers - embedding.
    self.emb_x = torch.nn.Embedding(num_embeddings=self.config.aa_num_tokens, embedding_dim=self.config.hidden_dim, padding_idx=self.config.aa_token_pad)
    self.emb_n = torch.nn.Embedding(num_embeddings=self.config.nt_num_tokens, embedding_dim=self.config.hidden_dim, padding_idx=self.config.nt_token_pad)
    self.emb_a = torch.nn.Embedding(num_embeddings=self.config.max_length   , embedding_dim=self.config.hidden_dim)
    self.do_h = torch.nn.Dropout(p=self.config.do_rate)
    self.rn_h = _l.norm.RMSNorm(normalized_shape=self.config.hidden_dim, eps=self.config.rn_eps)
    self.do_g = torch.nn.Dropout(p=self.config.do_rate)
    self.rn_g = _l.norm.RMSNorm(normalized_shape=self.config.hidden_dim, eps=self.config.rn_eps)
    # layers - attention.
    self.attn_stack = _l.attn.DualPassMHAStack(hidden_dim=self.config.hidden_dim, 
                                               num_layers=self.config.mha_num_layers, 
                                               num_heads =self.config.mha_num_heads, 
                                               do_rate_h =self.config.do_rate, 
                                               do_rate_g =self.config.do_rate, 
                                               ffn_hidden_dim=self.config.mha_ffn_hidden_dim, 
                                               ffn_hidden_act=self.config.        hidden_act, 
                                               res_do_rate=self.config.do_rate, 
                                               res_rn_eps =self.config.rn_eps, )
  def fw_embed(self, x: torch.LongTensor, n: torch.LongTensor) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.LongTensor, torch.LongTensor]]:
    # AA sequences.
    m_h = _n.create_padding_mask(x=x, token_pad=self.config.aa_token_pad)
    z_h = self.emb_x.forward(x)
    # N terminals.
    m_g = _n.create_padding_mask(x=n, token_pad=self.config.nt_token_pad)
    z_g = self.emb_n.forward(n)
    return (z_h, z_g), (m_h, m_g)
  def fw_stack(self, z:   tuple[torch.    Tensor, torch.    Tensor], 
                     m:   tuple[torch.LongTensor, torch.LongTensor], 
               ) -> tuple[tuple[torch.    Tensor, torch.    Tensor], 
                          tuple[torch.LongTensor, torch.LongTensor], ]:
    # unpack.
    (z_h, z_g), (m_h, m_g) = z, m
    # z_h pass.
    a = torch.arange(z_h.size(1), device=z_h.device).repeat(z_h.size(0), 1) # [B, L]
    z_h = z_h + self.emb_a.forward(a)
    z_h = self.do_h.forward(z_h)
    z_h = _l.norm.PadRMSNorm(h=z_h, m=m_h, rn=self.rn_h)
    # z_g pass.
    z_g = self.do_g.forward(z_g)
    z_g = _l.norm.PadRMSNorm(h=z_g, m=m_g, rn=self.rn_g)
    # attention.
    z_h, z_g = self.attn_stack.forward(h=z_h, m_h=m_h, g=z_g, m_g=m_g)
    return (z_h, z_g), (m_h, m_g)
  def to_rec_obj(self, z_emb: tuple[torch.    Tensor, torch.    Tensor]) -> torch.Tensor: return torch.cat((z_emb[1][:, :1, :], z_emb[0]), dim=1)
  def to_out_emb(self, z_out: tuple[torch.    Tensor, torch.    Tensor], 
                       m_out: tuple[torch.LongTensor, torch.LongTensor]) -> tuple[torch.Tensor, torch.LongTensor]:
    (z_h, z_g), (m_h, m_g) = z_out, m_out
    z_out = torch.cat((z_g[:, :1, :], z_h), dim=1)
    m_out = torch.cat((m_g[:, :1   ], m_h), dim=1)
    return z_out, m_out
  def forward(self, x: torch.LongTensor, n: torch.LongTensor, 
               ) -> tuple[tuple[torch.    Tensor, torch.    Tensor], 
                          tuple[torch.    Tensor, torch.    Tensor], 
                          tuple[torch.LongTensor, torch.LongTensor], ]:
    z_emb, m = self.fw_embed(x=x    , n=n)
    z_out, m = self.fw_stack(z=z_emb, m=m)
    return z_emb, z_out, m
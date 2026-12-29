"""Embeddings."""
# Authors: Zilin Song.


import typing

import torch

import peplearn.layer as _l


# Sole-passage embedding modules. ..................................................................
# Plain embedding module.
class Emb(torch.nn.Module):
  """The embedding module."""

  def __init__(self, 
               hidden_dim: int, 
               max_length: int, 
               num_tokens: int, 
               token_pad:  int, 
               rn_eps:     float, ):
    """Create an embedding module.
    
      Args:
        hidden_dim (int):   The hidden dim F.
        max_length (int):   The maximum sequence length inclusive L.
        num_tokens (int):   The number of tokens in the dictionary.
        token_pad  (int):   The token for `[PAD]`.
        rn_eps     (float): The eps to the RMSNorm layer.
    """
    torch.nn.Module.__init__(self)
    # dims.
    F, L, V = hidden_dim, max_length, num_tokens
    # layers.
    self.emb_x = torch.nn.Embedding(num_embeddings=V, embedding_dim=F, padding_idx=token_pad)
    self.emb_a = torch.nn.Embedding(num_embeddings=L, embedding_dim=F) # abs. pos. enc.
    self.rn    = _l.norm.RMSNorm(normalized_shape=F, eps=rn_eps)
  
  def forward(self, x: torch.LongTensor, m: torch.LongTensor) -> torch.Tensor:
    """The forward pass.
    
      Args:
        x (torch.LongTensor): The input tokens, [B, L].
        m (torch.LongTensor): The padding mask, [B, L].

      Returns:
        h (torch.Tensor): The hidden state [B, L, F].
    """
    a = torch.arange(x.size(1), device=x.device).repeat(x.size(0), 1) # [B, L]
    h = self.emb_x(x) + self.emb_a(a)
    h = _l.norm.PadRMSNorm(h=h, m=m, rn=self.rn)
    return h


# MHA embedding module.
class MHAEmb(torch.nn.Module):
  """The MHA embedding module."""

  def __init__(self, 
               hidden_dim: int, 
               hidden_act: str, 
               max_length: int, 
               num_tokens: int, 
               token_pad:  int, 
               do_rate:    float, 
               rn_eps:     float, 
               mha_num_layers:     int, 
               mha_num_heads:      int, 
               mha_ffn_hidden_dim: int, ):
    """Create an MHA embedding module.
    
      Args:
        hidden_dim (int):   The hidden dim F.
        hidden_act (str):   The hidden activation.
        max_length (int):   The maximum sequence length inclusive L.
        num_tokens (int):   The number of dictionary tokens.
        token_pad  (int):   The token for `[PAD]`.
        do_rate    (float): The rate to the Dropout layer.
        rn_eps     (float): The eps to the RMSNorm layer.
        mha_num_layers     (int): The number of `MHALayer`.
        mha_num_heads      (int): The number of attention heads H.
        mha_ffn_hidden_dim (int): The hidden dim of the FFN pass.
    """
    torch.nn.Module.__init__(self)
    # layers.
    self.emb = Emb(hidden_dim=hidden_dim, 
                   max_length=max_length, 
                   num_tokens=num_tokens, 
                   token_pad =token_pad, 
                   rn_eps    =rn_eps, )
    self.mha = _l.attn.MHAStack(hidden_dim=hidden_dim, 
                                num_layers=mha_num_layers, 
                                num_heads =mha_num_heads, 
                                do_rate   =do_rate, 
                                ffn_hidden_dim=mha_ffn_hidden_dim, 
                                ffn_hidden_act=        hidden_act, 
                                res_do_rate=do_rate, 
                                res_rn_eps =rn_eps, )
    
  def forward(self, x: torch.LongTensor, m: torch.LongTensor) -> torch.Tensor:
    """The forward pass.
    
      Args:
        x (torch.LongTensor): The input tokens, [B, L].
        m (torch.LongTensor): The padding mask, [B, L].

      Returns:
        h (torch.Tensor): The hidden state [B, L, F].
    """
    h = self.emb.forward(x=x, m=m)
    h = self.mha.forward(h=h, m=m)
    return h


TMHAEmb = typing.Union[MHAEmb, ]


# Dual-passage embedding module. ............................................................
# Dual-passage disentangled MHA embedding module.
class DualPassMHAEmb(torch.nn.Module):
  """The dual-passage MHA embedding module."""
  def __init__(self, 
               emb_h: typing.Union[Emb, TMHAEmb], 
               emb_g: typing.Union[Emb, TMHAEmb], 
               hidden_dim:  int, 
               hidden_act:  str, 
               max_length:  int, 
               do_rate:     float, 
               rn_eps:      float, 
               mha_num_layers:     int, 
               mha_num_heads:      int, 
               mha_ffn_hidden_dim: int, ):
    """Create a dual-passage disentangled MHA embedding module.
    
      Args:
        emb_h (Union[Emb, TMHAEmb]): The   principle embedding module.
        emb_g (Union[Emb, TMHAEmb]): The alternative embedding module.
        hidden_dim  (int): The hidden dim F.
        hidden_act  (str): The hidden activation.
        max_length  (int): The maximum sequence length inclusive L.
        do_rate     (float): The rate to the Dropout layer.
        rn_eps      (float): The eps to the RMSNorm layer.
        mha_num_layers     (int): The number of `DualPassDisentangledMHALayer`.
        mha_num_heads      (int): The number of attention heads H.
        mha_ffn_hidden_dim (int): The hidden dim of the FFN pass.
    """
    torch.nn.Module.__init__(self)
    # layers.
    self.emb_h = emb_h
    self.emb_g = emb_g
    self.dual_pass_mha = _l.attn.DualPassMHAStack(hidden_dim=hidden_dim, 
                                                  num_layers=mha_num_layers, 
                                                  num_heads =mha_num_heads, 
                                                  do_rate   =do_rate, 
                                                  ffn_hidden_dim=mha_ffn_hidden_dim, 
                                                  ffn_hidden_act=hidden_act, 
                                                  res_do_rate=do_rate, 
                                                  res_rn_eps =rn_eps, )
  def forward(self, 
              x_h: torch.LongTensor, m_h: torch.LongTensor, 
              x_g: torch.LongTensor, m_g: torch.LongTensor, 
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """The forward pass.
    
      Args:
        x_h (torch.LongTensor): The   principle input tokens, [B, L].
        m_h (torch.LongTensor): The   principle padding mask, [B, L].
        x_g (torch.LongTensor): The alternative input tokens, [B, L].
        m_g (torch.LongTensor): The alternative padding mask, [B, L].

      Returns:
        h (torch.Tensor): The   principle hidden state [B, L, F].
        g (torch.Tensor): The alternative hidden state [B, L, F].
    """
    h = self.emb_h.forward(x=x_h, m=m_h)
    g = self.emb_g.forward(x=x_g, m=m_g)
    h, g = self.dual_pass_mha.forward(h=h, m_h=m_h, g=g, m_g=m_g)
    return h, g

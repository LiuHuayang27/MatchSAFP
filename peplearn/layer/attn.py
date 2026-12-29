"""Attentions."""
# Authors: Zilin Song.


import math

import torch

import peplearn.layer as _l


# Helper functions. ................................................................................
def make_attn_mask(m_Q: torch.LongTensor, m_K: torch.LongTensor) -> torch.LongTensor:
  """Make the padding mask for attention score matrix, [B, L, L]."""
  B, L = m_Q.size(0), m_Q.size(1)
  return m_Q.view(B, L, 1) * m_K.view(B, 1, L)  # [B, L, L]


# Padding operations. ..............................................................................
def PadSoftmax(attn_score: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
  """Compute the softmax activated attention scores with the padding tokens masked.
  
    Args:
      attn_score (torch.Tensor): The attention score matrix, [B, H, L, L].
      attn_mask  (torch.Tensor): The attention padding mask, [B,    L, L].

    Returns:
      attn_probs (torch.Tensor): The softmax-activated attention probabilities, [B, H, L, L].
  """
  # [B, H, L, L] * [B, 1, L, L] -> [B, H, L, L]
  return torch.softmax(attn_score, dim=-1) * attn_mask.unsqueeze(1)


# Attentions. ......................................................................................
class MHA(torch.nn.Module):
  """The multi-head self-attention."""

  def __init__(self, hidden_dim: int, num_heads: int, do_rate: float):
    """Create a multi-head self-attention.

      Args:
        hidden_dim (int):   The hidden dim per head, F.
        num_heads  (int):   The number of attention heads, H.
        do_rate    (float): The dropout rate to the attention probabilities.
    """
    torch.nn.Module.__init__(self)
    # dim.
    self.F, self.H, self.HF = hidden_dim, num_heads, hidden_dim*num_heads
    # scalers.
    self.attn_score_scale = math.sqrt(self.F)
    # layers.
    ## QKV embeddings.
    self.proj_Qh = torch.nn.Linear(in_features=self.F, out_features=self.HF)
    self.proj_Kh = torch.nn.Linear(in_features=self.F, out_features=self.HF)
    self.proj_Vh = torch.nn.Linear(in_features=self.F, out_features=self.HF, bias=False)
    ## Attention probabilities dropout.
    self.do_h_probs = torch.nn.Dropout(p=do_rate)
    ## Output embedding.
    self.proj_h_out = torch.nn.Linear(in_features=self.HF, out_features=self.F, bias=False)

  def _transpose_for_attention(self, h: torch.Tensor) -> torch.Tensor:
    """Transpose the Q/K-projected `h` [B, L, H*F] for computing the `attn_score` [B*H, L, F]."""
    h = h.view(h.size(0), h.size(1), self.H, self.F)  # [B, L, H, F]
    h = h.permute(0, 2, 1, 3).contiguous()            # [B, H, L, F]
    return h.view(-1, h.size(2), self.F)              # [ B*H, L, F]

  def _transpose_for_output(self, h: torch.Tensor) -> torch.Tensor:
    """Transpose the attention-activated `h` [B*H, L, F] for the output projection [B, L, H*F]."""
    h = h.view(-1, self.H, h.size(1), self.F) # [B, H, L, F]
    h = h.permute(0, 2, 1, 3).contiguous()    # [B, L, H, F]
    return h.view(h.size(0), h.size(1), -1)   # [B, L,  H*F]
  
  def attn_h2h(self, h: torch.Tensor) -> tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    """Forward: compute and return the `h2h` attention scores, the `Qh`, the `Kh`, and the `Vh`."""
    # Q, K, V projections and transpositions.
    Qh = self._transpose_for_attention(h=self.proj_Qh(h)) # [B*H, L, F]
    Kh = self._transpose_for_attention(h=self.proj_Kh(h)) # [B*H, L, F]
    Vh = self._transpose_for_attention(h=self.proj_Vh(h)) # [B*H, L, F]
    # Batched-MatMul for attention scores.
    attn_score = torch.bmm(Qh, Kh.transpose(-1, -2))      # [B*H, L, L]
    return attn_score, Qh, Kh, Vh
  
  def to_output(self, V: torch.Tensor, attn_score: torch.Tensor, attn_mask: torch.LongTensor, 
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """"Forward: compute and return the output `h` and the `attn_probs`."""
    attn_score = attn_score.view(-1, self.H, attn_score.size(-2), attn_score.size(-1))# [B, H, L, L]
    h_probs = self.do_h_probs(PadSoftmax(attn_score=attn_score, attn_mask=attn_mask)) # [B, H, L, L]
    h_out = torch.bmm(h_probs.view(-1, V.size(1), V.size(1)), V)  # [B*H, L, F]
    h_out = self._transpose_for_output(h=h_out)                   # [B, L, H*F]
    return h_out, h_probs # [B, L, H*F], [B, H, L, L].
  
  def forward(self, h: torch.Tensor, m: torch.LongTensor, ret_probs: bool, 
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """The forward pass.

      Args:
        h         (torch.Tensor):     The hidden state, [B, L, F].
        m         (torch.LongTensor): The padding mask, [B, L].
        ret_probs (bool):             If return the attention probabilities, `attn_probs`.
    
      Returns:
        h_out   (torch.Tensor): The hidden state, [B,    L, F].
        h_probs (torch.Tensor): The `attn_probs`, [B, H, L, L], `None` if `ret_probs==False`.
    """
    # Compute attention score. .....................................................................
    attn_score, _, _, Vh = self.attn_h2h(h=h)
    attn_score /= self.attn_score_scale         # [B*H, L, L]
    # Compute module output and attention probabilities. ...........................................
    attn_mask   = make_attn_mask(m_Q=m, m_K=m)  # [  B, L, L]
    h_out, h_probs = self.to_output(V=Vh, attn_score=attn_score, attn_mask=attn_mask)
    h_out = self.proj_h_out(h_out)
    if ret_probs:
      return h_out, h_probs
    return h_out, None


class DualPassMHA(MHA):
  """The dual-passage multi-head self-attention."""

  def __init__(self, 
               hidden_dim: int, 
               num_heads:  int, 
               do_rate_h: float, 
               do_rate_g: float, ):
    """Create a dual-passage multi-head self-attention.
    
      Args:
        hidden_dim (int):   The hidden dim per head, F.
        num_heads  (int):   The number of attention heads, H.
        do_rate_h  (float): The dropout rate to the   principle attention probabilities.
        do_rate_g  (float): The dropout rate to the alternative attention probabilities.
    """
    MHA.__init__(self, hidden_dim=hidden_dim, num_heads=num_heads, do_rate=do_rate_h)
    del self.attn_score_scale
    self.h_attn_score_scale   = math.sqrt(self.F)
    self.h2g_attn_score_scale = math.sqrt(self.F)
    self.g2h_attn_score_scale = math.sqrt(self.F)
    # layers.
    ## Input dropout of alt. passage.
    self.do_g_input = torch.nn.Dropout(p=do_rate_g)
    ## QKV embedding of alt. passage.
    self.proj_Qg = torch.nn.Linear(in_features=self.F, out_features=self.HF)
    self.proj_Kg = torch.nn.Linear(in_features=self.F, out_features=self.HF)
    self.proj_Vg = torch.nn.Linear(in_features=self.F, out_features=self.HF, bias=False)
    ## Alternative attention probabilities dropout.
    # self.do_g_probs = torch.nn.Dropout(p=do_rate_g) # TODO: this is an incomplete impl.
    self.proj_g_out = torch.nn.Linear(in_features=self.HF, out_features=self.F, bias=False)
  
  def attn_g2g(self, g: torch.Tensor) -> tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    """Forward: compute and return the `g2g` attention scores."""
    # Q, K, V projections and transpositions.
    Qg = self._transpose_for_attention(h=self.proj_Qg(g)) # [B*H, L, F]
    Kg = self._transpose_for_attention(h=self.proj_Kg(g)) # [B*H, L, F]
    Vg = self._transpose_for_attention(h=self.proj_Vg(g)) # [B*H, L, F]
    # Batched-MatMul for attention scores.
    attn_score = torch.bmm(Qg, Kg.transpose(-1, -2))      # [B*H, L, L]
    return attn_score, Qg, Kg, Vg

  def attn_h2g(self, Qh: torch.Tensor, Kg: torch.Tensor) -> torch.Tensor:
    """Forward: compute and return the `h2g` attention scores."""
    return torch.bmm(Qh, Kg.transpose(-1, -2))  # [B*H, L, L]

  def attn_g2h(self, Qg: torch.Tensor, Kh: torch.Tensor) -> torch.Tensor:
    """Forward: compute and return the `g2h` attention scores."""
    return torch.bmm(Qg, Kh.transpose(-1, -2))  # [B*H, L, L]
  
  def forward(self, 
              h: torch.Tensor, m_h: torch.LongTensor, 
              g: torch.Tensor, m_g: torch.LongTensor, ret_probs: bool, 
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The forward pass.
    
      Args:
        h         (torch.Tensor):     The   principle hidden state, [B, L, F].
        m_h       (torch.LongTensor): The   principle padding mask, [B, L].
        g         (torch.Tensor):     The alternative hidden state, [B, L, F].
        m_g       (torch.LongTensor): The alternative padding mask, [B, L].
        ret_probs (bool):             If return the attention probabilities, `attn_probs`.
    
      Returns:
        h_out   (torch.Tensor): The   principle hidden state, [B,    L, F].
        h_probs (torch.Tensor): The   principle `attn_probs`, [B, H, L, L].
        g_out   (torch.Tensor): The alternative hidden state, [B,    L, F].
        h_probs (torch.Tensor): The alternative `attn_probs`, [B, H, L, L].
    """
    # dim.
    L = h.size(1)
    # h2h pass. ....................................................................................
    h_attn_score, Qh, Kh, Vh = self.attn_h2h(h=h)
    h_attn_score /= self.h_attn_score_scale
    h_attn_mask = make_attn_mask(m_Q=m_h, m_K=m_h)
    h_out, h_probs = self.to_output(V=Vh, attn_score=h_attn_score, attn_mask=h_attn_mask)
    # h2g pass. ....................................................................................
    _, Qg, Kg, Vg = self.attn_g2g(g=g)
    h2g_attn_score  = self.attn_h2g(Qh=Qh, Kg=Kg)
    h2g_attn_score /= self.h2g_attn_score_scale
    h2g_attn_mask   = make_attn_mask(m_Q=m_h, m_K=m_g)
    h2g_out, h2g_probs = self.to_output(V=Vg, attn_score=h2g_attn_score, attn_mask=h2g_attn_mask)
    # h2g + h. .....................................................................................
    h_out = self.proj_h_out(h2g_out + h_out)
    # g2h pass. ....................................................................................
    g2h_attn_score  = self.attn_g2h(Qg=Qg, Kh=Kh)
    g2h_attn_score /= self.g2h_attn_score_scale             # [ B*H, L, L]
    g2h_attn_score  = g2h_attn_score.view(-1, self.H, L, L) # [B, H, L, L]
    g2h_attn_mask   = make_attn_mask(m_Q=m_g, m_K=m_h)
    g2h_out, g2h_probs = self.to_output(V=Vh, attn_score=g2h_attn_score, attn_mask=g2h_attn_mask)
    # g2h + g. .....................................................................................
    g_out = self.proj_g_out(g2h_out)
    if ret_probs:
      return h_out, h_probs, g_out, g2h_probs
    return h_out, None, g_out, None


class FFN(torch.nn.Module):
  """The FFN in the MHA: ffn -> dropout -> rms norm."""

  def __init__(self, hidden_dim: int, hidden_dim_ffn: int, hidden_act: str):
    """Create an FFN in the MHA: ffn -> dropout -> rms norm.
    
      Args:
        hidden_dim     (int):   The hidden dim of the FFN input / output.
        hidden_dim_ffn (int):   The hidden dim in the FFN pass.
        hidden_act     (str):   The activation function in the FFN pass.
    """
    torch.nn.Module.__init__(self)
    # layers.
    self.proj0 = torch.nn.Linear(in_features=hidden_dim, out_features=hidden_dim_ffn)
    self.proj1 = torch.nn.Linear(in_features=hidden_dim_ffn, out_features=hidden_dim)
    self.act   = _l.ACT2FN[hidden_act]()
  
  def forward(self, h: torch.Tensor) -> torch.Tensor:
    """The forward pass."""
    # ffn.
    h = self.act(self.proj0(h))
    h =          self.proj1(h)
    return h
  

class RES(torch.nn.Module):
  """The residual connected Dropout and RMSNorm."""

  def __init__(self, hidden_dim: int, do_rate: float, rn_eps: float):
    """Create a residual connected Dropout and RMSNorm.
    
      Args:
        hidden_dim (float): The hidden dim.
        do_rate    (float): The rate to the Dropout layer in the RES pass.
        rn_eps     (float): The  eps to the RMSNorm layer in the RES pass.
    """
    torch.nn.Module.__init__(self)
    # layers.
    self.do = torch.nn.Dropout(p=do_rate)
    self.rn = _l.norm.RMSNorm(normalized_shape=hidden_dim, eps=rn_eps)
    
  def forward(self, h: torch.Tensor, m: torch.LongTensor, h_res: torch.Tensor) -> torch.Tensor:
    """The forward pass."""
    h = self.do(h) + h_res  # dropout & residual link.
    h = _l.norm.PadRMSNorm(h=h, m=m, rn=self.rn)
    return h


# Layers. ..........................................................................................
class MHALayer(torch.nn.Module):
  """The multi-head attention layer."""

  def __init__(self,
               hidden_dim: int, 
               num_heads:  int, 
               do_rate:    float, 
               ffn_hidden_dim: int, 
               ffn_hidden_act: str, 
               res_do_rate: float, 
               res_rn_eps:  float, ):
    """Create a multi-head attention layer.
    
      Args:
        hidden_dim (int):   The hidden dim, F.
        num_heads  (int):   The number of attention heads, H.
        do_rate    (float): The dropout rate to the attention probabilities.
        ffn_hidden_dim (int): The hidden dim in the FFN pass.
        ffn_hidden_act (str): The activation function in the FFN pass.
        res_do_rate  (float): The rate to the Dropout layer in the RES pass.
        res_rn_eps   (float): The  eps to the RMSNorm layer in the RES pass
    """
    torch.nn.Module.__init__(self)
    # mha.
    self.mha  = MHA(hidden_dim=hidden_dim, num_heads=num_heads, do_rate=do_rate)
    self.res0 = RES(hidden_dim=hidden_dim, do_rate=res_do_rate, rn_eps=res_rn_eps)
    # ffn.
    self.ffn  = FFN(hidden_dim=hidden_dim, hidden_dim_ffn=ffn_hidden_dim, hidden_act=ffn_hidden_act)
    self.res1 = RES(hidden_dim=hidden_dim, do_rate=res_do_rate, rn_eps=res_rn_eps)
  
  def forward(self, h: torch.Tensor, m: torch.LongTensor, ret_probs: bool, 
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """The forward pass.
    
      Args:
        h         (torch.Tensor):     The hidden state, [B, L, F].
        m         (torch.LongTensor): The padding mask, [B, L].
        ret_probs (bool):             If return the attention probabilities, `attn_probs`.
    
      Returns:
        h_out   (torch.Tensor): The hidden state, [B,    L, F].
        h_probs (torch.Tensor): The `attn_probs`, [B, H, L, L], `None` if `ret_probs==False`.
    """
    # mha.
    h_mha, h_probs = self.mha.forward(h=h, m=m, ret_probs=ret_probs)
    h = self.res0.forward(h=h_mha, m=m, h_res=h)
    # ffn.
    h_ffn = self.ffn.forward(h=h)
    h = self.res1.forward(h=h_ffn, m=m, h_res=h)
    return h, h_probs


class DualPassMHALayer(torch.nn.Module):
  """The dual-passage multi-head self-attention layer."""

  def __init__(self,
               hidden_dim: int, 
               num_heads:  int, 
               do_rate_h:  float, 
               do_rate_g:  float, 
               ffn_hidden_dim: int, 
               ffn_hidden_act: str, 
               res_do_rate: float, 
               res_rn_eps:  float, ):
    """Create a dual-passage multi-head self-attention layer.
    
      Args:
        hidden_dim (int):   The hidden dim, F.
        num_heads  (int):   The number of attention heads, H.
        do_rate_h  (float): The dropout rate to the   principle attention probabilities.
        do_rate_g  (float): The dropout rate to the alternative attention probabilities.
        ffn_hidden_dim (int): The hidden dim in the FFN pass.
        ffn_hidden_act (str): The activation function in the FFN pass.
        res_do_rate (float): The rate to the Dropout layer in the RES pass.
        res_rn_eps  (float): The  eps to the RMSNorm layer in the RES pass.
    """
    torch.nn.Module.__init__(self)
    # dual passage mha.
    self.mha = DualPassMHA(hidden_dim=hidden_dim, 
                           num_heads =num_heads, 
                           do_rate_h =do_rate_h, 
                           do_rate_g =do_rate_g, )
    self.res0h = RES(hidden_dim=hidden_dim, do_rate=res_do_rate, rn_eps=res_rn_eps)
    self.res0g = RES(hidden_dim=hidden_dim, do_rate=res_do_rate, rn_eps=res_rn_eps)
    # ffn.
    self.ffnh = FFN(hidden_dim=hidden_dim, hidden_dim_ffn=ffn_hidden_dim, hidden_act=ffn_hidden_act)
    self.ffng = FFN(hidden_dim=hidden_dim, hidden_dim_ffn=ffn_hidden_dim, hidden_act=ffn_hidden_act)
    self.res1h = RES(hidden_dim=hidden_dim, do_rate=res_do_rate, rn_eps=res_rn_eps)
    self.res1g = RES(hidden_dim=hidden_dim, do_rate=res_do_rate, rn_eps=res_rn_eps)
  def forward(self, 
              h: torch.Tensor, m_h: torch.LongTensor,
              g: torch.Tensor, m_g: torch.LongTensor, ret_probs: bool, 
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The forward pass.
    
      Args:
        h         (torch.Tensor):     The   principle hidden state, [B, L, F].
        m_h       (torch.LongTensor): The   principle padding mask, [B, L].
        g         (torch.Tensor):     The alternative hidden state, [B, L, F].
        m_g       (torch.LongTensor): The alternative padding mask, [B, L].
        ret_probs (bool):             If return the attention probabilities, `attn_probs`.
    
      Returns:
        h_out   (torch.Tensor): The   principle hidden state, [B,    L, F].
        h_probs (torch.Tensor): The   principle `attn_probs`, [B, H, L, L].
        g_out   (torch.Tensor): The alternative hidden state, [B,    L, F].
        h_probs (torch.Tensor): The alternative `attn_probs`, [B, H, L, L].
    """
    # dual-passage mha.
    h_mha, h_probs, g_mha, g_probs = self.mha.forward(h=h, m_h=m_h, 
                                                      g=g, m_g=m_g, ret_probs=ret_probs, )
    h = self.res0h.forward(h=h_mha, m=m_h, h_res=h)
    g = self.res0g.forward(h=g_mha, m=m_g, h_res=g)
    # ffn h
    h_ffn = self.ffnh.forward(h=h)
    h = self.res1h.forward(h=h_ffn, m=m_h, h_res=h)
    # ffn g.
    g_ffn = self.ffng.forward(h=g)
    g = self.res1g.forward(h=g_ffn, m=m_g, h_res=g)
    return h, h_probs, g, g_probs


# Stacks. ..........................................................................................
class MHAStack(torch.nn.Module):
  """The MHA stack."""

  def __init__(self,
               hidden_dim: int, 
               num_layers: int, 
               num_heads:  int,
               do_rate:    float,
               ffn_hidden_dim: int,
               ffn_hidden_act: str,
               res_do_rate: float,
               res_rn_eps:  float, ):
    """Create an MHA stack.
    
      Args:
        hidden_dim (int): The hidden dim, F.
        num_layers (int):   The number of `MHALayer`.
        num_heads  (int):   The number of attention heads, H.
        do_rate    (float): The dropout rate to the attention probabilities.
        ffn_hidden_dim (int): The hidden dim of the FFN pass.
        ffn_hidden_act (str): The activation function in the FFN pass.
        res_do_rate  (float): The rate to the Dropout layer in the RES pass.
        res_rn_eps   (float): The  eps to the RMSNorm layer in the RES pass.
    """
    torch.nn.Module.__init__(self)
    # layers.
    self.stack: list[_l.attn.MHALayer] = torch.nn.ModuleList()
    for _ in range(num_layers):
      self.stack.append(_l.attn.MHALayer(hidden_dim=hidden_dim, 
                                         num_heads =num_heads, 
                                         do_rate   =do_rate, 
                                         ffn_hidden_dim=ffn_hidden_dim, 
                                         ffn_hidden_act=ffn_hidden_act, 
                                         res_do_rate=res_do_rate, 
                                         res_rn_eps =res_rn_eps, ))
    
  def forward(self, h: torch.Tensor, m: torch.LongTensor) -> torch.Tensor:
    """The forward pass.
      
      Args:
        h (torch.Tensor):     The hidden state [B, L, F].
        m (torch.LongTensor): The padding mask [B, L].
      
      Returns:
        h (torch.Tensor): The hidden state [B, L, F].
    """
    for _, layer in enumerate(self.stack):
      h, __ = layer.forward(h=h, m=m, ret_probs=False)
    return h


class DualPassMHAStack(torch.nn.Module):
  """The dual-passage MHA stack."""

  def __init__(self, 
               hidden_dim: int, 
               num_layers: int, 
               num_heads:  int,
               do_rate_h:  float,
               do_rate_g:  float,
               ffn_hidden_dim: int,
               ffn_hidden_act: str,
               res_do_rate: float,
               res_rn_eps:  float, ):
    """Create an MHA stack.
    
      Args:
        hidden_dim (int): The hidden dim, F.
        num_layers (int):   The number of `DualPassMHALayer`.
        num_heads  (int):   The number of attention heads, H.
        do_rate_h  (float): The dropout rate to the   principle attention probabilities.
        do_rate_g  (float): The dropout rate to the alternative attention probabilities.
        ffn_hidden_dim (int): The hidden dim of the FFN pass.
        ffn_hidden_act (str): The activation function in the FFN pass.
        res_do_rate  (float): The rate to the Dropout layer in the RES pass.
        res_rn_eps   (float): The  eps to the RMSNorm layer in the RES pass.
    """
    torch.nn.Module.__init__(self)
    # layers.
    self.stack: list[_l.attn.DualPassMHALayer] = torch.nn.ModuleList()
    for _ in range(num_layers):
      self.stack.append(_l.attn.DualPassMHALayer(hidden_dim=hidden_dim, 
                                                 num_heads =num_heads, 
                                                 do_rate_h =do_rate_h, 
                                                 do_rate_g =do_rate_g, 
                                                 ffn_hidden_dim=ffn_hidden_dim, 
                                                 ffn_hidden_act=ffn_hidden_act, 
                                                 res_do_rate=res_do_rate, 
                                                 res_rn_eps =res_rn_eps, ))
      
  def forward(self, h: torch.Tensor, m_h: torch.LongTensor, g: torch.Tensor, m_g: torch.LongTensor, 
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """The forward pass.
      
      Args:
        h   (torch.Tensor):     The   principle hidden state [B, L, F].
        m_h (torch.LongTensor): The   principle padding mask [B, L].
        g   (torch.Tensor):     The alternative hidden state [B, L, F].
        m_g (torch.LongTensor): The alternative padding mask [B, L].

      Returns:
        h (torch.Tensor): The   principle hidden state [B, L, F].
        g (torch.Tensor): The alternative hidden state [B, L, F].
    """
    for _, layer in enumerate(self.stack):
      h, __, g, __ = layer.forward(h=h, m_h=m_h, g=g, m_g=m_g, ret_probs=False)
    return h, g


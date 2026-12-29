"""The token-wise binary classification heads."""
# Authors: Zilin Song.


import torch


def tbc_loss(h_tok: torch.Tensor, x_tok: torch.LongTensor, token_pad: int, token_map: dict[int,int], 
             ) -> tuple[torch.Tensor, torch.LongTensor]:
  """Compute the token-wise binary classification (TBC) loss and prediction.
  
    Args:
      h_tok (torch.Tensor):     The token-level hidden state [B, L, F].
      x_tok (torch.LongTensor): The token level input tokens [B, L].
      token_pad (int):            The token for `[PAD]`.
      token_map (dict[int, int]): The token class mapping dictionary, `{token: cls-0/1}`.
  
    Returns:
      tbc_loss (torch.Tensor):     The TBC loss       [nonpad_items].
      tbc_pred (torch.LongTensor): The TBC prediction [nonpad_items].
  """
  x_tok = x_tok.detach().clone()
  y_tok = x_tok.cpu().apply_(lambda _: token_map.get(_, 0)).to(x_tok.device).float()
  # non_padding_index: [B, L] -> [B*L] -> [nonpad_items, 1] -> [nonpad_items].
  non_padding_index = (x_tok!=token_pad).view(-1).nonzero().view(-1)
  h_tbc = h_tok.view(-1).index_select(dim=0, index=non_padding_index)
  y_tbc = y_tok.view(-1).index_select(dim=0, index=non_padding_index)
  # loss and prediction.
  tbc_loss = torch.nn.functional.binary_cross_entropy_with_logits(h_tbc, y_tbc, reduction='none')
  tbc_pred = (h_tbc>=.5).int()
  return tbc_loss, tbc_pred.clone().detach()


class TBCHead(torch.nn.Module):
  """The token-wise binary classification (TBC) head."""

  def __init__(self, hidden_dim: int, do_rate: float, token_pad: int, token_map: dict[int, int]):
    """Create a token-wise binary classification (TBC) head.
  
      Args:
        token_pad (int):            The token for `[PAD]`.
        token_map (dict[int, int]): The token class mapping dictionary, `{token: cls-0/1}`.
    """
    torch.nn.Module.__init__(self)
    self.do   = torch.nn.Dropout(p=do_rate)
    self.proj = torch.nn.Linear(in_features=hidden_dim, out_features=1, bias=False)
    self.token_pad = int(token_pad)
    self.token_map = token_map
  
  def forward(self, 
              h_tok: torch.    Tensor, 
              x_tok: torch.LongTensor, 
              ) -> tuple[torch.Tensor, torch.LongTensor]:
    """The forward pass.

      Args:
        h_tok (torch.Tensor):     The token-level hidden state [B, L, F].
        x_tok (torch.LongTensor): The token level input tokens [B, L].
    
      Returns:
        tbc_loss (torch.Tensor):     The TBC loss       [nonpad_items].
        tbc_pred (torch.LongTensor): The TBC prediction [nonpad_items].
    """
    h_tok = self.do  (h_tok)
    h_tok = self.proj(h_tok)  # [B, L, 1]
    return tbc_loss(h_tok=h_tok, x_tok=x_tok, token_pad=self.token_pad, token_map=self.token_map)
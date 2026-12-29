"""The auto-regressive modeling (ARM) head."""
# Authors: Zilin Song.


import torch


def arm_loss(h_tok: torch.Tensor, x_tok: torch.LongTensor, token_pad: int,
             ) -> tuple[torch.Tensor, torch.LongTensor]:
  """Compute the auto-regressive modeling (ARM) loss and prediction.
  
    Args:
      h_tok (torch.Tensor):     The token-level hidden state [B, L, C].
      x_tok (torch.LongTensor): The token-level input tokens [B, L].
      token_pad (int): The token for `[PAD]`.
    
    Returns:
      arm_loss (torch.Tensor):     The ARM loss       [nonpad_items].
      arm_pred (torch.LongTensor): The ARM prediction [nonpad_items].
  """
  # non_padding_index: [B, L] -> [B*L] -> [nonpad_items, 1] -> [nonpad_items].
  non_padding_index = (x_tok!=token_pad).view(-1).nonzero().view(-1)
  h_arm = h_tok.view(-1, h_tok.size(-1)).index_select(dim=0, index=non_padding_index)
  y_arm = x_tok.clone().detach().view(-1).index_select(dim=0, index=non_padding_index)
  # loss and prediction.
  # NOTE: For CrossEntropyLoss: expect h_arm shape [nonpad_items, V], y_arm shape [nonpad_items].
  arm_loss = torch.nn.functional.cross_entropy(h_arm, y_arm, reduction='none')
  arm_pred = torch.argmax(h_arm, dim=-1)
  return arm_loss, arm_pred.clone().detach()


class ARMHead(torch.nn.Module):
  """The auto-regressive modeling (ARM) head."""

  def __init__(self, hidden_dim: int, output_dim: int, token_pad: int):
    """Create an auto-regressive modeling (ARM) head.
    
      Args:
        hidden_dim (int): The hidden dim, F.
        output_dim (int): The output dim, C.
        token_pad  (int): The token for padding.
    """
    torch.nn.Module.__init__(self)
    self.proj = torch.nn.Linear(in_features=hidden_dim, out_features=output_dim, bias=False)
    self.token_pad = int(token_pad)
  
  def forward(self, 
              h_tok: torch.    Tensor, 
              x_tok: torch.LongTensor, 
              ) -> tuple[torch.Tensor, torch.LongTensor]:
    """The forward pass.
  
      Args:
        h_tok (torch.Tensor):     The token-level hidden state [B, L, F].
        x_tok (torch.LongTensor): The token-level input tokens [B, L].
        token_pad (int): The token for `[PAD]`.
      
      Returns:
        arm_loss (torch.Tensor):     The ARM loss       [nonpad_items].
        arm_pred (torch.LongTensor): The ARM prediction [nonpad_items].
    """
    h_tok = self.proj(h_tok)  # [B, L, C]
    return arm_loss(h_tok=h_tok, x_tok=x_tok, token_pad=self.token_pad)
"""Loss/head module utils."""
# Authors: Zilin Song.


import typing
import functools

import torch


def make_episode(h: torch.Tensor, y: torch.LongTensor, K_supp: int, K_query: int, 
                 ) -> tuple[tuple[torch.Tensor, torch.LongTensor], 
                            tuple[torch.Tensor, torch.LongTensor], torch.LongTensor]:
  """Makes the `N`-way `K`-shot episode from the `B`-batched `h`.
  
    Args:
      h (torch.Tensor):     The hidden state [B(, L), F].
      y (torch.LongTensor): The class labels [B].
      K_supp  (int): The number of support set samples.
      K_query (int): The number of   query set samples.
    
    Returns:
      supp_set  (tuple[torch.Tensor, torch.LongTensor]):
        The support set hidden state [N, K_supp , F] and class labels [N, K_supp ].
      query_set (tuple[torch.Tensor, torch.LongTensor]):
        The   query set hidden state [N, K_query, F] and class labels [N, K_query].
      y_unique (torch.LongTensor): 
        The `N`-way unique class labels [N].
  """
  y_unique: torch.LongTensor = y.unique() # [N] unique class labels.
  N, K = y_unique.size(0), int(y.size(0) / y_unique.size(0))
  # Sorting indexes according to the unique `y` labels: each row contains the same class.
  y_nb =                     y.repeat((N,   1))  # `y` repeated for each row         [B]->[N, B].
  c_nb = y_unique.unsqueeze(1).repeat((1, N*K))  # `c` repeated for each col [N]->[N, 1]->[N, B].
  ind = torch.arange(N*K, device=y.device).repeat(N, 1) # batch index repeated on each row [N, B].
  ind = torch.masked_select(ind, y_nb==c_nb).view(N, K) # batch index with y=c on each row [N, K].
  # Take `h` and `y` according to the row indices in `ind`.
  h = torch.vmap(torch.index_select, (None, None, 0))(h, 0, ind)  # [N, K, ...]
  y = torch.vmap(torch.index_select, (None, None, 0))(y, 0, ind)  # [N, K]
  assert (y_unique.unsqueeze(1).repeat(1, K)==y).all(), f"Illegal inequal no. samples per class."
  h_supp, h_query = torch.split(h, split_size_or_sections=[K_supp, K_query], dim=1)
  y_supp, y_query = torch.split(y, split_size_or_sections=[K_supp, K_query], dim=1)
  return ((h_supp .contiguous(), y_supp .contiguous()),
          (h_query.contiguous(), y_query.contiguous()), y_unique, )


def MakeEpisode(K_supp: int, K_query: int, 
                ) -> typing.Callable[[torch.Tensor, torch.Tensor], 
                                     tuple[tuple[torch.Tensor, torch.LongTensor], 
                                           tuple[torch.Tensor, torch.LongTensor], 
                                           torch.LongTensor, ], ]:
  """Makes the `N`-way `K`-shot episode from the `B`-batched `h`.
  
    Args:
      K_supp  (int): The number of support set samples.
      K_query (int): The number of   query set samples.
    
    Returns:
      MakeEpisode:
        The function that makes the episode from the batch.
        Takes:
          h (torch.Tensor): The hidden state [B(, L), F].
          y (torch.Tensor): The class labels [B].
        Returns:
          supp_set  (tuple[torch.Tensor, torch.LongTensor]):
            The support set hidden state [N, K_supp , F] and class labels [N, K_supp ].
          query_set (tuple[torch.Tensor, torch.LongTensor]):
            The   query set hidden state [N, K_query, F] and class labels [N, K_query].
          y_unique (torch.LongTensor): 
            The `N`-way unique class labels [N].
  """
  return functools.partial(make_episode, K_supp=int(K_supp), K_query=int(K_query))
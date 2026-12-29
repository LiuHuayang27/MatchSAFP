"""The randomly generated canonical amino acid sequences data."""
# Authors: Zilin Song.


import torch
from torch.utils.data import Dataset as TorchDataset, DataLoader as TorchDataLoader

import peplearn.utils as _u


class RandomAASeqDataset(TorchDataset):
  """The dataset of randomly generated canonical amino acid sequences."""
  def __init__(self, minlen: int, maxlen: int, num_seqs: int, rng: torch.Generator):
    """Create a dataset of randomly generated canonical amino acid sequences.
    
      Args:
        minlen   (int): The minimum length of the sequences (inclusive).
        maxlen   (int): The maximum length of the sequences (inclusive).
        num_seqs (int): The total number of sequences per epoch enumeration.
        rng (torch.Generator): The random number generator, `torch.Generator().manual_seed(123)`.
    """
    # configs: lengths.
    self.minlen   = int(minlen)
    self.maxlen   = int(maxlen)
    self.num_seqs = int(num_seqs)
    assert self.minlen < self.maxlen, f"Illegal `minlen`>`maxlen`: {self.minlen} > {self.maxlen}."
    assert self.num_seqs > 0,         f"Illegal non-positive `num_seqs`: {self.num_seqs}."
    self.rng = rng
  def __len__(self) -> int: return self.num_seqs
  def __getitem__(self, index) -> torch.LongTensor:
    seq = torch.randint(1, len(_u.token.AAS)+1, (self.maxlen, ), generator=self.rng)
    seq[torch.randint(self.minlen, self.maxlen+1, (1, ), generator=self.rng):] = 0
    return seq
  def to_loader(self, batch_size: int) -> TorchDataLoader:
    """Make data loader from the dataset."""
    def _collate_fn(_batch) -> dict[str, torch.LongTensor]:
      assert isinstance(_batch, list), f"Illegal non-list `_batch_list` to collate."
      return dict(seq=torch.stack(_batch, dim=0))
    return TorchDataLoader(dataset=self, batch_size=batch_size, collate_fn=_collate_fn)
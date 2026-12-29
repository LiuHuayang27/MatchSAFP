"""The self-assembling functional peptides (SAFP145) data."""
# Authors: Zilin Song.

import os
import typing

import numpy as np
import torch
from torch.utils.data import (Sampler as TorchSampler,
                              Dataset as TorchDataset, 
                              DataLoader as TorchDataLoader)

import peplearn.data  as _d
import peplearn.utils as _u


# SAFP145 utils. ...................................................................................
MIC_LABELS = {'A': 0, 'B': 1, 'C': 2, 'D': 3}
HEM_LABELS = {'a': 0, 'b': 1, 'c': 2}
CAC_LABELS = {'I': 0, 'II':1}


def parse_safp145_dataset(dat_dirs: list[str]) -> tuple[np.ndarray, np.ndarray]:
  """Parse the self-assembling functional peptides (SAFP145) dataset.
  
    Args:
      dat_dirs (list[str]): The list of file directories to parse.

    Returns:
      x (np.ndarray): The SAFP145 input tokens [n_samples, 2, L].
      y (np.ndarray): The SAFP145 class labels [n_samples, n_objectives].
  """
  # load all lines.
  lines: list[str] = []
  for _ in dat_dirs:
    with open(_, 'r') as f:
      lines.extend(f.readlines())
  # find the max sequence length.
  seqlen = []
  for line in lines:
    seqlen.append(len(line.split('|')[1].strip()))
  maxlen = max(seqlen)
  # process data.
  x, y = [], []
  for line in lines:
    words = line.split('|')
    # process x:
    tokens_seq   = list( map(lambda _: _u.token.AAS.get(_, np.nan), list(words[1].strip())) )
    tokens_nterm = _u.token.NTERMINALS.get(words[0].strip(), np.nan)
    x_seq, x_nterm = np.zeros((maxlen, )), np.zeros((maxlen, ))
    x_seq[:len(tokens_seq)] = np.asarray(tokens_seq)
    x_nterm[0] = int(tokens_nterm)
    x.append((x_seq, x_nterm))
    # process y: mic, hem, cac.
    y.append((MIC_LABELS.get(words[2].strip(), np.nan), 
              HEM_LABELS.get(words[3].strip(), np.nan), 
              CAC_LABELS.get(words[4].strip(), np.nan), ))
  return np.asarray(x), np.asarray(y)


def make_saft145_dat_dirs(cv_split: str) -> list[str]:
  """Make file directories for the self-assembling functional peptides (SAFP145) dataset.
  
    Args:
      cv_split (str): The CV split mode, allowed are: `0`, `1`, `2`, `01`, `02`, `12`, `012`.

    Returns:
      dat_dirs (list[str]): The data directories to parse for the SAFP145 data.
  """
  # cv ids.
  cvs = ((0, 1, 2, ) if cv_split=='012' else 
         (0, 1, )    if cv_split=='01'  else
         (0, 2, )    if cv_split=='02'  else 
         (1, 2, )    if cv_split=='12'  else
         (0, )       if cv_split=='0'   else
         (1, )       if cv_split=='1'   else
         (2, )       if cv_split=='2'   else None)
  assert not cvs is None, f"Illegal `cv_split` spec: {cv_split}."
  # load data.
  dat_dirs = list( os.path.join(os.path.dirname(__file__), f'cv{_}_safp145.dat') for _ in cvs )
  return dat_dirs


# SAFP145 dataset. .................................................................................
class SupervisedSAFP145Dataset(TorchDataset):
  """The supervised-learning self-assembling functional peptides (SAFP145) dataset."""
  def __init__(self, x: np.ndarray, y: np.ndarray):
    """Create a supervised-learning self-assembling functional peptides (SAFP145) dataset.
    
      Args:
        x (np.ndarray): The SAFP145 input tokens [n_samples, 2, L].
        y (np.ndarray): The SAFP145 class labels [n_samples, n_objectives].
    """
    assert x.shape[0]==y.shape[0], f"Illegal `x` first dim != `y` first dim."
    assert x.shape[1]==2,          f"Illegal `x` second dim != 2."
    self.x, self.y = np.copy(x), np.copy(y)
  def __len__(self) -> int: return self.x.shape[0]
  def __getitem__(self, index) -> tuple[torch.LongTensor, torch.LongTensor]:
    return torch.tensor(self.x[index]).long(), torch.tensor(self.y[index]).long()
  def to_loader(self, batch_size: int, shuffle=True) -> TorchDataLoader:
    """Make data loader from the dataset."""
    def _collate_fn(_batch) -> dict[str, torch.LongTensor]:
      assert isinstance(_batch, list), f"Illegal non-list `_batch_list` to collate."
      return dict(seq=torch.stack(list(_ for _, __ in _batch), dim=0), 
                  cls=torch.stack(list(_ for __, _ in _batch), dim=0), )
    return TorchDataLoader(dataset=self, 
                           batch_size=batch_size, 
                           shuffle=shuffle, 
                           collate_fn=_collate_fn, )


class SupervisedSAFP145EpisodeSet(TorchDataset):
  """The supervised-learning self-assembling functional peptides (SAFP145) episode set."""
  def __init__(self, 
               x: np.ndarray, 
               y: np.ndarray, 
               num_episodes: int, 
               nums_ways:  tuple[int], 
               nums_shots: tuple[int], 
               rng: torch.Generator, 
               ) -> TorchDataLoader:
    """Create a supervised-learning self-assembling functional peptides (SAFP145) episode set.
    
      Args:
        x (np.ndarray): The input tokens [N_samples, 2, L], 2=(seq,nterm).
        y (np.ndarray): The class labels [N_samples, N_objectives].
        num_episodes (int): The number of batches / episodes.
        nums_ways  (tuple[int]): Per objective, the number of different classes in episode `N`.
        nums_shots (tuple[int]): Per objective, the number of samples per class in episode `K`.
        rng (torch.Generator): The random number generator, `torch.Generator().manual_seed(123)`.
    """
    assert x.shape[0]==y.shape[0],              f"Illegal `x` first dim != `y` first dim."
    self.x, self.y = np.copy(x), np.copy(y)
    self.episode_set = _d.MultiObjEpisodeSet(x=x,
                                             y=y,
                                             num_episodes=num_episodes,
                                             nums_ways   =nums_ways,
                                             nums_shots  =nums_shots,
                                             rng=rng, )
  def __len__(self) -> int: return self.episode_set.num_episodes
  def __getitem__(self, index: int) -> tuple[torch.LongTensor, torch.LongTensor, list[int]]:
    return self.episode_set.__getitem__(index=index)
  def to_loader(self) -> TorchDataLoader:
    """Make data loader from the episode set."""
    def _collate_fn(_batch) -> dict[str, typing.Union[torch.LongTensor, list[int]]]:
      assert isinstance(_batch, list), f"Illegal non-list `_batch_list` to collate."
      assert len(_batch)==1,           f"Illegal `len(_batch_list) != 1`."
      _seq, _cls, _split = _batch[0]
      return dict(seq=_seq, cls=_cls, split=_split)
    return TorchDataLoader(dataset=self, 
                           batch_size=1, 
                           collate_fn=_collate_fn, 
                           generator=self.episode_set.rng)


# Peptides utils. ..................................................................................
def parse_peptide_dataset(dat_dirs: list[str]) -> np.ndarray:
  """Parse the unlabeled peptides dataset.
  
    Args:
      dat_dirs (list[str]): The list of file directories to parse.

    Returns:
      x (np.ndarray): The input tokens [N_samples, 2, L], 2=(seq,nterm).
  """
  lines: list[str] = []
  for _ in dat_dirs:
    with open(_, 'r') as f:
      lines.extend(f.readlines())
  # find the max sequence length.
  seqlen = []
  for line in lines:
    seqlen.append(len(line.strip()))
  maxlen = max(seqlen)
  # process data.
  x = []
  for line in lines:
    tokens_seq    = list( map(lambda _: _u.token.AAS.get(_, np.nan), list(line.strip())) )
    tokens_nterms = list( _u.token.NTERMINALS.values() )
    for tokens_nterm in tokens_nterms:  # add all nterms.
      x_seq, x_nterm = np.zeros((maxlen, )), np.zeros((maxlen, ))
      x_seq[:len(tokens_seq)] = np.asarray(tokens_seq)
      x_nterm[0] = int(tokens_nterm)
      x.append((x_seq, x_nterm))
  return np.asarray(x)


# SAFP145 plus unlabeled peptides dataset. .........................................................
class SemisupervisedSAFP145EpisodeSet(TorchDataset):
  """The semisupervised-learning self-assembling functional peptides (SAFP145) plus unlabeled 
    peptides episode set.
  """
  def __init__(self, 
               x:           np.ndarray, 
               y:           np.ndarray, 
               x_unlabeled: np.ndarray, 
               num_episodes: int, 
               nums_ways:    tuple[int], 
               nums_shots:   tuple[int], 
               rng: torch.Generator, ):
    """Create a semisupervised-learning self-assembling functional peptides (SAFP145) plus unlabeled 
      peptides episode set.

      Args:
        x           (np.ndarray): The SAFP145 input tokens [n_samples, 2, L].
        y           (np.ndarray): The SAFP145 class labels [n_samples, n_objectives].
        x_unlabeled (np.ndarray): The unlabeled input tokens [m_samples, 2, L].
        num_episodes (int): The number of batches / episodes.
        nums_ways  (tuple[int]): Per objective, the number of different classes in episode `N`.
        nums_shots (tuple[int]): Per objective, the number of samples per class in episode `K`.
        rng (torch.Generator): The random number generator, `torch.Generator().manual_seed(123)`.
    """
    assert x.shape[0]==y.shape[0],              f"Illegal `x` first dim != `y` first dim."
    assert x.shape[0]<=x_unlabeled.shape[0],    f"Illegal `x` first dim > `x_unlabeled` first dim."
    assert x.shape[1]==x_unlabeled.shape[1]==2, f"Illegal `x` or `x_unlabeled` second dim != 2."
    self.x, self.y, self.x_unlabeled = np.copy(x), np.copy(y), np.copy(x_unlabeled)
    self.episode_set = _d.MultiObjEpisodeSet(x=x,
                                             y=y,
                                             num_episodes=num_episodes,
                                             nums_ways   =nums_ways,
                                             nums_shots  =nums_shots,
                                             rng=rng, )
  def __len__(self) -> int: return self.episode_set.num_episodes
  def __getitem__(self, index: tuple[int, list[int]],
                  ) -> tuple[torch.LongTensor, torch.LongTensor, list[int], torch.LongTensor]:
    ind_sup, ind_unsup = index
    x, y, split = self.episode_set.__getitem__(index=ind_sup)
    x_unlabeled = torch.tensor(self.x_unlabeled[ind_unsup, :, :]).long()
    return torch.vstack((x, x_unlabeled)), y, split
  def to_loader(self) -> TorchDataLoader:
    """Make data loader from the episode set."""
    def _collate_fn(_batch) -> dict[str, typing.Union[torch.LongTensor, list[int]]]:
      assert isinstance(_batch, list), f"Illegal non-list `_batch_list` to collate."
      assert len(_batch)==1,           f"Illegal `len(_batch_list) != 1`."
      _seq, _cls, _split = _batch[0]
      return dict(seq=_seq, cls=_cls, split=_split)
    sampler = _d.SemisupervisedEpisodeSampler(num_supervised_samples  =len(self.episode_set), 
                                              num_unsupervised_samples=self.x_unlabeled.shape[0], )
    return TorchDataLoader(dataset=self, 
                           batch_size=1, 
                           sampler=sampler, 
                           collate_fn=_collate_fn, 
                           generator=self.episode_set.rng, )
"""The preset data sets."""
# Authors: Zilin Song.

import typing
import numpy as np
import torch
from torch.utils.data import Sampler as TorchSampler, Dataset as TorchDataset


# Episode sets. ....................................................................................
class EpisodeSet(TorchDataset):
  """The few-shot learning `N`-way-`K`-shot episode set."""
  def __init__(self, 
               x: np.ndarray, 
               y: np.ndarray, 
               num_episodes: int, 
               num_ways:  int, 
               num_shots: int, 
               rng: torch.Generator, ):
    """Create a few-shot learning `N`-way-`K`-shot episode set.
    
      Args:
        x (np.ndarray): The input tokens [n_samples, ...].
        y (np.ndarray): The class labels [n_samples].
        num_episodes (int): The number of batches / episodes.
        num_ways     (int): The number of different classes in episode `N`.
        num_shots    (int): The number of samples per class in episode `K`.
        rng (torch.Generator): The random number generator, `torch.Generator().manual_seed(123)`.
    """
    assert len(x.shape)>=2, f"Illegal `x` dims < 2."
    assert len(y.shape)==1, f"Illegal `y` dims != 1."
    assert x.shape[0]==y.shape[0], f"Illegal inequal first dims for `x` and `y`."
    # unpack.
    self.x, self.y = np.copy(x), np.copy(y)
    # configs per episode.
    self.num_episodes, self.N, self.K = int(num_episodes), int(num_ways), int(num_shots)
    assert self.num_episodes>0,  f"Illegal `num_episodes` <= 0: {self.num_episodes}."
    assert self.N           >0,  f"Illegal `num_ways` <= 0: {self.N}."
    assert self.K           >0,  f"Illegal `num_shots` <= 0: {self.K}."
    # metadata.
    self.y_unique = np.unique(self.y)
    self.y_unique_number = self.y_unique.shape[0] # no. unique classes.
    self.y_unique_x_dict = list(map(lambda _: np.copy(self.x[self.y==_]), self.y_unique)) # x by y.
    assert self.N<=self.y_unique_number, f"Illegal `num_ways` > `num_classes`."
    self.metadata = dict(zip(self.y_unique, self.y_unique_x_dict))
    for k, x in self.metadata.items():
      assert self.K<=len(x), f"Illegal `num_shots`({self.K})>`num_samples`({len(x)}) in way `{k}`."
    # prng
    self.rng = rng
  def _one_way_k_shots(self, way: int) -> tuple[np.ndarray, np.ndarray]:
    """Gather `K` shots for the class `way`."""
    shots = self.metadata.get(int(way), None)
    shots_ind = torch.randperm(shots.shape[0], generator=self.rng)[:self.K].numpy()
    return np.copy(shots[shots_ind])
  def __len__(self) -> int: return self.num_episodes
  def __getitem__(self, index) -> tuple[torch.LongTensor, torch.LongTensor]:
    # select N ways.
    ways_ind = torch.randperm(self.y_unique_number, generator=self.rng)[:self.N].numpy()
    ways_sel = np.copy(self.y_unique[ways_ind]) # [N]
    # select K shots for each of the N ways.
    shots = np.asarray(list(map(self._one_way_k_shots, ways_sel.tolist()))) # x [N, K, ...]
    ways: np.ndarray = np.repeat(ways_sel[:, np.newaxis], self.K, axis=-1)  # y [N, 1] -> [N, K]
    # pack to episode.
    x = shots.reshape(self.N*self.K, *shots.shape[2:])  # [N*K, ...]
    y =  ways.reshape(self.N*self.K)                    # [N*K]
    return torch.tensor(x), torch.tensor(y)


class MultiObjEpisodeSet(TorchDataset):
  """The multi-objective few-shot learning `N`-way-`K`-shot episode set."""
  def __init__(self, 
               x: np.ndarray, 
               y: np.ndarray, 
               num_episodes: int, 
               nums_ways:    tuple[int], 
               nums_shots:   tuple[int], 
               rng: torch.Generator, ):
    """Create an multi-objective few-shot learning `N`-way-`K`-shot episode set.
    
      Args:
        x (np.ndarray): The input tokens [n_samples, ...].
        y (np.ndarray): The class labels [n_samples, n_objectives].
        num_episodes (int): The number of batches / episodes.
        nums_ways  (tuple[int]): Per objective, the number of different classes in episode `N`.
        nums_shots (tuple[int]): Per objective, the number of samples per class in episode `K`.
        rng (torch.Generator): The random number generator, `torch.Generator().manual_seed(123)`.
    """
    assert len(x.shape)>=2, f"Illegal `x` dims < 2."
    assert len(y.shape)==2, f"Illegal `y` dims != 2."
    assert x.shape[0]==y.shape[0], f"Illegal `x` first dim != `y` first dim."
    assert y.shape[1]==len(nums_ways),  f"Illegal inequal objectives with `nums_ways`."
    assert y.shape[1]==len(nums_shots), f"Illegal inequal objectives with `nums_shots`."
    # configs per episode.
    self.num_objectives = int(y.shape[1])
    self.num_episodes = int(num_episodes)
    self.Ns = nums_ways
    self.Ks = nums_shots
    self.ys = list(np.copy(y[:, _o]) for _o in range(y.shape[1]))
    # prng.
    self.rng = rng
    # ds per objective.
    init_fn = lambda _y, _n, _k: EpisodeSet(x= x, 
                                            y=_y, 
                                            num_episodes=num_episodes, 
                                            num_ways =_n, 
                                            num_shots=_k, 
                                            rng=self.rng, )
    self.metadata = tuple( map(init_fn, self.ys, self.Ns, self.Ks) )
  def __len__(self) -> int: return self.num_episodes
  def __getitem__(self, index) -> tuple[torch.LongTensor, torch.LongTensor, list[int]]:
    batch   = tuple(ds.__getitem__(index) for ds in self.metadata)  # [(xs0, ys0), ..., (xsn, ysn)]
    batch_x = tuple(_ for _, __ in batch)  # tuple([Ni*Ki, ...])
    batch_y = tuple(_ for __, _ in batch)  # tuple([Ni*Ki])
    split   = list(_.size(0) for _, __ in batch)  # [N0*K0, ..., Nn*Kn]
    # [sum(N0*K0, ..., Nn*Kn), ...], [sum(N0*K0, ..., Nn*Kn)], list(N0*K0, ..., Nn*Kn)
    return torch.concat(batch_x, dim=0).long(), torch.concat(batch_y, dim=0).long(), split


# Semisupervised data samplers. ....................................................................
class SemisupervisedEpisodeSampler(TorchSampler):
  """The data sampler for the semisupervised-learning episode set."""
  def __init__(self, num_supervised_samples: int, num_unsupervised_samples: int):
    """Create a data sampler for the semisupervised-learning episode set.

      Args:
        num_supervised_samples   (int): The number of samples in the   supervised episode set.
        num_unsupervised_samples (int): The number of samples in the unsupervised dataset.
      
      __iter__: (int, list[int]):
        returns the tuple of the supervised indice and the list of unsupervised indices.
    """
    assert int(num_supervised_samples)<=int(num_unsupervised_samples), \
      f"Illegal `num_safp145_samples` > `num_peptide_samples`."
    self._n_sup, self._n_unsup = int(num_supervised_samples), int(num_unsupervised_samples)
  def __iter__(self) -> typing.Iterator[tuple[int, list[int]]]:
    # compute the unsupervised sections for splitting.
    n_unsup_entries_perbatch = int(self._n_unsup//self._n_sup)
    n_unsup_entries_residual = int(self._n_unsup %self._n_sup)
    sections_unsup = np.ones((self._n_sup-1, ))*n_unsup_entries_perbatch  # minus 1 to remove last.
    sections_unsup[:n_unsup_entries_residual]+=1
    sections_unsup=list( int(_) for _ in np.cumsum(sections_unsup) )
    # permute the indices.
    inds_sup   = np.random.permutation(x=self._n_sup)
    inds_unsup = np.random.permutation(x=self._n_unsup)
    inds_unsup = np.split(inds_unsup, indices_or_sections=sections_unsup, axis=0)
    # pair the supervised indices and the unsupervised induces sets.
    inds = list( (inds_sup[_], inds_unsup[_].tolist()) for _ in range(self._n_sup) )
    yield from inds
  def __len__(self) -> int:
    return self._n_sup


def compute_class_weight(y_class: np.ndarray) -> torch.Tensor:
  """Compute the class weight `weight_yi = N(y) / N(y_unique) / N(yi)` by the class labels."""
  y_unique = np.unique(y_class)
  w_map_fn = lambda _y: float(y_class.shape[0] / y_unique.shape[0] / y_class[y_class==_y].shape[0])
  y_weight = list(map(w_map_fn, list(y_unique)))
  return torch.tensor(y_weight)


from peplearn.data import randseq, safp145
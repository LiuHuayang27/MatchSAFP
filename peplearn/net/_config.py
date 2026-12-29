"""Net configurations."""
# Authors: Zilin Song.


import abc
import typing
import pickle
import json

import torch


class NetCfg(abc.ABC):
  """The base class for module configurations."""
  
  def __repr__(self): 
    return str(self.__dict__)

  @classmethod
  def from_pkl(cls, pickle_file: str) -> typing.Self:
    """Deserializes the `NetConfig` at the directory `pickle_file`."""
    with open(pickle_file, 'rb') as f: 
      config: typing.Self = pickle.load(f)
    return config

  def to_pkl(self, pickle_file: str) -> dict:
    """Serializes the config instance to the directory `pickle_file`."""
    with open(pickle_file, 'wb') as f:
      pickle.dump(self, file=f)

  def to_json(self, json_file: str) -> str:
    """Serializes the config instance to a JSON string."""
    json_string = json.dumps(self.__dict__, default=lambda _: _.__dict__, indent=2, sort_keys=True)
    with open(json_file, 'w') as f:
      f.write(f"{json_string}\n")

  @abc.abstractmethod
  def create_net(self, **kwargs) -> torch.nn.Module:
    """Create an instance of the net configured by this configuration."""
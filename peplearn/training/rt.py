"""Trainer runtime."""
# Authors: Zilin Song.


import os
import sys
import logging
logging.basicConfig(format="%(levelname)s: %(asctime)s %(name)s | %(funcName)s(): %(message)s", 
                    datefmt="%y-%m-%d,%H:%M:%S", 
                    level=logging.INFO, 
                    stream=sys.stdout, )

import torch


class InfoLogger:
  """The persistent InfoLogger."""
  def __init__(self, name: str, file_dir: str):
    """Create a InfoLogger."""
    self._name = name
    self._file = open(file_dir, 'w')
  @property
  def name(self) -> str: return self._name
  def write(self, info: str) -> None:
    """Write the `info` to file."""
    self._file.write(info)
    self._file.flush()
  def close(self) -> None:
    """Close the InfoLogger."""
    self._file.close()


class MetricLogger:
  """The persistent MetricLogger."""
  def __init__(self, name: str):
    """Create a MetricLogger."""
    self._name: str = name
    self.reset()
  def reset(self) -> None:
    self._nbatch: int = 0.
    self._metric: torch.Tensor = 0.
  @property
  def name(self) -> str: return self._name
  def log(self, value: torch.Tensor) -> None:
    self._nbatch += 1
    self._metric += value
  def str(self) -> str:
    return f"{self.name} {self._metric/self._nbatch:>7.4f} | "


class TrainerRuntime:
  """The trainer runtime."""

  def __init__(self, who_am_i: str, work_dir: str):
    """Create a pipeline runtime manager.
    
      Args:
       whoami  (str): The identity string for this pipeline.
       workdir (str): The default directory for the pipeline i/o.
    """
    assert isinstance(who_am_i,  str), f"Illegal `whoami` type: {type(who_am_i)}."
    assert isinstance(work_dir, str), f"Illegal `workdir` type: {type(work_dir)}."
    self._whoami = who_am_i
    self._logger = logging.getLogger(name=self._whoami)
    self._logger.setLevel('INFO')
    self._workdir = work_dir
    # Persistent files.
    self.info_loggers:   list[  InfoLogger] = []
    self.metric_loggers: list[MetricLogger] = []
  
  @property
  def whoami(self) -> str: return self._whoami

  @property
  def logger(self) -> logging.Logger: return self._logger
  
  @property
  def workdir(self) -> str: return self._workdir
  
  def __enter__(self):
    self.mkdir(directory=self.workdir)
    self.logger.info(f"Executing at working directory: {self.workdir}.")
    self.logger.info(f"Executing trainer ...")
    return self
  
  def __exit__(self, exc_type, exc_value, exc_traceback) -> None:
    for log_file in self.info_loggers:
      log_file.close()
      self.logger.info((f"Checked out LOG file handler: {log_file.name}."))
    if not exc_type is None: # If there is an exception raised during Runtime.
      self.logger.info(f"Abnormal exit: Exception raised during Runtime !!!")
    else:
      self.logger.info(f"Normal exit: Done.")
  
  def mkdir(self, directory: str):
    """Create a directory in the file system."""
    try:
      os.makedirs(directory)
      self.logger.info(f"Directory created: {directory}.")
    except FileExistsError as e:
      self.logger.info(f"Directory already exists: {directory}.")
    return
  
  def todir(self, *filename: str):
    """Get the path of the file, absolute path discards all preceding filenames."""
    return os.path.join(self.workdir, *filename)

  def info_log(self, name: str, info: str) -> None:
    """Log the `info` to the `name` file. 
      During the life time of the `Runtime`, the `to_write` will be automatically appended to the 
      log if the file already exists.
    """
    if not name in [f.name for f in self.info_loggers]:
      info_logger = InfoLogger(name=name, file_dir=(file_dir:=self.todir(name)))
      self.info_loggers.append(info_logger)
      self.logger.info(f"Log info file: {file_dir} ; Handler: {name}.")
    for info_logger in self.info_loggers:
      if name == info_logger.name:
        info_logger.write(info=info)
        return
    raise RuntimeError(f"Handler `{name}` not found in `{[f.name for f in self.info_loggers]}`.")
  
  def metric_log(self, name: str, value: torch.Tensor) -> None:
    """Log the `value` to the `name` metric logger."""
    if not name in [f.name for f in self.metric_loggers]:
      metric_logger = MetricLogger(name=name)
      self.metric_loggers.append(metric_logger)
      self.logger.info(f"Log metric: `{name}` ; Handler: `{name}`.")
    for metric_logger in self.metric_loggers:
      if name == metric_logger.name:
        metric_logger.log(value=value)
        return
    raise RuntimeError(f"Handler `{name}` not found in `{[f.name for f in self.metric_loggers]}`.")
  
  def metrics_stat(self, name_prefix: str = '') -> str:
    """Stat of all metric logger with logger names leading by `prefix`."""
    info = ''
    for metric_logger in self.metric_loggers:
      if metric_logger.name.startswith(name_prefix) == True:
        info += metric_logger.str()
    return info
  
  def metrics_reset(self, name_prefix: str = '') -> None:
    """Reset all metrics logger."""
    for metric_logger in self.metric_loggers:
      if metric_logger.name.startswith(name_prefix) == True:
        metric_logger.reset()
      # self.logger.info(f"Reset metric logger: `{metric_logger.name}`.")
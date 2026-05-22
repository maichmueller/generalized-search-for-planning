from __future__ import annotations

import copy
import functools
import hashlib
import inspect
import os
import pathlib
import random
import re
import time
from collections import deque
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from functools import singledispatch
from inspect import signature
from pathlib import Path
from typing import Any, Callable, Iterable, List, Reversible, Tuple, Union

import networkx as nx
import torch
from torch_geometric.data import Batch

import xmimir as xmi
from plangolin.logging_setup import get_logger


def get_colors(graph: nx.Graph):
    return sorted(set(graph[node]["color"].value for node in graph))


def get_device_cuda_if_possible(device_id: int | None = None) -> torch.device:
    if torch.cuda.is_available():
        if device_id is not None and device_id < torch.cuda.device_count():
            return torch.device(f"cuda:{device_id}")
        elif device_id is not None:
            raise ValueError(
                f"Requested CUDA device {device_id}, but only {torch.cuda.device_count()} are available."
            )
    return torch.device("cuda")


@contextmanager
def stream_context(stream):
    if stream is not None:
        with torch.cuda.stream(stream):
            yield
    else:
        with nullcontext():
            yield


def time_delta_now(previous: float) -> str:
    return ftime(time.time() - previous)


def ftime(seconds: float) -> str:
    delta = (
        timedelta(seconds=int(seconds)) if seconds >= 60 else timedelta(seconds=seconds)
    )

    if delta.days > 0:
        return str(delta) + "d"
    if delta.seconds >= 3600:
        return str(delta) + "h"
    if delta.seconds >= 60:
        return str(delta)[2:] + "m"
    if delta.seconds >= 1:
        return str(delta.seconds) + "s"
    if delta.microseconds > 1000:
        return str(delta.microseconds // 1000) + "ms"
    return str(delta.microseconds) + "us"


def broadcastable(shape1: Reversible[int], shape2: Reversible[int]):
    for a, b in zip(reversed(shape1), reversed(shape2)):
        if a != b and a != 1 and b != 1:
            return False
    return True


def import_all_from(
    directory: Path | str, domain_filename: str = "domain"
) -> Tuple[xmi.XDomain, List[xmi.XProblem]]:
    """
    Import all pddl-problems and their domain from a directory.
    :param directory: The directory in which both problems and domain-file are located.
    :param domain_filename: The exact file name (without suffix) of the domain-file
    :return: A tuple of domain and list of problems.
    """
    directory = Path(directory)
    assert directory.is_dir(), str(directory)
    domain_file = (directory / domain_filename).with_suffix(".pddl")
    if not domain_file.exists():
        ValueError(f"Could not find domain file at {domain_file}")
    return import_problems(directory, domain_file)


def import_problems(
    directory: pathlib.Path | str, domain_filepath: Path
) -> Tuple[xmi.XDomain, List[xmi.XProblem]]:
    directory: pathlib.Path = Path(directory)
    assert directory.is_dir(), str(directory)

    problems: List[xmi.XProblem] = []
    files = list(filter(lambda fp: fp != domain_filepath, directory.glob("*.pddl")))
    if not files:
        raise ValueError(f"No problems found in {directory}")
    for file in files:
        try:
            domain, problem = xmi.parse(
                str(domain_filepath.absolute()), str(file.absolute())
            )
            assert problem is not None
            problems.append(problem)
        except (ValueError, AssertionError) as e:
            get_logger(__name__).warning(
                f"Skipped {file} while parsing problems: " + str(e)
            )

    return domain, problems


class KeyAwareDefaultDict(dict):
    def __init__(self, default_factory: Callable[[Any], Any], *args, **kwargs):
        if not callable(default_factory):
            raise TypeError("default_factory must be a callable")
        self.default_factory = default_factory
        super().__init__(*args, **kwargs)

    def __missing__(self, key):
        # Generate the default value using the key
        value = self.default_factory(key)
        self[key] = value  # Store the value in the dictionary
        return value


def env_aware_cpu_count(ignore_slurm: bool = False) -> int:
    """
    Returns the number of CPUs available on the machine.
    :return: Number of CPUs
    """
    return int(
        os.cpu_count()
        if ignore_slurm
        else os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())
    )


def env_aware_torch_devices(
    ignore_slurm: bool = False, include_cpu_fallback: bool = False
) -> list[torch.device]:
    """Return the list of torch devices visible to this process.

    The result honours common environment-based constraints such as
    ``CUDA_VISIBLE_DEVICES`` and Slurm GPU reservations. Apple MPS devices are
    added when available. Set ``include_cpu_fallback`` to preserve backward
    compatibility in contexts where at least one device should always be
    returned.
    """

    devices: list[torch.device] = []

    devices.extend(_available_cuda_devices(ignore_slurm=ignore_slurm))

    if torch.mps.is_available():
        devices.append(torch.device("mps"))

    if not devices and include_cpu_fallback:
        devices.append(torch.device("cpu"))

    return devices


def _available_cuda_devices(ignore_slurm: bool) -> list[torch.device]:
    if not torch.cuda.is_available():
        return []

    indices, remap, explicit_empty = _resolve_cuda_constraints(
        ignore_slurm=ignore_slurm
    )

    count = torch.cuda.device_count()
    if count == 0 or explicit_empty:
        return []

    if indices is None:
        visible_indices = list(range(count))
    elif remap:
        visible_indices = list(range(min(len(indices), count)))
        if not visible_indices and count:
            visible_indices = list(range(count))
    else:
        visible_indices = [idx for idx in indices if 0 <= idx < count]
        if not visible_indices and indices:
            max_len = min(len(indices), count)
            visible_indices = list(range(max_len))

    return [torch.device(f"cuda:{idx}") for idx in visible_indices]


def _resolve_cuda_constraints(
    ignore_slurm: bool = False,
) -> tuple[list[int] | None, bool, bool]:
    visible_envs = (
        ("CUDA_VISIBLE_DEVICES", True),
        ("ROCR_VISIBLE_DEVICES", True),
        ("HIP_VISIBLE_DEVICES", True),
        ("NVIDIA_VISIBLE_DEVICES", True),
    )

    for key, remap in visible_envs:
        raw = os.environ.get(key)
        if raw is None:
            continue
        raw = raw.strip()
        if raw == "":
            return [], remap, True
        lowered = raw.lower()
        if lowered in {"none", "no", "off"}:
            return [], remap, True
        parsed = _parse_device_spec(raw)
        if parsed is not None:
            return parsed, remap, False
        return None, remap, False

    if not ignore_slurm:
        slurm_list_envs = (
            "SLURM_STEP_GPUS",
            "SLURM_JOB_GPUS",
            "SLURM_GPUS",
        )
        for key in slurm_list_envs:
            raw = os.environ.get(key)
            if raw is None:
                continue
            raw = raw.strip()
            if raw == "":
                return [], False, True
            parsed = _parse_device_spec(raw)
            if parsed is not None:
                return parsed, False, False

        slurm_count_envs = (
            "SLURM_GPUS_PER_TASK",
            "SLURM_GPUS_ON_NODE",
        )
        for key in slurm_count_envs:
            raw = os.environ.get(key)
            if raw is None:
                continue
            count = _parse_first_int(raw)
            if count is not None and count >= 0:
                return list(range(count)), False, False

    return None, False, False


def _parse_device_spec(raw: str) -> list[int] | None:
    tokens = re.findall(r"\d+(?:-\d+)?", raw)
    if not tokens:
        return None

    indices: list[int] = []
    for token in tokens:
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            try:
                start = int(start_s)
                end = int(end_s)
            except ValueError:
                continue
            step = 1 if end >= start else -1
            indices.extend(range(start, end + step, step))
        else:
            try:
                indices.append(int(token))
            except ValueError:
                continue
    return indices if indices else None


def _parse_first_int(raw: str) -> int | None:
    match = re.search(r"\d+", raw)
    return int(match.group()) if match else None


def persistent_hash(data: Iterable[Any], sep: str = ",") -> str:
    """
    When saving to disk under a hash folder name, you need to use a stable hash.
    The builtin function `hash` is deterministic only WITHIN the same execution of the interpreter.
    It is not guaranteed to be the same across different runs/platforms/python-versions.
    """
    sha1 = hashlib.sha1(str.encode(sep.join(str(d) for d in data)))
    metadata_hash_hexa = sha1.hexdigest()
    return str(metadata_hash_hexa)


@functools.wraps
def copy_return(func):
    """
    Decorator to copy the return value of a function.
    This is useful for functions that return a tensor, as it ensures that the tensor is copied to the CPU.
    """

    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        if hasattr(result, "clone") and callable(result.clone):
            return result.clone()
        else:
            copy.copy(result)
        return result

    return wrapper


@singledispatch
def num_nodes_per_entry(
    data: Batch, node_type: str = None
) -> dict[str, torch.Tensor] | torch.Tensor:
    """
    Returns the number of nodes per graph-entry in the batch.

    :param data: The batch of graphs.
    :param node_type: The node type to count. If None, counts all node types.
    """
    if hasattr(data, "batch_dict"):
        batch_dict = data.batch_dict
        if node_type is None:
            return {
                ntype: _num_nodes_per_entry(batch[ntype])
                for ntype, batch in batch_dict.items()
            }
        else:
            return _num_nodes_per_entry(batch_dict[node_type])
    elif hasattr(data, "batch"):
        return _num_nodes_per_entry(data.batch)
    else:
        raise ValueError("No batch attribute found in data")


@num_nodes_per_entry.register
def _num_nodes_per_entry(batch: torch.Tensor) -> torch.Tensor:
    num_entries = batch.max() + 1
    out = torch.zeros(
        num_entries,
        dtype=torch.long,
        device=batch.device,
    )
    return out.scatter_add_(0, batch, torch.ones_like(batch, dtype=torch.long))


def to_batch_index(counts: torch.Tensor) -> torch.Tensor:
    assert counts.dim() == 1
    return torch.repeat_interleave(
        torch.arange(len(counts), device=counts.device), counts
    ).long()  # scatter indices need to be long


@singledispatch
def tolist(input_, **kwargs) -> List:
    return list(input_)


@tolist.register(list)
def _(input_: list, *, ensure_copy: bool = False, **kwargs) -> List:
    if ensure_copy:
        return input_.copy()
    return input_

@tolist.register(Batch)
def _(input_: Batch, **kwargs) -> List:
    return input_.to_data_list()


def as_forwarding_args(func, args, kwargs, defaults: dict[str, Any] | None = None):
    """
    Given a function and some args/kwargs, bind them to the function's signature
    and return a BoundArguments object with all defaults applied.
    This is useful for forwarding arguments to another function while ensuring
    that all required arguments are provided and defaults are used where necessary.
    It also avoids the issue of passing some arguments double (e.g. in args and kwargs) when passing
    defaults for missing arguments.

    Example:
        >>> class MyParentClass:
        >>>    def __init__(self, some_arg, another_arg=10):
        >>>        pass
        >>>
        >>> class MyChildClass(MyParentClass):
        >>>    def __init__(self, *args, **kwargs):
        >>>        bound_args = as_forwarding_args(MyParentClass.__init__, args, kwargs, defaults={"some_arg": 42})
        >>>        super().__init__(*bound_args.args, **bound_args.kwargs)

    """
    parent_sig = signature(func)
    kwargs = (defaults or {}) | kwargs
    bound_args = parent_sig.bind_partial(*args, **kwargs)
    bound_args.apply_defaults()
    return bound_args


def forward_kwargs(fn, kwargs):
    sig = inspect.signature(fn)
    # prefilter to avoid TypeError on unknown keys
    allowed = {k: v for k, v in kwargs.items() if k in sig.parameters}
    bound = sig.bind_partial(**allowed)
    # prop positional-only and *args entries just in case
    result = {
        k: v
        for k, v in bound.arguments.items()
        if k in sig.parameters
        and sig.parameters[k].kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
            inspect.Parameter.VAR_KEYWORD,
        )
    }
    return result


def return_true(*args, **kwargs) -> bool:
    return True


def identity(x: Any) -> Any:
    """
    Identity function that returns the input unchanged.
    Useful as a default function argument.
    """
    return x


@contextmanager
def monkeypatch(obj, attribute_name, new_value):
    """
    Like pytest's monkeypatch, but as a context manager.
    """
    old_value = getattr(obj, attribute_name)
    try:
        setattr(obj, attribute_name, new_value)
        yield
    finally:
        setattr(obj, attribute_name, old_value)


@contextmanager
def monkeypatches(obj, attribute_names, new_values):
    """
    Like pytest's monkeypatch, but as a context manager.
    """
    old_values = [getattr(obj, attribute_name) for attribute_name in attribute_names]
    try:
        for attribute_name, new_value in zip(attribute_names, new_values):
            setattr(obj, attribute_name, new_value)
        yield
    finally:
        for attribute_name, old_value in zip(attribute_names, old_values):
            setattr(obj, attribute_name, old_value)


class ProbabilisticBuffer:
    """
    A fixed-size buffer that acts like a queue, but when full
    each new append has a 1/capacity chance to replace a random element.
    """

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.capacity = capacity
        self._buffer = deque()

    def append(self, item):
        """
        Add an item to the buffer.
        - If buffer not yet full: enqueue it.
        - If full: with probability 1/self.capacity, replace one random element.
        """
        if len(self._buffer) < self.capacity:
            self._buffer.append(item)
        else:
            if random.random() < 1 / self.capacity:
                self._buffer.pop()
                self._buffer.append(item)

    def pop(self):
        """
        Remove and return the oldest item. Raises IndexError if empty.
        """
        return self._buffer.popleft()

    def __len__(self):
        return len(self._buffer)

    def __iter__(self):
        return iter(self._buffer)

    def __repr__(self):
        return f"{self.__class__.__name__}(capacity={self.capacity}, buffer={list(self._buffer)})"


class DummyPbar:
    def __init__(self, *args, **kwargs):
        pass

    def update(self, *args, **kwargs):
        pass

    def set_description(self, *args, **kwargs):
        pass

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


class OnlineAverageCounter:
    def __init__(self, window_size: int | None = None):
        self.avg = 0
        self.count = 0
        self.window_size = window_size
        self.values = deque([0], maxlen=window_size or 1)

    def update(self, value):
        if self.window_size is None:
            self.avg = (self.avg * self.count + value) / (self.count + 1)
        elif (count := len(self.values)) < self.window_size:
            self.avg = (self.avg * count + value) / (count + 1)
        else:
            self.avg = (self.avg * count + value - self.values[0]) / (count + 1)
        self.values.append(value)
        self.count += 1

    def last(self):
        return self.values[-1]

    def __call__(self):
        return self.avg
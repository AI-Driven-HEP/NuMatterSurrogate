"""Load and split one- and two-angle probability tables."""
import json

import numpy as np
import torch


def read_table(path, n_angles):
    names = ("theta12_deg", "theta13_deg")[:n_angles] + ("omega12_eV", "eta_deg")
    with np.load(path, allow_pickle=False) as data:
        axes = {name: torch.from_numpy(data[name]).double() for name in names}
        maps = torch.from_numpy(data["I1"])
        meta = json.loads(data["metadata_json"].item())
    if (tuple(meta["axis_order"]) != names or
            tuple(maps.shape) != tuple(len(axis) for axis in axes.values()) or
            len(axes["theta12_deg"]) < 4):
        raise ValueError("Invalid lookup shape or axis order")
    for axis in axes.values():
        if axis.ndim != 1 or not torch.isfinite(axis).all() or not (axis.diff() > 0).all():
            raise ValueError("Lookup axes must be finite and strictly increasing")
    if not torch.isfinite(maps).all():
        raise ValueError("Lookup contains non-finite maps")
    return axes, maps.flatten(start_dim=n_angles), meta


def split(count):
    val = torch.arange(2, count - 1, 5)
    train = torch.ones(count, dtype=torch.bool)
    train[val] = False
    return train.nonzero(as_tuple=True)[0], val

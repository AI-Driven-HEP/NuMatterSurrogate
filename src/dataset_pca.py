"""Training grids and off-grid validation maps for the PCA surrogates."""
import hashlib
import json

import numpy as np
import torch

GRIDS = {"pca1": ("10", "100", "1000"), "pca2": ("10x5", "20x5", "100x20")}
DEFAULT = {"pca1": "100", "pca2": "20x5"}
IMAGE = ("omega12_eV", "eta_deg")
DENSITY = "f786a38c58de25377861899d4834b8546d7fad45398c4bab16e6f81447f07653"


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def training_axes(grid):
    """Select nearest parent indices, including the endpoints."""
    def nodes(low, high, size, count):
        return np.linspace(low, high, size)[np.rint(np.linspace(0, size - 1, count)).astype(int)]

    if grid in GRIDS["pca1"]:
        return {"theta12_deg": nodes(30., 40., 1000, int(grid))}
    if grid in GRIDS["pca2"]:
        return {"theta12_deg": nodes(30., 40., 100, int(grid.split("x")[0])),
                "theta13_deg": nodes(7.5, 9.5, 20, int(grid.split("x")[1]))}
    raise ValueError(f"Unknown PCA grid {grid}")


def validation_axes(n_angles):
    """The same off-grid validation points are used for each training grid."""
    if n_angles == 1:
        return {"theta12_deg": 30. + 10. * (4 * np.arange(100) + 1) / 400}
    return {"theta12_deg": 30. + 10. * (4 * np.arange(20) + 1) / 80,
            "theta13_deg": 7.5 + 2. * (4 * np.arange(5) + 1) / 20}


def image_axes():
    return {"omega12_eV": np.linspace(6e-5 / (2e6 * 20), 9e-5 / (2e6 * 5), 192),
            "eta_deg": np.linspace(0., 95., 192)}


def check_axes(axes, grid):
    expected = {**training_axes(grid), **image_axes()}
    if axes.keys() != expected.keys():
        raise ValueError(f"Incorrect axes for {grid}")
    for name, nodes in expected.items():
        if axes[name].shape != nodes.shape or not np.allclose(axes[name], nodes, rtol=1e-13, atol=0):
            raise ValueError(f"Incorrect {name} nodes for grid {grid}")


def check_physics(meta, n_angles):
    if (meta["max_radial_step_km"] != 5 or meta["detector_depth_km"] != 1
            or meta["density_profile_sha256"] != DENSITY
            or (n_angles == 1 and meta["theta13_deg"] != 8.62)):
        raise ValueError("Incompatible Earth profile, depth, radial step or fixed mixing angle")


def read_table(path, n_angles, grid=None):
    names = ("theta12_deg", "theta13_deg")[:n_angles] + IMAGE
    with np.load(path, allow_pickle=False) as data:
        axes = {name: torch.from_numpy(data[name]).double() for name in names}
        maps = torch.from_numpy(data["I1"])
        meta = json.loads(data["metadata_json"].item())
    actual = "x".join(str(len(axes[k])) for k in names[:n_angles])
    check_axes(axes, grid or actual)
    check_physics(meta, n_angles)
    if (maps.dtype != torch.float32 or tuple(meta["axis_order"]) != names or maps.shape != tuple(map(len, axes.values()))
            or not torch.isfinite(maps).all()):
        raise ValueError("Invalid training maps or axis order")
    return axes, maps.flatten(start_dim=n_angles), meta


def read_validation(path, axes, parent=None):
    """Accept the original paper NPZ format. Reject swapped roles and altered grids."""
    n = 2 if "theta13_deg" in axes else 1
    expected = validation_axes(n)
    with np.load(path, allow_pickle=False) as data:
        if data["role"].item() != "validation":
            raise ValueError(f"{path} is not the validation reference")
        if "physics_json" in data:
            check_physics(json.loads(data["physics_json"].item()), n)
        elif n == 1 or "parent_sha256" not in data:
            raise ValueError("Missing reference physics or parent identifier")
        if parent and "parent_sha256" in data and data["parent_sha256"].item() != parent:
            raise ValueError("Incompatible reference parent")
        for key in IMAGE:
            if not np.array_equal(data[key], axes[key].numpy()):
                raise ValueError(f"Incompatible {key} grid")
        for key, nodes in expected.items():
            if not np.array_equal(data[key], nodes) or np.intersect1d(nodes, axes[key]).size:
                raise ValueError(f"Incorrect or overlapping {key} in validation")
        maps = torch.from_numpy(data["I1"])
    shape = (*map(len, expected.values()), 192, 192)
    if maps.shape != shape or maps.dtype != torch.float64 or not torch.isfinite(maps).all():
        raise ValueError(f"Expected finite float64 validation maps of shape {shape}")
    nodes = [torch.from_numpy(a) for a in expected.values()]
    query = nodes[0][:, None] if n == 1 else torch.cartesian_prod(*nodes)
    return query, maps.reshape(100, -1)

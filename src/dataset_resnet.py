import numpy as np
import torch
from torch.utils.data import TensorDataset


def paper_grid():
    return np.array([(theta, dm) for theta in np.linspace(30., 40., 21)
                     for dm in np.linspace(6e-5, 9e-5, 21)])


def load_samples(input_file):
    """Read physical parameters and the original I_i maps in NCHW order."""
    with np.load(input_file) as data:
        params = torch.from_numpy(data["param"].astype(np.float32))
        maps = torch.from_numpy(data["U_Evol"].astype(np.float32))

    if params.ndim != 2 or params.shape[1] != 2:
        raise ValueError("param must have shape (N, 2)")
    if maps.shape != (len(params), 192, 192, 3):
        raise ValueError("U_Evol must have shape (N, 192, 192, 3)")
    if not torch.isfinite(params).all() or not torch.isfinite(maps).all():
        raise ValueError("param and U_Evol must contain finite values")
    return TensorDataset(params, maps.permute(0, 3, 1, 2))


def split_indices(n_samples, seed):
    """Use the same 80/20 split procedure as the original dataset builder."""
    n_val = int(0.2 * n_samples)
    if not n_val:
        raise ValueError("At least five parameter points are required for an 80/20 split")
    indices = torch.from_numpy(np.random.default_rng(seed).permutation(n_samples))
    return indices[n_val:], indices[:n_val]


# ============================================================
# Normalization
# ============================================================

def normalize_parameters(theta12, dm21):
    """
    Normalize the parameters to approximately [-1, 1].

    theta12 : degrees
    dm21    : eV^2
    """

    theta12_min = 30.0
    theta12_max = 40.0

    dm21_min = 6.0e-5
    dm21_max = 9.0e-5

    theta12_norm = (
        2.0 * (theta12 - theta12_min)
        / (theta12_max - theta12_min)
        - 1.0
    )

    dm21_norm = (
        2.0 * (dm21 - dm21_min)
        / (dm21_max - dm21_min)
        - 1.0
    )

    return theta12_norm, dm21_norm

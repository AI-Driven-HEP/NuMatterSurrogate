"""Coefficient network and map reconstruction for the two-flavor PCA surrogates."""
import math

import torch
from torch import nn


def vacuum(angles, fixed_theta13):
    if fixed_theta13 is not None:
        return math.cos(math.radians(fixed_theta13))**2 * torch.deg2rad(angles).cos().square()
    return torch.deg2rad(angles).cos().square().prod(dim=1, keepdim=True)


def network(width, rank, n_angles):
    return nn.Sequential(nn.Linear(n_angles, width), nn.Tanh(), nn.Linear(width, width),
                         nn.Tanh(), nn.Linear(width, rank)).double()


def scaled_theta(theta, bounds):
    return (2 * (theta - bounds[0]) / (bounds[1] - bounds[0]) - 1)


def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = network(ckpt["width"], len(ckpt["basis"]), ckpt["bounds"][0].numel())
    model.load_state_dict(ckpt["model"])
    return ckpt, model.eval()


@torch.inference_mode()
def predict(ckpt, model, theta):
    bounds = ckpt["bounds"]
    theta = torch.as_tensor(theta, dtype=torch.float64)
    if theta.ndim != 2 or theta.shape[1] != bounds[0].numel():
        raise ValueError("Expected one row of mixing angles per prediction")
    if not (torch.isfinite(theta) & (theta >= bounds[0]) & (theta <= bounds[1])).all():
        raise ValueError("Prediction angles must be within the training range")
    coeff = model(scaled_theta(theta, bounds)) * ckpt["coeff_scale"] + ckpt.get("coeff_mean", 0.)
    maps = vacuum(theta, ckpt.get("theta13_deg")) + ckpt["mean"] + coeff @ ckpt["basis"]
    axes = ckpt["axes"]
    return maps.reshape(-1, len(axes["omega12_eV"]), len(axes["eta_deg"]))

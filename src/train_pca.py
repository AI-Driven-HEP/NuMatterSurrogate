"""Train the one- and two-angle PCA surrogates."""
import torch

from src.dataset_pca import read_table, split
from src.pca_surrogate import network, predict, scaled_theta, vacuum


def fit_pca(residual, rank):
    """Snapshot SVD. Form the smaller angle-by-angle Gram matrix in float64."""
    mean = residual.mean(0)
    residual -= mean
    eigenvalues, vectors = torch.linalg.eigh(residual @ residual.T)
    singular = eigenvalues.flip(0).clamp_min(0).sqrt()
    usable = int((singular > singular[0] * 1e-7).sum())
    if not 1 <= rank <= usable:
        raise ValueError(f"Requested rank {rank}, but only {usable} modes are numerically resolved")
    basis = (vectors[:, -rank:].flip(1).T @ residual) / singular[:rank, None]
    coeff = residual @ basis.T
    return mean, basis, coeff, singular


def train(table, output_dir, n_angles, epochs, seed):
    """Fit the basis and coefficient MLP, holding out every fifth interior theta12."""
    torch.manual_seed(seed)
    axes, maps, meta = read_table(table, n_angles)
    theta12 = axes["theta12_deg"]
    train_idx, val_idx = split(len(theta12))
    if n_angles == 1:
        angles = theta12[:, None]
        fixed = float(meta["theta13_deg"])
    else:
        angles = torch.cartesian_prod(theta12, axes["theta13_deg"]).reshape(len(theta12), -1, 2)
        fixed = None
    x = angles[train_idx].reshape(-1, n_angles)
    val_x = angles[val_idx].reshape(-1, n_angles)
    target = maps[val_idx].reshape(len(val_x), -1).double()
    residual = maps[train_idx].reshape(len(x), -1).double() - vacuum(x, fixed)
    rank = 7 if n_angles == 1 else 10
    mean, basis, coeff, _ = fit_pca(residual, rank)
    scale = coeff.std(dim=0, correction=0)
    center = coeff.mean(dim=0)
    weights = scale.square() / scale.square().sum()
    z = (coeff - center) / scale
    bounds = x[[0, -1]]
    model = network(32, rank, n_angles)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=40)
    checkpoint = dict(width=32, basis=basis, mean=mean, bounds=bounds, axes=axes,
                      coeff_scale=scale, coeff_mean=center, theta13_deg=fixed)
    output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        error = model(scaled_theta(x, bounds)) - z
        loss = (weights * error.square()).sum(dim=1).mean()
        loss.backward()
        optimizer.step()
        estimate = predict(checkpoint, model, val_x).flatten(1)
        rmse = (estimate - target).square().mean().sqrt().item()
        scheduler.step(rmse)
        if rmse < best:
            best = rmse
            tmp = output_dir / "best.pt.tmp"
            torch.save(dict(checkpoint, model=model.state_dict(), epoch=epoch, val_rmse=rmse), tmp)
            tmp.replace(output_dir / "best.pt")
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            print(f"Epoch {epoch} | validation RMSE {rmse:.3e} | best {best:.3e}")
    if not best < float("inf"):
        raise RuntimeError("Training finished without a finite validation RMSE")

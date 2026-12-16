"""Train the one- and two-angle PCA surrogates."""
import json

import torch

from src.dataset_pca import digest, read_validation, read_table
from src.pca_surrogate import network, scaled_theta, vacuum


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


def schedule(grid):
    """Epoch limit and early stopping patience in the archived paper runs."""
    if grid == "1000":
        return 35000, 35000
    return (35000 if "x" in grid else 25000), 100


def train(table, validation, output_dir, grid, epochs, seed):
    if (output_dir / "best.pt").exists():
        raise FileExistsError(f"Choose a new training directory instead of {output_dir}")
    torch.manual_seed(seed)
    n = 2 if "x" in grid else 1
    rank = 10 if n == 2 else 7
    _, patience = schedule(grid)
    axes, maps, meta = read_table(table, n, grid)
    table_hash = digest(table)
    parent = meta.get("parent_sha256", table_hash if grid == "100x20" else None)
    if meta.get("regenerated"):
        # A rebuilt table has a different file hash even on the same physical grid.
        parent = None
    val_x, target = read_validation(validation, axes, parent)
    theta12 = axes["theta12_deg"]
    fixed = meta["theta13_deg"] if n == 1 else None
    x = theta12[:, None] if n == 1 else torch.cartesian_prod(theta12, axes["theta13_deg"])
    bounds = x[[0, -1]]
    residual = maps.reshape(len(x), -1).double()
    del maps
    residual -= vacuum(x, fixed)
    mean, basis, coeff, _ = fit_pca(residual, rank)
    del residual
    center = coeff.mean(0)
    scale = coeff.std(dim=0, correction=0)
    if not (torch.isfinite(scale) & (scale > 0)).all():
        raise ValueError("Invalid training coefficient scales")
    weights = scale.square() / scale.square().sum()
    z = (coeff - center) / scale
    train_input = scaled_theta(x, bounds)
    val_input = scaled_theta(val_x, bounds)
    val_offset = vacuum(val_x, fixed)
    model = network(32, rank, n)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=40)
    checkpoint = dict(width=32, rank=rank, basis=basis, mean=mean, bounds=bounds, axes=axes,
                      coeff_scale=scale, coeff_mean=center, grid=grid, loss="weighted",
                      training_map_count=len(x), validation_count=len(val_x),
                      table_sha256=table_hash, validation_sha256=digest(validation),
                      seed=seed, early_stop_patience=patience, epochs=epochs)
    if n == 1:
        checkpoint.update(theta13_deg=fixed, train_indices=torch.arange(len(x)),
                          validation_indices=torch.empty(0, dtype=torch.long))
    else:
        checkpoint.update(train12=torch.arange(len(theta12)), train13=torch.arange(len(axes["theta13_deg"])),
                          reference_parent_sha256=parent)
    output_dir.mkdir(parents=True, exist_ok=True)
    best, best_epoch = float("inf"), 0
    print(f"{len(x)} training maps, {len(val_x)} off-grid validation maps, rank {rank}")
    with (output_dir / "training.jsonl").open("x", buffering=1) as log:
        config = {k: v for k, v in checkpoint.items() if isinstance(v, (str, int, float))}
        print(json.dumps(dict(config, event="run_start", cpu_threads=torch.get_num_threads())), file=log)
        for epoch in range(1, epochs + 1):
            optimizer.zero_grad(set_to_none=True)
            loss = (weights * (model(train_input) - z).square()).sum(dim=1).mean()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                estimate = model(val_input) * scale + center
                error = val_offset + mean + estimate @ basis - target
                rmse = error.square().mean().sqrt().item()
            if not 0 <= rmse < float("inf"):
                raise RuntimeError("Nonfinite validation RMSE")
            if rmse < best:
                best, best_epoch = rmse, epoch
                scores = {"rmse_I1": rmse, "max_abs_I1": error.abs().max().item()}
                tmp = output_dir / "best.pt.tmp"
                torch.save(dict(checkpoint, model=model.state_dict(), epoch=epoch, validation=scores), tmp)
                tmp.replace(output_dir / "best.pt")
            print(json.dumps(dict(epoch=epoch, weighted_coefficient_mse=loss.item(),
                                  validation_rmse_I1=rmse, lr=optimizer.param_groups[0]["lr"])), file=log)
            scheduler.step(rmse)
            if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
                print(f"Epoch {epoch} | validation RMSE {rmse:.3e} | best {best:.3e}")
            if epoch - best_epoch >= patience:
                break
    print(f"Best epoch {best_epoch}, validation RMSE {best:.7e}")

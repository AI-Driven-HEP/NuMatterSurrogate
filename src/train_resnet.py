import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.dataset_resnet import load_samples, split_indices
from src.resnet_surrogate import VacuumResidualSurrogate


LATENT_WEIGHT = 0.01
# Express the physical sum error in units of one percentage point.
SUM_SCALE = 0.01


def run_epoch(model, loader, device, sum_weight, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(4, device=device)

    with torch.set_grad_enabled(training):
        for x, probabilities in loader:
            x = x.to(device)
            probabilities = probabilities.to(device)
            pred, target, latent, target_latent = model.training_outputs(x, probabilities)
            image_loss = F.mse_loss(pred, target)
            latent_loss = F.mse_loss(latent, target_latent)
            physical = model.restore(x, pred)
            sum_mse = (physical.sum(dim=1) - 1).square().mean()
            loss = image_loss + LATENT_WEIGHT * latent_loss + sum_weight * sum_mse / SUM_SCALE**2

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            totals += len(x) * torch.stack((loss, image_loss, latent_loss, sum_mse)).detach()

    return (totals / len(loader.dataset)).tolist()


def train(sample_file, output_dir, epochs, batch_size, seed, device, sum_weight):
    torch.manual_seed(seed)
    dataset = load_samples(sample_file)
    train_indices, val_indices = split_indices(len(dataset), seed)
    train_loader = DataLoader(Subset(dataset, train_indices.tolist()),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_indices.tolist()), batch_size=batch_size)

    model = VacuumResidualSurrogate()
    x, probabilities = dataset.tensors
    model.fit_residual_stats(x[train_indices], probabilities[train_indices])
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=10)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_model.pt"
    if checkpoint_path.exists() or (output_dir / "epoch_569.pt").exists():
        raise FileExistsError(f"Choose a new training directory instead of {output_dir}")
    print(f"Training on {device} | train={len(train_indices)} | val={len(val_indices)} "
          f"| sum weight={sum_weight:g}", flush=True)

    best_val_loss = float("inf")
    for epoch in range(1, epochs + 1):
        train_loss, *_ = run_epoch(model, train_loader, device, sum_weight, optimizer)
        val_loss, val_image, val_latent, val_sum_mse = run_epoch(
            model, val_loader, device, sum_weight,
        )
        scheduler.step(val_loss)
        print(f"Epoch {epoch:03d}/{epochs} | train={train_loss:.6e} | val={val_loss:.6e} "
              f"| val_image={val_image:.5e} | val_latent={val_latent:.5e} "
              f"| val_sum_rmse={val_sum_mse**0.5:.5e} "
              f"| lr={optimizer.param_groups[0]['lr']:.3e}", flush=True)

        if val_loss < best_val_loss or epoch == 569:
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "train_indices": train_indices,
                "val_indices": val_indices,
                "sum_weight": sum_weight,
                "val_loss": val_loss,
            }
            # Preserve the manuscript epoch independently of later validation improvements.
            if epoch == 569:
                snapshot = output_dir / "epoch_569.pt"
                with snapshot.open("xb") as stream:
                    torch.save(checkpoint, stream)
            if val_loss >= best_val_loss:
                continue
            best_val_loss = val_loss
            temporary_path = checkpoint_path.with_suffix(".tmp")
            torch.save(checkpoint, temporary_path)
            os.replace(temporary_path, checkpoint_path)
            print(f"Saved {checkpoint_path}", flush=True)

    if best_val_loss == float("inf"):
        raise RuntimeError("Training finished without a finite validation loss")

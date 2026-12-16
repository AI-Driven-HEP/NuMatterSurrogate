import argparse
import math
from pathlib import Path

import torch

from src import pca_surrogate, train_pca, train_resnet
from src.dataset_pca import DEFAULT, GRIDS
from src.resnet_surrogate import VacuumResidualSurrogate


ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def example(name, path):
    if name == "resnet":
        model = VacuumResidualSurrogate.from_checkpoint(path)
        # theta12 (degrees), delta m21 squared (eV²)
        return model(torch.tensor([[33.44, 7.42e-5]]))
    checkpoint, model = pca_surrogate.load_model(path)
    angles = [[33.44]] if name == "pca1" else [[33.44, 8.62]]
    return pca_surrogate.predict(checkpoint, model, angles)


def main():
    parser = argparse.ArgumentParser(description="Train a surrogate or run a prediction example.")
    parser.add_argument("model", nargs="?", choices=("resnet", *GRIDS), default="resnet")
    parser.add_argument("--grid", help="pca1: 10, 100 (default), 1000. pca2: 10x5, 20x5 (default), 100x20.")
    parser.add_argument("--validation", type=Path, help="Override the independent PCA validation archive.")
    parser.add_argument("--predict", action="store_true", help="Run the example with pretrained weights.")
    parser.add_argument("--checkpoint", type=Path, help="Override the prediction checkpoint.")
    parser.add_argument("--sample", type=Path, help="Override the training archive.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, help="Output directory (default runs/<checkpoint stem>).")
    parser.add_argument("--epochs", type=int, help="Override the paper epoch budget.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, help="Number of CPU threads.")
    options = parser.add_argument_group("ResNet training")
    options.add_argument("--batch-size", type=int, default=8)
    options.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    options.add_argument("--sum-weight", type=float, default=1.0,
                        help="Probability-sum penalty weight.")
    args = parser.parse_args()
    resnet = args.model == "resnet"
    if args.grid is not None and (resnet or args.grid not in GRIDS[args.model]):
        parser.error(f"Invalid grid for {args.model}. See --help.")
    grid = args.grid or DEFAULT.get(args.model)
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be positive")
    if args.threads is not None or not resnet:
        torch.set_num_threads(args.threads or 10)
    if args.validation and (args.predict or resnet):
        parser.error("--validation applies only to PCA training")
    if args.checkpoint and not args.predict:
        parser.error("--checkpoint requires --predict")

    name = args.model
    if not resnet and grid != DEFAULT[args.model]:
        name += f"_{grid}"
    folder = ROOT / args.data_dir
    filename = "parameter_samples.npz" if resnet else f"I1_theta{grid}.npz"
    sample = ROOT / args.sample if args.sample else folder / filename
    path = ROOT / (args.checkpoint or f"checkpoints/{name}.pt")
    if args.predict:
        if not path.is_file():
            parser.error(f"Missing checkpoint {path}")
        maps = example(args.model, path)
        print(f"{args.model}: shape {tuple(maps.shape)}, range [{maps.min():.7f}, {maps.max():.7f}]")
        return

    if not sample.is_file():
        parser.error(f"Missing training archive {sample}")
    epochs = args.epochs if args.epochs is not None else (2000 if resnet else train_pca.schedule(grid)[0])
    if epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    output = ROOT / (args.output_dir or f"runs/{name}")
    if any((output / f).exists() for f in ("best_model.pt", "best.pt", "epoch_569.pt", "training.jsonl")):
        parser.error(f"{output} contains existing results. Choose a new --output-dir.")
    if resnet:
        if not math.isfinite(args.sum_weight) or args.sum_weight < 0:
            parser.error("--sum-weight must be finite and nonnegative")
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Use --device cpu.")
        train_resnet.train(sample, output, epochs, args.batch_size, args.seed,
                           torch.device(args.device), args.sum_weight)
    else:
        validation = ROOT / args.validation if args.validation else folder / args.model / "validation.npz"
        if not validation.is_file():
            parser.error(f"Missing independent validation data {validation}")
        train_pca.train(sample, validation, output, grid, epochs, args.seed)


if __name__ == "__main__":
    main()

import argparse
import math
from pathlib import Path

import torch

from src import pca_surrogate, train_pca, train_resnet
from src.resnet_surrogate import VacuumResidualSurrogate


ROOT = Path(__file__).resolve().parent
SAMPLES = {"resnet": "parameter_samples.npz", "pca1": "I1_theta100.npz",
           "pca2": "I1_theta20x5.npz"}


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
    parser.add_argument("model", nargs="?", choices=SAMPLES, default="resnet")
    parser.add_argument("--predict", action="store_true", help="Run the example with pretrained weights.")
    parser.add_argument("--checkpoint", type=Path, help="Override the example checkpoint.")
    parser.add_argument("--sample", type=Path, help="Override the training archive.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, help="Training output (default runs/MODEL).")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, help="Number of CPU threads.")
    resnet = parser.add_argument_group("ResNet training")
    resnet.add_argument("--batch-size", type=int, default=8)
    resnet.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    resnet.add_argument("--sum-weight", type=float, default=1.0,
                        help="Probability-sum penalty weight.")
    args = parser.parse_args()
    if args.threads is not None:
        if args.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_threads(args.threads)

    if args.predict:
        path = ROOT / (args.checkpoint or f"checkpoints/{args.model}.pt")
        if not path.is_file():
            parser.error(f"Missing {path}. See the README for checkpoint placement.")
        maps = example(args.model, path)
        print(f"{args.model}: shape {tuple(maps.shape)}, range [{maps.min():.7f}, {maps.max():.7f}]")
        return

    if args.checkpoint:
        parser.error("--checkpoint requires --predict")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    sample = ROOT / (args.sample or args.data_dir / SAMPLES[args.model])
    if not sample.is_file():
        parser.error(f"Missing training archive at {sample}")
    output = ROOT / (args.output_dir or f"runs/{args.model}")
    if any((output / name).exists() for name in ("best_model.pt", "best.pt")):
        parser.error(f"{output} already contains a checkpoint. Choose a new --output-dir.")
    if args.model == "resnet":
        if not math.isfinite(args.sum_weight) or args.sum_weight < 0:
            parser.error("--sum-weight must be finite and nonnegative")
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Use --device cpu.")
        train_resnet.train(sample, output, args.epochs, args.batch_size, args.seed,
                           torch.device(args.device), args.sum_weight)
    else:
        n_angles = 1 if args.model == "pca1" else 2
        train_pca.train(sample, output, n_angles, args.epochs, args.seed)


if __name__ == "__main__":
    main()

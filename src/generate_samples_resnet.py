import numpy as np
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset_resnet import paper_grid

# ============================================================
# Parameter ranges
# ============================================================

ETA_MIN = 0.0         # degrees
ETA_MAX = 95.0       # degrees
N_ETA   = 192

E_MIN = 5.0           # MeV
E_MAX = 20.0          # MeV
N_E   = 192

# ============================================================
# Sample generator
# ============================================================

def generate_samples():
    """Compute PEANUTS maps on the training grid."""

    eta = np.linspace(
        ETA_MIN,
        ETA_MAX,
        N_ETA)

    energy  = np.logspace(
        np.log10(E_MIN),
        np.log10(E_MAX),
        N_E)

    param = paper_grid()
    from src.physics import SurvivalProbablity

    model = SurvivalProbablity()
    U_Evol = np.zeros((len(param), N_ETA, N_E, 3))
    Mass_W = np.zeros((len(param), N_E, 3))
    for k, (theta, dm) in enumerate(param):
        model.th12 = np.radians(theta)
        model.DeltamSq21 = dm
        U_Evol[k], Mass_W[k], _ = model._MSW(np.radians(eta), energy)

    return {
        "param": param,
        "eta": eta,
        "energy": energy,
        "U_Evol" : U_Evol,
        "mass_weights" : Mass_W,
    }


# ============================================================
# Save
# ============================================================

def save_samples(samples, filename):

    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        filename,
        param=samples["param"],
        eta=samples["eta"],
        energy=samples["energy"],
        U_Evol=samples["U_Evol"],
        Mass_W=samples["mass_weights"]
    )

    print(f"Saved samples to: {filename}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(description="Generate the ResNet PEANUTS archive.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.out = args.out or ROOT / "data" / "parameter_samples.npz"
    if args.out.suffix != ".npz":
        parser.error("--out must end in .npz")
    if args.out.exists():
        parser.error(f"{args.out} already exists. Choose a different --out.")
    save_samples(generate_samples(), args.out)

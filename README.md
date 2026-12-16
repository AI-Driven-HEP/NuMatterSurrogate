# Fast Surrogate Models for Earth Matter Effects on Solar Neutrinos

<p align="center">
  <img src="images/image3_1_1.png" width="1000" alt="Earth matter effects on solar neutrinos">
</p>

NuMatterSurrogate predicts energy- and trajectory-dependent transition probabilities for solar neutrinos crossing the Earth. It provides a fast alternative to repeated numerical propagation calculations for a range of oscillation parameters.

## Models

| Model | Physical approximation | Input parameters | Architecture |
|---|---|---|---|
| `resnet` | Three-flavor | $\theta_{12},\ \Delta m^2_{21}$ | Conditioned U-ResNet |
| `pca1` | Two-flavor | $\theta_{12}$ | Rank-7 PCA + MLP |
| `pca2` | Two-flavor | $\theta_{12},\ \theta_{13}$ | Rank-10 PCA + MLP |

The ResNet returns three mass-to-electron transition maps $I_i$ on a nadir-angle and energy grid. The PCA models return $I_1$ on a frequency and nadir-angle grid, where $\omega_{12}=\Delta m^2_{21}/(2E_\nu)$. In the two-state approximation the other probabilities follow analytically from $I_2=\cos^2\theta_{13}-I_1$ and $I_3=\sin^2\theta_{13}$. The one-angle model fixes $\theta_{13}=8.62^\circ$.

## Installation

Use Python 3.11 or later. Run commands from the repository root.

```bash
git clone --recurse-submodules https://github.com/AI-Driven-HEP/NuMatterSurrogate.git
cd NuMatterSurrogate
python -m pip install numpy torch
python -m pip install matplotlib jupyterlab  # notebooks only
```

`run.py` selects the model and operation. `src/` contains the models, loaders, trainers and simulation generators. `notebooks/` contains six examples. Both external source trees are tracked directly under `external/`. This revision has no Git submodules. Only simulation generation requires solver dependencies.

## Files and inference

* **Pretrained checkpoints** (link pending) — download separately for inference.
* **Training and validation data** (link pending) — download for training and notebook comparisons.

Place the downloaded folders at the repository root. Git ignores `data/`, `checkpoints/` and `runs/`.

```text
data/
  parameter_samples.npz
  I1_theta10.npz       I1_theta100.npz    I1_theta1000.npz
  I1_theta10x5.npz     I1_theta20x5.npz   I1_theta100x20.npz
  pca1/validation.npz
  pca2/validation.npz
checkpoints/
  resnet.pt
  pca1_10.pt    pca1.pt    pca1_1000.pt
  pca2_10x5.pt  pca2.pt    pca2_100x20.pt
```

```bash
python run.py resnet --predict
python run.py pca1 --predict
python run.py pca2 --predict
```

Each example loads only its checkpoint and prints the output shape and range. The default PCA models use 100 maps each (100 and 20×5, Figure 13). Add `--grid` to select another configuration or `--checkpoint PATH` to load your own weights. The ResNet output order is (batch, channel, nadir, energy). PCA output order is (batch, frequency, nadir).

## Training

```bash
python run.py resnet
python run.py pca1    # equivalent to --grid 100
python run.py pca2    # equivalent to --grid 20x5

# Other paper grids
python run.py pca1 --grid 10
python run.py pca1 --grid 1000
python run.py pca2 --grid 10x5
python run.py pca2 --grid 100x20
```

Use `--sample PATH` for an existing table under another name (e.g. `I1_two_flavor_1000.npz` or `I1_two_angles.npz`), `--validation PATH` for the PCA validation archive, and `--output-dir DIR` for a new run. The default directory is `runs/<checkpoint stem>/`. Existing results are protected. See `python run.py --help` for overrides.

### Conditioned U-ResNet

The original 21×21 grid uses 21 equally spaced values in each of $30^\circ\leq\theta_{12}\leq40^\circ$ and $6\times10^{-5}\leq\Delta m^2_{21}\leq9\times10^{-5}$ eV². A NumPy seed-42 permutation assigns the first 88 pairs to validation and 353 to training. The model subtracts the vacuum probabilities, standardizes each residual pixel using training statistics and restores physical probabilities at inference.

Training uses float32, seed 42, AdamW (learning rate 0.0003, weight decay 0.0001), batches of 8 and a 2,000-epoch budget. The loss combines standardized image MSE, 0.01 times latent MSE and the mean square of $(\sum_i I_i-1)/0.01$. The conservation weight defaults to 1. The scheduler halves the learning rate on a validation-loss plateau with patience 10.

`best_model.pt` minimizes the combined validation loss. The reported comparison uses epoch 569 (`checkpoints/resnet.pt`). Training also retains `epoch_569.pt` because later validation improvements can replace the best file.

### PCA surrogates

Each model fits its basis and coefficient network on **every training map**. Smaller grids select nearest indices from the uniform 1,000 or 100×20 parent axes, including endpoints. For each model, all three grids share 100 off-grid validation maps. These maps never enter the PCA fit, normalization or gradient updates.

For one angle, the validation nodes lie at fractions $(4i+1)/400$ of the angular interval for $i=0,\ldots,99$. For two angles, use the Cartesian product of 20 and 5 nodes. Each axis uses fractions $(4i+1)/(4n)$ for $i=0,\ldots,n-1$ with $n=20$ or $5$.

After vacuum and training-mean subtraction, a float64 snapshot decomposition gives the PCA basis. The MLP has two 32-unit tanh hidden layers and predicts standardized coefficients from angles scaled to $[-1,1]$. The full-batch MSE weights each coefficient by its training variance divided by the total retained variance. Training uses float64, seed 42, 10 CPU threads and AdamW (learning rate 0.003, zero weight decay). Validation RMSE over reconstructed physical $I_1$ pixels selects `best.pt` and drives learning-rate halving with patience 40.

| Grid | Epoch limit | Early stopping patience |
|---|---:|---:|
| 10, 100 | 25,000 | 100 |
| 1,000 | 35,000 | 35,000 |
| 10×5, 20×5, 100×20 | 35,000 | 100 |

## Numerical archive format

All files are NumPy NPZ archives. Angles are in degrees. Each image axis has 192 samples. Nadir angle $\eta$ spans 0–95° linearly.

| Archive | Arrays in stored axis order |
|---|---|
| ResNet training | `param (N,2)` in $\theta_{12}$, $\Delta m^2_{21}$ (eV²) order, `eta (192,)`, `energy (192,)` logarithmic from 5 to 20 MeV, `U_Evol (N,192,192,3)` in sample, nadir, energy, mass-state order, `Mass_W (N,192,3)` in sample, energy, mass-state order. $N=441$. |
| One-angle PCA | `theta12_deg (A,)`, `I1 (A,192,192)` in angle, frequency, nadir order. $A=10,100,1000$ for training or 100 for validation. |
| Two-angle PCA | `theta12_deg (A,)`, `theta13_deg (B,)`, `I1 (A,B,192,192)` in angle 12, angle 13, frequency, nadir order. Training shapes above, 20×5 for validation. |

PCA angles span 30–40° and, when varied, 7.5–9.5°. Both formats include `omega12_eV (192,)` from $1.5\times10^{-12}$ to $9\times10^{-12}$ eV and `eta_deg (192,)`, both linear. Training tables store float32 maps and scalar `metadata_json` with axis order and solver settings. Validation archives store float64 maps, scalar `role` (`validation`) and `physics_json` or the original two-angle `parent_sha256`.

## Generate missing simulations

Prefer archived data. For ResNet generation install the [PEANUTS dependencies](external/PEANUTS/README.md). PCA generation uses a C++17 compiler, the PEANUTS density profile and [NuFast-Earth](https://github.com/PeterDenton/NuFast-Earth) geometry from revision `327586d`. The two-state solver uses a maximum radial step of 5 km and detector depth of 1 km.

```bash
python src/generate_samples_resnet.py
python src/generate_samples_pca.py pca1 --grid 1000
python src/generate_samples_pca.py pca1 --grid 100 --parent data/I1_theta1000.npz
python src/generate_samples_pca.py pca2 --grid 100x20
python src/generate_samples_pca.py pca2 --grid 20x5 --parent data/I1_theta100x20.npz
python src/generate_samples_pca.py pca1 --role validation
```

Use the same parent commands with `10` or `10x5` for the smallest grids. Repeat the validation command with `pca2` for the two-angle model. Omitting `--parent` computes the selected nodes directly. Generators refuse existing outputs. Use `--out PATH.npz` for another destination.

## Notebooks and citation

Run `jupyter lab` and open [notebooks/](notebooks/). Examples 01 and 02 inspect PEANUTS data and the saved split. Examples 03 and 04 demonstrate ResNet inference and a survival-probability comparison on a validation sample. Examples 05 and 06 predict one- and two-angle maps and compare them with off-grid validation examples.

Please cite [NuMatterSurrogate, arXiv:2609.25229](https://arxiv.org/abs/2609.25229). For simulations also see [PEANUTS](https://arxiv.org/abs/2303.15527) and [NuFast-Earth](https://doi.org/10.1103/jgw1-lnrl).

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

`run.py` selects the model and operation. `src/` contains the models, loaders, trainers and simulation generators. `notebooks/` contains six examples. Both external source trees are tracked directly under `external/`.

## Files and inference

* **Pretrained checkpoints** (link pending) — download separately for inference.
* **Training and validation data** (link pending) — download for training and notebook comparisons.

Place the downloaded folders at the repository root. Git ignores `data/`, `checkpoints/` and `runs/`.


```bash
python run.py resnet --predict
python run.py pca1 --predict
python run.py pca2 --predict
```

The default PCA models use 100 maps each (100 and 20×5). Add `--grid` to select another configuration or `--checkpoint PATH` to load your own weights. The ResNet output order is (batch, channel, nadir, energy). PCA output order is (batch, frequency, nadir).

## Training

```bash
python run.py resnet
python run.py pca1    # equivalent to --grid 100
python run.py pca2    # equivalent to --grid 20x5

```
See `python run.py --help` for overrides.


## Generating Simulations with PEANUTS or NuFast-Earth

NuMatterSurrogate can be trained using simulations generated with **PEANUTS**.

PEANUTS is an independent software package for calculating solar-neutrino propagation and Earth-matter effects. It is included in this repository under `external/PEANUTS/`.

The upstream PEANUTS project has its own installation procedure and dependencies. Please follow its documentation for installing and running PEANUTS.

PEANUTS documentation:

https://github.com/michelelucente/PEANUTS

PEANUTS is described in:

T. E. Gonzalo and M. Lucente,
*PEANUTS: a software for the automatic computation of solar neutrino flux and its propagation within Earth*,
Eur. Phys. J. C **84** (2024) 119, [arXiv:2303.15527](https://arxiv.org/abs/2303.15527).


### Using NuFast-Earth

Alternatively, the training data can be generated using **NuFast-Earth**, an independent C++ implementation for fast calculations of solar-neutrino propagation through the Earth and the associated matter effects.

https://github.com/PeterDenton/NuFast-Earth

Please follow the installation and usage instructions provided in the original repository.

The generated simulation samples must be converted into the NumPy `.npz` format required by NuMatterSurrogate.

A detailed description of NuFast-Earth is provided in Peter B. Denton and Stephen J. Parke, [*NuFast-Earth: Efficient Atmospheric, Solar, and Supernova Neutrino Propagation Through the Earth*, Phys. Rev. D **113**, 053002 (2026)](https://doi.org/10.1103/jgw1-lnrl).

---

## Jupyter Notebooks

The six [Jupyter notebooks](notebooks/) provide examples of data visualization, surrogate inference, and comparison with numerical simulations.

Before running the notebooks, download the required datasets and pretrained checkpoints and place the `data/` and `checkpoints/` folders at the repository root.

The notebooks use precomputed numerical simulations and do not require a separate installation of PEANUTS or NuFast-Earth.

## Citation

If you use this repository in your research, please cite the associated publication:

> *https://arxiv.org/abs/2609.25229*


# Fast Surrogate for the Earth Matter Effect on Solar Neutrinos


<p align="center">
  <img src="images/image3_1_1.png" width="1000">
</p>

NuMatterSurrogate provides machine learning-based surrogate models for the fast calculation of Earth matter effects on solar neutrinos. Given the relevant neutrino oscillation parameters, the models predict energy- and trajectory-dependent transition probabilities, providing a computationally efficient alternative to direct numerical simulations.


---

## Requirements

The NuMatterSurrogate training and inference code requires:

* Python 3.11+
* NumPy
* PyTorch
* Matplotlib


If the training data are generated with **PEANUTS**, PEANUTS has its own dependencies. See the PEANUTS repository and documentation before generating the simulation samples.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/AI-Driven-HEP/NuMatterSurrogate.git
cd NuMatterSurrogate
```

PEANUTS and NuFast-Earth are included under `external/`. Install their dependencies only if you generate simulations.

The directory structure is:

```text
NuMatterSurrogate/
├── README.md
├── run.py
├── notebooks/
├── src/
│   ├── dataset_resnet.py
│   ├── dataset_pca.py
│   ├── generate_samples_resnet.py
│   ├── generate_samples_pca.py
│   ├── earth_lookup.cpp
│   ├── physics.py
│   ├── resnet_surrogate.py
│   ├── pca_surrogate.py
│   ├── train_resnet.py
│   └── train_pca.py
├── external/
│   ├── PEANUTS/
│   └── NuFast-Earth/
└── .gitmodules
```

---

# Inference Mode

Download **checkpoints** (link pending) for inference or **data** (link pending) for training. Place the folders at the repository root.
| Example | File in `checkpoints/` | File in `data/` |
| --- | --- | --- |
| `python run.py resnet --predict` | `resnet.pt` (epoch 569) | `parameter_samples.npz` |
| `python run.py pca1 --predict` | `pca1.pt` (rank 7) | `I1_theta100.npz` |
| `python run.py pca2 --predict` | `pca2.pt` (rank 10) | `I1_theta20x5.npz` |

Each example prints the map shape and probability range. The six [Jupyter notebooks](notebooks/) cover the simulation data, dataset split, ResNet predictions and comparison with PEANUTS, and both PCA models. Place both downloaded folders at the repository root and run each notebook from the top. The examples use saved simulations and require no solver installation.


# Training Mode

Omit `--predict` to train from the corresponding archive. The PCA examples use regenerated lookup tables and hold out every fifth mixing angle node starting at index 2 for validation. To regenerate the PCA tables, run `python src/generate_samples_pca.py pca1` or `python src/generate_samples_pca.py pca2` with a C++17 compiler. Use `--out PATH.npz` to choose a new output file. The simulation instructions below apply to the ResNet.

There are two possible ways to obtain these simulations.

## Option 1: Generate simulations with PEANUTS or NuFast-Earth

NuMatterSurrogate can be trained using simulations generated with **PEANUTS**.

PEANUTS is an independent software package for calculating solar-neutrino propagation and Earth-matter effects. It is included in this repository under `external/PEANUTS/`.

The upstream PEANUTS project has its own installation procedure and dependencies. Please follow its documentation for installing and running PEANUTS.

To have the simulation data simply run


```python

python src/generate_samples_resnet.py

```

PEANUTS documentation:

https://github.com/michelelucente/PEANUTS

PEANUTS is described in:

T. E. Gonzalo and M. Lucente,
*PEANUTS: a software for the automatic computation of solar neutrino flux and its propagation within Earth*,
Eur. Phys. J. C 84 (2024) 119, arXiv:2303.15527.


### Using NuFast-Earth

Alternatively, the training data can be generated using **NuFast-Earth**, an independent C++ implementation for fast calculations of solar-neutrino propagation through the Earth and the associated matter effects.

The source in `external/NuFast-Earth/` comes from revision `327586d` of

https://github.com/PeterDenton/NuFast-Earth

Please follow the installation and usage instructions provided in the original repository.

The generated simulation samples must be converted into the NumPy `.npz` format required by NuMatterSurrogate (see Option 2). In particular, the output should contain the two arrays `param` and `U_Evol`, with the shapes and parameter conventions described above.

A detailed description of NuFast-Earth is provided in Peter B. Denton and Stephen J. Parke, [*NuFast-Earth: Efficient Atmospheric, Solar, and Supernova Neutrino Propagation Through the Earth*, Phys. Rev. D **113**, 053002 (2026)](https://doi.org/10.1103/jgw1-lnrl).

---

## Option 2: Use your own simulation

You can also generate the training samples using your own neutrino-oscillation code.

The simulation output must be provided as a NumPy `.npz` file containing the following two arrays:

```text
param
U_Evol
```

The required format is:

```text
param
    shape = (N, 2)

U_Evol
    shape = (N, 192, 192, 3)
```

where:

* `N` is the number of simulated parameter points;
* `param[:,0]` contains $\theta_{12}$ in degrees;
* `param[:,1]` contains $\Delta m^2_{21}$ in $\mathrm{eV}^2$;
* `U_Evol[n]` contains the corresponding three-channel $192\times192$ Earth-matter evolution/probability map for the $n$-th parameter point. See the papers for details


### Raw simulation file

Therefore, the final file supplied to NuMatterSurrogate should look like:

```text
parameter_samples.npz
├── param     # (N, 2)
└── U_Evol    # (N, 192, 192, 3)
```

The ResNet reads the raw archive directly and stores normalization statistics in its checkpoint.

---

## Training the ResNet

To train the conditioned ResNet using the default parameters, run

```bash
python run.py resnet
```

The main training parameters can be specified explicitly using

```bash
python run.py resnet \
    --sample data/parameter_samples.npz \
    --epochs 2000 \
    --batch-size 8 \
    --seed 42 \
    --sum-weight 1.0 \
    --output-dir runs/resnet
```

The parameter `--sum-weight` controls the contribution of the
probability-conservation penalty to the loss function.

Training automatically uses CUDA when available. To explicitly select
the computational device, use `--device cpu` or `--device cuda`.

The model with the lowest validation loss is saved to
`runs/resnet/best_model.pt`.

## Training the PCA Surrogates

To train the one-mixing angle PCA surrogate, run

```bash
python run.py pca1 \
    --sample data/I1_theta100.npz \
    --epochs 2000 \
    --seed 42 \
    --output-dir runs/pca1
```

To train the two-mixing angle PCA surrogate, run

```bash
python run.py pca2 \
    --sample data/I1_theta20x5.npz \
    --epochs 2000 \
    --seed 42 \
    --output-dir runs/pca2
```

The best-performing models, selected according to the validation RMSE,
are saved to `runs/pca1/best.pt` and `runs/pca2/best.pt`, respectively.

## Using a Newly Trained Model

To perform inference using a newly trained checkpoint, run

```bash
python run.py resnet --predict --checkpoint runs/resnet/best_model.pt
python run.py pca1 --predict --checkpoint runs/pca1/best.pt
python run.py pca2 --predict --checkpoint runs/pca2/best.pt
```

Use `python run.py --help` to display all available command-line options.


## Citation

If you use this repository in your research, please cite the associated publication:

> *https://arxiv.org/abs/2609.25229*

## License

License information will be added.



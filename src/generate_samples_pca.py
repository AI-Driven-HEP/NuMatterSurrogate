"""Generate the raw two-flavor I1 training cube with one native CPU worker."""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
NUFAST = ROOT / "external/NuFast-Earth"
DENSITY_PROFILE = ROOT / "external/PEANUTS/Data/Earth_Density.csv"


def build_solver(directory):
    """Build the two-state propagator against the bundled NuFast-Earth geometry."""
    lib = Path(directory) / "earth_lookup.so"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-shared", "-fPIC",
                    "-I", str(NUFAST / "include"), str(NUFAST / "src/Geometry.cpp"),
                    str(ROOT / "src/earth_lookup.cpp"), "-o", str(lib)], check=True)
    return ctypes.CDLL(str(lib))


def direct_maps(library, theta, omega, eta, theta13_deg, radial_step_km, depth_km):
    native_grid = library.generate_grid
    vector = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    native_grid.argtypes = [ctypes.c_char_p] + [ctypes.c_double] * 3 + [
        vector, ctypes.c_int,
    ] * 3 + [vector]
    native_grid.restype = ctypes.c_int

    # Native API uses q = Delta m21^2 / E, with E in MeV.
    q = 2e6 * omega
    cube = np.empty((len(theta), len(omega), len(eta)), dtype=np.float64)
    print(f"Generating I1 {cube.shape} at theta13={theta13_deg:g} deg", flush=True)
    status = native_grid(os.fsencode(DENSITY_PROFILE), radial_step_km, depth_km, theta13_deg,
                         theta, len(theta), q, len(q), eta, len(eta), cube)
    if status:
        raise RuntimeError(f"Native grid generation failed (status {status})")
    c13sq = math.cos(math.radians(theta13_deg))**2
    if not np.isfinite(cube).all() or cube.min() < 0. or cube.max() > c13sq + 1e-12:
        raise RuntimeError("The direct solver produced unphysical probabilities")

    return cube


def nodes(low, high, parent_size, count):
    """Select the same nearest parent nodes as the published lookup grids."""
    indices = np.rint(np.linspace(0, parent_size - 1, count)).astype(int)
    return np.linspace(low, high, parent_size)[indices]


def main():
    parser = argparse.ArgumentParser(description="Generate a two-flavor PCA training table.")
    parser.add_argument("model", choices=("pca1", "pca2"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    one = args.model == "pca1"
    name = "I1_theta100.npz" if one else "I1_theta20x5.npz"
    args.out = args.out or ROOT / "data" / name
    if args.out.suffix != ".npz" or args.out.exists():
        parser.error("Choose an unused .npz file with --out")
    theta12 = nodes(30., 40., 1000, 100) if one else nodes(30., 40., 100, 20)
    theta13 = np.array([8.62]) if one else nodes(7.5, 9.5, 20, 5)
    omega = np.linspace(6e-5 / (2e6 * 20), 9e-5 / (2e6 * 5), 192)
    eta = np.linspace(0., 95., 192)
    axes = {"theta12_deg": theta12}
    if not one:
        axes["theta13_deg"] = theta13
    axes.update(omega12_eV=omega, eta_deg=eta)
    data = np.empty((len(theta12), len(theta13), len(omega), len(eta)), dtype=np.float32)
    radial_step, depth = 5., 1.
    with tempfile.TemporaryDirectory() as directory:
        solver = build_solver(directory)
        for index, angle in enumerate(theta13):
            data[:, index] = direct_maps(solver, theta12, omega, eta, angle, radial_step, depth)
    if one:
        data = data[:, 0]
    meta = {
        "schema_version": 1, "axis_order": list(axes),
        "target": "I1 (raw probability)", "earth_solver": "two-state coherent propagation",
        "omega12_definition": "positive Delta m21^2/(2 E_nu), in eV",
        "detector_depth_km": depth, "max_radial_step_km": radial_step,
        "density_profile": DENSITY_PROFILE.name,
        "density_profile_sha256": hashlib.sha256(DENSITY_PROFILE.read_bytes()).hexdigest(),
        "nufast_geometry_base_commit": "327586dddcb8c01282feb7560d029b63ea1257f4",
    }
    if one:
        meta["theta13_deg"] = float(theta13[0])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with temp.open("wb") as handle:
            np.savez(handle, I1=data, **axes, metadata_json=json.dumps(meta))
        temp.chmod(0o644)
        temp.replace(args.out)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Saved {data.shape} to {args.out}", flush=True)


if __name__ == "__main__":
    main()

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
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset_pca import DEFAULT, GRIDS, digest, image_axes, read_table, validation_axes, training_axes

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


def main():
    parser = argparse.ArgumentParser(description="Generate missing PCA tables or shared references.")
    parser.add_argument("model", choices=GRIDS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--grid")
    parser.add_argument("--parent", type=Path, help="Extract a smaller training grid from a dense archive.")
    parser.add_argument("--role", choices=("train", "validation"), default="train")
    args = parser.parse_args()
    one = args.model == "pca1"
    if args.role == "train":
        grid = args.grid or DEFAULT[args.model]
        if grid not in GRIDS[args.model]:
            parser.error(f"Choose a grid from {GRIDS[args.model]}")
        axes = training_axes(grid)
        name = f"I1_theta{grid}.npz"
    else:
        if args.grid:
            parser.error("References are common to all grids. Omit --grid.")
        axes = validation_axes(1 if one else 2)
        name = f"{args.model}/{args.role}.npz"
    args.out = args.out or ROOT / "data" / name
    if args.out.suffix != ".npz" or args.out.exists():
        parser.error("Choose an unused .npz file with --out")
    if args.parent:
        if args.role != "train" or grid == GRIDS[args.model][-1]:
            parser.error("--parent requires a smaller training grid")
        parent, maps, meta = read_table(args.parent, 1 if one else 2, GRIDS[args.model][-1])
        selection = []
        for key, nodes in axes.items():
            idx = np.rint(np.linspace(0, len(parent[key]) - 1, len(nodes))).astype(int)
            selection.append(idx)
            axes[key] = parent[key].numpy()[idx]
            meta["parent_" + key.removesuffix("_deg") + "_indices"] = idx.tolist()
        axes.update({k: parent[k].numpy() for k in ("omega12_eV", "eta_deg")})
        meta.update(parent_sha256=digest(args.parent), axis_spacing="nearest parent nodes")
        values = maps.numpy()[np.ix_(*selection)].reshape(*map(len, axes.values()))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as handle:
            np.savez(handle, **axes, I1=values, metadata_json=json.dumps(meta))
        print(f"Extracted {values.shape} from {args.parent}")
        return
    theta12 = axes["theta12_deg"]
    theta13 = axes.get("theta13_deg", [8.62])
    axes.update(image_axes())
    omega, eta = axes["omega12_eV"], axes["eta_deg"]
    dtype = np.float32 if args.role == "train" else np.float64
    data = np.empty((len(theta12), len(theta13), len(omega), len(eta)), dtype=dtype)
    radial_step, depth = 5., 1.
    with tempfile.TemporaryDirectory() as directory:
        solver = build_solver(directory)
        for index, angle in enumerate(theta13):
            data[:, index] = direct_maps(solver, theta12, omega, eta, angle, radial_step, depth)
    if one:
        data = data[:, 0]
    meta = {
        "schema_version": 1, "axis_order": list(axes), "regenerated": True,
        "target": "I1 (raw probability)", "earth_solver": "two-state coherent propagation with piecewise path-mean density",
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
            if args.role == "train":
                np.savez(handle, I1=data, **axes, metadata_json=json.dumps(meta))
            else:
                np.savez(handle, role=args.role, I1=data, **axes, physics_json=json.dumps(meta))
        temp.chmod(0o644)
        temp.replace(args.out)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Saved {data.shape} to {args.out}", flush=True)


if __name__ == "__main__":
    main()

"""Stage 1 acceptance: 5-axis stability + reproducibility check for the
GPU MOFA+ runs (seed 0 vs seed 1).

Inputs (default paths):
    results/mofa.h5ad         (from cloud/unpack_output.py, seed=0)
    results/mofa_seed1.h5ad   (seed=1, optional)

Outputs:
    results/mofa_validation.json
"""
from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc

PROJ = Path(__file__).resolve().parents[1]
RESULTS = PROJ / "results"

import sys

sys.path.insert(0, str(PROJ))
from src import metrics as M  # noqa: E402


def procrustes(a: np.ndarray, b: np.ndarray) -> float:
    """Generalized Procrustes disparity in [0, ~2]; lower = more similar."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    a /= np.linalg.norm(a) + 1e-12
    b /= np.linalg.norm(b) + 1e-12
    U, _, Vt = np.linalg.svd(a.T @ b, full_matrices=False)
    R = U @ Vt
    return float(np.linalg.norm(a @ R - b) ** 2)


def main():
    out = {}

    p_seed0 = RESULTS / "mofa.h5ad"
    p_seed1 = RESULTS / "mofa_seed1.h5ad"

    if not p_seed0.exists():
        raise SystemExit(f"missing {p_seed0}; run cloud/unpack_output.py first")

    s0 = ad.read_h5ad(p_seed0)
    out["seed0"] = {
        "n_obs": int(s0.n_obs),
        "n_factors": int(s0.obsm["X_mofa"].shape[1]),
        **{k.replace("mofa_", ""): (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
           for k, v in s0.uns.items() if k.startswith("mofa_")},
    }

    if p_seed1.exists():
        s1 = ad.read_h5ad(p_seed1)
        if s1.n_obs != s0.n_obs:
            raise SystemExit("seed0 and seed1 have different n_obs")
        idx = s1.obs_names.get_indexer(s0.obs_names)
        Z1 = s1.obsm["X_mofa"][idx]
        out["seed1"] = {
            "n_obs": int(s1.n_obs),
            "n_factors": int(s1.obsm["X_mofa"].shape[1]),
            **{k.replace("mofa_", ""): (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
               for k, v in s1.uns.items() if k.startswith("mofa_")},
        }
        out["procrustes_seed0_vs_seed1"] = procrustes(s0.obsm["X_mofa"], Z1)
    else:
        print(f"[INFO] {p_seed1} not present; skipping seed-reproducibility check")

    print("[INFO] computing composite ...")
    sc.pp.neighbors(s0, use_rep="X_mofa", n_neighbors=15, random_state=0)
    series = M.scib_metrics_all(s0, embed_key="X_mofa")
    out["composite"] = float(series["Composite"])
    out["batch"] = float(series["Batch"])
    out["bio"] = float(series["Bio"])

    out_path = RESULTS / "mofa_validation.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

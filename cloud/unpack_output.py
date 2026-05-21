r"""Merge cloud `mofa_seedN.npz` back into a local AnnData h5ad.

Run with the local venv after downloading the file:
    D:\v\Scripts\python.exe cloud\unpack_output.py --input cloud\mofa_seed0.npz \
        --rna results\rna_norm.h5ad --out results\mofa.h5ad
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np

PROJ = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=str(PROJ / "cloud" / "mofa_seed0.npz"))
    p.add_argument("--rna", default=str(PROJ / "results" / "rna_norm.h5ad"))
    p.add_argument("--out", default=str(PROJ / "results" / "mofa.h5ad"))
    args = p.parse_args()

    z = np.load(args.input, allow_pickle=True)
    Z = z["Z"]
    obs = z["obs_names"].astype(str)
    info = {
        "seed": int(z["seed"]),
        "factors": int(z["factors"]),
        "factors_retained": int(z["factors_retained"]),
        "iter": int(z["iter"]),
        "convergence": str(z["convergence"]),
        "train_secs": float(z["train_secs"]),
        "elbo": float(z["elbo"]),
    }
    print("loaded:", json.dumps(info, indent=2))
    print("Z shape:", Z.shape)

    rna = ad.read_h5ad(args.rna)
    idx = rna.obs_names.get_indexer(obs)
    assert (idx >= 0).all(), "obs_names mismatch between rna_norm.h5ad and the cloud npz"

    rna_sub = rna[idx].copy()
    rna_sub.obsm["X_mofa"] = Z.astype(np.float32)
    for k, v in info.items():
        rna_sub.uns[f"mofa_{k}"] = v

    rna_sub.write_h5ad(args.out, compression="gzip")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

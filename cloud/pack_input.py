"""Pack RNA + ATAC matrices into a slim .npz for upload to a GPU cloud server.

Run from project root with the local venv:
    D:\v\Scripts\python.exe cloud\pack_input.py

Produces `cloud/mofa_input.npz` (sparse CSR + minimal metadata, ~1 GB compressed).
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp

PROJ = Path(__file__).resolve().parents[1]
RESULTS = PROJ / "results"
OUT = PROJ / "cloud" / "mofa_input.npz"

print("loading h5ad ...")
rna = ad.read_h5ad(RESULTS / "rna_norm.h5ad")
atac = ad.read_h5ad(RESULTS / "atac_tfidf_8k.h5ad")
assert (rna.obs_names == atac.obs_names).all()
print(f"  RNA  {rna.shape}  nnz={rna.X.nnz}")
print(f"  ATAC {atac.shape} nnz={atac.X.nnz}")

rna_csr = sp.csr_matrix(rna.X).astype(np.float32)
atac_csr = sp.csr_matrix(atac.X).astype(np.float32)

np.savez_compressed(
    OUT,
    rna_data=rna_csr.data,
    rna_indices=rna_csr.indices,
    rna_indptr=rna_csr.indptr,
    rna_shape=np.asarray(rna_csr.shape, dtype=np.int64),
    rna_var_names=np.asarray(list(rna.var_names)),
    atac_data=atac_csr.data,
    atac_indices=atac_csr.indices,
    atac_indptr=atac_csr.indptr,
    atac_shape=np.asarray(atac_csr.shape, dtype=np.int64),
    atac_var_names=np.asarray(list(atac.var_names)),
    obs_names=np.asarray(list(rna.obs_names)),
    cell_type=np.asarray(rna.obs["cell_type"].astype(str).values),
    batch=np.asarray(rna.obs["batch"].astype(str).values),
)

mb = OUT.stat().st_size / 1024 / 1024
print(f"wrote {OUT}  ({mb:.1f} MB)")

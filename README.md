# MultiVI MiniProject: Benchmarking Multi-omics Integration on BMMC Multiome

CMML3 MiniProject 、 Systematic comparison of three single-cell multi-omics integration methods on the NeurIPS 2021 BMMC 10x Multiome dataset (12 healthy donors x 4 sites, nested batch design, ~70k nuclei):

| Method | Family | Role |
|---|---|---|
| **MultiVI** | Deep generative VAE (conditional, shared latent) | Method under evaluation |
| **MOFA+** | Matrix factorization (linear factor) | Classical baseline |
| **Cobolt** | Deep generative VAE (mixture-of-experts decoder) | Architecture ablation vs MultiVI |

A single sensitivity analysis (MultiVI with `batch_key='Site'` + `categorical_covariate_keys=['DonorID']`) is included to probe the over-correction risk of treating the nested batch structure naively.

## Quickstart

### 1. Environment

GPU (CUDA >= 11.8) strongly recommended for MultiVI / Cobolt; the full pipeline also runs on CPU with `n_latent=15` and downsampled cells.

#### Option A: pip (used during development)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install PyTorch matching your CUDA first (example for CUDA 12.1):
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

#### Option B: conda / mamba

```bash
mamba env create -f environment.yml
mamba activate multivi-mini
```

### 2. Data

The NeurIPS 2021 BMMC dataset (GEO `GSE194122`) is released pre-QC'd and annotated. We use it as-is (no re-QC) to preserve comparability with published benchmarks (Luecken 2022, Cao 2022).

```powershell
python data/download_bmmc.py
```

Roughly 6 GB; resumable HTTP download with checksum.

### 3. Run notebooks in order

```powershell
jupyter lab
```

Then execute:

1. `notebooks/00_download_inspect.ipynb` - load, summarise, sanity-check.
2. `notebooks/01_preprocess.ipynb` - feature selection only (no cell-level QC).
3. `notebooks/02_multivi.ipynb` - main MultiVI run + over-correction sensitivity.
4. `notebooks/03_mofa.ipynb` - MOFA+ baseline. CPU fallback path; use `cloud/` for the headline full-dataset GPU run.
5. `notebooks/04_cobolt.ipynb` - Cobolt baseline (25k peaks).
6. `notebooks/05_benchmark_scib.ipynb` - scIB-inspired panel + composite score.
7. `notebooks/06_biology_interpretation.ipynb` - single-lineage integrated story + biology numbers feeding Fig. 2.

All intermediate `.h5ad` and metric `.csv` files are cached under `results/` (gitignored). Re-running notebooks reads from cache, so figure scripts can run without re-training.

### 4. Full-scale MOFA+ on a GPU server

The headline MOFA+ result reported here is trained on all ~69k cells on a cloud GPU (CPU MOFA+ on the full panel is infeasible). Notebook 03 is a CPU fallback only. To regenerate the headline run:

```bash
# locally
python cloud/pack_input.py        # bundles preprocessed input into cloud/mofa_input.npz
# upload cloud/ to a GPU instance, then on the instance:
bash cloud/setup.sh
python cloud/run_mofa_gpu.py --seed 0   # main run -> mofa_seed0.npz
python cloud/run_mofa_gpu.py --seed 1   # reproducibility check -> mofa_seed1.npz
# bring *.npz back, then locally:
python cloud/unpack_output.py     # writes results/mofa.h5ad and results/mofa_seed1.h5ad
python scripts/validate_mofa.py   # seed-vs-seed Procrustes + composite sanity check
```

See `cloud/README.md` for the full workflow.

### 5. Regenerate figures

```powershell
python scripts/make_fig1_panels.py     # fig1a/b UMAP rows + fig1c heatmap + fig1d trade-off
python scripts/make_missing_panels.py  # fig2a/b/c/d panels
python scripts/make_supp_figs.py       # figS1 (a donor-zoom UMAPs, b sensitivity) + figS2 (MOFA+ seed)
python scripts/stitch_figures.py       # stitch panels into figures/fig1.pdf and fig2.pdf
```

## Reproducibility

- All RNGs fixed to `random_state=0` (scanpy, numpy, torch, scvi).
- Notebook order is strict; later notebooks read `.h5ad` produced by earlier ones.
- Each training notebook saves both the model (`.pt` / `.pkl`) and the AnnData with the latent embedding in `obsm['X_<method>']`.
- `results/scib_metrics.csv` is the single source of truth for benchmark numbers in the main text.

## Compute budget

| Step | Approx. wall time (single mid-range GPU / 70k cells) |
|---|---|
| Preprocess | 3 min |
| MultiVI main | 40 min |
| MultiVI sensitivity | 40 min |
| MOFA+ | 25 min |
| Cobolt | 50 min |
| scIB metrics | 15 min |
| Biology pipeline | 10 min |
| **Total** | **~3 h** |

CPU-only mode: multiply by ~5x. Subsample to 20k cells via `src.preprocess.subsample(adata, n=20000)` for a quick first pass.

## File layout

```
CMML3_ICA2/
├── README.md
├── requirements.txt
├── environment.yml
├── .gitignore
├── data/
│   └── download_bmmc.py            # GEO downloader for GSE194122
├── src/
│   ├── preprocess.py               # shared feature-selection helpers
│   ├── metrics.py                  # scIB-inspired panel + composite score
│   └── plotting.py                 # publication-quality figure helpers
├── notebooks/
│   ├── 00_download_inspect.ipynb
│   ├── 01_preprocess.ipynb
│   ├── 02_multivi.ipynb
│   ├── 03_mofa.ipynb               # 30k CPU baseline
│   ├── 04_cobolt.ipynb
│   ├── 05_benchmark_scib.ipynb
│   └── 06_biology_interpretation.ipynb
├── scripts/
│   ├── make_fig1_panels.py         # Fig. 1 a/b UMAP rows + c heatmap + d trade-off
│   ├── make_missing_panels.py      # Fig. 2 a/b/c/d
│   ├── make_supp_figs.py           # Supp. Figs. S1 (a,b) + S2 (MOFA+ seed reproducibility)
│   ├── stitch_figures.py           # PDF assembly
│   └── validate_mofa.py            # seed-vs-seed MOFA+ sanity check
├── cloud/                          # GPU bundle for the full-dataset MOFA+ run
│   ├── README.md
│   ├── setup.sh
│   ├── requirements_cloud.txt
│   ├── pack_input.py               # local: build cloud/mofa_input.npz
│   ├── run_mofa_gpu.py             # on the GPU server: train, write mofa_seed{0,1}.npz
│   └── unpack_output.py            # local: write results/mofa.h5ad
├── results/                        # .h5ad / .csv caches (gitignored, rebuilt by notebooks)
└── figures/                        # .pdf exports (gitignored, rebuilt by scripts/)
```

## Known platform notes

- **Windows native**: `cobolt` and `mofapy2` install cleanly via pip on Python 3.10. `pycistarget` (originally planned for motif scanning) requires WSL or Linux; we therefore use `decoupler` + CollecTRI for TF activity inference (see `notebooks/06_biology_interpretation.ipynb`).
- **macOS**: PyTorch MPS works for MultiVI; Cobolt requires CPU fallback (`device='cpu'`).

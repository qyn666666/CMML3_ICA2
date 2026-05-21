# MOFA+ on a GPU cloud server

Goal: train MOFA+ on the **full 69 249-cell** BMMC Multiome dataset using GPU
acceleration (cupy), so the benchmark comparison against MultiVI / Cobolt is on
the same cells.

## 0. Local: pack the inputs (one-off, ~3 min)

From the project root with the local venv:

```powershell
D:\v\Scripts\python.exe cloud\pack_input.py
```

This writes `cloud\mofa_input.npz` (sparse CSR + minimal obs metadata,
~600-900 MB compressed). Copy `cloud\mofa_input.npz`, `cloud\run_mofa_gpu.py`,
`cloud\setup.sh`, and `cloud\requirements_cloud.txt` to the GPU server (scp,
JuiceFS, or the platform web upload — anything works).

Suggested cloud working dir layout:

```
mofa_cloud/
  run_mofa_gpu.py
  setup.sh
  requirements_cloud.txt
  mofa_input.npz
```

## 1. Cloud: install (one-off, ~3 min)

```bash
cd ~/multivi_project/mofa_cloud         # adjust to your actual path
ls -lh                                  # expect: mofa_input.npz (~559 MB) + 3 .py / .sh / .txt
```

If `setup.sh` is uploaded from Windows, it has CRLF line endings and `./setup.sh`
will die with `/usr/bin/env: 'bash\r': No such file or directory`. **Two options**:

**Option A (clean: convert + use):**

```bash
sed -i 's/\r$//' setup.sh requirements_cloud.txt *.py
chmod +x setup.sh
./setup.sh
```

**Option B (bullet-proof: conda env at Python 3.10).** Required if the cloud
image defaults to Python 3.12 / 3.13 - scipy 1.12 has no wheel above cp311 and
will fall back to a source build that needs OpenBLAS dev headers.

```bash
conda create -y -n mofa python=3.10
conda activate mofa
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    "numpy<2" "scipy<1.13" "mofapy2==0.7.4" "cupy-cuda12x==13.3.0" h5py

python -c "
import numpy, scipy, cupy, mofapy2
print('numpy', numpy.__version__, 'scipy', scipy.__version__)
print('cupy ', cupy.__version__, 'mofapy2', mofapy2.__version__)
free, total = cupy.cuda.Device(0).mem_info
print(f'GPU free {free/1e9:.2f}/{total/1e9:.2f} GB')
"
```

Either route ends with cupy reporting free GPU memory.

## 2. Cloud: main run (seed=0)

```bash
source .venv/bin/activate
python run_mofa_gpu.py \
    --input mofa_input.npz \
    --seed 0 \
    --factors 15 \
    --iter 2000 \
    --convergence medium \
    --out mofa_seed0.npz \
    2>&1 | tee mofa_seed0.log
```

Estimated time on a modern data-center GPU: **30-60 min**.

Sanity checks to do once it finishes:

* `mofa_seed0.log` ends with `summary: seed=0 factors_kept=K elbo=...`
* `mofa_seed0.npz` is ~5-10 MB
* No `cupy.cuda.memory.OutOfMemoryError` in the log

## 3. Cloud: reproducibility run (seed=1)

```bash
python run_mofa_gpu.py \
    --input mofa_input.npz \
    --seed 1 \
    --factors 15 \
    --iter 2000 \
    --convergence medium \
    --out mofa_seed1.npz \
    2>&1 | tee mofa_seed1.log
```

## 4. Local: import the result(s)

Download `mofa_seed0.npz` (and `seed1`) back into `cloud\` on Windows, then:

```powershell
D:\v\Scripts\python.exe cloud\unpack_output.py --input cloud\mofa_seed0.npz --out results\mofa.h5ad
D:\v\Scripts\python.exe cloud\unpack_output.py --input cloud\mofa_seed1.npz --out results\mofa_seed1.h5ad
```

These get picked up automatically by the next-stage notebooks.

## Troubleshooting

* **`/usr/bin/env: 'bash\r': No such file or directory`.** Windows CRLF line
  endings on `setup.sh`. Fix with `sed -i 's/\r$//' setup.sh`, then re-run; or
  follow Option B above.
* **`chmod: cannot access 'setup.sh'` while `ls` shows it.** Filename has a
  trailing `\r` from the upload (rare with web upload, common with paste).
  `ls -1 | cat -A` will show `setup.sh^M`; rename with
  `mv $'setup.sh\r' setup.sh`.
* **`mofa_input.npz: No such file or directory` during training.** The 559 MB
  blob did not upload (or is in another folder). Run
  `find ~ -name mofa_input.npz -size +500M` to locate it, or just
  `--input /full/path/to/mofa_input.npz`.
* **`OutOfMemoryError` from cupy.** Cut `--factors` to 12 first, then add
  `--no-gpu` and let it run on CPU (much slower; the host machine typically
  still has enough RAM for the 70k CPU path).
* **`numpy 2 vs numpy <2` complaint.** The pinned `cupy-cuda12x==13.3.0`
  fixes this; if the cloud image already has numpy 2, force-reinstall
  `numpy==1.26.4` before running.
* **Different exit time on the GPU.** ELBO + factors_kept printed at the end
  is what the benchmark cares about; wall-clock varies with the platform.

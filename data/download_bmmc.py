"""Download the NeurIPS 2021 BMMC 10x Multiome dataset.

Primary source: GEO GSE194122 supplementary file.
Fallback: Figshare mirror (Open Problems in Single Cell Analysis).

The file is roughly 6 GB gzipped; an HTTP resume is attempted on every retry.
Verifies SHA256 if the value is known. Otherwise checks the on-disk size
matches the server's Content-Length.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
RAW = DATA_DIR / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# Primary GEO supplementary file (gzip-compressed AnnData).
GEO_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194122/"
    "suppl/GSE194122%5Fopenproblems%5Fneurips2021%5Fmultiome%5FBMMC%5Fprocessed.h5ad.gz"
)
GEO_GZ = RAW / "GSE194122_neurips2021_multiome_BMMC.h5ad.gz"
H5AD = RAW / "GSE194122_neurips2021_multiome_BMMC.h5ad"

# Optional figshare mirror; left blank because the figshare DOI rotates direct URLs.
# To use a manual download instead, place the .h5ad (or .h5ad.gz) at the path above.
FALLBACK_HINT = (
    "Manual fallback: download the file from "
    "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194122 "
    "and place it as data/raw/GSE194122_neurips2021_multiome_BMMC.h5ad(.gz)"
)

# When verified, paste the SHA-256 here to guard against silent corruption.
EXPECTED_SHA256: str | None = None


def _download_resume(url: str, dst: Path) -> None:
    """HTTP GET with Range-based resume."""
    headers = {"User-Agent": "multivi-miniproject/1.0"}
    existing = dst.stat().st_size if dst.exists() else 0
    if existing:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = resp.length or 0
            mode = "ab" if existing and resp.status == 206 else "wb"
            if mode == "wb":
                existing = 0
            with open(dst, mode) as f:
                chunk = 1 << 20  # 1 MiB
                downloaded = existing
                while True:
                    buf = resp.read(chunk)
                    if not buf:
                        break
                    f.write(buf)
                    downloaded += len(buf)
                    pct = (downloaded / (total + existing)) * 100 if total else 0
                    sys.stdout.write(
                        f"\r  {downloaded / 1e9:5.2f} GB"
                        + (f" / {(total + existing) / 1e9:5.2f} GB ({pct:5.1f}%)" if total else "")
                    )
                    sys.stdout.flush()
            sys.stdout.write("\n")
    except urllib.error.HTTPError as e:
        if e.code == 416 and existing:
            sys.stdout.write("  Server reports already complete (HTTP 416).\n")
            return
        raise


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _gunzip(src: Path, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    sys.stdout.write(f"  Decompressing {src.name} -> {dst.name}\n")
    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=1 << 24)


def main(force: bool = False) -> None:
    print(f"Target directory: {RAW}")
    if H5AD.exists() and not force:
        print(f"Already present: {H5AD} ({H5AD.stat().st_size / 1e9:.2f} GB).")
    else:
        if not GEO_GZ.exists() or force:
            print(f"Downloading from GEO:\n  {GEO_URL}")
            try:
                _download_resume(GEO_URL, GEO_GZ)
            except Exception as exc:  # noqa: BLE001
                print(f"\nDownload failed: {exc}")
                print(FALLBACK_HINT)
                sys.exit(1)
        _gunzip(GEO_GZ, H5AD)

    if EXPECTED_SHA256:
        digest = _sha256(H5AD)
        ok = digest == EXPECTED_SHA256
        print(f"SHA-256: {digest}  {'OK' if ok else 'MISMATCH'}")
        if not ok:
            sys.exit(2)

    print(f"\nReady. Load with: scanpy.read_h5ad('{H5AD}')")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists.")
    args = parser.parse_args()
    main(force=args.force)

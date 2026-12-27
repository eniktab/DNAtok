"""Public-data downloader for the three biology case studies.

Idempotent: each function checks whether the target file already exists
and skips the download if so. Cache lives under ``bio_examples/_data/``.

Sources:
- hg38 chr21 (and any single chromosome): UCSC golden path.
- ClinVar SNV VCF: NCBI FTP (current release).
- ENCODE GM12878 CTCF ChIP-seq narrowPeak: ENCODE portal.

We avoid pulling the whole 3 GB hg38 reference — single-chromosome
files are sufficient for the case studies and reduce setup friction.
"""
from __future__ import annotations

import gzip
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

DATA_DIR = Path(os.environ.get("DNATOK_DATA_DIR", Path(__file__).resolve().parent))
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# hg38 — per-chromosome FASTA from UCSC
# ---------------------------------------------------------------------

UCSC_CHR_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/{chrom}.fa.gz"


def download_hg38_chrom(chrom: str = "chr21") -> Path:
    """Download a single hg38 chromosome FASTA. Returns the unzipped path."""
    out_gz = DATA_DIR / f"{chrom}.fa.gz"
    out_fa = DATA_DIR / f"{chrom}.fa"
    if out_fa.exists() and out_fa.stat().st_size > 0:
        return out_fa
    if not out_gz.exists():
        url = UCSC_CHR_URL.format(chrom=chrom)
        print(f"  fetching {url} -> {out_gz} ...", flush=True)
        urllib.request.urlretrieve(url, out_gz)
    print(f"  gunzipping -> {out_fa} ...", flush=True)
    with gzip.open(out_gz, "rb") as fin, open(out_fa, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    return out_fa


def load_chrom_sequence(chrom: str = "chr21") -> str:
    """Return the chromosome sequence as a single uppercase string."""
    fa = download_hg38_chrom(chrom)
    seq_chunks = []
    with open(fa) as f:
        for line in f:
            if line.startswith(">"):
                continue
            seq_chunks.append(line.strip())
    return "".join(seq_chunks).upper()


# ---------------------------------------------------------------------
# ClinVar — VCF of SNVs with pathogenic/benign labels
# ---------------------------------------------------------------------

CLINVAR_VCF_URL = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz"


def download_clinvar_vcf() -> Path:
    """Download the current ClinVar VCF (GRCh38). ~80 MB compressed."""
    out_gz = DATA_DIR / "clinvar.vcf.gz"
    if out_gz.exists() and out_gz.stat().st_size > 1_000_000:
        return out_gz
    print(f"  fetching {CLINVAR_VCF_URL} -> {out_gz} ...", flush=True)
    urllib.request.urlretrieve(CLINVAR_VCF_URL, out_gz)
    return out_gz


# ---------------------------------------------------------------------
# ENCODE — GM12878 CTCF ChIP-seq narrowPeak
# ---------------------------------------------------------------------

# ENCSR000AKB, file ENCFF797SDL — replicated peaks (IDR 0.05) for
# CTCF ChIP-seq in GM12878 on GRCh38. 41,952 peaks; FRiP 0.158.
# Verified against the ENCODE portal API.
ENCODE_CTCF_GM12878_URL = "https://www.encodeproject.org/files/ENCFF797SDL/@@download/ENCFF797SDL.bed.gz"


def download_encode_ctcf_gm12878() -> Path:
    """ENCODE GM12878 CTCF narrowPeak. ~1 MB."""
    out_gz = DATA_DIR / "encode_ctcf_gm12878.bed.gz"
    if out_gz.exists() and out_gz.stat().st_size > 100_000:
        return out_gz
    print(f"  fetching {ENCODE_CTCF_GM12878_URL} -> {out_gz} ...", flush=True)
    urllib.request.urlretrieve(ENCODE_CTCF_GM12878_URL, out_gz)
    return out_gz


if __name__ == "__main__":
    # Quick smoke test: download chr21 (small, fast).
    fa = download_hg38_chrom("chr21")
    print(f"chr21 path: {fa}")
    print(f"chr21 size: {fa.stat().st_size / 2**20:.1f} MiB")
    seq = load_chrom_sequence("chr21")
    print(f"chr21 length: {len(seq):,} bp")
    print(f"chr21 GC%: {(seq.count('G') + seq.count('C')) / max(1, len(seq) - seq.count('N')) * 100:.1f}%")
    print(f"chr21 N%: {seq.count('N') / len(seq) * 100:.1f}%")

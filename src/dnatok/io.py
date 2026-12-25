"""Zero-dependency `mmap` FASTA interval & VCF Ref/Alt variant-window streamers.

Eliminates external `pysam`/`pyfaidx` overhead when streaming genomic intervals
or centered `(REF, ALT)` variant-effect windows from indexed `.fa` + `.fai` (or
`.fa.gz`) reference assemblies directly into `DNATok.prefetch_batches()` or
`dnatok.accelerate()`.
"""
from __future__ import annotations

import dataclasses
import gzip
import mmap
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from dna_tokenizer import DNATok


# 256-byte case-preserving IUPAC nucleotide complement lookup table:
# A<->T, C<->G, R<->Y, S<->S, W<->W, K<->M, B<->V, D<->H, N<->N, U<->A
_IUPAC_SRC = b"ACGTRYSWKMBDHVNUacgtryswkmbdhvnu"
_IUPAC_DST = b"TGCAYRSWMKVHDBNAtgcayrswmkvhdbna"
_COMP_TABLE = bytes.maketrans(_IUPAC_SRC, _IUPAC_DST)
_STRIP_NL = b"\r\n"


def reverse_complement_ascii(seq: Union[str, bytes]) -> str:
    """Case-preserving IUPAC reverse-complement in C-speed `bytes.translate`."""
    raw = seq.encode("ascii") if isinstance(seq, str) else seq
    return raw.translate(_COMP_TABLE)[::-1].decode("ascii")


@dataclasses.dataclass(frozen=True)
class FaiEntry:
    name: str
    length: int
    offset: int
    line_bases: int
    line_bytes: int


class IndexedFastaMmap:
    """Zero-dependency `mmap` reader over `.fa` + `.fai` (with `.fa.gz` fallback)."""

    def __init__(self, fasta_path: Union[str, Path], *, uppercase: bool = False) -> None:
        self.fasta_path = Path(fasta_path)
        self.uppercase = uppercase
        self._fh = None
        self._mm: Optional[mmap.mmap] = None
        self._index: Dict[str, FaiEntry] = {}
        self._mem_chroms: Optional[Dict[str, bytes]] = None

        fai_path = Path(str(self.fasta_path) + ".fai")
        if not str(self.fasta_path).endswith(".gz") and fai_path.is_file():
            for line in fai_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) >= 5:
                    self._index[parts[0]] = FaiEntry(
                        name=parts[0],
                        length=int(parts[1]),
                        offset=int(parts[2]),
                        line_bases=int(parts[3]),
                        line_bytes=int(parts[4]),
                    )
            self._fh = open(self.fasta_path, "rb")
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        else:
            # Transparent fallback for unindexed .fa or .fa.gz files
            self._mem_chroms = {}
            op = gzip.open if str(self.fasta_path).endswith(".gz") else open
            cur_name: Optional[str] = None
            chunks: List[bytes] = []
            with op(self.fasta_path, "rb") as f:
                for raw_ln in f:
                    if raw_ln.startswith(b">"):
                        if cur_name is not None:
                            self._mem_chroms[cur_name] = b"".join(chunks)
                        cur_name = raw_ln[1:].strip().split()[0].decode("ascii", errors="replace")
                        chunks = []
                    else:
                        chunks.append(raw_ln.strip())
                if cur_name is not None:
                    self._mem_chroms[cur_name] = b"".join(chunks)

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "IndexedFastaMmap":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _resolve_chrom(self, chrom: str) -> str:
        store = self._index if self._mm is not None else (self._mem_chroms or {})
        if chrom in store:
            return chrom
        alt = chrom[3:] if chrom.startswith("chr") else ("chr" + chrom)
        if alt in store:
            return alt
        raise KeyError(f"Contig {chrom!r} not found in {self.fasta_path}")

    def chrom_length(self, chrom: str) -> int:
        c = self._resolve_chrom(chrom)
        if self._mm is not None:
            return self._index[c].length
        assert self._mem_chroms is not None
        return len(self._mem_chroms[c])

    def fetch_bytes(self, chrom: str, start: int, end: int, strand: str = "+", pad_oob_with_n: bool = True) -> bytes:
        """Fetch 0-based half-open `[start, end)` as raw ASCII bytes."""
        if end <= start:
            return b""
        c = self._resolve_chrom(chrom)
        clen = self.chrom_length(c)

        left_pad = 0
        right_pad = 0
        q_start = start
        q_end = end
        if q_start < 0:
            if pad_oob_with_n:
                left_pad = min(end - start, -q_start)
            q_start = 0
        if q_end > clen:
            if pad_oob_with_n:
                right_pad = min(end - start - left_pad, q_end - clen)
            q_end = clen

        if q_start >= q_end:
            core = b""
        elif self._mm is not None:
            ent = self._index[c]
            b_start = ent.offset + (q_start // ent.line_bases) * ent.line_bytes + (q_start % ent.line_bases)
            last = q_end - 1
            b_end = ent.offset + (last // ent.line_bases) * ent.line_bytes + (last % ent.line_bases) + 1
            raw = self._mm[b_start:b_end]
            core = raw.translate(None, _STRIP_NL) if (ent.line_bytes != ent.line_bases) else raw
        else:
            assert self._mem_chroms is not None
            core = self._mem_chroms[c][q_start:q_end]

        if left_pad or right_pad:
            core = (b"N" * left_pad) + core + (b"N" * right_pad)
        if self.uppercase:
            core = core.upper()
        if strand == "-":
            core = core.translate(_COMP_TABLE)[::-1]
        return core

    def fetch(self, chrom: str, start: int, end: int, strand: str = "+", pad_oob_with_n: bool = True) -> str:
        return self.fetch_bytes(chrom, start, end, strand=strand, pad_oob_with_n=pad_oob_with_n).decode("ascii")


class FastaWindowStream:
    """Streams BED / `(chrom, start, end[, strand])` intervals directly into
    sequence batches or overlapped GPU token tensors."""

    def __init__(
        self,
        fasta_path: Union[str, Path],
        intervals: Sequence[Union[Tuple[str, int, int], Tuple[str, int, int, str]]],
        *,
        batch_size: int = 64,
        uppercase: bool = False,
    ) -> None:
        self.fasta_path = Path(fasta_path)
        self.intervals = intervals
        self.batch_size = max(1, int(batch_size))
        self.uppercase = uppercase

    def iter_string_batches(self) -> Iterator[List[str]]:
        with IndexedFastaMmap(self.fasta_path, uppercase=self.uppercase) as fa:
            batch: List[str] = []
            for iv in self.intervals:
                chrom, st, en = iv[0], int(iv[1]), int(iv[2])
                strand = iv[3] if len(iv) >= 4 else "+"  # type: ignore[misc]
                batch.append(fa.fetch(chrom, st, en, strand=strand))
                if len(batch) >= self.batch_size:
                    yield batch
                    batch = []
            if batch:
                yield batch

    def iter_device_batches(self, tokenizer_or_dnatok: Any, *, device: str = "cuda") -> Iterator[Tuple[Any, Any]]:
        """Yield `(input_ids, attention_mask)` directly on `device`."""
        dn = tokenizer_or_dnatok if isinstance(tokenizer_or_dnatok, DNATok) else (
            tokenizer_or_dnatok._get_dnatok_engine()
            if hasattr(tokenizer_or_dnatok, "_get_dnatok_engine")
            else DNATok.from_tokenizer(tokenizer_or_dnatok)
        )
        for batch in self.iter_string_batches():
            yield dn.encode_batch_to_device(batch, device=device)


class VcfRefAltStream:
    """Streams paired `(REF, ALT)` centered genomic windows of exact length
    `window_bp` for SNVs, insertions, and deletions from a FASTA + VCF records."""

    def __init__(
        self,
        fasta_path: Union[str, Path],
        variants: Sequence[Tuple[str, int, str, str]],
        *,
        window_bp: int = 4096,
        variants_per_batch: int = 32,
        uppercase: bool = True,
        verify_ref: bool = True,
    ) -> None:
        self.fasta_path = Path(fasta_path)
        self.variants = variants  # 1-based VCF (chrom, pos_1based, ref, alt)
        self.window_bp = int(window_bp)
        self.variants_per_batch = max(1, int(variants_per_batch))
        self.uppercase = uppercase
        self.verify_ref = verify_ref

    def iter_ref_alt_string_batches(self) -> Iterator[List[str]]:
        """Yield interleaved `[ref_0, alt_0, ref_1, alt_1, ...]` string batches
        where every REF and ALT window has exact length `window_bp`."""
        half = self.window_bp // 2
        with IndexedFastaMmap(self.fasta_path, uppercase=self.uppercase) as fa:
            batch: List[str] = []
            for chrom, pos_1b, ref_a, alt_a in self.variants:
                ref_b = ref_a.upper().encode("ascii") if self.uppercase else ref_a.encode("ascii")
                alt_b = alt_a.upper().encode("ascii") if self.uppercase else alt_a.encode("ascii")
                zpos = int(pos_1b) - 1
                ref_len = len(ref_b)
                alt_len = len(alt_b)

                # Reference window [zpos - half, zpos - half + window_bp)
                w_start = zpos - half
                ref_win = fa.fetch_bytes(chrom, w_start, w_start + self.window_bp, pad_oob_with_n=True)
                if self.verify_ref:
                    obs_ref = ref_win[half : half + ref_len]
                    if obs_ref.upper() != ref_b.upper():
                        raise ValueError(
                            f"VCF REF mismatch at {chrom}:{pos_1b}: expected {ref_a!r}, observed {obs_ref.decode('ascii')!r}"
                        )

                # Centered ALT window of exact length `window_bp` (handles SNVs, insertions, and deletions!)
                need_right = self.window_bp - half - alt_len
                if need_right >= 0:
                    left_flank = fa.fetch_bytes(chrom, zpos - half, zpos, pad_oob_with_n=True)
                    right_flank = fa.fetch_bytes(chrom, zpos + ref_len, zpos + ref_len + need_right, pad_oob_with_n=True)
                    alt_win = left_flank + alt_b + right_flank
                else:
                    # Large insertion exceeding right half-window: center or truncate right end to window_bp
                    left_flank = fa.fetch_bytes(chrom, zpos - half, zpos, pad_oob_with_n=True)
                    alt_win = (left_flank + alt_b)[: self.window_bp]

                batch.append(ref_win.decode("ascii"))
                batch.append(alt_win.decode("ascii"))
                if len(batch) >= self.variants_per_batch * 2:
                    yield batch
                    batch = []
            if batch:
                yield batch

    def iter_device_batches(self, tokenizer_or_dnatok: Any, *, device: str = "cuda") -> Iterator[Tuple[Any, Any]]:
        dn = tokenizer_or_dnatok if isinstance(tokenizer_or_dnatok, DNATok) else (
            tokenizer_or_dnatok._get_dnatok_engine()
            if hasattr(tokenizer_or_dnatok, "_get_dnatok_engine")
            else DNATok.from_tokenizer(tokenizer_or_dnatok)
        )
        for batch in self.iter_ref_alt_string_batches():
            yield dn.encode_batch_to_device(batch, device=device)

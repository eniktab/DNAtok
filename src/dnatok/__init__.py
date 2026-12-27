"""DNAtok: Bit-exact GPU-native tokenization for genomic foundation models.

Provides both:
  1. Zero-call-site-change 1-line Hugging Face drop-in acceleration:
         import dnatok
         tokenizer = dnatok.accelerate(tokenizer, device="cuda")
         batch = tokenizer(sequences, return_tensors="pt", padding=True)
  2. Self-certifying SHA-256 parity certificates & anytime-valid online auditing:
         cert = dnatok.certify(tokenizer)
  3. Zero-copy mmap FASTA & VCF Ref/Alt variant-window streaming:
         from dnatok.io import FastaWindowStream, VcfRefAltStream
  4. Direct low-level GPU & dual-stream APIs (`DNATok`):
         dna = dnatok.from_tokenizer(tokenizer)
         ids_gpu, mask_gpu = dna.encode_batch_to_device(sequences, device="cuda")
"""
from __future__ import annotations

from dna_tokenizer import DNATok
from dnatok.certify import ParityCertificate, certify
from dnatok.hf_dropin import ParityViolationError, accelerate
from dnatok.io import FastaWindowStream, VcfRefAltStream, reverse_complement_ascii

__version__ = "2.2.0"


def from_tokenizer(tokenizer, **kwargs) -> DNATok:
    """Construct a verified `DNATok` runtime directly from an upstream tokenizer."""
    return DNATok.from_tokenizer(tokenizer, **kwargs)


__all__ = [
    "__version__",
    "DNATok",
    "from_tokenizer",
    "accelerate",
    "certify",
    "ParityCertificate",
    "ParityViolationError",
    "FastaWindowStream",
    "VcfRefAltStream",
    "reverse_complement_ascii",
]

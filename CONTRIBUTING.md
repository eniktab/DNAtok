# Contributing to DNAtok

Contributions adding support for new genomic foundation-model tokenizers, hardware backends, or biological workflows are welcome.

## Core Invariant: Bit-Identical Exactness

Every fast path in DNAtok **must** produce bit-identical `input_ids` and `attention_mask` tensors compared to the upstream reference tokenizer across real genomic loci and adversarial edge cases (`N`-runs, partial-$k$ tails, lowercase soft-masked repeats, IUPAC ambiguity codes, delimiter barriers, and `16–32 kbp` contigs). Any input outside a kernel's verified domain must fall back automatically to the upstream tokenizer rather than approximate silently.

## Local Development Setup

```bash
git clone https://github.com/eniktab/DNAtok.git
cd DNAtok
pip install -e ".[dev,examples]"

# Check environment & CUDA kernel status
dnatok --version
dnatok doctor

# Run the unit and parity regression suite
pytest -q
```

## Adding or Verifying a New Genomic Model

1. Test zero-code discovery immediately with the CLI:
   ```bash
   dnatok info --model <org>/<model-name>
   dnatok certify --model <org>/<model-name> --n 256 --window 1024
   dnatok bench --model <org>/<model-name> --n 1024 --window 1024
   ```
2. Register the validated configuration in `MODEL_REGISTRY` (`src/dnatok_cli.py`) and `MODEL_SPECS` (`benchmarks/model_registry.py`), and add a parity regression test under `tests/`.

#!/usr/bin/env bash
# DNAtok container & package smoke test across all three backends,
# one-line Hugging Face drop-in (`dnatok.accelerate`), SHA-256 parity certificates,
# and mmap FASTA / VCF streaming (`dnatok.io`).
#
# Usage:
#   /work/docker/smoke_test.sh             # Full 10-model Hub/cache + synthetic check
#   /work/docker/smoke_test.sh --offline   # Air-gapped zero-network check (HPC/CI)
set -euo pipefail

OFFLINE=0
if [[ "${1:-}" == "--offline" ]]; then
    OFFLINE=1
fi

echo "============================================================"
echo "DNAtok container & package smoke test (offline=${OFFLINE})"
echo "============================================================"

echo "[1] CLI version & offline doctor check"
dnatok --version
dnatok doctor

echo "[2] dnatok list-models --json (expect 19 configurations)"
N_REG=$(dnatok list-models --json | python3 -c "import json,sys; rows=json.load(sys.stdin); assert len(rows)==19, len(rows); print(len(rows))")
echo "    OK (${N_REG} registered open-weight configurations)"

echo "[3] Zero-network synthetic parity across 1-nt, 6-mer, and BPE backends"
pytest -q tests/test_release_v22_adoption.py tests/test_dnatok_package_and_dropin.py

if [[ "$OFFLINE" -eq 1 ]]; then
    echo "============================================================"
    echo "Offline smoke test PASSED"
    echo "============================================================"
    exit 0
fi

MODELS=(
    "zhihan1996/DNABERT-2-117M"
    "PoetschLab/GROVER"
    "AIRI-Institute/gena-lm-bert-base-t2t"
    "metagene-ai/METAGENE-1"
    "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
    "GenerTeam/GENERator-v2-eukaryote-1.2b-base"
    "HuggingFaceBio/Carbon-500M"
    "InstaDeepAI/NTv3_650M_post_131kb"
    "LongSafari/hyenadna-large-1m-seqlen-hf"
    "arcinstitute/evo2_1b_base"
)

PASS=0
FAIL=0
for model in "${MODELS[@]}"; do
    echo "------------------------------------------------------------"
    echo "Model: $model"
    if ! dnatok info --model "$model" --json > /tmp/info.json 2>/tmp/info.err; then
        echo "    [info]     FAIL (see /tmp/info.err)"; cat /tmp/info.err
        FAIL=$((FAIL + 1)); continue
    fi
    PATH_SELECTED=$(python3 -c "import json, torch; p=json.load(open('/tmp/info.json'))['selected_path']; assert (not torch.cuda.is_available()) or p != 'upstream-reference', f'Unexpected fallback on GPU: {p}'; print(p)")
    echo "    [info]     OK (path=$PATH_SELECTED)"

    if ! dnatok certify --model "$model" --n 64 --window 512 --json > /tmp/cert.json 2>/tmp/cert.err; then
        echo "    [certify]  FAIL (see /tmp/cert.err)"; cat /tmp/cert.err
        FAIL=$((FAIL + 1)); continue
    fi
    TIER=$(python3 -c "import json; c=json.load(open('/tmp/cert.json')); assert c['verified_exact'] is True; print(c['proof_tier'])")
    echo "    [certify]  OK (tier=$TIER, exact=True)"
    PASS=$((PASS + 1))
done

echo "============================================================"
echo "Summary: passed=${PASS}/${#MODELS[@]} failed=${FAIL}/${#MODELS[@]}"
[ "$FAIL" -eq 0 ]

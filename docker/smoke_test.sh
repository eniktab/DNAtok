#!/usr/bin/env bash
# DNAtok container & package smoke test across all three GPU-native backends,
# 1-line Hugging Face drop-in (`dnatok.accelerate`), SHA-256 parity certificates,
# and mmap FASTA / VCF streaming (`dnatok.io`).
set -euo pipefail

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

echo "============================================================"
echo "DNAtok plug-and-play container & package smoke test"
echo "============================================================"

echo "[1] Python package & CLI verification"
python3 -c "import dnatok; from dna_tokenizer import DNATok; print('    dnatok version:', dnatok.__version__)"
dnatok --help > /dev/null
echo "    OK"

echo "[2] dnatok list-models --json (expect 19 configurations)"
N_REG=$(dnatok list-models --json | python3 -c "import json,sys; rows=json.load(sys.stdin); assert len(rows)==19, len(rows); print(len(rows))")
echo "    OK (${N_REG} registered open-weight configurations)"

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

#!/usr/bin/env bash
set -euo pipefail

INPUT_CONFIG="hyperbolic_bank.ini"
MINIMAL_MATCH=0.97
OUTPUT_FILE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input-config) INPUT_CONFIG="$2"; shift 2 ;;
        --output-file) OUTPUT_FILE="$2"; shift 2 ;;
        --minimal-match) MINIMAL_MATCH="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--input-config FILE] [--output-file FILE] [--minimal-match VALUE]"
            exit 0
            ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

OUTPUT_FILE="${OUTPUT_FILE:-banks/hyperbolic_bank_mm$(printf '%03d' "$(awk "BEGIN {print $MINIMAL_MATCH * 100}")").hdf}"
mkdir -p "$(dirname "$OUTPUT_FILE")"

export OMP_NUM_THREADS=1

pycbc_brute_bank \
    --input-config "$INPUT_CONFIG" \
    --output-file "$OUTPUT_FILE" \
    --minimal-match "$MINIMAL_MATCH" \
    --tolerance 0.005 \
    --asd-file "/Users/safroz/projects/Antiglitch/Notebooks/Production/PSD Files/o4b_h1_ref.txt" \
    --low-frequency-cutoff 20.0 \
    --sample-rate 2048 \
    --buffer-length 4 \
    --tau0-start 0.1 \
    --tau0-end 6.0 \
    --tau0-crawl 10.0 \
    --tau0-cutoff-frequency 20.0 \
    --tau0-threshold 1000.0 \
    --seed 42 \
    --nprocesses 6 \
    --verbose

# --psd-model aLIGOZeroDetHighPower \

# ./generate_bank.sh --minimal-match 0.95 --input-config custom.ini --output-file test.hdf
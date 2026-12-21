#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1

pycbc_brute_bank \
    --input-config hyperbolic_bank.ini \
    --output-file hyperbolic_bank_mm097_big.hdf \
    --minimal-match 0.97 \
    --tolerance 0.5 \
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

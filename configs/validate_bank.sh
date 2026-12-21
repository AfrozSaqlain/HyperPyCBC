#!/usr/bin/env bash
set -euo pipefail

python validate_bank.py \
    --bank-file hyperbolic_bank_mm097_big.hdf \
    --input-config hyperbolic_bank.ini \
    --n-injections 1000 \
    --seed 12345 \
    --asd-file "/Users/safroz/projects/Antiglitch/Notebooks/Production/PSD Files/o4b_h1_ref.txt" \
    --low-frequency-cutoff 20.0 \
    --sample-rate 2048 \
    --buffer-length 4 \
    --output-hdf banksim_mm097_big.hdf \
    --output-plot banksim_mm097_big.png


# --psd-model aLIGOZeroDetHighPower \
#!/usr/bin/env bash
set -euo pipefail

mkdir -p banksim/plots

python configs/validate_bank.py \
    --bank-file banks/hyperbolic_bank_mm097.hdf \
    --input-config configs/hyperbolic_bank.ini \
    --n-injections 1000 \
    --seed 12345 \
    --asd-file "/Users/safroz/projects/Antiglitch/Notebooks/Production/PSD Files/o4b_h1_ref.txt" \
    --low-frequency-cutoff 20.0 \
    --sample-rate 2048 \
    --buffer-length 4 \
    --output-hdf banksim/banksim_mm097.hdf \
    --output-plot banksim/plots/banksim_mm097.png

# --psd-model aLIGOZeroDetHighPower \
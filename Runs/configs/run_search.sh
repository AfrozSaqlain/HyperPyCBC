#!/usr/bin/env bash
set -euo pipefail

# Run a detector-agnostic single-IFO PyCBC matched-filter search for hyperbolic
# encounters (works for H1, L1, V1, etc.).
#
# Usage:
#   ./configs/run_search_h1.sh \
#     --bank-file banks/hyperbolic_bank_mm097.hdf \
#     --frame-file data/H-H1_GWOSC_O4a_4KHZ_R1-1387458560-4096.gwf \
#     --channel H1:GWOSC-4KHZ_R1_STRAIN \
#     --gps-start 1387458568 \
#     --gps-end 1387462648 \
#     --output-file search/H1_O4a_1387458560_4096_hyperbolic_trigs.hdf
#
# L1 example:
#   ./configs/run_search_h1.sh \
#     --bank-file banks/hyperbolic_bank_mm097.hdf \
#     --frame-file data/L-L1_GWOSC_O4a_4KHZ_R1-1387458560-4096.gwf \
#     --channel L1:GWOSC-4KHZ_R1_STRAIN \
#     --gps-start 1387458568 \
#     --gps-end 1387462648 \
#     --output-file search/L1_O4a_1387458560_4096_hyperbolic_trigs.hdf
#
# Note: pycbc_inspiral reads [gps_start - pad_data, gps_end + pad_data] with
#       pad_data = 8 s, so pass frame_start + 8 and frame_end - 8.
# All 6 options can also be supplied via environment variables of the same name.

usage() {
  cat <<EOF
Usage: $0 [options]

Required options (via CLI flags or environment variables):
  --bank-file PATH      Template bank HDF5 file (env: BANK_FILE)
  --frame-file PATH     Input .gwf frame file (env: FRAME_FILE)
  --channel NAME        Strain channel name, e.g. H1:GWOSC-4KHZ_R1_STRAIN or
                        L1:GWOSC-4KHZ_R1_STRAIN (env: CHANNEL)
  --gps-start INT       Analysis GPS start time (frame_start + 8 s) (env: GPS_START)
  --gps-end INT         Analysis GPS end time (frame_end - 8 s) (env: GPS_END)
  --output-file PATH    Output triggers HDF5 file (env: OUTPUT_FILE)
  -h, --help            Show this help message and exit

Optional environment overrides:
  CHISQ_BINS            Number of power-chisq bins (default: 16)
  AUTOGATING            Whitened-strain autogating threshold (default: 100)
EOF
}

BANK_FILE="${BANK_FILE:-}"
FRAME_FILE="${FRAME_FILE:-}"
CHANNEL="${CHANNEL:-}"
GPS_START="${GPS_START:-}"
GPS_END="${GPS_END:-}"
OUTPUT_FILE="${OUTPUT_FILE:-}"
CHISQ_BINS="${CHISQ_BINS:-16}"
AUTOGATING="${AUTOGATING:-100}"
PAD_DATA=8

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bank-file)
      [[ $# -ge 2 ]] || { echo "Error: --bank-file requires a value." >&2; exit 2; }
      BANK_FILE="$2"
      shift 2
      ;;
    --frame-file)
      [[ $# -ge 2 ]] || { echo "Error: --frame-file requires a value." >&2; exit 2; }
      FRAME_FILE="$2"
      shift 2
      ;;
    --channel)
      [[ $# -ge 2 ]] || { echo "Error: --channel requires a value." >&2; exit 2; }
      CHANNEL="$2"
      shift 2
      ;;
    --gps-start)
      [[ $# -ge 2 ]] || { echo "Error: --gps-start requires a value." >&2; exit 2; }
      GPS_START="$2"
      shift 2
      ;;
    --gps-end)
      [[ $# -ge 2 ]] || { echo "Error: --gps-end requires a value." >&2; exit 2; }
      GPS_END="$2"
      shift 2
      ;;
    --output-file)
      [[ $# -ge 2 ]] || { echo "Error: --output-file requires a value." >&2; exit 2; }
      OUTPUT_FILE="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

missing=()
[[ -n "$BANK_FILE" ]]   || missing+=("--bank-file")
[[ -n "$FRAME_FILE" ]]  || missing+=("--frame-file")
[[ -n "$CHANNEL" ]]     || missing+=("--channel")
[[ -n "$GPS_START" ]]   || missing+=("--gps-start")
[[ -n "$GPS_END" ]]     || missing+=("--gps-end")
[[ -n "$OUTPUT_FILE" ]] || missing+=("--output-file")

if [[ ${#missing[@]} -gt 0 ]]; then
  echo "Error: missing required option(s): ${missing[*]}" >&2
  echo >&2
  usage >&2
  exit 2
fi

[[ -f "$BANK_FILE" ]]  || { echo "Error: bank file not found: $BANK_FILE" >&2; exit 1; }
[[ -f "$FRAME_FILE" ]] || { echo "Error: frame file not found: $FRAME_FILE" >&2; exit 1; }
[[ "$GPS_START" =~ ^[0-9]+$ ]] || { echo "Error: --gps-start must be an integer: $GPS_START" >&2; exit 2; }
[[ "$GPS_END" =~ ^[0-9]+$ ]]   || { echo "Error: --gps-end must be an integer: $GPS_END" >&2; exit 2; }
(( GPS_END > GPS_START ))      || { echo "Error: --gps-end ($GPS_END) must be > --gps-start ($GPS_START)." >&2; exit 2; }

mkdir -p "$(dirname "$OUTPUT_FILE")"

echo "Running hyperbolic search: channel=${CHANNEL} | GPS=[${GPS_START}, ${GPS_END}] | bank=${BANK_FILE} | frame=${FRAME_FILE} | output=${OUTPUT_FILE}"

pycbc_inspiral \
  --bank-file "$BANK_FILE" \
  --approximant hyperbolic \
  --channel-name "$CHANNEL" \
  --frame-files "$FRAME_FILE" \
  --gps-start-time "$GPS_START" \
  --gps-end-time "$GPS_END" \
  --sample-rate 2048 \
  --low-frequency-cutoff 20.0 \
  --strain-high-pass 15 \
  --pad-data "$PAD_DATA" \
  --segment-length 256 \
  --segment-start-pad 64 \
  --segment-end-pad 16 \
  --psd-estimation median \
  --psd-segment-length 16 \
  --psd-segment-stride 8 \
  --psd-inverse-length 16 \
  --chisq-bins "$CHISQ_BINS" \
  --snr-threshold 5.5 \
  --newsnr-threshold 4.5 \
  --cluster-window 1.0 \
  --autogating-threshold "$AUTOGATING" \
  --autogating-width 0.25 \
  --autogating-taper 0.25 \
  --autogating-pad 16 \
  --output "$OUTPUT_FILE" \
  --verbose

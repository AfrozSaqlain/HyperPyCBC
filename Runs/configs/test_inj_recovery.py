#!/usr/bin/env python3
"""Inject known hyperbolic waveforms into a short real O4a strain segment, run
`pycbc_inspiral`, and calibrate:
  1. Exact trigger `end_time` vs true waveform peak GPS time (per template).
  2. Recovered SNR, power-chisq, and newsnr across --chisq-bins values.
  3. Whether --autogating-threshold preserves loud hyperbolic injections.
"""

import argparse
import os
import subprocess
import tempfile

import h5py
import numpy as np
import pycbc.frame
import pycbc.psd
import pycbc.types
import pycbc.waveform.bank as wb
from pycbc.events.ranking import newsnr as compute_newsnr


def load_template_waveform(bank_path, tmpl_idx, sr, f_low, duration=8.0):
    """Generate a single template FD waveform via FilterBank and return TD + peak offset."""
    delta_f = 1.0 / duration
    delta_t = 1.0 / sr
    tlen = int(round(duration * sr))
    flen = tlen // 2 + 1
    fb = wb.FilterBank(
        bank_path, filter_length=flen, delta_f=delta_f,
        dtype=np.complex128, low_frequency_cutoff=f_low,
    )
    wf_fd = fb[tmpl_idx]
    # Note: FilterBank applies shift/epoch=-duration when building the filter
    td = wf_fd.to_timeseries(delta_t=delta_t)
    pk_idx = int(np.argmax(np.abs(td.numpy())))
    t_pk_rel = float(td.sample_times[pk_idx])  # negative relative to end_time=0
    return td, t_pk_rel, dict(zip(wf_fd.params.dtype.names, wf_fd.params.tolist()))


def measure_optimal_snr(h_td, psd_interp, f_low):
    hf = h_td.to_frequencyseries()
    kmin = int(round(f_low / hf.delta_f))
    kmax = min(len(hf), len(psd_interp))
    p = psd_interp[kmin:kmax].numpy()
    h = hf[kmin:kmax].numpy()
    good = np.isfinite(p) & (p > 0)
    return float(np.sqrt(4.0 * hf.delta_f * np.sum((np.abs(h[good]) ** 2) / p[good])))


def run_inspiral(gwf_path, channel, bank_path, out_hdf, gps_start, gps_end, chisq_bins, autogating):
    cmd = [
        "pycbc_inspiral",
        "--bank-file", bank_path,
        "--approximant", "hyperbolic",
        "--channel-name", channel,
        "--frame-files", gwf_path,
        "--gps-start-time", str(gps_start),
        "--gps-end-time", str(gps_end),
        "--sample-rate", "2048",
        "--low-frequency-cutoff", "20.0",
        "--strain-high-pass", "15",
        "--pad-data", "8",
        "--segment-length", "256",
        "--segment-start-pad", "64",
        "--segment-end-pad", "16",
        "--psd-estimation", "median",
        "--psd-segment-length", "16",
        "--psd-segment-stride", "8",
        "--psd-inverse-length", "16",
        "--chisq-bins", str(chisq_bins),
        "--snr-threshold", "5.5",
        "--newsnr-threshold", "4.0",
        "--cluster-window", "1.0",
        "--output", out_hdf,
    ]
    if autogating is not None:
        cmd += [
            "--autogating-threshold", str(autogating),
            "--autogating-width", "0.25",
            "--autogating-taper", "0.25",
            "--autogating-pad", "16",
        ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"pycbc_inspiral failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gwf", required=True)
    ap.add_argument("--channel", default="H1:GWOSC-4KHZ_R1_STRAIN")
    ap.add_argument("--ifo", default=None, help="Detector prefix (default: inferred from --channel).")
    ap.add_argument("--bank", required=True)
    ap.add_argument("--gps-start", type=int, default=1387458560)
    ap.add_argument("--seg-len", type=int, default=256)
    ap.add_argument("--chisq-bins", default="8,16")
    ap.add_argument("--autogating", type=float, default=100.0)
    args = ap.parse_args()

    ifo = args.ifo or args.channel.split(":")[0]
    gps_start = args.gps_start
    # pad_data=8 on each side => read [start, start + seg_len + 16]
    read_end = gps_start + args.seg_len + 16
    raw = pycbc.frame.read_frame(args.gwf, args.channel, start_time=gps_start, end_time=read_end)
    sr_orig = int(round(raw.sample_rate))
    dt_orig = 1.0 / sr_orig

    # Estimate local PSD at 2048 Hz for scaling injections to target optimal SNR
    psd_est = pycbc.psd.welch(raw.resample(1.0 / 2048.0), seg_len=16 * 2048, seg_stride=8 * 2048)

    # Inject 3 templates spanning low/mid/high mass well inside the analyzed window
    # Analyzed window is [gps_start + 8 + 64, read_end - 8 - 16] = [gps_start+72, gps_start+248]
    inj_specs = [
        # (tmpl_idx, target_snr, peak_offset_from_start)
        (10, 12.0, 100.0),  # low mass (m1=13.0, m2=10.4)
        (0,  15.0, 145.0),  # mid mass (m1=56.6, m2=15.8)
        (6,  20.0, 190.0),  # high mass (m1=111.4, m2=35.6)
        (0,  35.0, 225.0),  # loud mid mass (test autogating)
    ]

    inj_strain = raw.copy()
    inj_meta = []
    for ti, target_snr, t_off in inj_specs:
        td_tmpl, t_pk_rel, tp = load_template_waveform(args.bank, ti, sr_orig, 20.0, duration=4.0)
        psd_i = pycbc.psd.interpolate(psd_est, 1.0 / 4.0)
        opt0 = measure_optimal_snr(td_tmpl, psd_i, 20.0)
        scale = target_snr / opt0
        h_arr = td_tmpl.numpy() * scale

        # Place waveform peak exactly at gps_start + t_off
        pk_idx_in_h = int(np.argmax(np.abs(h_arr)))
        t_pk_gps = float(gps_start + t_off)
        pk_idx_in_data = int(round(t_off / dt_orig))
        i0 = pk_idx_in_data - pk_idx_in_h
        i1 = i0 + len(h_arr)
        inj_strain.data[i0:i1] += h_arr

        # Also measure exact FilterBank peak offset at search rate 2048 Hz
        _, t_pk_rel_2k, _ = load_template_waveform(args.bank, ti, 2048.0, 20.0, duration=4.0)
        inj_meta.append((ti, target_snr, t_pk_gps, t_pk_rel_2k, tp["mass1"], tp["mass2"]))

    chisq_list = [int(x.strip()) for x in args.chisq_bins.split(",")]

    with tempfile.TemporaryDirectory() as tmp:
        inj_gwf = os.path.join(tmp, "inj_test.gwf")
        pycbc.frame.write_frame(inj_gwf, args.channel, inj_strain)

        for cb in chisq_list:
            out_hdf = os.path.join(tmp, f"trigs_cb{cb}.hdf")
            run_inspiral(inj_gwf, args.channel, args.bank, out_hdf, gps_start + 8, read_end - 8, cb, args.autogating)
            print(f"\n=== Injection Recovery (chisq_bins={cb}, autogating={args.autogating}) ===")
            with h5py.File(out_hdf, "r") as f:
                g = f[ifo]
                if cb == chisq_list[0]:
                    print(f"  HDF5 {ifo} keys:", list(g.keys()))
                if "snr" not in g or len(g["snr"]) == 0:
                    print("  No triggers!")
                    continue
                snr = g["snr"][:]
                chisq = g["chisq"][:]
                dof = g["chisq_dof"][:]
                end_t = g["end_time"][:]
                if "template_id" in g:
                    tid = g["template_id"][:]
                elif "template_hash" in g:
                    tb = wb.TemplateBank(args.bank)
                    h2i = {int(h): i for i, h in enumerate(tb.table["template_hash"])}
                    tid = np.array([h2i.get(int(h), -1) for h in g["template_hash"][:]])
                else:
                    tid = np.full(len(snr), -1)
                # PyCBC stores chisq_dof = number of bins p; reduced chisq = chisq / (2p - 2)
                rchisq = chisq / np.maximum(2.0 * dof - 2.0, 1.0)
                nsnr = compute_newsnr(snr, rchisq)

                for ti, tsnr, t_pk_gps, t_pk_rel_2k, m1, m2 in inj_meta:
                    # Search within ±2.5 s of true peak
                    mask = np.abs(end_t - t_pk_gps) < 2.5
                    if not np.any(mask):
                        print(f"  MISSED tmpl={ti:2d} (m1={m1:5.1f}, m2={m2:4.1f}) inj_SNR={tsnr:4.1f} peak={t_pk_gps:.3f}")
                        continue
                    idx_best = np.where(mask)[0][int(np.argmax(snr[mask]))]
                    dt_trig = float(end_t[idx_best] - t_pk_gps)
                    print(
                        f"  tmpl={ti:2d} (m1={m1:5.1f}, m2={m2:4.1f}) inj_SNR={tsnr:4.1f} -> "
                        f"rec_tmpl={int(tid[idx_best]):2d}, SNR={snr[idx_best]:5.2f}, "
                        f"rchisq={rchisq[idx_best]:.3f}, newsnr={nsnr[idx_best]:5.2f}, "
                        f"(end_time - t_peak)={dt_trig:+.4f} s  [expected {-t_pk_rel_2k:+.4f} s]"
                    )


if __name__ == "__main__":
    main()

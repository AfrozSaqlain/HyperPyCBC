#!/usr/bin/env python3
"""Check H1-L1 coincidence using peak-corrected trigger times from `pycbc_inspiral`
and plot side-by-side H1 vs L1 Q-scans + whitened strain around Rank 1 (and any
coincident candidates within +-15 ms).
"""

import argparse
import os

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycbc.frame
import pycbc.waveform.bank as wb
from gwpy.timeseries import TimeSeries as GwpyTS
from pycbc.events.ranking import newsnr as compute_newsnr


def load_offsets(bank_path, sr=2048.0, f_low=20.0, duration=4.0):
    flen = int(round(duration * sr)) // 2 + 1
    fb = wb.FilterBank(
        bank_path, filter_length=flen, delta_f=1.0 / duration,
        dtype=np.complex128, low_frequency_cutoff=f_low,
    )
    h2i, offs, rows = {}, {}, []
    for i in range(len(fb)):
        wf = fb[i]
        td = wf.to_timeseries(delta_t=1.0 / sr)
        t_pk_rel = float(td.sample_times[int(np.argmax(np.abs(td.numpy())))])
        h = int(wf.params["template_hash"])
        h2i[h] = i
        offs[i] = t_pk_rel
        rows.append(dict(zip(wf.params.dtype.names, wf.params.tolist())))
    return h2i, offs, rows


def load_trigs(hdf_path, ifo, h2i, offs):
    with h5py.File(hdf_path, "r") as f:
        g = f[ifo]
        snr = g["snr"][:]
        chisq = g["chisq"][:]
        dof = g["chisq_dof"][:]
        end_t = g["end_time"][:]
        thash = g["template_hash"][:]
        gates = g["gating/auto/time"][:] if "gating/auto/time" in g else np.array([])
    tid = np.array([h2i.get(int(h), -1) for h in thash], dtype=int)
    t_pk = end_t + np.array([offs.get(int(i), 0.0) for i in tid])
    rchisq = chisq / np.maximum(2.0 * dof - 2.0, 1.0)
    nsnr = compute_newsnr(snr, rchisq)
    return dict(snr=snr, rchisq=rchisq, nsnr=nsnr, end_time=end_t, t_peak=t_pk, tid=tid, gates=gates)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1-trigs", required=True)
    ap.add_argument("--l1-trigs", required=True)
    ap.add_argument("--h1-gwf", required=True)
    ap.add_argument("--l1-gwf", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out-plot", required=True)
    args = ap.parse_args()

    h2i, offs, rows = load_offsets(args.bank)
    h1 = load_trigs(args.h1_trigs, "H1", h2i, offs)
    l1 = load_trigs(args.l1_trigs, "L1", h2i, offs)

    # L1 DQMASK check
    l1_dq = pycbc.frame.read_frame(args.l1_gwf, "L1:GWOSC-4KHZ_R1_DQMASK")
    l1_arr = l1_dq.numpy().astype(int)
    bad_l1 = np.where(l1_arr != 511)[0]
    print(f"L1 DQMASK != 511 count: {len(bad_l1)} (unique: {dict(zip(*np.unique(l1_arr, return_counts=True)))})")
    print(f"L1 Autogates          : {len(l1['gates'])} {np.round(l1['gates'], 3).tolist()}")
    print(f"H1 triggers           : {len(h1['snr'])} | max SNR={h1['snr'].max():.2f} | max newsnr={h1['nsnr'].max():.2f}")
    print(f"L1 triggers           : {len(l1['snr'])} | max SNR={l1['snr'].max():.2f} | max newsnr={l1['nsnr'].max():.2f}")

    # Check exact H1 Rank-1 time (1387458904.044) in L1
    t_r1 = float(h1["t_peak"][int(np.argmax(h1["nsnr"]))])
    print(f"\n=== Checking L1 around H1 Rank 1 (t_peak = {t_r1:.3f} GPS) ===")
    for win in (0.015, 0.1, 1.0, 5.0):
        m = np.abs(l1["t_peak"] - t_r1) <= win
        print(f"  L1 triggers within +-{win*1000:.0f} ms of {t_r1:.3f}: {int(np.sum(m))}")
        for idx in np.where(m)[0]:
            dt_ms = (l1["t_peak"][idx] - t_r1) * 1e3
            print(f"    dt={dt_ms:+.1f} ms | tmpl=T{l1['tid'][idx]} | SNR={l1['snr'][idx]:.2f} | rchisq={l1['rchisq'][idx]:.2f} | newsnr={l1['nsnr'][idx]:.2f}")

    # Check ALL H1-L1 coincidences across the entire 4000 s (same template & any template)
    print("\n=== Full 4000 s H1-L1 Coincidence Scan (|t_H1 - t_L1| <= 15 ms) ===")
    coincs_any = []
    coincs_same = []
    for i in range(len(h1["t_peak"])):
        dt = l1["t_peak"] - h1["t_peak"][i]
        hits = np.where(np.abs(dt) <= 0.015)[0]
        for j in hits:
            net_nsnr = float(np.sqrt(h1["nsnr"][i] ** 2 + l1["nsnr"][j] ** 2))
            rec = (net_nsnr, h1["t_peak"][i], dt[j] * 1e3, h1["tid"][i], h1["snr"][i], h1["nsnr"][i], l1["tid"][j], l1["snr"][j], l1["nsnr"][j])
            coincs_any.append(rec)
            if h1["tid"][i] == l1["tid"][j]:
                coincs_same.append(rec)
    coincs_any.sort(reverse=True)
    coincs_same.sort(reverse=True)
    # Expected accidental rate for 15 ms half-window (30 ms full): N_H * N_L * (0.030 / 4000)
    exp_acc = len(h1["snr"]) * len(l1["snr"]) * (0.030 / 4000.0)
    print(f"  Any-template pairs  : {len(coincs_any)} (expected random background ≈ {exp_acc:.2f})")
    print(f"  Same-template pairs : {len(coincs_same)}")
    for r in coincs_any[:10]:
        print(
            f"    net_newsnr={r[0]:5.2f} | t_H1={r[1]:.3f} | dt={r[2]:+5.1f} ms | "
            f"H1(T{r[3]:2d}, SNR={r[4]:5.2f}, ns={r[5]:5.2f}) | "
            f"L1(T{r[6]:2d}, SNR={r[7]:5.2f}, ns={r[8]:5.2f})"
        )

    # Check top 4 H1 distinct events in L1 within +-50 ms
    print("\n=== L1 Status at Top 4 Distinct H1 Events (+-50 ms) ===")
    order_h = np.argsort(h1["nsnr"])[::-1]
    picked = []
    for idx in order_h:
        if all(abs(h1["t_peak"][idx] - h1["t_peak"][p]) >= 1.5 for p in picked):
            picked.append(int(idx))
        if len(picked) >= 4:
            break
    for rank, idx in enumerate(picked, 1):
        tp = float(h1["t_peak"][idx])
        m = np.abs(l1["t_peak"] - tp) <= 0.050
        print(f"  H1 Rank {rank}: t_peak={tp:.3f} (T{h1['tid'][idx]}, SNR={h1['snr'][idx]:.2f}, newsnr={h1['nsnr'][idx]:.2f}) -> {int(np.sum(m))} L1 trigger(s) within +-50 ms")

    # Side-by-side H1 vs L1 Q-scan & whitened TD plot at H1 Rank 1
    os.makedirs(os.path.dirname(args.out_plot), exist_ok=True)
    h1_ts = GwpyTS.read(args.h1_gwf, "H1:GWOSC-4KHZ_R1_STRAIN").resample(2048).crop(t_r1 - 16, t_r1 + 16)
    l1_ts = GwpyTS.read(args.l1_gwf, "L1:GWOSC-4KHZ_R1_STRAIN").resample(2048).crop(t_r1 - 16, t_r1 + 16)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.6))
    for col, (ifo, ts) in enumerate([("H1 (Hanford)", h1_ts), ("L1 (Livingston)", l1_ts)]):
        qt = ts.q_transform(outseg=(t_r1 - 0.5, t_r1 + 0.5), frange=(16, 512), qrange=(4, 64), whiten=True, tres=0.002)
        ax = axes[0, col]
        mesh = ax.pcolormesh(
            qt.times.value - t_r1, qt.frequencies.value, qt.value.T,
            cmap="viridis", vmin=0, vmax=25, shading="auto",
        )
        ax.axvline(-0.010, color="#ffffff", ls=":", lw=0.9, alpha=0.8)
        ax.axvline(+0.010, color="#ffffff", ls=":", lw=0.9, alpha=0.8, label=r"Light travel ($\pm 10$ ms)")
        ax.axvline(0.0, color="#ff6b6b", ls="--", lw=1.0, alpha=0.85, label=r"H1 $t_{\mathrm{peak}}$")
        ax.set_yscale("log")
        ax.set_ylim(16, 512)
        ax.set_xlim(-0.5, 0.5)
        ax.set_xlabel(rf"Time relative to {t_r1:.3f} GPS [s]")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(f"{ifo} — Q-transform", fontweight="bold")
        ax.legend(loc="upper right", fontsize=7.5)
        cb = fig.colorbar(mesh, ax=ax, pad=0.015)
        cb.set_label("Normalized energy")

        # Bottom row: whitened TD strain [20-400 Hz] (same fixed y-scale so amplitude difference is unmistakable!)
        w = ts.whiten(fftlength=4.0, overlap=2.0).bandpass(20, 400)
        t_rel = w.times.value - t_r1
        m = np.abs(t_rel) <= 0.15
        ax = axes[1, col]
        ax.plot(t_rel[m], w.value[m], color="#126782" if col == 0 else "#cc541e", lw=1.15)
        ax.axvspan(-0.010, 0.010, color="#6c757d", alpha=0.14, label=r"$\pm 10$ ms H1–L1 window")
        ax.set_xlim(-0.15, 0.15)
        # Share scale based on H1 peak
        ax.set_xlabel(rf"Time relative to {t_r1:.3f} GPS [s]")
        ax.set_ylabel(r"Whitened strain ($\sigma$)")
        ax.set_title(f"{ifo} — Whitened Strain [20–400 Hz]", fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=7.5)

    # Set identical y-limits across bottom row for honest visual comparison
    ymax = max(abs(axes[1, 0].get_ylim()[0]), abs(axes[1, 0].get_ylim()[1]), abs(axes[1, 1].get_ylim()[0]), abs(axes[1, 1].get_ylim()[1]))
    axes[1, 0].set_ylim(-ymax, ymax)
    axes[1, 1].set_ylim(-ymax, ymax)

    fig.suptitle(
        rf"Definitive H1–L1 Coincidence Check at H1 Rank 1 ($t_{{\mathrm{{peak}}}} = {t_r1:.3f}$ GPS)",
        fontsize=13.2, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(args.out_plot, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved H1-L1 comparison plot: {args.out_plot}")


if __name__ == "__main__":
    main()

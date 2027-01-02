#!/usr/bin/env python3
"""Inspect single-detector triggers from `pycbc_inspiral` (H1, L1, V1, etc.),
correct trigger timestamps using each template's FilterBank peak offset, check
GWOSC DQ flags and autogates, print ranked summaries, and produce diagnostic +
Q-scan plots.
"""

import argparse
import os

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycbc.frame
import pycbc.psd
import pycbc.waveform.bank as wb
from gwpy.timeseries import TimeSeries as GwpyTS
from pycbc.events.ranking import newsnr as compute_newsnr


def get_template_table_and_offsets(bank_path, sr=2048.0, f_low=20.0, duration=4.0):
    """Load bank metadata and compute each template's exact peak offset (s)
    relative to FilterBank's end_time=0.0 (so t_peak_gps = end_time + t_pk_rel).
    """
    delta_f = 1.0 / duration
    delta_t = 1.0 / sr
    flen = int(round(duration * sr)) // 2 + 1
    fb = wb.FilterBank(
        bank_path, filter_length=flen, delta_f=delta_f,
        dtype=np.complex128, low_frequency_cutoff=f_low,
    )
    rows = []
    hash_to_idx = {}
    for i in range(len(fb)):
        wf = fb[i]
        td = wf.to_timeseries(delta_t=delta_t)
        pk_idx = int(np.argmax(np.abs(td.numpy())))
        t_pk_rel = float(td.sample_times[pk_idx])  # negative relative to end_time=0
        p = {k: (v.decode() if isinstance(v, (bytes, np.bytes_)) else v)
             for k, v in zip(wf.params.dtype.names, wf.params.tolist())}
        p["template_id"] = i
        p["t_pk_rel"] = t_pk_rel
        rows.append(p)
        hash_to_idx[int(p["template_hash"])] = i
    return rows, hash_to_idx, fb


def load_dq_bad_times(gwf_path, dq_channel="H1:GWOSC-4KHZ_R1_DQMASK"):
    dq = pycbc.frame.read_frame(gwf_path, dq_channel)
    arr = dq.numpy().astype(int)
    t0 = int(round(float(dq.start_time)))
    bad_idx = np.where(arr != 511)[0]
    return {t0 + int(i): int(arr[i]) for i in bad_idx}, t0, int(round(float(dq.duration)))


def select_distinct_top(order, times, k=4, min_sep=1.5):
    picked = []
    for idx in order:
        t = times[idx]
        if all(abs(t - times[j]) >= min_sep for j in picked):
            picked.append(int(idx))
        if len(picked) >= k:
            break
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trigs", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--gwf", required=True)
    ap.add_argument("--channel", default="H1:GWOSC-4KHZ_R1_STRAIN")
    ap.add_argument(
        "--dq-channel", default=None,
        help="GWOSC DQMASK channel (default: <IFO>:GWOSC-4KHZ_R1_DQMASK).",
    )
    ap.add_argument(
        "--ifo", default=None,
        help="Detector prefix such as H1 or L1 (default: inferred from --channel).",
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-qscans", type=int, default=4)
    ap.add_argument("--sample-rate", type=float, default=2048.0)
    ap.add_argument("--low-frequency-cutoff", type=float, default=20.0)
    args = ap.parse_args()

    ifo = args.ifo or args.channel.split(":")[0]
    dq_channel = args.dq_channel or f"{ifo}:GWOSC-4KHZ_R1_DQMASK"

    os.makedirs(args.out_dir, exist_ok=True)
    tmpl_rows, hash_to_idx, fb = get_template_table_and_offsets(
        args.bank, sr=args.sample_rate, f_low=args.low_frequency_cutoff, duration=4.0,
    )
    bad_dq, gwf_start, gwf_dur = load_dq_bad_times(args.gwf, dq_channel)

    with h5py.File(args.trigs, "r") as f:
        g = f[ifo]
        snr = g["snr"][:]
        chisq = g["chisq"][:]
        dof = g["chisq_dof"][:]
        end_t = g["end_time"][:]
        coa_phase = g["coa_phase"][:]
        thash = g["template_hash"][:]
        if "search" in g and "start_time" in g["search"]:
            seg_starts = g["search"]["start_time"][:]
            seg_ends = g["search"]["end_time"][:]
            analyzed_dur = float(np.sum(seg_ends - seg_starts))
            win_start = float(seg_starts.min())
            win_end = float(seg_ends.max())
        else:
            analyzed_dur = float(gwf_dur)
            win_start, win_end = float(gwf_start), float(gwf_start + gwf_dur)

        gate_times = np.array([])
        if "gating" in g and "auto" in g["gating"] and "time" in g["gating"]["auto"]:
            gate_times = g["gating"]["auto"]["time"][:]
        elif "gating" in g and ifo in g["gating"] and "time" in g["gating"][ifo]:
            gate_times = g["gating"][ifo]["time"][:]
        elif "gating" in g and "time" in g["gating"]:
            gate_times = g["gating"]["time"][:]

    tid = np.array([hash_to_idx.get(int(h), -1) for h in thash], dtype=int)
    t_pk_rel = np.array([tmpl_rows[i]["t_pk_rel"] if i >= 0 else 0.0 for i in tid])
    t_peak = end_t + t_pk_rel
    # PyCBC stores chisq_dof = number of bins p; reduced chisq = chisq / (2p - 2)
    rchisq = chisq / np.maximum(2.0 * dof - 2.0, 1.0)
    nsnr = compute_newsnr(snr, rchisq)

    # Flag DQ status within +-2 s of corrected peak time
    bad_t_arr = np.array(sorted(bad_dq.keys()), dtype=float)
    near_bad_dq = np.zeros(len(snr), dtype=bool)
    if bad_t_arr.size > 0:
        for i, tp in enumerate(t_peak):
            if np.any(np.abs(bad_t_arr - tp) <= 2.0):
                near_bad_dq[i] = True

    print(f"=== O4a {ifo} Hyperbolic Search Summary ===")
    print(f"Triggers HDF5   : {args.trigs}")
    print(f"Frame window    : [{gwf_start}, {gwf_start + gwf_dur}] ({gwf_dur} s)")
    print(f"Analyzed window : [{win_start:.0f}, {win_end:.0f}] (total analyzed = {analyzed_dur:.1f} s)")
    print(f"DQMASK != 511   : {sorted(bad_dq.items()) if bad_dq else 'None'}")
    print(f"Autogates       : {len(gate_times)} {np.round(gate_times, 2).tolist() if len(gate_times) else ''}")
    print(f"Total triggers  : {len(snr)} (rate = {len(snr)/max(analyzed_dur, 1):.4f} Hz)")
    print(f"Max SNR         : {snr.max():.2f} | Max newsnr : {nsnr.max():.2f}")

    order_nsnr = np.argsort(nsnr)[::-1]
    order_snr = np.argsort(snr)[::-1]

    print("\nTop 15 triggers ranked by newsnr:")
    print("  Rank |  t_peak (GPS)  | end_time (GPS) |   SNR | rchisq | newsnr | Tmpl |  m1   |  m2  | H_hyp | j_hyp | DQ")
    for rank, idx in enumerate(order_nsnr[:15], 1):
        p = tmpl_rows[tid[idx]]
        dq_str = "BAD" if near_bad_dq[idx] else "OK"
        print(
            f"  {rank:4d} | {t_peak[idx]:14.3f} | {end_t[idx]:14.3f} | "
            f"{snr[idx]:5.2f} | {rchisq[idx]:6.3f} | {nsnr[idx]:6.2f} | {tid[idx]:4d} | "
            f"{p['mass1']:5.1f} | {p['mass2']:4.1f} | {p['h_hyp']:5.3f} | {p['j_hyp']:5.3f} | {dq_str}"
        )

    print("\nTop 5 triggers ranked by raw SNR:")
    for rank, idx in enumerate(order_snr[:5], 1):
        p = tmpl_rows[tid[idx]]
        dq_str = "BAD" if near_bad_dq[idx] else "OK"
        print(
            f"  {rank:4d} | t_peak={t_peak[idx]:.3f} | SNR={snr[idx]:6.2f} | "
            f"rchisq={rchisq[idx]:6.3f} | newsnr={nsnr[idx]:5.2f} | tmpl={tid[idx]:2d} "
            f"(m1={p['mass1']:.1f}, m2={p['mass2']:.1f}) | DQ={dq_str}"
        )

    print("\nTrigger count per template:")
    for i, p in enumerate(tmpl_rows):
        cnt = int(np.sum(tid == i))
        max_n = float(nsnr[tid == i].max()) if cnt > 0 else 0.0
        max_s = float(snr[tid == i].max()) if cnt > 0 else 0.0
        print(
            f"  tmpl {i:2d}: count={cnt:4d} | max_SNR={max_s:5.2f} | max_newsnr={max_n:5.2f} | "
            f"m1={p['mass1']:5.1f}, m2={p['mass2']:4.1f}, tau0={p['tau0']:.2f}, H={p['h_hyp']:.3f}, j={p['j_hyp']:.3f}"
        )

    # ---- Figure 1: 2x2 Summary Diagnostic ----
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))

    # (0, 0) SNR vs rchisq with newsnr contours
    ax = axes[0, 0]
    sc = ax.scatter(snr, rchisq, c=nsnr, cmap="viridis", s=26, alpha=0.85, edgecolors="none")
    if np.any(near_bad_dq):
        ax.scatter(snr[near_bad_dq], rchisq[near_bad_dq], facecolors="none", edgecolors="#c1121f",
                   s=64, lw=1.2, label=r"Near $\mathrm{DQ} \neq 511$")
    sg = np.linspace(5.0, max(float(snr.max()) * 1.05, 10.0), 300)
    for target in (6.0, 8.0, 10.0):
        # Solve newsnr = snr / (0.5 * (1 + rchisq^3))^(1/6) => rchisq = (2*(snr/target)^6 - 1)^(1/3)
        val = 2.0 * (sg / target) ** 6 - 1.0
        ok = val > 0
        rc_curve = np.cbrt(val[ok])
        ax.plot(sg[ok], rc_curve, ls="--", lw=1.0, color="#555555", alpha=0.65)
        # Label curve near right edge or top
        mask_lbl = (rc_curve >= 0.5) & (rc_curve <= 8.0)
        if np.any(mask_lbl):
            ix = np.where(mask_lbl)[0][int(0.6 * np.sum(mask_lbl))]
            ax.text(sg[ok][ix], rc_curve[ix], rf"$\hat{{\rho}}={target:.0f}$", fontsize=7.5, color="#333333")
    ax.axhline(1.0, color="#c1121f", ls=":", lw=1.1, label=r"$\chi_r^2 = 1$")
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label(r"$\hat{\rho}$ ($\mathrm{newsnr}$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Matched-filter SNR ($\rho$)")
    ax.set_ylabel(r"Reduced $\chi^2$ ($\chi_r^2$)")
    ax.set_title(r"SNR vs. $\chi_r^2$ (colored by newsnr)", fontweight="bold")
    ax.set_xlim(5.2, max(float(snr.max()) * 1.15, 12.0))
    ax.set_ylim(max(0.5, float(rchisq.min()) * 0.85), max(10.0, float(rchisq.max()) * 1.4))
    ax.grid(which="both", alpha=0.22)
    ax.legend(loc="upper left", fontsize=8)

    # (0, 1) Trigger timeline
    ax = axes[0, 1]
    t_rel = t_peak - gwf_start
    ax.scatter(t_rel[~near_bad_dq], nsnr[~near_bad_dq], color="#126782", s=22, alpha=0.8, label="DQ = OK")
    if np.any(near_bad_dq):
        ax.scatter(t_rel[near_bad_dq], nsnr[near_bad_dq], color="#c1121f", s=38, marker="x", label=r"Near $\mathrm{DQ}\neq 511$")
    for bt in bad_t_arr:
        ax.axvline(bt - gwf_start, color="#c1121f", alpha=0.25, lw=1.5)
    for gt in gate_times:
        ax.axvline(float(gt) - gwf_start, color="#e76f51", ls="--", alpha=0.65, lw=1.0)
    if len(gate_times):
        ax.plot([], [], color="#e76f51", ls="--", lw=1.0, label=f"Autogates ({len(gate_times)})")
    ax.set_xlabel(f"Time since GPS {gwf_start} (s)")
    ax.set_ylabel(r"$\hat{\rho}$ ($\mathrm{newsnr}$)")
    ax.set_title("Trigger Timeline (corrected peak GPS)", fontweight="bold")
    ax.set_xlim(0, gwf_dur)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=8)

    # (1, 0) Cumulative survival distribution (count >= threshold)
    ax = axes[1, 0]
    s_sorted = np.sort(snr)
    n_sorted = np.sort(nsnr)
    cnt_desc = np.arange(len(s_sorted), 0, -1)
    ax.step(s_sorted, cnt_desc, where="post", color="#cc541e", lw=1.8, label=r"Raw SNR ($\rho$)")
    ax.step(n_sorted, cnt_desc, where="post", color="#126782", lw=1.8, label=r"newsnr ($\hat{\rho}$)")
    ax.set_yscale("log")
    ax.set_xlabel("Detection statistic threshold")
    ax.set_ylabel("Number of triggers >= threshold")
    ax.set_title(f"Trigger Distribution ({len(snr)} triggers in {analyzed_dur:.0f} s)", fontweight="bold")
    ax.grid(which="both", alpha=0.22)
    ax.legend(loc="upper right", fontsize=8.5)

    # (1, 1) Triggers per template
    ax = axes[1, 1]
    tids = np.arange(len(tmpl_rows))
    counts = np.array([int(np.sum(tid == i)) for i in tids])
    bars = ax.bar(tids, counts, color="#126782", alpha=0.85, edgecolor="#0d4a5e")
    ax.set_xticks(tids)
    ax.set_xticklabels(
        [f"T{i}\n({tmpl_rows[i]['mass1']:.0f},{tmpl_rows[i]['mass2']:.0f})" for i in tids],
        fontsize=7.2, rotation=35, ha="right",
    )
    ax.set_ylabel("Trigger count")
    ax.set_xlabel(r"Template ID $(m_1, m_2)\ [M_\odot]$")
    ax.set_title("Triggers per Template", fontweight="bold")
    ax.grid(axis="y", alpha=0.22)

    fig.suptitle(
        f"O4a {ifo} Hyperbolic Search — GPS [{gwf_start}, {gwf_start + gwf_dur}] ({analyzed_dur:.0f} s analyzed)",
        fontsize=13, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    sum_path = os.path.join(args.out_dir, f"{ifo}_O4a_summary.png")
    fig.savefig(sum_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved summary plot : {sum_path}")

    # ---- Figure 2: Top distinct candidates — Q-scan + Whitened TD overlay ----
    top_idxs = select_distinct_top(order_nsnr, t_peak, k=args.n_qscans, min_sep=1.5)
    if top_idxs:
        raw_full = GwpyTS.read(args.gwf, args.channel)
        raw_2k = raw_full.resample(args.sample_rate)
        fig, axes = plt.subplots(len(top_idxs), 2, figsize=(12.8, 3.2 * len(top_idxs) + 0.6), squeeze=False)

        for row, idx in enumerate(top_idxs):
            tp_gps = float(t_peak[idx])
            ti = int(tid[idx])
            p = tmpl_rows[ti]
            t_lo = max(float(raw_2k.t0.value), tp_gps - 8.0)
            t_hi = min(float(raw_2k.t0.value + raw_2k.duration.value), tp_gps + 8.0)
            seg = raw_2k.crop(t_lo, t_hi)

            # Q-transform around corrected peak time
            qt = seg.q_transform(
                outseg=(tp_gps - 0.75, tp_gps + 0.75),
                frange=(16, 512),
                qrange=(4, 64),
                whiten=True,
                tres=0.002,
            )
            ax = axes[row, 0]
            mesh = ax.pcolormesh(
                qt.times.value - tp_gps, qt.frequencies.value, qt.value.T,
                cmap="viridis", vmin=0, vmax=min(25.0, float(np.percentile(qt.value, 99.8)) + 2.0),
                shading="auto",
            )
            ax.axvline(0.0, color="#ffffff", ls="--", lw=1.0, alpha=0.85, label=r"Corrected $t_{\mathrm{peak}}$")
            ax.axvline(end_t[idx] - tp_gps, color="#ff6b6b", ls=":", lw=1.1, alpha=0.85, label=r"Raw $\mathrm{end\_time}$")
            ax.set_yscale("log")
            ax.set_ylim(16, 512)
            ax.set_xlim(-0.75, 0.75)
            ax.set_xlabel(rf"Time relative to $t_{{\mathrm{{peak}}}}$ ({tp_gps:.3f} GPS) [s]")
            ax.set_ylabel("Frequency (Hz)")
            ax.set_title(
                rf"Rank {row+1} Q-scan ($\hat{{\rho}}={nsnr[idx]:.2f}$, $\rho={snr[idx]:.2f}$, $\chi_r^2={rchisq[idx]:.2f}$)",
                fontsize=9.5, fontweight="bold",
            )
            ax.legend(loc="upper right", fontsize=6.8, frameon=True)
            cb = fig.colorbar(mesh, ax=ax, pad=0.015)
            cb.set_label("Normalized energy")

            # Whitened bandpassed TD strain vs aligned best-matching template
            ax = axes[row, 1]
            # Use local ASD via Welch on 32 s chunk around trigger (fallback to 16 s)
            w_lo = max(float(raw_2k.t0.value), tp_gps - 16.0)
            w_hi = min(float(raw_2k.t0.value + raw_2k.duration.value), tp_gps + 16.0)
            seg_w = raw_2k.crop(w_lo, w_hi)
            # Whiten with local ASD and bandpass [20, 400] Hz
            w_ts = seg_w.whiten(fftlength=4.0, overlap=2.0).bandpass(20, 400)
            t_arr = w_ts.times.value - tp_gps
            m = np.abs(t_arr) <= 0.25
            d_win = w_ts.value[m]
            t_win = t_arr[m]

            # Build whitened, bandpassed template aligned by peak & coa_phase
            wf_fd = fb[ti]
            asd_ts = seg_w.asd(fftlength=4.0, overlap=2.0)
            asd_i = np.interp(wf_fd.sample_frequencies.numpy(), asd_ts.frequencies.value, asd_ts.value)
            spec = wf_fd.numpy().copy()
            f_arr = wf_fd.sample_frequencies.numpy()
            bp = (f_arr >= 20.0) & (f_arr <= 400.0) & (asd_i > 0) & np.isfinite(asd_i)
            spec[~bp] = 0.0
            spec[bp] /= asd_i[bp]
            # Apply recovered coalescence phase (exp(-i*phi))
            spec *= np.exp(-1j * coa_phase[idx])
            td_t = np.fft.irfft(spec, n=int(round(4.0 * args.sample_rate))) * args.sample_rate
            # Align template peak to t=0
            pk_i = int(np.argmax(np.abs(td_t)))
            n_t = len(td_t)
            center = n_t // 2
            td_t = np.roll(td_t, center - pk_i)
            t_t = (np.arange(n_t) - center) / args.sample_rate
            mt = np.abs(t_t) <= 0.25
            # Normalize both to peak unit amplitude for shape comparison
            d_plot = d_win / max(np.max(np.abs(d_win)), 1e-30)
            # Match sign via dot product on overlap (avoids phase-convention flip in visual overlay)
            t_interp = np.interp(t_win, t_t[mt], td_t[mt])
            if np.dot(d_win, t_interp) < 0:
                t_interp = -t_interp
            t_plot = t_interp / max(np.max(np.abs(t_interp)), 1e-30)

            ax.plot(t_win, d_plot, color="#126782", lw=1.1, alpha=0.9, label=f"Whitened {ifo} [20–400 Hz]")
            ax.plot(t_win, t_plot, color="#cc541e", lw=1.3, ls="--", label=f"Template {ti} (shape)")
            ax.set_xlim(-0.25, 0.25)
            ax.set_xlabel(r"Time relative to $t_{\mathrm{peak}}$ [s]")
            ax.set_ylabel("Normalized amplitude")
            dq_tag = "DQ!=511" if near_bad_dq[idx] else "DQ=OK"
            ax.set_title(
                rf"T{ti}: $m_1={p['mass1']:.1f}$, $m_2={p['mass2']:.1f}$, $H={p['h_hyp']:.3f}$, $j={p['j_hyp']:.3f}$ [{dq_tag}]",
                fontsize=9.2, fontweight="bold",
            )
            ax.grid(alpha=0.22)
            ax.legend(loc="upper right", fontsize=7.0, frameon=True)

        fig_h = 3.2 * len(top_idxs) + 0.6
        fig.suptitle(
            f"Top {len(top_idxs)} Distinct O4a {ifo} Candidates (ranked by newsnr, corrected peak time)",
            fontsize=12.8, fontweight="bold", y=(fig_h - 0.12) / fig_h,
        )
        fig.tight_layout(rect=[0, 0, 1, (fig_h - 0.45) / fig_h])
        q_path = os.path.join(args.out_dir, f"{ifo}_O4a_top_qscans.png")
        fig.savefig(q_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved Q-scan plot  : {q_path}")


if __name__ == "__main__":
    main()

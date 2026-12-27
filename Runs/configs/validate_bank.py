#!/usr/bin/env python3
"""Independent banksim validation for a PyCBC hyperbolic template bank.

Draws fresh random injections from the same `.ini` prior config (using a
different random seed), computes the fitting factor (max match over all
templates in the bank), saves results to HDF5, prints summary statistics,
and generates a diagnostic 3-panel plot.
"""

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import pycbc.fft
import pycbc.filter
import pycbc.psd
import pycbc.types
import pycbc.waveform
from pycbc.distributions import read_params_from_config
from pycbc.distributions.utils import draw_samples_from_config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bank-file", required=True,
        help="Path to the template bank HDF5 file produced by pycbc_brute_bank.",
    )
    parser.add_argument(
        "--input-config", required=True,
        help="Path to the INI config file defining variable_params, static_params, and priors.",
    )
    parser.add_argument(
        "--n-injections", type=int, default=500,
        help="Number of valid random injections to evaluate (default: 500).",
    )
    parser.add_argument(
        "--seed", type=int, default=12345,
        help="Random seed for injections; use a different seed from bank generation (default: 12345).",
    )
    parser.add_argument(
        "--sample-rate", type=float, default=4096.0,
        help="Sample rate in Hz (must match bank generation, default: 4096).",
    )
    parser.add_argument(
        "--buffer-length", type=float, default=8.0,
        help="Waveform buffer length in seconds; delta_f = 1 / buffer_length (default: 8).",
    )
    parser.add_argument(
        "--low-frequency-cutoff", type=float, default=20.0,
        help="Low-frequency cutoff in Hz for PSD and match (default: 20).",
    )
    parser.add_argument(
        "--high-frequency-cutoff", type=float, default=None,
        help="Optional high-frequency cutoff in Hz (defaults to bank/config f_final or Nyquist).",
    )
    parser.add_argument(
        "--minimal-match", type=float, default=None,
        help="Target minimal match for plots/thresholds (defaults to bank HDF5 attr).",
    )
    parser.add_argument(
        "--use-td-waveform", action="store_true",
        help="Generate waveforms in time domain and convert via to_frequencyseries().",
    )
    parser.add_argument(
        "--max-draw-factor", type=int, default=10,
        help="Stop drawing if total attempts exceed max_draw_factor * n_injections (default: 10).",
    )
    parser.add_argument(
        "--output-hdf", default="banksim_results.hdf",
        help="Output HDF5 file path for fitting factors and injection parameters.",
    )
    parser.add_argument(
        "--output-plot", default="banksim_results.png",
        help="Output image file path (PNG/PDF) for diagnostic plots.",
    )
    parser.add_argument(
        "--output-worst-plot", default=None,
        help="Output image path for the lowest-FF waveform comparison figure "
             "(defaults to <output-plot stem>_worst.png).",
    )
    parser.add_argument(
        "--n-worst", type=int, default=3,
        help="Maximum number of below-MM injections (FF < target MM) to show in the "
             "diagnostic comparison figure (default: 3). Skipped if no injection falls below MM.",
    )
    pycbc.psd.insert_psd_option_group(parser)
    return parser.parse_args()


class FastMatcher:
    """Whitened FD waveform generator and exact phase/time-maximized matcher.

    Matches the exact normalization and correlation logic used by
    `pycbc_brute_bank` (`GenUniformWaveform`) so banksim results are directly
    comparable with the bank's construction criterion.
    """

    def __init__(self, args, f_high):
        self.args = args
        self.f_lower = args.low_frequency_cutoff
        self.f_high = f_high
        self.delta_f = 1.0 / args.buffer_length
        self.delta_t = 1.0 / args.sample_rate
        tlen = int(round(args.buffer_length * args.sample_rate))
        self.tlen = tlen
        self.flen = tlen // 2 + 1
        self.kmin = int(round(self.f_lower * args.buffer_length))
        nyquist = (self.flen - 1) * self.delta_f
        f_max = nyquist if f_high is None else min(float(f_high), nyquist)
        self.kmax = min(int(np.floor(f_max / self.delta_f)), self.flen - 1)
        if self.kmax <= self.kmin:
            raise ValueError(
                f"Invalid frequency band [{self.f_lower}, {f_max}] Hz for df={self.delta_f} Hz."
            )
        self.freqs = np.arange(self.kmin, self.kmax, dtype=np.float64) * self.delta_f

        psd = pycbc.psd.from_cli(args, self.flen, self.delta_f, self.f_lower)
        psd_slice = psd[self.kmin:self.kmax].numpy()
        valid = np.isfinite(psd_slice) & (psd_slice > 0)
        weights = np.zeros_like(psd_slice, dtype=np.float64)
        weights[valid] = 1.0 / np.sqrt(psd_slice[valid])
        self.w = weights.astype(np.float64)

        self.qtilde = pycbc.types.zeros(tlen, dtype=np.complex128)
        self.q = pycbc.types.zeros(tlen, dtype=np.complex128)
        self.qtilde_view = self.qtilde[self.kmin:self.kmax]
        self.ifft = pycbc.fft.IFFT(self.qtilde, self.q)

    def generate_whitened(self, params):
        kwds = dict(params)
        if "approximant" in kwds and hasattr(kwds["approximant"], "decode"):
            kwds["approximant"] = kwds["approximant"].decode()
        if "f_lower" not in kwds:
            kwds["f_lower"] = self.f_lower
        if "f_final" not in kwds and self.f_high is not None:
            kwds["f_final"] = self.f_high

        approx = kwds["approximant"]
        if self.args.use_td_waveform and approx in pycbc.waveform.td_approximants():
            hp, _ = pycbc.waveform.get_td_waveform(delta_t=self.delta_t, **kwds)
            hp = hp.to_frequencyseries(delta_f=self.delta_f)
        elif approx in pycbc.waveform.fd_approximants():
            hp, _ = pycbc.waveform.get_fd_waveform(
                delta_f=self.delta_f, delta_t=self.delta_t, **kwds
            )
        else:
            hp = pycbc.waveform.get_waveform_filter(
                pycbc.types.zeros(self.flen, dtype=np.complex128),
                delta_f=self.delta_f,
                delta_t=self.delta_t,
                **kwds,
            )

        hp.resize(self.flen)
        arr = hp.numpy()[self.kmin:self.kmax].astype(np.complex128, copy=True)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Waveform contains NaN/Inf values.")
        arr *= self.w
        norm_sq = 4.0 * self.delta_f * np.sum(arr.real ** 2 + arr.imag ** 2)
        if norm_sq <= 0 or not np.isfinite(norm_sq):
            raise ValueError("Waveform has zero or non-finite whitened norm.")
        arr /= np.sqrt(norm_sq)
        return pycbc.types.Array(arr, dtype=np.complex128)

    def match(self, h_inj, h_tmpl):
        pycbc.filter.correlate(h_inj, h_tmpl, self.qtilde_view)
        self.ifft.execute()
        return float(np.abs(self.q.numpy()).max() * 4.0 * self.delta_f)

    def match_details(self, h_inj, h_tmpl):
        """Return (match, dt_shift_sec, phi_rad) aligning h_tmpl onto h_inj."""
        pycbc.filter.correlate(h_inj, h_tmpl, self.qtilde_view)
        self.ifft.execute()
        qa = self.q.numpy()
        idx = int(np.argmax(np.abs(qa)))
        shift_idx = idx if idx < self.tlen // 2 else idx - self.tlen
        dt_shift = shift_idx * self.delta_t
        phi_rad = float(np.angle(qa[idx]))
        match_val = float(np.abs(qa[idx]) * 4.0 * self.delta_f)
        return match_val, dt_shift, phi_rad

    def to_whitened_td(self, h_whitened):
        """Convert a unit-norm whitened FD slice (kmin:kmax) to a real TD series."""
        spec = np.zeros(self.flen, dtype=np.complex128)
        spec[self.kmin:self.kmax] = h_whitened.numpy()
        return np.fft.irfft(spec, n=self.tlen) / self.delta_t


def load_bank(bank_file):
    with h5py.File(bank_file, "r") as f:
        attrs = dict(f.attrs)
        keys = [k for k in f.keys() if k != "max_matches"]
        data = {}
        for k in keys:
            arr = f[k][:]
            if arr.dtype.kind == "S":
                arr = np.array([x.decode() for x in arr])
            data[k] = arr
    n = len(data[keys[0]])
    templates = [{k: data[k][i].item() if hasattr(data[k][i], "item") else data[k][i] for k in keys} for i in range(n)]
    return templates, data, attrs


def pick_plot_axes(variable_args, bank_data):
    """Choose the two most informative parameters for the 2D scatter panel."""
    varying = []
    for k in variable_args:
        if k in bank_data and np.unique(bank_data[k]).size > 1:
            varying.append(k)
    if len(variable_args) >= 2:
        if "h_hyp" in variable_args and "j_hyp" in variable_args:
            return "h_hyp", "j_hyp"
        return variable_args[0], variable_args[1]
    if len(varying) >= 2:
        return varying[0], varying[1]
    if len(variable_args) == 1:
        return variable_args[0], None
    return None, None


def make_plot(out_path, ff, mismatches, mm_target, inj_data, bank_data, all_keys):
    """Build a 1x3 plot (2D banks) or 2x3 plot (higher-D / mass-varying banks)."""
    latex_names = {
        "mass1": r"$m_1$",
        "mass2": r"$m_2$",
        "q": r"$q$",
        "tau0": r"$\tau_0$",
        "mchirp": r"$\mathcal{M}_c$",
        "h_hyp": r"$H_{\mathrm{hyp}}$",
        "j_hyp": r"$j_{\mathrm{hyp}}$",
    }
    latex_axis = {
        "mass1": r"$m_1\ (M_\odot)$",
        "mass2": r"$m_2\ (M_\odot)$",
        "q": r"$q$",
        "tau0": r"$\tau_0\ (\mathrm{s})$",
        "mchirp": r"$\mathcal{M}_c\ (M_\odot)$",
        "h_hyp": r"$H_{\mathrm{hyp}}$",
        "j_hyp": r"$j_{\mathrm{hyp}}$",
    }

    extra_panels = []
    if all(k in inj_data for k in ("tau0", "q")):
        extra_panels.append(("scatter2d", "tau0", "q", rf"Effectualness in ({latex_names['tau0']}, {latex_names['q']})"))
    if all(k in inj_data for k in ("mass1", "mass2")):
        extra_panels.append(("scatter2d", "mass1", "mass2", rf"Effectualness in ({latex_names['mass1']}, {latex_names['mass2']})"))
    if "mchirp" in inj_data:
        extra_panels.append(("scatter1d", "mchirp", None, rf"$\mathrm{{FF}}$ vs {latex_names['mchirp']}"))
    elif "mass1" in inj_data and "mass2" in inj_data:
        extra_panels.append(("scatter1d_mtot", None, None, r"$\mathrm{FF}$ vs Total Mass"))

    n_rows = 2 if extra_panels else 1
    fig, axes = plt.subplots(
        n_rows, 3, figsize=(15.8, 4.9 if n_rows == 1 else 9.0), squeeze=False
    )

    n_templates = len(next(iter(bank_data.values())))
    below = ff < mm_target
    frac_below = float(np.mean(below)) * 100.0
    mm_label = f"{mm_target:.2f}" if np.isclose(mm_target, round(mm_target, 2)) else f"{mm_target:g}"
    # Prevent extreme outliers from flattening color contrast across [MM-0.03, 1.0]
    vmin = max(0.0, min(float(np.percentile(ff, 2)), mm_target - 0.03))
    extend_mode = "min" if ff.min() < vmin else "neither"

    # Panel (0, 0): CDF of fitting factors (sensibly zoomed)
    ax = axes[0, 0]
    ff_sorted = np.sort(ff)
    cdf = np.arange(1, len(ff_sorted) + 1) / len(ff_sorted)
    ax.plot(ff_sorted, cdf, color="#126782", lw=2.0, label="Injections CDF")
    ax.axvline(mm_target, color="#c1121f", ls="--", lw=1.6, label=rf"Target $\mathrm{{MM}} = {mm_label}$")
    xlo = max(0.0, min(float(np.percentile(ff_sorted, 1)), mm_target - 0.03) - 0.005)
    ax.axvspan(xlo, mm_target, color="#c1121f", alpha=0.07)
    n_clipped = int(np.sum(ff_sorted < xlo))
    if n_clipped > 0:
        ax.text(
            0.03, 0.72, f"{n_clipped} outlier(s) < {xlo:.2f}\n(min FF = {ff_sorted.min():.3f})",
            transform=ax.transAxes, fontsize=8, color="#7f1d1d",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec="#c1121f", alpha=0.9),
        )
    ax.set_xlabel(r"Fitting factor ($\mathrm{FF}$)")
    ax.set_ylabel("Cumulative fraction")
    ax.set_title(rf"Fitting Factor CDF (${frac_below:.1f}\% < {mm_label}$)")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(xlo, 1.002)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Panel (0, 1): CDF of mismatches (1 - FF) on log scale
    ax = axes[0, 1]
    mm_pos = np.sort(np.clip(mismatches, 1e-6, 1.0))
    ax.plot(mm_pos, cdf, color="#cc541e", lw=2.0, label="Mismatch CDF")
    ax.axvline(1.0 - mm_target, color="#c1121f", ls="--", lw=1.6,
               label=rf"$1 - \mathrm{{MM}} = {1.0 - mm_target:.2f}$")
    ax.set_xscale("log")
    ax.set_xlabel(r"Mismatch ($1 - \mathrm{FF}$)")
    ax.set_ylabel("Cumulative fraction")
    ax.set_title(rf"Mismatch CDF (median $= {np.median(mismatches):.4f}$)")
    ax.set_ylim(0, 1.02)
    ax.grid(which="both", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    def _draw_2d_panel(ax_obj, xk, yk, title):
        sc = ax_obj.scatter(
            inj_data[xk], inj_data[yk], c=ff,
            cmap="viridis", s=20, alpha=0.85,
            vmin=vmin, vmax=1.0, edgecolors="none", label="Injections",
        )
        if np.any(below):
            ax_obj.scatter(
                inj_data[xk][below], inj_data[yk][below],
                facecolors="none", edgecolors="#c1121f", s=48, linewidths=1.1,
                label=rf"$\mathrm{{FF}} < {mm_label}$ ({int(below.sum())})",
            )
        if xk in bank_data and yk in bank_data:
            ax_obj.scatter(
                bank_data[xk], bank_data[yk],
                marker="*", s=50, color="#ffffff", edgecolors="#000000",
                linewidths=0.9, zorder=5, label=f"Templates ({n_templates})",
            )
        cbar = fig.colorbar(sc, ax=ax_obj, pad=0.02, extend=extend_mode)
        cbar.set_label(r"Fitting factor ($\mathrm{FF}$)")
        ax_obj.set_xlabel(latex_axis.get(xk, xk))
        ax_obj.set_ylabel(latex_axis.get(yk, yk))
        ax_obj.set_title(title)
        ax_obj.grid(alpha=0.2)
        ax_obj.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.18),
            ncol=3, frameon=True, fontsize=7.6,
        )

    # Panel (0, 2): Primary scatter — (h_hyp, j_hyp) when available
    if "h_hyp" in inj_data and "j_hyp" in inj_data:
        _draw_2d_panel(
            axes[0, 2], "h_hyp", "j_hyp",
            rf"Effectualness in ({latex_names['h_hyp']}, {latex_names['j_hyp']})",
        )
    elif len(all_keys) >= 2:
        k0, k1 = all_keys[0], all_keys[1]
        _draw_2d_panel(
            axes[0, 2], k0, k1,
            f"Effectualness in ({latex_names.get(k0, k0)}, {latex_names.get(k1, k1)})",
        )
    elif len(all_keys) == 1:
        ax = axes[0, 2]
        k0 = all_keys[0]
        ax.scatter(inj_data[k0], ff, color="#126782", s=20, alpha=0.8)
        ax.axhline(mm_target, color="#c1121f", ls="--", lw=1.6)
        ax.set_xlabel(latex_axis.get(k0, k0))
        ax.set_ylabel(r"Fitting factor ($\mathrm{FF}$)")
        ax.set_title(f"$\\mathrm{{FF}}$ vs {latex_names.get(k0, k0)}")
        ax.grid(alpha=0.25)

    # Optional Row 2: extra parameter projections for 4D+ / transformed configs
    if extra_panels:
        for col_idx in range(3):
            ax = axes[1, col_idx]
            if col_idx >= len(extra_panels):
                ax.axis("off")
                continue
            kind, xk, yk, title = extra_panels[col_idx]
            if kind == "scatter2d":
                _draw_2d_panel(ax, xk, yk, title)
            elif kind == "scatter1d":
                ax.scatter(inj_data[xk], ff, color="#126782", s=16, alpha=0.65, label="Injections")
                if np.any(below):
                    ax.scatter(inj_data[xk][below], ff[below], color="#c1121f", s=20, alpha=0.85,
                               label=rf"$\mathrm{{FF}} < {mm_label}$")
                ax.axhline(mm_target, color="#c1121f", ls="--", lw=1.5, label=rf"$\mathrm{{MM}} = {mm_label}$")
                if xk in bank_data:
                    for val in bank_data[xk]:
                        ax.axvline(val, color="#6c757d", ls=":", lw=0.7, alpha=0.45)
                ax.set_xlabel(latex_axis.get(xk, xk))
                ax.set_ylabel(r"Fitting factor ($\mathrm{FF}$)")
                ax.set_title(title)
                y_lo = max(0.0, float(ff.min()) - 0.03)
                y_hi = 1.01
                ax.set_ylim(y_lo, y_hi)
                # Keep top headroom above 1.0 while hiding ticks > 1.0 (e.g., 1.01)
                ax.set_yticks([t for t in ax.get_yticks() if y_lo - 1e-9 <= t <= 1.0 + 1e-9])
                ax.set_ylim(y_lo, y_hi)
                ax.grid(alpha=0.25)
                ax.legend(loc="lower right", frameon=True, fontsize=8)

    fig.suptitle(
        f"Banksim Validation: {len(ff)} injections vs {n_templates} templates",
        fontsize=13, y=1.01,
    )
    fig.tight_layout(h_pad=2.6)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_worst_match_plot(
    out_path, matcher, worst_indices, ff, best_idx,
    inj_data, templates, inj_wfs_by_idx, bank_wfs_by_orig_idx, all_keys, mm_target,
):
    """Build an N_worst x 3 diagnostic figure explaining why FF is low.

    Columns:
      1. Aligned whitened time-domain waveforms (and residual).
      2. Whitened frequency-domain amplitude spectra (log-log).
      3. Cumulative inner-product overlap vs frequency (highlighting where FF is lost).
    """
    n_rows = len(worst_indices)
    if n_rows == 0:
        return

    fig_h = 3.6 * n_rows + 0.6
    fig, axes = plt.subplots(n_rows, 3, figsize=(13.6, fig_h), squeeze=False)
    freqs = matcher.freqs
    df = matcher.delta_f
    dt = matcher.delta_t

    print("\n=== Worst-Match Waveform Diagnostics ===")
    for row, idx in enumerate(worst_indices):
        ti = int(best_idx[idx])
        h_inj = inj_wfs_by_idx[idx]
        h_tmpl = bank_wfs_by_orig_idx[ti]
        m_val, dt_shift, phi_rad = matcher.match_details(h_inj, h_tmpl)

        # Align template FD spectrum onto injection using exact correlate+IFFT signs:
        #   Re(sum h_inj * conj(h_tmpl) * exp(i(-2*pi*f*dt_shift + phi_rad))) == m_val
        phase_factor = np.exp(1j * (2.0 * np.pi * freqs * dt_shift - phi_rad))
        h_tmpl_aligned_fd = h_tmpl.numpy() * phase_factor
        h_inj_fd = h_inj.numpy()

        # Verify numerical alignment accuracy
        recon = 4.0 * df * np.real(np.sum(h_inj_fd * np.conj(h_tmpl_aligned_fd)))
        # Convert aligned whitened spectra to time domain (circularly centered at injection peak)
        td_inj = matcher.to_whitened_td(h_inj)
        spec_t = np.zeros(matcher.flen, dtype=np.complex128)
        spec_t[matcher.kmin:matcher.kmax] = h_tmpl_aligned_fd
        td_tmpl = np.fft.irfft(spec_t, n=matcher.tlen) / dt

        # Center both around the injection peak with circular roll
        peak_i = int(np.argmax(np.abs(td_inj)))
        center = matcher.tlen // 2
        roll = center - peak_i
        td_inj = np.roll(td_inj, roll)
        td_tmpl = np.roll(td_tmpl, roll)
        t_axis = (np.arange(matcher.tlen) - center) * dt

        # Adaptive zoom covering 1% .. 99% of injection whitened energy (plus margin)
        energy_td = np.cumsum(td_inj ** 2)
        energy_td /= energy_td[-1]
        i_lo = int(np.searchsorted(energy_td, 0.01))
        i_hi = int(np.searchsorted(energy_td, 0.99))
        pad = max(int(0.02 / dt), int(0.25 * (i_hi - i_lo)))
        t_lo = max(t_axis[0], t_axis[max(0, i_lo - pad)])
        t_hi = min(t_axis[-1], t_axis[min(matcher.tlen - 1, i_hi + pad)])
        if t_hi - t_lo < 0.12:
            t_lo, t_hi = -0.06, 0.06
        if t_hi - t_lo > 0.50:
            t_lo, t_hi = -0.25, 0.25

        # Normalize TD display by injection peak for clean visual comparison
        scale = max(float(np.max(np.abs(td_inj))), 1e-30)
        td_inj_n = td_inj / scale
        td_tmpl_n = td_tmpl / scale
        td_res_n = td_inj_n - td_tmpl_n

        # Build LaTeX parameter comparison bar (no '#', bold rank)
        tp = templates[ti]
        latex_names = {
            "mass1": r"$m_1$",
            "mass2": r"$m_2$",
            "q": r"$q$",
            "tau0": r"$\tau_0$",
            "mchirp": r"$\mathcal{M}_c$",
            "h_hyp": r"$H_{\mathrm{hyp}}$",
            "j_hyp": r"$j_{\mathrm{hyp}}$",
        }
        show_keys = [k for k in ["mass1", "mass2", "q", "tau0", "mchirp", "h_hyp", "j_hyp"] if k in inj_data and k in tp]
        if not show_keys:
            show_keys = [k for k in all_keys if k in tp][:6]
        inj_str = ", ".join(f"{latex_names.get(k, k)}={inj_data[k][idx]:.3g}" for k in show_keys)
        tmp_str = ", ".join(f"{latex_names.get(k, k)}={float(tp[k]):.3g}" for k in show_keys)
        f_pk_inj = float(freqs[int(np.argmax(np.abs(h_inj_fd)))])
        f_pk_tmp = float(freqs[int(np.argmax(np.abs(h_tmpl_aligned_fd)))])

        # Cumulative overlap vs ideal cumulative self-norm + amp/phase decomposition
        c_ideal = np.cumsum(4.0 * df * (np.abs(h_inj_fd) ** 2))
        c_overlap = np.cumsum(4.0 * df * np.real(h_inj_fd * np.conj(h_tmpl_aligned_fd)))
        total_loss = max(1.0 - m_val, 1e-12)
        m_amp = float(4.0 * df * np.sum(np.abs(h_inj_fd) * np.abs(h_tmpl_aligned_fd)))
        amp_loss = 1.0 - m_amp
        phase_loss = m_amp - m_val
        amp_pct = 100.0 * amp_loss / total_loss
        phase_pct = 100.0 * phase_loss / total_loss

        print(
            f"  {row+1}. FF={m_val:.5f} (recon={recon:.5f}, mismatch={1-m_val:.5f}) | "
            f"amp_loss={amp_loss:.5f} ({amp_pct:.1f}%), phase_loss={phase_loss:.5f} ({phase_pct:.1f}%) | "
            f"f_peak: inj={f_pk_inj:.1f} Hz vs tmpl={f_pk_tmp:.1f} Hz | "
            f"shift={dt_shift*1e3:+.2f} ms, phi={phi_rad:+.2f} rad"
        )

        # ---- Column 1: Aligned whitened time-domain overlay ----
        ax = axes[row, 0]
        ax.plot(t_axis, td_inj_n, color="#126782", lw=1.4, label="Injection (whitened)")
        ax.plot(t_axis, td_tmpl_n, color="#cc541e", lw=1.2, ls="--", label=f"Template {ti} (aligned)")
        ax.plot(t_axis, td_res_n, color="#6c757d", lw=0.8, alpha=0.65, label=r"Residual ($h_{\mathrm{inj}} - h_{\mathrm{tmpl}}$)")
        ax.set_xlim(t_lo, t_hi)
        ax.set_xlabel("Time from injection peak (s)")
        ax.set_ylabel("Normalized whitened strain")
        ax.set_title(
            rf"Rank {row+1} — TD Aligned ($\mathrm{{FF}}={m_val:.4f}$, $\Delta t={dt_shift*1e3:+.1f}\,\mathrm{{ms}}$)",
            fontsize=9.5, fontweight="bold", pad=6,
        )
        ax.grid(alpha=0.22)
        ax.legend(loc="upper right", fontsize=7.2, frameon=True)

        # ---- Column 2: Whitened FD amplitude spectrum (log-log) ----
        ax = axes[row, 1]
        a_inj = np.abs(h_inj_fd)
        a_tmp = np.abs(h_tmpl_aligned_fd)
        ax.loglog(freqs, a_inj, color="#126782", lw=1.4, label=rf"Injection ($f_{{\mathrm{{peak}}}}={f_pk_inj:.0f}$ Hz)")
        ax.loglog(freqs, a_tmp, color="#cc541e", lw=1.2, ls="--", label=rf"Template {ti} ($f_{{\mathrm{{peak}}}}={f_pk_tmp:.0f}$ Hz)")
        ax.set_xlim(freqs[0], freqs[-1])
        y_top = max(float(a_inj.max()), float(a_tmp.max())) * 2.0
        y_bot = y_top * 1e-4
        ax.set_ylim(y_bot, y_top)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(r"$|\hat{h}(f)|$ (whitened, unit-norm)")
        ax.set_title("Whitened Amplitude Spectrum", fontsize=9.5, fontweight="bold", pad=6)
        ax.grid(which="both", alpha=0.22)
        ax.legend(loc="lower left", fontsize=7.2, frameon=True)

        # ---- Column 3: Cumulative overlap vs frequency (signed gap, no non-monotonic percentile bug) ----
        ax = axes[row, 2]
        ax.plot(freqs, c_ideal, color="#222222", lw=1.2, ls=":", label=r"Ideal self-overlap ($1.0$)")
        ax.plot(freqs, c_overlap, color="#126782", lw=1.6, label=rf"Aligned overlap ($\mathrm{{FF}}={m_val:.4f}$)")
        ax.fill_between(
            freqs, c_overlap, c_ideal, where=(c_ideal >= c_overlap),
            interpolate=True, color="#c1121f", alpha=0.16,
            label=r"Deficit ($\mathrm{inj} > \mathrm{tmpl}$)",
        )
        ax.fill_between(
            freqs, c_overlap, c_ideal, where=(c_ideal < c_overlap),
            interpolate=True, color="#2a9d8f", alpha=0.18,
            label=r"Excess ($\mathrm{tmpl} > \mathrm{inj}$)",
        )
        ax.axhline(mm_target, color="#6c757d", ls="-.", lw=0.9, alpha=0.7)
        ax.set_xscale("log")
        ax.set_xlim(freqs[0], freqs[-1])
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Cumulative overlap")
        ax.set_title(
            rf"Cumulative Overlap (Amp: ${amp_pct:.0f}\%$, Phase: ${phase_pct:.0f}\%$)",
            fontsize=9.5, fontweight="bold", pad=6,
        )
        ax.grid(which="both", alpha=0.22)
        ax.legend(loc="lower right", fontsize=6.9, frameon=True)

        # Store row header to place cleanly above each row
        axes[row, 1]._row_label = (
            f"Rank {row+1}  ({inj_str})   vs.   Template {ti}  ({tmp_str})"
        )

    noun = "Injection" if n_rows == 1 else "Injections"
    mm_label = f"{mm_target:.2f}" if np.isclose(mm_target, round(mm_target, 2)) else f"{mm_target:g}"
    fig.suptitle(
        rf"Below-MM Diagnostic: Worst {n_rows} {noun} ($\mathrm{{FF}} < {mm_label}$)",
        fontsize=13.2, fontweight="bold", y=(fig_h - 0.12) / fig_h,
    )
    # Use inch-based margins so spacing stays consistent for 1, 2, or more rows
    top_margin = (fig_h - 1.05) / fig_h
    bottom_margin = 0.62 / fig_h
    banner_offset = 0.36 / fig_h
    fig.subplots_adjust(
        left=0.06, right=0.985, top=top_margin, bottom=bottom_margin,
        wspace=0.26, hspace=0.58 if n_rows > 1 else 0.0,
    )
    for row in range(n_rows):
        bbox = axes[row, 1].get_position()
        fig.text(
            0.52, bbox.y1 + banner_offset,
            axes[row, 1]._row_label,
            ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1d3557",
            bbox=dict(boxstyle="round,pad=0.30", fc="#eef6f9", ec="#b9d6e0"),
        )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()

    # Load bank
    templates, bank_data, bank_attrs = load_bank(args.bank_file)
    mm_target = (
        args.minimal_match
        if args.minimal_match is not None
        else float(bank_attrs.get("minimal_match", 0.97))
    )

    # Load config
    cp = pycbc.types.config.InterpolatingConfigParser()
    with open(args.input_config, "r") as fh:
        cp.read_file(fh)
    variable_args, static_args = read_params_from_config(
        cp,
        prior_section="prior",
        vargs_section="variable_params",
        sargs_section="static_params",
    )

    f_high = args.high_frequency_cutoff
    if f_high is None and static_args and "f_final" in static_args:
        f_high = float(static_args["f_final"])

    # Check Nyquist compatibility if f_final is specified
    nyquist = args.sample_rate / 2.0
    if f_high is not None and f_high > nyquist:
        print(f"  [WARN] f_final ({f_high} Hz) > Nyquist ({nyquist} Hz); clamping to Nyquist.")
        f_high = nyquist

    print(f"Bank file      : {args.bank_file} ({len(templates)} templates)")
    print(f"Target MM      : {mm_target:.4f}")
    print(f"Variable params: {variable_args}")
    if args.asd_file:
        print(f"PSD / ASD      : asd_file={args.asd_file}")
    elif args.psd_file:
        print(f"PSD / ASD      : psd_file={args.psd_file}")
    else:
        print(f"PSD / ASD      : psd_model={args.psd_model}")
    print(f"Band           : [{args.low_frequency_cutoff}, {f_high}] Hz | df={1.0/args.buffer_length:.4f} Hz | sr={args.sample_rate:.0f} Hz")
    print(f"Injections     : {args.n_injections} (seed={args.seed})")

    matcher = FastMatcher(args, f_high=f_high)

    # Pre-generate whitened bank templates
    print("Generating whitened bank templates...")
    bank_wfs = []
    valid_bank_indices = []
    bank_wfs_by_orig_idx = {}
    for i, tp in enumerate(templates):
        try:
            wf_i = matcher.generate_whitened(tp)
            bank_wfs.append(wf_i)
            valid_bank_indices.append(i)
            bank_wfs_by_orig_idx[i] = wf_i
        except Exception as exc:
            print(f"  [WARN] Skipping bank template {i}: {exc}")
    if not bank_wfs:
        raise RuntimeError("No valid templates could be generated from the bank file.")
    bank_data_valid = {k: v[valid_bank_indices] for k, v in bank_data.items()}

    # Draw and evaluate fresh injections (keep variable + waveform_transform params)
    rng = np.random.default_rng(args.seed)
    n_target = args.n_injections
    max_attempts = args.max_draw_factor * n_target
    batch_size = min(max(n_target // 4, 25), 250)

    inj_records = {}
    all_keys = []
    ff_list = []
    best_idx_list = []
    attempts = 0
    failed = 0
    first_error = None

    print("Evaluating injections...")
    while len(ff_list) < n_target and attempts < max_attempts:
        draw_seed = int(rng.integers(0, 2**32 - 1))
        samples = draw_samples_from_config(args.input_config, batch_size, draw_seed)
        fieldnames = list(samples.fieldnames)
        if not all_keys:
            all_keys = list(fieldnames)
            for k in all_keys:
                inj_records[k] = []

        for i in range(len(samples[fieldnames[0]])):
            if len(ff_list) >= n_target or attempts >= max_attempts:
                break
            attempts += 1
            p = dict(static_args) if static_args is not None else {}
            for name in fieldnames:
                val = samples[name][i]
                p[name] = val.item() if hasattr(val, "item") else val
            try:
                h_inj = matcher.generate_whitened(p)
            except Exception as exc:
                failed += 1
                if first_error is None:
                    first_error = f"{type(exc).__name__}: {exc}"
                continue

            best_m = -1.0
            best_j = -1
            for j, h_t in enumerate(bank_wfs):
                m = matcher.match(h_inj, h_t)
                if m > best_m:
                    best_m = m
                    best_j = valid_bank_indices[j]

            for k in all_keys:
                inj_records[k].append(p[k])
            ff_list.append(best_m)
            best_idx_list.append(best_j)

            if len(ff_list) % 100 == 0:
                print(f"  Evaluated {len(ff_list)}/{n_target} valid injections (skipped {failed})...")

    if not ff_list:
        raise RuntimeError(f"All injection waveform generations failed. First error: {first_error}")

    ff = np.array(ff_list, dtype=np.float64)
    mismatches = 1.0 - ff
    best_idx = np.array(best_idx_list, dtype=np.int64)
    inj_data = {k: np.array(v, dtype=np.float64) for k, v in inj_records.items()}

    # Save HDF5 results (including derived parameters from waveform_transforms)
    out_dir = os.path.dirname(os.path.abspath(args.output_hdf))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with h5py.File(args.output_hdf, "w") as out:
        out.attrs["bank_file"] = os.path.abspath(args.bank_file)
        out.attrs["input_config"] = os.path.abspath(args.input_config)
        out.attrs["target_minimal_match"] = mm_target
        out.attrs["n_bank_templates"] = len(bank_wfs)
        out.attrs["n_injections"] = len(ff)
        out.attrs["n_failed_injections"] = failed
        out.attrs["seed"] = args.seed
        out.attrs["low_frequency_cutoff"] = args.low_frequency_cutoff
        out.attrs["high_frequency_cutoff"] = f_high if f_high is not None else -1.0
        out.attrs["buffer_length"] = args.buffer_length
        out.attrs["sample_rate"] = args.sample_rate
        if args.asd_file:
            out.attrs["asd_file"] = os.path.abspath(args.asd_file)
        elif args.psd_file:
            out.attrs["psd_file"] = os.path.abspath(args.psd_file)
        else:
            out.attrs["psd_model"] = str(args.psd_model)
        out["fitting_factor"] = ff
        out["mismatch"] = mismatches
        out["best_template_idx"] = best_idx
        for k, arr in inj_data.items():
            out[k] = arr

    # Diagnostic summary
    pct_below = 100.0 * np.mean(ff < mm_target)
    print("\n=== Banksim Summary ===")
    print(f"Valid injections : {len(ff)} (failed/skipped: {failed})")
    if first_error is not None:
        print(f"First skip reason: {first_error}")
    print(f"Saved params     : {all_keys}")
    print(f"Min FF           : {ff.min():.5f}  (max mismatch: {mismatches.max():.5f})")
    print(f"1st percentile   : {np.percentile(ff, 1):.5f}")
    print(f"5th percentile   : {np.percentile(ff, 5):.5f}")
    print(f"Median FF        : {np.median(ff):.5f}  (median mismatch: {np.median(mismatches):.5f})")
    print(f"Mean FF          : {ff.mean():.5f}")
    print(f"Below MM={mm_target:.2f}    : {int(np.sum(ff < mm_target))} / {len(ff)} ({pct_below:.2f}%)")

    # Show 10 worst injections (with derived mass parameters)
    worst_order = np.argsort(ff)[:min(10, len(ff))]
    print("\nLowest-match injections:")
    for rank, idx in enumerate(worst_order, 1):
        pstr = ", ".join(f"{k}={inj_data[k][idx]:.4f}" for k in all_keys)
        print(f"  {rank:2d}. FF={ff[idx]:.5f} (mismatch={mismatches[idx]:.5f}) | {pstr} | best_tmpl={best_idx[idx]}")

    if pct_below <= 1.0:
        print("\nVerdict: PASS — bank meets target effectualness well.")
    elif pct_below <= 5.0:
        print("\nVerdict: MARGINAL — a few percent fall below target MM; consider lowering tolerance and re-seeding with --input-file.")
    else:
        print("\nVerdict: UNDER-COVERED — lower tolerance / tighten placement and continue populating via pycbc_brute_bank --input-file.")

    # Plot main summary + separate worst-match diagnostic figure
    make_plot(args.output_plot, ff, mismatches, mm_target, inj_data, bank_data_valid, all_keys)
    print(f"\nSaved HDF5 results : {args.output_hdf}")
    print(f"Saved diagnostic   : {args.output_plot}")

    if args.n_worst > 0:
        below_idx = np.where(ff < mm_target)[0]
        if below_idx.size == 0:
            mm_label = f"{mm_target:.2f}" if np.isclose(mm_target, round(mm_target, 2)) else f"{mm_target:g}"
            print(f"Skipping worst-match plot : 0 injections fell below MM={mm_label}.")
        else:
            if args.output_worst_plot is not None:
                worst_plot_path = args.output_worst_plot
            else:
                stem, ext = os.path.splitext(args.output_plot)
                worst_plot_path = f"{stem}_worst{ext or '.png'}"
            below_sorted = below_idx[np.argsort(ff[below_idx])]
            worst_k = below_sorted[:args.n_worst]
            # Regenerate whitened FD arrays only for the plotted below-MM injections (low RAM)
            inj_wfs_by_idx = {}
            for idx in worst_k:
                p = dict(static_args) if static_args is not None else {}
                for k in all_keys:
                    p[k] = float(inj_data[k][idx])
                inj_wfs_by_idx[int(idx)] = matcher.generate_whitened(p)
            make_worst_match_plot(
                worst_plot_path, matcher, [int(i) for i in worst_k],
                ff, best_idx, inj_data, templates,
                inj_wfs_by_idx, bank_wfs_by_orig_idx, all_keys, mm_target,
            )
            print(f"Saved worst-match  : {worst_plot_path} ({len(worst_k)}/{below_idx.size} below-MM injections)")


if __name__ == "__main__":
    sys.exit(main())

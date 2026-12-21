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
        self.flen = tlen // 2 + 1
        self.kmin = int(round(self.f_lower * args.buffer_length))
        nyquist = (self.flen - 1) * self.delta_f
        f_max = nyquist if f_high is None else min(float(f_high), nyquist)
        self.kmax = min(int(np.floor(f_max / self.delta_f)), self.flen - 1)
        if self.kmax <= self.kmin:
            raise ValueError(
                f"Invalid frequency band [{self.f_lower}, {f_max}] Hz for df={self.delta_f} Hz."
            )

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
    extra_panels = []
    if all(k in inj_data for k in ("tau0", "q")):
        extra_panels.append(("scatter2d", "tau0", "q", "Effectualness in (tau0, q)"))
    if all(k in inj_data for k in ("mass1", "mass2")):
        extra_panels.append(("scatter2d", "mass1", "mass2", "Effectualness in (mass1, mass2)"))
    if "mchirp" in inj_data:
        extra_panels.append(("scatter1d", "mchirp", None, "FF vs Chirp Mass"))
    elif "mass1" in inj_data and "mass2" in inj_data:
        extra_panels.append(("scatter1d_mtot", None, None, "FF vs Total Mass"))

    n_rows = 2 if extra_panels else 1
    fig, axes = plt.subplots(
        n_rows, 3, figsize=(15.8, 4.9 if n_rows == 1 else 9.0), squeeze=False
    )

    n_templates = len(next(iter(bank_data.values())))
    below = ff < mm_target
    frac_below = float(np.mean(below)) * 100.0
    # Prevent extreme outliers from flattening color contrast across [MM-0.03, 1.0]
    vmin = max(0.0, min(float(np.percentile(ff, 2)), mm_target - 0.03))
    extend_mode = "min" if ff.min() < vmin else "neither"

    # Panel (0, 0): CDF of fitting factors (sensibly zoomed)
    ax = axes[0, 0]
    ff_sorted = np.sort(ff)
    cdf = np.arange(1, len(ff_sorted) + 1) / len(ff_sorted)
    ax.plot(ff_sorted, cdf, color="#126782", lw=2.0, label="Injections CDF")
    ax.axvline(mm_target, color="#c1121f", ls="--", lw=1.6, label=f"Target MM = {mm_target:.2f}")
    xlo = max(0.0, min(float(np.percentile(ff_sorted, 1)), mm_target - 0.03) - 0.005)
    ax.axvspan(xlo, mm_target, color="#c1121f", alpha=0.07)
    n_clipped = int(np.sum(ff_sorted < xlo))
    if n_clipped > 0:
        ax.text(
            0.03, 0.72, f"{n_clipped} outlier(s) < {xlo:.2f}\n(min FF = {ff_sorted.min():.3f})",
            transform=ax.transAxes, fontsize=8, color="#7f1d1d",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec="#c1121f", alpha=0.9),
        )
    ax.set_xlabel("Fitting factor (FF)")
    ax.set_ylabel("Cumulative fraction")
    ax.set_title(f"Fitting Factor CDF ({frac_below:.1f}% < {mm_target:.2f})")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(xlo, 1.002)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Panel (0, 1): CDF of mismatches (1 - FF) on log scale
    ax = axes[0, 1]
    mm_pos = np.sort(np.clip(mismatches, 1e-6, 1.0))
    ax.plot(mm_pos, cdf, color="#cc541e", lw=2.0, label="Mismatch CDF")
    ax.axvline(1.0 - mm_target, color="#c1121f", ls="--", lw=1.6,
               label=f"1 - MM = {1.0 - mm_target:.2f}")
    ax.set_xscale("log")
    ax.set_xlabel("Mismatch (1 - FF)")
    ax.set_ylabel("Cumulative fraction")
    ax.set_title(f"Mismatch CDF (median = {np.median(mismatches):.4f})")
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
                label=f"FF < {mm_target:.2f} ({int(below.sum())})",
            )
        if xk in bank_data and yk in bank_data:
            ax_obj.scatter(
                bank_data[xk], bank_data[yk],
                marker="*", s=160, color="#ffffff", edgecolors="#000000",
                linewidths=0.9, zorder=5, label=f"Templates ({n_templates})",
            )
        cbar = fig.colorbar(sc, ax=ax_obj, pad=0.02, extend=extend_mode)
        cbar.set_label("Fitting factor")
        ax_obj.set_xlabel(xk)
        ax_obj.set_ylabel(yk)
        ax_obj.set_title(title)
        ax_obj.grid(alpha=0.2)
        ax_obj.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.18),
            ncol=3, frameon=True, fontsize=7.6,
        )

    # Panel (0, 2): Primary scatter — (h_hyp, j_hyp) when available
    if "h_hyp" in inj_data and "j_hyp" in inj_data:
        _draw_2d_panel(axes[0, 2], "h_hyp", "j_hyp", "Effectualness in (h_hyp, j_hyp)")
    elif len(all_keys) >= 2:
        _draw_2d_panel(axes[0, 2], all_keys[0], all_keys[1], f"Effectualness in ({all_keys[0]}, {all_keys[1]})")
    elif len(all_keys) == 1:
        ax = axes[0, 2]
        ax.scatter(inj_data[all_keys[0]], ff, color="#126782", s=20, alpha=0.8)
        ax.axhline(mm_target, color="#c1121f", ls="--", lw=1.6)
        ax.set_xlabel(all_keys[0])
        ax.set_ylabel("Fitting factor")
        ax.set_title(f"FF vs {all_keys[0]}")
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
                               label=f"FF < {mm_target:.2f}")
                ax.axhline(mm_target, color="#c1121f", ls="--", lw=1.5, label=f"MM = {mm_target:.2f}")
                if xk in bank_data:
                    for val in bank_data[xk]:
                        ax.axvline(val, color="#6c757d", ls=":", lw=0.7, alpha=0.45)
                ax.set_xlabel(xk)
                ax.set_ylabel("Fitting factor")
                ax.set_title(title)
                ax.set_ylim(max(0.0, float(ff.min()) - 0.03), 1.01)
                ax.grid(alpha=0.25)
                ax.legend(loc="lower right", frameon=True, fontsize=8)

    fig.suptitle(
        f"Banksim Validation: {len(ff)} injections vs {n_templates} templates",
        fontsize=13, y=1.01,
    )
    fig.tight_layout(h_pad=2.6)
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
    for i, tp in enumerate(templates):
        try:
            bank_wfs.append(matcher.generate_whitened(tp))
            valid_bank_indices.append(i)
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

    # Plot
    make_plot(args.output_plot, ff, mismatches, mm_target, inj_data, bank_data_valid, all_keys)
    print(f"\nSaved HDF5 results : {args.output_hdf}")
    print(f"Saved diagnostic   : {args.output_plot}")


if __name__ == "__main__":
    sys.exit(main())

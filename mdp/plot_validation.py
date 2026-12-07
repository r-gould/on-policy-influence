"""Figure 3 of the paper: predicted influence vs paired ablation effect, per method.

Panels: (left, default --left_panel scatter) per-state predicted influence I_i vs the ablation effect Delta f_i, one
colour per method with its Pearson r and Spearman rho; (top right) magnitude precision@k, the fraction of each
method's top-k states by |I_i| among the top-k by |Delta f_i|; (bottom right) sign precision@k, the fraction of the
top-k whose sign(I_i) matches sign(-Delta f_i).

Usage:
  python -m mdp.plot_validation --paired_json paired_validation_n1024.json --out figure3.pdf
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _spearman_rho(x, y):
    """Spearman rank correlation = Pearson r on the ranks. No tie-correction
    (assumes continuous data); matches scipy.stats.spearmanr in the no-ties case."""
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


COL_ADJOINT  = "#B30000"
COL_DIRECT   = "#ff7f0e"
COL_HESSONLY = "#2ca02c"
COL_IF       = "#9467bd"      # purple — 4th method
COL_TRACIN   = "#17becf"      # cyan — TracIn (Direct with ∇f(θ^(k-1)))
COL_RANDOM   = "#7f7f7f"

LBL_ADJOINT_TEX  = r"$I_{\textsc{OnPol}}$ (ours)"
LBL_DIRECT_TEX   = r"$I_{\textsc{Direct}}$"
LBL_HESSONLY_TEX = r"$I_{\textsc{OffPol}}$"
LBL_IF_TEX       = r"$I_{\textsc{IF}}$"
LBL_TRACIN_TEX   = r"$I_{\textsc{TracIn}}$"
LBL_ADJOINT_PLN  = "I_OnPol (ours)"
LBL_DIRECT_PLN   = "I_Direct"
LBL_HESSONLY_PLN = "I_OffPol"
LBL_IF_PLN       = "I_IF"
LBL_TRACIN_PLN   = "I_TracIn"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tsv", type=Path,
                     help="ablation_sweep TSV (e.g., ablation_sweep_*.tsv). "
                          "Mean Δf and mean predicted influences; per-seed Δf "
                          "available via sibling JSON.")
    src.add_argument("--paired_json", type=Path,
                     help="paired_validation JSON (from `python -m mdp.run validate`, shards merged with "
                          "mdp/merge_shards.py; Figure 3 = the 1024-seed merge).")
    ap.add_argument("--out", type=Path, required=True, help="Output PDF path.")
    ap.add_argument("--figsize", default="12,3.02")
    ap.add_argument("--tex", action="store_true", default=True,
                    help="Use LaTeX rendering for labels (default on; "
                         "use --no-tex to disable).")
    ap.add_argument("--no-tex", dest="tex", action="store_false")
    ap.add_argument("--legend_stats", action="store_true",
                    help="include per-method r, ρ, slope in the scatter legend. "
                         "Default off — stats are printed to stdout in caption-ready "
                         "form so you can drop them into the figure caption instead.")
    ap.add_argument("--inset_stats", action="store_true", default=True,
                    help="overlay per-method r, ρ as a color-coded inset in the "
                         "bottom-left of the scatter (default on; "
                         "use --no-inset_stats to disable).")
    ap.add_argument("--no-inset_stats", dest="inset_stats", action="store_false")
    ap.add_argument("--snr_filter", type=float, default=0.0,
                    help="If > 0, restrict the right-panel precision@k and "
                         "sign-precision@k computations to states whose per-"
                         "state SNR² = mean(Δf)² / var(Δf) across seeds "
                         "is >= this threshold. Matches the existing intervention "
                         "pipeline's snr_threshold field on snr2_raw. The left "
                         "panel (state_index residuals etc.) is unchanged. "
                         "Use 1, 2, 3 to filter at progressively stricter mean-"
                         "detectability levels.")
    ap.add_argument("--abs_residuals", action="store_true",
                    help="In state_index mode, plot the per-state mean of "
                         "|−I(i,s) − Δf(i,s)| across seeds (per-state per-seed "
                         "MAE) instead of the signed mean. The signed mean is "
                         "permutation-invariant in s and so collapses per-seed "
                         "error structure; the absolute version exposes it. "
                         "Lower curve = better per-seed prediction at that state.")
    ap.add_argument("--shift_delta_seeds", type=int, default=0,
                    help="If nonzero, cyclically shift Δf along the seed axis "
                         "(delta_per_seed[:, s] ← delta_per_seed[:, (s+shift) mod N]). "
                         "Any nonzero shift guarantees no I(i,s) is paired with "
                         "its own Δf(i,s) — a clean null for whether the "
                         "I↔Δf seed pairing is load-bearing. Affects state_index "
                         "residuals and right-panel per-seed precision@k; scatter "
                         "(per-state mean) and dotcloud (marginals) are invariant.")
    ap.add_argument("--left_panel", choices=["state_index", "scatter", "bar", "dotcloud"],
                    default="scatter",
                    help="Layout of the left panel. 'state_index' (default): "
                         "x = state index sorted by mean Δf, boxplot of per-seed "
                         "Δf in background, predicted Δf=-I curves per method. "
                         "'scatter': the original predicted-vs-actual scatter. "
                         "'bar': one bar per method showing summary accuracy "
                         "metric (mean |−I−Δf| over states, ±std over seeds). "
                         "'dotcloud': per-state scatter of all per-seed Δf and "
                         "−I_OnPol values (one dot per seed, both methods on the "
                         "same y-axis) to show per-state distribution shape.")
    args = ap.parse_args()

    plt.rcParams.update({"xtick.labelsize": 12, "ytick.labelsize": 12})
    if args.tex:
        plt.rcParams.update({
            "text.usetex": True, "font.family": "serif",
            "font.serif": ["Times"], "font.size": 9,
        })

    # ---- Load data: TSV or paired_validation JSON ----
    # Both code paths populate: state_idxs (n,), delta (n,), delta_se (n,),
    # e_adj/e_dir/e_hess/e_if (n,), has_if (bool), and optionally
    # delta_per_seed (n, n_seeds) and pred_per_seed: dict[method -> (n, n_seeds)].
    pred_per_seed = None      # dict[method -> (n, n_seeds)] when available
    if args.paired_json is not None:
        with args.paired_json.open() as f:
            pdata = json.load(f)
        items = pdata["items"]
        state_idxs = np.array([int(it["state_idx"]) for it in items])
        delta_per_seed = np.array(
            [it["delta_f_per_seed"] for it in items], dtype=float,
        )  # (n, n_seeds)
        delta = delta_per_seed.mean(axis=1)
        n_seeds_p = delta_per_seed.shape[1]
        delta_se = delta_per_seed.std(axis=1, ddof=1) / max(n_seeds_p ** 0.5, 1.0)
        # Per-method per-seed predictions
        pred_per_seed = {}
        for m in ("adjoint", "direct", "hessonly", "if", "tracin"):
            if all(m in it["predicted_per_seed"] for it in items):
                pred_per_seed[m] = np.array(
                    [it["predicted_per_seed"][m] for it in items], dtype=float,
                )
        e_adj  = pred_per_seed["adjoint"].mean(axis=1)
        e_dir  = pred_per_seed["direct"].mean(axis=1)  if "direct"  in pred_per_seed else np.full_like(e_adj, np.nan)
        e_hess = pred_per_seed["hessonly"].mean(axis=1) if "hessonly" in pred_per_seed else np.full_like(e_adj, np.nan)
        has_if = "if" in pred_per_seed
        e_if = pred_per_seed["if"].mean(axis=1) if has_if else None
        has_tracin = "tracin" in pred_per_seed
        e_tracin = pred_per_seed["tracin"].mean(axis=1) if has_tracin else None
        n = len(items)
        print(f"loaded {n} states × {n_seeds_p} seeds from "
              f"{args.paired_json.name}; methods: {list(pred_per_seed.keys())}")
        if args.shift_delta_seeds:
            shift = args.shift_delta_seeds % n_seeds_p
            if shift == 0:
                print(f"  [shift_delta_seeds={args.shift_delta_seeds} ≡ 0 mod "
                      f"{n_seeds_p}: no shift applied (identity)]")
            else:
                delta_per_seed = np.roll(delta_per_seed, shift, axis=1)
                # Per-state mean is invariant to permutation; recompute SE just
                # to be explicit (also invariant).
                delta = delta_per_seed.mean(axis=1)
                delta_se = (delta_per_seed.std(axis=1, ddof=1)
                            / max(n_seeds_p ** 0.5, 1.0))
                print(f"  [shift_delta_seeds: rolled Δf seed axis by "
                      f"+{shift} (mod {n_seeds_p}); no I(i,s) now paired with "
                      f"its own Δf(i,s)]")
    else:
        rows = list(csv.DictReader(args.tsv.open(), delimiter="\t"))
        state_idxs = np.array([int(r["state_idx"]) for r in rows])
        delta = np.array([float(r["delta_f_mean"]) for r in rows])
        delta_se = np.array([float(r["delta_f_se"]) for r in rows])
        e_adj  = np.array([float(r["predicted_e_adjoint"]) for r in rows])
        e_dir  = np.array([float(r["predicted_e_direct"]) for r in rows])
        e_hess = np.array([float(r["predicted_e_hessonly"]) for r in rows])
        e_if_raw = np.array([float(r.get("predicted_e_if", "nan")) for r in rows])
        has_if = not np.isnan(e_if_raw).any()
        e_if = e_if_raw if has_if else None
        n = len(rows)
        print(f"loaded {n} states from {args.tsv.name}; IF column populated: {has_if}")

    # When using --tsv, optionally load the sibling JSON for per-seed Δf arrays
    # (needed for the state_index left panel's boxplots). When using
    # --paired_json, delta_per_seed is already populated above.
    if args.tsv is not None:
        delta_per_seed = None  # shape (n, n_seeds) when available
        json_path = args.tsv.with_suffix(".json")
        if json_path.exists():
            with json_path.open() as f:
                jdata = json.load(f)
            items_json = jdata["items"]
            # Index items_json by state_idx so we align with the TSV order.
            by_sid = {int(it["state_idx"]): it for it in items_json}
            try:
                delta_per_seed = np.array(
                    [by_sid[int(sid)]["delta_per_seed"] for sid in state_idxs],
                    dtype=float,
                )
                print(f"  loaded per-seed Δf from {json_path.name}: "
                      f"shape={delta_per_seed.shape}")
            except KeyError:
                delta_per_seed = None
        if args.left_panel == "state_index" and delta_per_seed is None:
            raise SystemExit(
                f"--left_panel state_index requires per-seed Δf arrays from the "
                f"ablation_sweep JSON. Looked for {json_path} — not found or "
                f"missing 'delta_per_seed' field. Either run the ablation_sweep "
                f"again (it now saves the JSON automatically) or use "
                f"--left_panel scatter."
            )

    # ---- Plot ----
    # Layout: left = scatter (full height); right = stacked panels
    # (precision on top at 2× height, sign accuracy below at 1× height).
    fw, fh = (float(x) for x in args.figsize.split(","))
    fig = plt.figure(figsize=(fw, fh))
    if args.left_panel == "dotcloud":
        # Single full-width panel — no right-side precision@k panels.
        ax_sc = fig.add_subplot(1, 1, 1)
        ax_pk = ax_sa = None
    else:
        gs = fig.add_gridspec(2, 2, height_ratios=[2, 1], width_ratios=[1, 1],
                              hspace=0.10, wspace=0.25)
        ax_sc = fig.add_subplot(gs[:, 0])     # scatter spans both rows
        ax_pk = fig.add_subplot(gs[0, 1])     # precision (top, taller)
        ax_sa = fig.add_subplot(gs[1, 1], sharex=ax_pk)  # sign accuracy (bottom)

    # === Panel A: predicted vs actual (two layouts) ===
    if args.tex:
        lbl_adj, lbl_dir, lbl_hess, lbl_if, lbl_tracin = (
            LBL_ADJOINT_TEX, LBL_DIRECT_TEX, LBL_HESSONLY_TEX,
            LBL_IF_TEX, LBL_TRACIN_TEX,
        )
    else:
        lbl_adj, lbl_dir, lbl_hess, lbl_if, lbl_tracin = (
            LBL_ADJOINT_PLN, LBL_DIRECT_PLN, LBL_HESSONLY_PLN,
            LBL_IF_PLN, LBL_TRACIN_PLN,
        )
    # Order = legend order + z-order (idx=0 drawn on top via the per-method
    # zorder logic later). Target stacking front→back: OnPol, OffPol, Direct,
    # TracIn, IF.
    methods = [
        (lbl_adj,  e_adj,  COL_ADJOINT,  "o"),
        (lbl_hess, e_hess, COL_HESSONLY, "s"),
        (lbl_dir,  e_dir,  COL_DIRECT,   "^"),
    ]
    if has_tracin:
        methods.append((lbl_tracin, e_tracin, COL_TRACIN, "v"))
    if has_if:
        methods.append((lbl_if, e_if, COL_IF, "D"))

    if args.left_panel == "state_index":
        sort_idx = np.argsort(-delta)         # descending mean Δf
        x = np.arange(1, n + 1)               # 1..n on x-axis

        if pred_per_seed is not None:
            # Paired-validation mode: per-seed residuals r_{i,s,m}
            # = -pred_per_seed[m][i,s] - delta_per_seed[i,s]. Same seed s
            # is shared between predicted and actual, so residuals are
            # controlled across seeds (unlike Δf itself).
            # Map method *name* (TeX/plain) back to the per-seed key.
            name_to_key = {
                lbl_adj:  "adjoint",  lbl_dir:  "direct",
                lbl_hess: "hessonly", lbl_if:   "if",
                lbl_tracin: "tracin",
            }
            # Per-seed across-state correlations (Pearson r, Spearman ρ).
            # For each seed s_idx, correlate predicted Δf = -I over states with
            # actual Δf over states. Pearson is affine-invariant at fixed seed
            # and Spearman is rank-based, so per-seed scale differences cancel.
            # Summarize as mean ± std over seeds.
            corr_stats = []  # list of (name, color, r_mean, r_std, ρ_mean, ρ_std)
            n_methods = len(methods)
            for idx, (name, e, color, marker) in enumerate(methods):
                key = name_to_key.get(name)
                if key is None or key not in pred_per_seed:
                    continue
                pred_seed = pred_per_seed[key]                # (n, n_seeds)
                resid = -pred_seed - delta_per_seed           # (n, n_seeds)
                if args.abs_residuals:
                    resid = np.abs(resid)                     # per-seed MAE
                resid_sorted = resid[sort_idx]                # (n, n_seeds)
                mean_r = resid_sorted.mean(axis=1)
                ns = resid_sorted.shape[1]
                se_r = resid_sorted.std(axis=1, ddof=1) / max(ns ** 0.5, 1.0)
                # First method (adjoint = OnPol) gets the highest zorder so it
                # draws on top of the other baselines.
                zorder = 10 + (n_methods - idx)
                ax_sc.errorbar(x, mean_r, yerr=se_r, color=color,
                               marker=marker, markersize=4, linewidth=1.0,
                               capsize=1.5, alpha=0.9, label=name, zorder=zorder)
                # Per-seed across-state correlations
                rs_, rhos_ = [], []
                for s_idx in range(pred_seed.shape[1]):
                    xs_ = -pred_seed[:, s_idx]                # predicted Δf
                    ys_ = delta_per_seed[:, s_idx]            # actual Δf
                    if np.std(xs_) > 0 and np.std(ys_) > 0:
                        rs_.append(float(np.corrcoef(xs_, ys_)[0, 1]))
                        rhos_.append(_spearman_rho(xs_, ys_))
                rs_arr = np.array(rs_); rhos_arr = np.array(rhos_)
                corr_stats.append((
                    name, color,
                    float(rs_arr.mean()),   float(rs_arr.std(ddof=1)) if rs_arr.size > 1 else 0.0,
                    float(rhos_arr.mean()), float(rhos_arr.std(ddof=1)) if rhos_arr.size > 1 else 0.0,
                ))
            ax_sc.axhline(0, color="black", linewidth=0.8, alpha=0.6,
                          linestyle="--")

            # Secondary y-axis: actual ablative impact Δf per state. Lets the
            # reader see which states genuinely have large effects vs which
            # are quiet, without crowding the residual y-scale.
            ax_df = ax_sc.twinx()
            ns_df = delta_per_seed.shape[1]
            df_mean = delta_per_seed[sort_idx].mean(axis=1)
            df_se = (delta_per_seed[sort_idx].std(axis=1, ddof=1)
                     / max(ns_df ** 0.5, 1.0) if ns_df > 1 else np.zeros(n))
            ax_df.plot(x, df_mean, color="#888888", linewidth=1.0,
                       alpha=0.7, label=r"$\overline{\Delta f_i}$" if args.tex else "mean Δf",
                       zorder=2)
            ax_df.fill_between(x, df_mean - df_se, df_mean + df_se,
                               color="#888888", alpha=0.15, linewidth=0,
                               zorder=1)
            ax_df.set_ylabel(
                r"ablative effect $\overline{\Delta f_i}$ (gray)" if args.tex
                else "mean Δf_i (gray)",
                fontsize=15, color="#666666",
            )
            ax_df.tick_params(axis="y", labelcolor="#666666")

            # Color-coded inset: per-method per-seed (r, ρ) summary.
            # Free up the top of the panel by shifting the y-window up, then
            # place the inset in the upper-left.
            y_lo, y_hi = ax_sc.get_ylim()
            shift = 0.15 * (y_hi - y_lo)
            ax_sc.set_ylim(y_lo - shift, y_hi + shift)
            y0, dy = 0.96, 0.07
            header = (r"per-seed (across states): mean$\pm$std"
                      if args.tex else "per-seed (across states): mean±std")
            ax_sc.text(0.02, y0, header, transform=ax_sc.transAxes,
                       fontsize=11, color="#444444", ha="left", va="top")
            for i, (name, color, rm, rsd, rhom, rhosd) in enumerate(corr_stats):
                if args.tex:
                    txt = (rf"{name}: $r{{=}}{rm:+.2f}\!\pm\!{rsd:.2f}$, "
                           rf"$\rho{{=}}{rhom:+.2f}\!\pm\!{rhosd:.2f}$")
                else:
                    txt = (f"{name}: r={rm:+.2f}±{rsd:.2f}, "
                           f"ρ={rhom:+.2f}±{rhosd:.2f}")
                ax_sc.text(0.02, y0 - (i + 1) * dy, txt,
                           transform=ax_sc.transAxes, fontsize=11, color=color,
                           ha="left", va="top")
            print("per-seed across-state (mean ± std over seeds):")
            for name, _, rm, rsd, rhom, rhosd in corr_stats:
                print(f"  {name}: r = {rm:+.2f} ± {rsd:.2f}, "
                      f"ρ = {rhom:+.2f} ± {rhosd:.2f}")
            if args.abs_residuals:
                ax_sc.set_ylabel(
                    r"per-seed MAE  $\overline{|{-}I^i - \Delta f_i|}_s$"
                    if args.tex else
                    "per-seed MAE  mean_s |-I^i − Δf_i|",
                    fontsize=18,
                )
                ax_sc.set_title(
                    "Per-state per-seed absolute residuals (lower = better)",
                    fontsize=20,
                )
            else:
                ax_sc.set_ylabel(
                    r"residual $(-I^i) - \Delta f_i$  (per-seed paired)"
                    if args.tex else
                    "residual (-I^i) − Δf_i  (per-seed paired)",
                    fontsize=18,
                )
                ax_sc.set_title(
                    "Per-state paired residuals (calibrated $\\Rightarrow$ near 0)"
                    if args.tex else
                    "Per-state paired residuals (calibrated => near 0)",
                    fontsize=20,
                )
        else:
            # Δf-y-axis view: background boxplots of per-seed Δf; foreground
            # curves are predicted Δf=-I per method. (Used with --tsv where
            # predicted and Δf are computed at separate, unmatched seeds.)
            bp_data = [delta_per_seed[i] for i in sort_idx]
            ax_sc.boxplot(
                bp_data, positions=x, widths=0.65,
                patch_artist=True, showfliers=False,
                boxprops=dict(facecolor="#dddddd", edgecolor="#888888",
                              alpha=0.5, linewidth=0.6),
                whiskerprops=dict(color="#888888", linewidth=0.6, alpha=0.5),
                capprops=dict(color="#888888", linewidth=0.6, alpha=0.5),
                medianprops=dict(color="#444444", linewidth=0.8),
                zorder=1,
            )
            for name, e, color, marker in methods:
                predicted_delta = -e[sort_idx]
                ax_sc.plot(x, predicted_delta, color=color, marker=marker,
                           markersize=4, linewidth=1.0, alpha=0.9,
                           label=name, zorder=3)
            ax_sc.axhline(0, color="black", linewidth=0.4, alpha=0.4)
            ax_sc.set_ylabel(
                r"ablative effect $\Delta f_i$  (curves: $-I^i$)" if args.tex
                else "Δf_i  (curves: -I^i)",
                fontsize=18,
            )
            ax_sc.set_title(
                "Per-state predicted vs actual ablative effect",
                fontsize=20,
            )

        ax_sc.set_xlim(0.5, n + 0.5)
        tick_stride = max(1, n // 10)
        tick_pos = np.arange(1, n + 1, tick_stride)
        ax_sc.set_xticks(tick_pos)
        ax_sc.set_xticklabels([str(s) for s in tick_pos])
        ax_sc.set_xlabel(
            r"state index (sorted by $\overline{\Delta f}$ desc.)" if args.tex
            else "state index (sorted by mean Δf desc.)",
            fontsize=18,
        )
        ax_sc.legend(loc="best", fontsize=12, frameon=False, markerfirst=False)
        ax_sc.grid(True, alpha=0.2)

        # Right panels still need fits' caption text — compute (r, ρ, slope)
        # quietly even though we don't draw them on the left.
        fits = []
        caption_parts = []
        for name, e, color, marker in methods:
            r = float(np.corrcoef(e, delta)[0, 1])
            rho = _spearman_rho(e, delta)
            slope, intercept = (float(v) for v in np.polyfit(e, delta, 1))
            fits.append((name, e, color, marker, r, slope, intercept))
            caption_parts.append(f"{name}: r={r:+.2f}, ρ={rho:+.2f}, slope={slope:+.2f}")
        print("stats (caption-ready): " + "; ".join(caption_parts))

    elif args.left_panel == "scatter":
        # Original scatter layout (predicted_e vs Δf with per-method fits).
        fits = []
        caption_parts = []
        n_methods = len(methods)
        for idx, (name, e, color, marker) in enumerate(methods):
            # Pearson r (linear correlation), Spearman ρ (rank correlation), and slope
            r = float(np.corrcoef(e, delta)[0, 1])
            rho = _spearman_rho(e, delta)
            slope, intercept = (float(v) for v in np.polyfit(e, delta, 1))
            fits.append((name, e, color, marker, r, slope, intercept))
            if args.legend_stats:
                if args.tex:
                    label = f"{name}: $r$={r:+.2f}, $\\rho$={rho:+.2f}, slope={slope:+.2f}"
                else:
                    label = f"{name}: r={r:+.2f}, ρ={rho:+.2f}, slope={slope:+.2f}"
            else:
                label = name
            if args.tex:
                caption_parts.append(f"{name}: $r{{=}}{r:+.2f}$, $\\rho{{=}}{rho:+.2f}$, "
                                     f"slope ${{=}}{slope:+.2f}$")
            else:
                caption_parts.append(f"{name}: r={r:+.2f}, ρ={rho:+.2f}, slope={slope:+.2f}")
            # First method in the list (adjoint) gets the highest zorder so it
            # draws on top of the others.
            zorder = 10 + (n_methods - idx)
            ax_sc.errorbar(e, delta, yerr=delta_se, fmt=marker, color=color,
                           markersize=3, capsize=2, alpha=0.7, label=label,
                           zorder=zorder)
        print("scatter stats (caption-ready): " + "; ".join(caption_parts))

        # Reference & per-method fit lines spanning the full x-range.
        # Include all present methods so the fit lines cover all scatter dots.
        _x_arrays = [e_adj, e_dir, e_hess]
        if has_if:
            _x_arrays.append(e_if)
        if has_tracin:
            _x_arrays.append(e_tracin)
        all_x = np.concatenate(_x_arrays)
        e_lo, e_hi = float(all_x.min()), float(all_x.max())
        pad = 0.05 * (e_hi - e_lo)
        xs_ref = np.linspace(e_lo - pad, e_hi + pad, 100)
        # Use a label starting with '_' so matplotlib excludes it from the legend.
        ax_sc.plot(xs_ref, -xs_ref, "k--", linewidth=2.5, alpha=0.5,
                   label="_ideal", zorder=3)
        for name, e, color, marker, r, sl, b in fits:
            ax_sc.plot(xs_ref, sl * xs_ref + b, color=color, linewidth=2.5,
                       alpha=1.0, zorder=3)

        ax_sc.axhline(0, color="black", linewidth=0.4, alpha=0.4)
        if args.inset_stats:
            # Shift the visible y-window down so the data sits higher in the panel,
            # freeing up the bottom for the inset (no added range, just a shift —
            # uses up the existing top whitespace).
            y_lo, y_hi = ax_sc.get_ylim()
            shift = 0.10 * (y_hi - y_lo)
            ax_sc.set_ylim(y_lo - shift, y_hi - shift)
            # Color-coded per-method (r, ρ) inset in the bottom-left
            y0, dy = 0.02, 0.10
            for i, (name, e, color, _, r, _, _) in enumerate(fits):
                rho = _spearman_rho(e, delta)
                if args.tex:
                    txt = rf"$r{{=}}{-r:+.2f}$, $\rho{{=}}{-rho:+.2f}$"
                else:
                    txt = f"r={r:+.2f}, ρ={rho:+.2f}"
                ax_sc.text(0.02, y0 + (len(fits) - 1 - i) * dy, txt,
                           transform=ax_sc.transAxes, fontsize=14, color=color,
                           ha="left", va="bottom")
        ax_sc.set_xlabel(r"predicted influence $I^i$" if args.tex else "predicted influence I^i",
                         fontsize=18)
        ax_sc.set_ylabel(r"ablative effect $\Delta f_i$" if args.tex else "actual Δf_i",
                         fontsize=18)
        ax_sc.set_title("Predicted vs true ablative effect", fontsize=20)
        # Lock x-axis to the fit-line endpoints (no whitespace beyond them),
        # capped on the right at 0.024 so the predicted-influence axis matches
        # across plots.
        ax_sc.set_xlim(xs_ref[0], min(xs_ref[-1], 0.024))
        # Clamp the y-axis bottom so it doesn't drop below -0.03 (raise the
        # bottom up to -0.03 if matplotlib's autoscale chose something lower).
        _y_bot, _y_top = ax_sc.get_ylim()
        ax_sc.set_ylim(max(_y_bot, -0.03), _y_top)
        handles, labels = ax_sc.get_legend_handles_labels()
        ideal_idx = next((i for i, l in enumerate(labels) if "ideal" in l), None)
        if ideal_idx is not None:
            handles.append(handles.pop(ideal_idx))
            labels.append(labels.pop(ideal_idx))
        # Two side-by-side legends so all 5 method labels fit cleanly:
        #   left column near the middle of the panel: OnPol, OffPol
        #   right column (where the legend used to sit): Direct, TracIn, IF, ideal
        _left_keys = ("OnPol", "OffPol")
        _l_h, _l_l, _r_h, _r_l = [], [], [], []
        for _h, _l in zip(handles, labels):
            if any(k in _l for k in _left_keys):
                _l_h.append(_h); _l_l.append(_l)
            else:
                _r_h.append(_h); _r_l.append(_l)
        # handletextpad + handlelength reduced from defaults (0.8, 2.0) so the
        # gap between the marker visual and the label text is tighter than the
        # default while still leaving a small visible gap.
        _right_leg = ax_sc.legend(_r_h, _r_l, loc="upper right",
                                  fontsize=12, frameon=False,
                                  bbox_to_anchor=(1.0, 1.02),
                                  markerfirst=False,
                                  handletextpad=0.3, handlelength=0.8)
        ax_sc.add_artist(_right_leg)
        ax_sc.legend(_l_h, _l_l, loc="upper right",
                     fontsize=12, frameon=False,
                     bbox_to_anchor=(0.764, 1.02),
                     markerfirst=False,
                     handletextpad=0.3, handlelength=0.8)
        ax_sc.grid(True, alpha=0.2)

    elif args.left_panel == "dotcloud":
        # Per-state cloud: for each state (x = state rank by mean Δf), scatter
        # all n_seeds values of Δf and of −I_OnPol on the same y-axis. Each
        # state has 2·n_seeds dots (jittered horizontally for visibility) plus
        # mean curves overlaid. Lets you see the per-state distribution shape
        # — variance, skew, overlap between predictor and truth — that the
        # state_index residual view collapses.
        if pred_per_seed is None or "adjoint" not in pred_per_seed:
            raise SystemExit("--left_panel dotcloud requires paired_json with "
                             "per-seed adjoint predictions.")
        sort_idx = np.argsort(-delta)         # descending mean Δf
        x = np.arange(1, n + 1)
        ns = delta_per_seed.shape[1]
        rng = np.random.default_rng(0)
        jitter_w = 0.18                       # small horiz jitter so dots fan out

        df_sorted   = delta_per_seed[sort_idx]                       # (n, ns)
        onpol_sorted = -pred_per_seed["adjoint"][sort_idx]           # (n, ns) — −I

        # Distinct hues so dots and mean lines don't blend:
        #   Δf dots = light gray, Δf mean = solid black
        #   OnPol dots = pinkish red (light), OnPol mean = saturated dark red
        DOT_DF    = "#888888"
        DOT_ONPOL = "#ff9999"
        MEAN_DF    = "black"
        MEAN_ONPOL = "#7a0000"  # darker than COL_ADJOINT for contrast vs the pink dots

        # Scatter clouds: flatten (state, seed) → 1D, x = state_x + jitter.
        for arr, color, label in [
            (df_sorted,    DOT_DF,    r"$\Delta f^i$ (per-seed)" if args.tex else "Δf^i (per-seed)"),
            (onpol_sorted, DOT_ONPOL, (r"$-I_{\textsc{OnPol}}^i$ (per-seed)" if args.tex
                                       else "−I_OnPol^i (per-seed)")),
        ]:
            jx = rng.uniform(-jitter_w, jitter_w, size=arr.shape)    # (n, ns)
            xs_flat = (x[:, None] + jx).ravel()
            ys_flat = arr.ravel()
            ax_sc.scatter(xs_flat, ys_flat, s=4, color=color, alpha=0.2,
                          linewidths=0, label=label, zorder=2)

        # Mean curves on top of the clouds. White path-effect halo gives the
        # line a contrasting outline so it reads against the same-hue dots.
        import matplotlib.patheffects as pe
        halo = [pe.Stroke(linewidth=3.5, foreground="white"), pe.Normal()]
        ax_sc.plot(x, df_sorted.mean(axis=1),    color=MEAN_DF,    linewidth=1.8,
                   alpha=1.0, zorder=5, path_effects=halo,
                   label=("mean $\\Delta f$" if args.tex else "mean Δf"))
        ax_sc.plot(x, onpol_sorted.mean(axis=1), color=MEAN_ONPOL, linewidth=1.8,
                   alpha=1.0, zorder=5, path_effects=halo,
                   label=("mean $-I_{\\textsc{OnPol}}$"
                          if args.tex else "mean −I_OnPol"))
        ax_sc.axhline(0, color="black", linewidth=0.4, alpha=0.4)

        ax_sc.set_xlim(0.5, n + 0.5)
        tick_stride = max(1, n // 10)
        tick_pos = np.arange(1, n + 1, tick_stride)
        ax_sc.set_xticks(tick_pos)
        ax_sc.set_xticklabels([str(s) for s in tick_pos])
        ax_sc.set_xlabel(
            r"state index (sorted by $\overline{\Delta f}$ desc.)" if args.tex
            else "state index (sorted by mean Δf desc.)",
            fontsize=18,
        )
        ax_sc.set_ylabel(
            r"$\Delta f^i$ vs $-I_{\textsc{OnPol}}^i$  (per seed)" if args.tex
            else "Δf^i vs −I_OnPol^i  (per seed)",
            fontsize=18,
        )
        ax_sc.set_title(
            f"Per-state distribution across {ns} seeds",
            fontsize=20,
        )
        ax_sc.legend(loc="best", fontsize=11, frameon=False, markerfirst=False)
        ax_sc.grid(True, alpha=0.2)

        # Right panels still need fits' caption text.
        fits = []
        for name, e, color, marker in methods:
            r = float(np.corrcoef(e, delta)[0, 1])
            slope, intercept = (float(v) for v in np.polyfit(e, delta, 1))
            fits.append((name, e, color, marker, r, slope, intercept))

    else:
        # --- bar layout: one bar per method showing summary accuracy. ---
        # Metric: mean absolute residual |−I − Δf| averaged across (state, seed).
        # Bar error bar: per-seed (mean over states of |residual|) std across seeds.
        # Requires paired_validation JSON (per-seed arrays). Falls back to a
        # per-state |⟨−I⟩ − ⟨Δf⟩| over states for TSV-only input (no per-seed).
        name_to_key = {
            lbl_adj:  "adjoint",  lbl_dir:  "direct",
            lbl_hess: "hessonly", lbl_if:   "if",
            lbl_tracin: "tracin",
        }
        bar_stats = []  # list of (name, color, mean_err, err_std)
        caption_parts = []
        for name, e, color, marker in methods:
            key = name_to_key.get(name)
            if pred_per_seed is not None and key in pred_per_seed:
                # Per-seed paired residuals: (n_states, n_seeds)
                resid = -pred_per_seed[key] - delta_per_seed
                # Per-seed: mean over states of |residual|; then mean/std over seeds.
                per_seed_err = np.mean(np.abs(resid), axis=0)   # (n_seeds,)
                mean_err = float(per_seed_err.mean())
                err_std  = float(per_seed_err.std(ddof=1)) if per_seed_err.size > 1 else 0.0
            else:
                # Fallback: across-state-mean residual magnitude (no per-seed spread).
                resid_mean = -e - delta
                mean_err = float(np.mean(np.abs(resid_mean)))
                err_std  = 0.0
            bar_stats.append((name, color, mean_err, err_std))
            caption_parts.append(f"{name}: mean|−I−Δf|={mean_err:.3e}±{err_std:.3e}")
        print("bar stats (caption-ready): " + "; ".join(caption_parts))

        names    = [b[0] for b in bar_stats]
        colors   = [b[1] for b in bar_stats]
        heights  = [b[2] for b in bar_stats]
        errstds  = [b[3] for b in bar_stats]
        xs = np.arange(len(bar_stats))
        ax_sc.bar(xs, heights, color=colors, yerr=errstds, capsize=4,
                  alpha=0.85, edgecolor="black", linewidth=0.4)
        ax_sc.set_xticks(xs)
        ax_sc.set_xticklabels(names, fontsize=14, rotation=0)
        ax_sc.set_ylabel(
            r"mean $|{-}I^i - \Delta f_i|$  (per seed, $\pm\sigma$ over seeds)"
            if args.tex else
            "mean |-I^i − Δf_i|  (per seed, ±σ over seeds)",
            fontsize=16,
        )
        ax_sc.set_title(
            r"Per-method prediction accuracy" if args.tex
            else "Per-method prediction accuracy",
            fontsize=20,
        )
        ax_sc.grid(True, axis="y", alpha=0.2)
        ax_sc.set_ylim(bottom=0)

    # === Panel B (top): precision@k (sign-agnostic ranking quality) ===
    # === Panel B (bottom): sign-accuracy@k within method's top-k ===
    # precision@k = |top-k by |I_i| ∩ top-k by |Δf|| / k
    # sign-acc.@k = (within method's top-k by |I_i|) fraction with
    #               sign(I_i) opposite to sign(Δf_i)  [Δf ≈ -I_i ideal]
    # In paired mode we compute these per seed and plot mean ± SE over seeds;
    # in TSV mode we have only across-seed means, so plot a single curve.
    # Skipped entirely in dotcloud mode (left panel is full-width).
    if ax_pk is None:
        fig.tight_layout()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, format="pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {args.out}")
        return

    # SNR filter: restrict the precision@k / sign-precision@k ranking to states
    # whose per-state empirical SNR² over seeds passes the threshold. Computed
    # from delta_per_seed if available; falls back to "keep all states" when
    # per-seed Δf isn't on hand (TSV-only mode).
    keep_mask = np.ones(n, dtype=bool)
    if args.snr_filter > 0:
        if delta_per_seed is None:
            print(f"  [snr_filter requested but per-seed Δf unavailable; "
                  f"keeping all {n} states for ranking]")
        else:
            d_mean = delta_per_seed.mean(axis=1)
            d_var  = delta_per_seed.var(axis=1, ddof=1)
            snr2 = (d_mean ** 2) / np.maximum(d_var, 1e-30)
            keep_mask = snr2 >= args.snr_filter
            n_keep = int(keep_mask.sum())
            print(f"  [snr_filter ≥ {args.snr_filter}: keeping "
                  f"{n_keep}/{n} states for precision@k]")
            if n_keep < 2:
                raise SystemExit(
                    f"--snr_filter {args.snr_filter} leaves only {n_keep} "
                    f"state(s) — too few to plot. Try a lower threshold."
                )
    # Effective n for precision@k (used by chance baseline and x-range).
    n_eff = int(keep_mask.sum())
    ks = np.arange(1, n_eff + 1)

    # Order = legend order. Per-method zorder below ensures stacking is
    # front→back: OnPol, OffPol, Direct, TracIn, IF.
    rk_methods = [(lbl_adj,  e_adj,  COL_ADJOINT,  "o", "adjoint"),
                  (lbl_hess, e_hess, COL_HESSONLY, "s", "hessonly"),
                  (lbl_dir,  e_dir,  COL_DIRECT,   "^", "direct")]
    if has_tracin:
        rk_methods.append((lbl_tracin, e_tracin, COL_TRACIN, "v", "tracin"))
    if has_if:
        rk_methods.append((lbl_if, e_if, COL_IF, "D", "if"))

    def _topk_metrics(e_states, d_states):
        """precision@k and sign-acc@k arrays of length n_eff for one seed.
        Inputs are filtered to the SNR-pass subset (length n_eff)."""
        e_states = e_states[keep_mask]
        d_states = d_states[keep_mask]
        gt_order = np.argsort(-np.abs(d_states))
        method_order = np.argsort(-np.abs(e_states))
        precs = np.empty(n_eff); sas = np.empty(n_eff)
        for k in range(1, n_eff + 1):
            topk_method = method_order[:k]
            overlap = len(set(topk_method.tolist())
                          .intersection(set(gt_order[:k].tolist())))
            precs[k - 1] = overlap / k
            sign_correct = int(np.sum(
                np.sign(e_states[topk_method]) * np.sign(d_states[topk_method]) < 0
            ))
            sas[k - 1] = sign_correct / k
        return precs, sas

    # Right-panel granularity matches the left panel's choice:
    #   state_index → per-seed precision@k aggregated as mean ± SE over seeds
    #                 (consistent with the left panel's per-seed residuals).
    #   scatter / bar → precision@k computed on the across-seed mean predicted I
    #                   and mean Δf per state (consistent with the left panel's
    #                   averaged scatter points / averaged bar metric).
    use_per_seed_rightside = (
        pred_per_seed is not None and args.left_panel == "state_index"
    )

    _n_rk = len(rk_methods)
    for idx, (name, e, color, marker, key) in enumerate(rk_methods):
        # Stacking: first method (OnPol) gets highest zorder → drawn on top.
        zorder = 10 + (_n_rk - idx)
        if use_per_seed_rightside and key in pred_per_seed:
            pred_seed = pred_per_seed[key]       # (n, n_seeds)
            ns = pred_seed.shape[1]
            prec_seeds = np.empty((ns, n_eff))
            sa_seeds = np.empty((ns, n_eff))
            for s_idx in range(ns):
                p_, s_ = _topk_metrics(pred_seed[:, s_idx],
                                       delta_per_seed[:, s_idx])
                prec_seeds[s_idx] = p_
                sa_seeds[s_idx] = s_
            prec_m = prec_seeds.mean(axis=0)
            prec_se = (prec_seeds.std(axis=0, ddof=1) / max(ns ** 0.5, 1.0)
                       if ns > 1 else np.zeros(n))
            sa_m = sa_seeds.mean(axis=0)
            sa_se = (sa_seeds.std(axis=0, ddof=1) / max(ns ** 0.5, 1.0)
                     if ns > 1 else np.zeros(n))
            ax_pk.plot(ks, prec_m, color=color, linewidth=1.5, marker=marker,
                       markersize=2, label=name, zorder=zorder)
            ax_pk.fill_between(ks, prec_m - prec_se, prec_m + prec_se,
                               color=color, alpha=0.18, linewidth=0,
                               zorder=zorder - 0.5)
            ax_sa.plot(ks, sa_m, color=color, linewidth=1.5, marker=marker,
                       markersize=2, label=name, zorder=zorder)
            ax_sa.fill_between(ks, sa_m - sa_se, sa_m + sa_se,
                               color=color, alpha=0.18, linewidth=0,
                               zorder=zorder - 0.5)
        else:
            # Single curve from the across-seed means (matches scatter / bar
            # left panel, and also the TSV-only fallback).
            precs, sign_accs = _topk_metrics(e, delta)
            ax_pk.plot(ks, precs, color=color, linewidth=1.5, marker=marker,
                       markersize=2, label=name, zorder=zorder)
            ax_sa.plot(ks, sign_accs, color=color, linewidth=1.5, marker=marker,
                       markersize=2, label=name, zorder=zorder)

    # Random-chance references
    ax_pk.plot(ks, ks / n_eff, color=COL_RANDOM, linewidth=1.0, linestyle="--")#,
               #label="chance ($k/n$)" if args.tex else "chance (k/n)")
    ax_sa.axhline(0.5, color=COL_RANDOM, linewidth=1.0, linestyle="--",
                  label="chance (0.5)")

    ax_pk.set_ylabel(r"magnitude\n precision@$k$" if args.tex else "precision@k", fontsize=18)
    ax_pk.set_ylabel(r"\shortstack{magnitude \\ precision@$k$}" if args.tex
                 else "magnitude\nprecision@k", fontsize=16)
    ax_pk.set_title("Top-$k$ identification accuracy" if args.tex
                    else "Top-k identification accuracy", fontsize=20)
    ax_pk.set_ylim(0, 1.05)
    ax_pk.tick_params(labelbottom=False)   # x labels live on the bottom panel
    # Two side-by-side legends so all 5 method labels fit:
    #   right column (Direct, TracIn, IF) at the bottom-right of the axes
    #   left column (OnPol, OffPol) just to the left, bottom-aligned so OnPol
    #     sits in the middle row and OffPol in the bottom row — leaving a
    #     visual empty slot above OnPol that lines up with "Direct".
    _pk_handles, _pk_labels = ax_pk.get_legend_handles_labels()
    _pk_left_keys = ("OnPol", "OffPol")
    _pk_l_h, _pk_l_l, _pk_r_h, _pk_r_l = [], [], [], []
    for _h, _l in zip(_pk_handles, _pk_labels):
        if any(k in _l for k in _pk_left_keys):
            _pk_l_h.append(_h); _pk_l_l.append(_l)
        else:
            _pk_r_h.append(_h); _pk_r_l.append(_l)
    _pk_right_leg = ax_pk.legend(_pk_r_h, _pk_r_l, loc="lower right",
                                 fontsize=11, frameon=False, markerfirst=False,
                                 bbox_to_anchor=(1.0, -0.05))
    ax_pk.add_artist(_pk_right_leg)
    ax_pk.legend(_pk_l_h, _pk_l_l, loc="lower right",
                 fontsize=11, frameon=False, markerfirst=False,
                 bbox_to_anchor=(0.713, -0.05))
    ax_pk.grid(True, alpha=0.2)

    ax_sa.set_xlabel(r"top-$k$ by $|I^i|$" if args.tex else "top-k by |I^i|", fontsize=18)
    ax_sa.set_ylabel(r"\shortstack{sign \\ precision@$k$}" if args.tex
                 else "sign\nprecision@k", fontsize=16)
    ax_sa.set_ylim(0.4, 1.05)
    ax_sa.grid(True, alpha=0.2)
    ax_pk.set_xlim(1, n_eff)
    if args.snr_filter > 0:
        ax_pk.set_title(
            (ax_pk.get_title() or "") +
            f"  (SNR²≥{args.snr_filter}: {n_eff}/{n} states)",
            fontsize=15,
        )

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
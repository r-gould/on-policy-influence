"""Figure 4 of the paper: intervention effects across attribution methods.

Two panels: final Delta f vs the continuous-reweighting strength alpha, and vs the bottom-K ablation budget K, one
line per method with a standard-error band (as a percentage of the original runs' mean |f|).

Usage:
  python -m mdp.plot_interventions --base_dir <figure4.sh out dir> --out figure4.pdf
"""
import argparse
import glob
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COL_ADJOINT  = "#B30000"   # red — primary method
COL_DIRECT   = "#ff7f0e"   # orange
COL_HESSONLY = "#2ca02c"   # green
COL_IF       = "#9467bd"   # purple — 4th method (IF)
COL_TRACIN   = "#17becf"   # cyan — 5th method (TracIn)
COL_RANDOM   = "#7f7f7f"   # gray

# When True, _final_delta(_per_seed) returns Δf / |baseline| × 100 (percentage
# change relative to the baseline's final f-value) instead of raw Δf. Set from
# the --pct CLI flag inside main(). Module-level so the helpers below can read
# it without threading an extra arg through every call site.
_PCT_MODE = False
# The single global reference value used as the pct denominator. Set ONCE in
# main() after a pre-pass over all baseline data; same constant divides every
# seed in every file → plot is exactly a unit conversion of the raw-Δf plot.
_PCT_REF = None
# Guard against divide-by-zero when baseline f is very small on some seeds.
_PCT_EPS = 1e-9


def _compute_global_pct_ref(base_dir, chunks_str):
    """Compute mean(|baseline final-step f|) over the UNION of all unique
    seeds across all chunks. Returns a single scalar used as the constant
    denominator for percentage-mode conversion.

    Baselines are the un-intervened training trajectory — independent of the
    intervention method and α/K — so one file per chunk gives us that chunk's
    full baseline data. We pick one file per chunk by reusing _v2_alpha_dir
    with the smallest available α tag, which exists for every chunk."""
    chunks = [c.strip() for c in chunks_str.split(",") if c.strip()]
    pooled = []
    found_chunks = 0
    for chunk in chunks:
        # The α=0.05 file (tag '005') should exist for every chunk.
        sub = base_dir / _v2_alpha_dir(chunk, "adjoint", "005") / "training_curves"
        candidates = glob.glob(str(sub / "*/f_curve.json"))
        if not candidates:
            print(f"  [pct ref] WARN: no file for chunk {chunk} at {sub}")
            continue
        d = json.load(open(candidates[0]))
        if "f_per_step_baseline" not in d:
            continue
        b = np.array(d["f_per_step_baseline"])[:, -1]
        pooled.append(np.abs(b))
        found_chunks += 1
    if not pooled:
        raise RuntimeError(
            "_compute_global_pct_ref: no baseline data found across "
            f"chunks={chunks_str} under {base_dir}.")
    arr = np.concatenate(pooled)
    ref = float(arr.mean())
    print(f"  [pct ref] global mean(|b|) over {len(arr)} seeds "
          f"from {found_chunks} chunks: {ref:.6f}")
    return ref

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


def _final_delta(p):
    d = json.load(open(p))
    if "f_per_step_ablated" not in d:
        return None
    b = np.array(d["f_per_step_baseline"])[:, -1]
    f = np.array(d["f_per_step_ablated"])[:, -1]
    delta = f - b
    if _PCT_MODE:
        # Single GLOBAL reference computed in main() before any plotting:
        # mean(|b|) over the union of all unique seeds across all chunks.
        # Same constant divides every seed in every file → result is exactly
        # a unit conversion of the raw-Δf plot.
        if _PCT_REF is None or _PCT_REF < _PCT_EPS:
            return None
        delta = delta / _PCT_REF * 100.0
    return float(delta.mean()), float(delta.std(ddof=1) / np.sqrt(len(delta)))


def _final_delta_per_seed(p):
    """Return raw per-seed Δf array (no aggregation). Lets callers concatenate
    across chunks before computing mean/SE over the combined seed set.

    When _PCT_MODE is True, divides by the SINGLE global reference _PCT_REF
    (computed once in main() over all unique seeds in all chunks), so the
    result is a strict unit conversion of the raw-Δf plot — no per-file or
    per-chunk artifacts."""
    d = json.load(open(p))
    if "f_per_step_ablated" not in d:
        return None
    b = np.array(d["f_per_step_baseline"])[:, -1]
    f = np.array(d["f_per_step_ablated"])[:, -1]
    delta = f - b
    if _PCT_MODE:
        if _PCT_REF is None or _PCT_REF < _PCT_EPS:
            return None
        return delta / _PCT_REF * 100.0
    return delta


def _v2_K_dir(chunk, method, K):
    """Bottom-K runs of one shard (mdp/figure4.sh layout)."""
    return f"chunk_seeds_{chunk}/variant2_perseed_{method}_bottom{K}"


def _v2_alpha_dir(chunk, method, tag):
    """Reweighting runs of one shard (mdp/figure4.sh layout)."""
    return f"chunk_seeds_{chunk}/alpha/v2_perseed_{method}_alphaN{tag}"


def _load_v2_K_aggregated(base_dir, method, K_values, chunks):
    """For each K, concatenate per-seed Δf across all chunks → mean+SE over
    the combined seed count (typically 1024 = 8 chunks × 128 seeds)."""
    rows = []
    for K in K_values:
        all_deltas = []
        for chunk in chunks:
            sub = base_dir / _v2_K_dir(chunk, method, K)
            for fc in sub.glob("training_curves/*/f_curve.json"):
                d = _final_delta_per_seed(fc)
                if d is not None:
                    all_deltas.extend(d.tolist())
        if all_deltas:
            arr = np.array(all_deltas)
            rows.append((K, float(arr.mean()),
                         float(arr.std(ddof=1) / np.sqrt(len(arr)))))
    return sorted(rows, key=lambda r: r[0])


def _load_v2_alpha_aggregated(base_dir, method, alpha_tags, chunks):
    """For each α tag (XXX in alphaN{XXX}), concatenate per-seed Δf across
    all chunks → mean+SE over combined seeds. α value is XXX/100.0."""
    rows = []
    for tag in alpha_tags:
        all_deltas = []
        for chunk in chunks:
            sub = base_dir / _v2_alpha_dir(chunk, method, tag)
            for fc in sub.glob("training_curves/*/f_curve.json"):
                d = _final_delta_per_seed(fc)
                if d is not None:
                    all_deltas.extend(d.tolist())
        if all_deltas:
            arr = np.array(all_deltas)
            rows.append((int(tag) / 100.0, float(arr.mean()),
                         float(arr.std(ddof=1) / np.sqrt(len(arr)))))
    return sorted(rows, key=lambda r: r[0])


def _v1_K_dir(chunk, method, K):
    """v1_avg K-sweep dir layout. Mirrors v2's special-case: seeds_1_128 has
    no chunk wrapper AND uses bare 'variant1_avg_bottom' (no 'adjoint_' infix)
    for adjoint; chunk_seeds_X_Y wraps everything and uses '_adjoint_' uniformly
    (matches the launcher's run_chunk naming for chunks 129+)."""
    if chunk == "1_128":
        if method == "adjoint":
            return f"variant1_avg_bottom{K}"
        return f"variant1_avg_{method}_bottom{K}"
    return f"chunk_seeds_{chunk}/variant1_avg_{method}_bottom{K}"


def _v1_alpha_dir(chunk, method, tag):
    """v1_avg α-sweep dir layout. Uniform across chunks (method infix always
    present in alpha layout, matching the V2 convention)."""
    if chunk == "1_128":
        return f"alpha/v1_avg_{method}_alphaN{tag}"
    return f"chunk_seeds_{chunk}/alpha/v1_avg_{method}_alphaN{tag}"


def _load_v1_K_aggregated(base_dir, method, K_values, chunks):
    """For each K, concatenate per-seed Δf across all chunks → mean+SE over
    the combined seed count (typically 1024 = 8 chunks × 128 seeds). V1 picks
    are population-mean-shared within a chunk, then the per-seed Δf is still
    a 128-element array per chunk that we concat across chunks."""
    rows = []
    for K in K_values:
        all_deltas = []
        for chunk in chunks:
            sub = base_dir / _v1_K_dir(chunk, method, K)
            for fc in sub.glob("training_curves/*/f_curve.json"):
                d = _final_delta_per_seed(fc)
                if d is not None:
                    all_deltas.extend(d.tolist())
        if all_deltas:
            arr = np.array(all_deltas)
            rows.append((K, float(arr.mean()),
                         float(arr.std(ddof=1) / np.sqrt(len(arr)))))
    return sorted(rows, key=lambda r: r[0])


def _load_v1_alpha_aggregated(base_dir, method, alpha_tags, chunks):
    """For each α tag, concatenate per-seed Δf across all V1 chunks."""
    rows = []
    for tag in alpha_tags:
        all_deltas = []
        for chunk in chunks:
            sub = base_dir / _v1_alpha_dir(chunk, method, tag)
            for fc in sub.glob("training_curves/*/f_curve.json"):
                d = _final_delta_per_seed(fc)
                if d is not None:
                    all_deltas.extend(d.tolist())
        if all_deltas:
            arr = np.array(all_deltas)
            rows.append((int(tag) / 100.0, float(arr.mean()),
                         float(arr.std(ddof=1) / np.sqrt(len(arr)))))
    return sorted(rows, key=lambda r: r[0])


# Best α₁ per method from the V2 1024-seed single-pass results — must match
# the launcher (run/launch_v2_2pass_diminishing_returns.sh) hardcoded values.
_TWO_PASS_BEST_A1_TAG = {
    "adjoint":  "050",
    "direct":   "040",
    "hessonly": "040",
    "if":       "055",
    "tracin":   "060",
}


def _load_2pass_alpha(base_dir, method, comp_tag, alpha_tags, chunks=("1_128",)):
    """Load 2nd-pass per-seed Δf for a given method × composition over all α₂,
    aggregated across the listed chunks.

    base_dir = paired_per_seed_compare (where 2pass_v2_*/ dirs live).
    chunks = list of chunk tags; "1_128" maps to the top-level dirs
      (paired_per_seed_compare/2pass_v2_*) since seeds_1_128 has no chunk
      wrapper; all other chunks map to chunk_seeds_<CK>/2pass_v2_*.
    """
    a1_tag = _TWO_PASS_BEST_A1_TAG[method]
    rows = []
    for tag in alpha_tags:
        all_deltas = []
        for chunk in chunks:
            if chunk == "1_128":
                sub = base_dir / f"2pass_v2_{method}_a1{a1_tag}_{comp_tag}_alphaN{tag}"
            else:
                sub = (base_dir / f"chunk_seeds_{chunk}"
                       / f"2pass_v2_{method}_a1{a1_tag}_{comp_tag}_alphaN{tag}")
            for fc in sub.glob("training_curves/*/f_curve.json"):
                d = _final_delta_per_seed(fc)
                if d is not None:
                    all_deltas.extend(d.tolist())
        if all_deltas:
            arr = np.array(all_deltas)
            rows.append((int(tag) / 100.0, float(arr.mean()),
                         float(arr.std(ddof=1) / np.sqrt(len(arr)))))
    return sorted(rows, key=lambda r: r[0])


def _load_K_sweep(base_dir, dir_pattern, regex_pat):
    rows = []
    for p in glob.glob(str(base_dir / dir_pattern / "training_curves/*/f_curve.json")):
        m = re.search(regex_pat, p)
        if not m:
            continue
        K = int(m.group(1))
        r = _final_delta(p)
        if r is None:
            continue
        rows.append((K, *r))
    return sorted(rows, key=lambda r: r[0])


def _load_alpha_sweep(base_dir, dir_glob, regex_pat):
    rows = []
    for p in glob.glob(str(base_dir / dir_glob / "training_curves/*/f_curve.json")):
        m = re.search(regex_pat, p)
        if not m:
            continue
        a = int(m.group(1))
        r = _final_delta(p)
        if r is None:
            continue
        rows.append((a, *r))
    return sorted(rows, key=lambda r: r[0])


def _load_random(base_dir):
    """Random K=32 control: 16 sets × 128 seeds, return (mean, SE) over sets.

    When _PCT_MODE is True, each per-file mean(Δf) is divided by the global
    _PCT_REF (same constant as the methods) × 100."""
    paths = sorted(glob.glob(str(base_dir / "training_curve_random32_*/training_curves/*/f_curve.json")))
    deltas = []
    for p in paths:
        d = json.load(open(p))
        b = np.array(d["f_per_step_baseline"])[:, -1]
        f = np.array(d["f_per_step_ablated"])[:, -1]
        if _PCT_MODE:
            if _PCT_REF is None or _PCT_REF < _PCT_EPS:
                continue
            deltas.append(float((f - b).mean() / _PCT_REF * 100.0))
        else:
            deltas.append((f - b).mean())
    arr = np.array(deltas)
    return arr.mean(), arr.std(ddof=1) / np.sqrt(len(arr))


def _draw_curve(ax, xs, means, ses, color, label, marker="o", lw=1.5, zorder=2):
    xs = np.array(xs)
    means = np.array(means)
    ses = np.array(ses)
    ax.plot(xs, means, color=color, linewidth=lw, marker=marker, markersize=4,
            label=label, zorder=zorder)
    ax.fill_between(xs, means - ses, means + ses, color=color, alpha=0.20,
                    zorder=zorder - 0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_dir", type=Path, required=True,
                    help="directory of the intervention runs, laid out as mdp/figure4.sh writes them")
    ap.add_argument("--out", type=Path, required=True, help="Output PDF path.")
    ap.add_argument("--figsize", default="10.31,2.91")
    ap.add_argument("--tex", action="store_true", default=True,
                    help="Use LaTeX rendering for labels (default on; "
                         "use --no-tex to disable).")
    ap.add_argument("--no-tex", dest="tex", action="store_false")
    ap.add_argument("--x_max", type=float, default=1.205,
                    help="Clamp the α-sweep panel's x-axis right edge to this "
                         "value. Default: 1.205 (the canonical paper figure "
                         "range; pass an explicit value to override).")
    ap.add_argument("--y_min", type=float, default=-4.5,
                    help="Clamp the y-axis bottom of both panels to this value. "
                         "Default: -4.5 (= -4.5%% under --pct, gives a clean "
                         "band of empty space below 0%%). Pass to override.")
    ap.add_argument("--seed_suffix", default="",
                    help="suffix on per-experiment dir names for both K-sweep and "
                         "α-sweep (e.g. '_512s' to use the 512-seed reruns). "
                         "Default '' uses the original 128-seed dirs. The K=31 "
                         "'_clean' special-case is only applied for the default mode.")
    ap.add_argument("--k_seed_suffix", default=None,
                    help="optional override for the K-sweep suffix only. When "
                         "unset, falls back to --seed_suffix. Use to mix seed "
                         "counts across panels (e.g. α from _512s + K from _1024s).")
    ap.add_argument("--show_random", action="store_true",
                    help="show the K=32 random-ablation control as a horizontal band "
                         "across both panels. Off by default — the band is computed "
                         "only at K=32 and would be misleading when shown across all "
                         "K and α; report it in the caption instead.")
    ap.add_argument("--mark_best_alpha", action="store_true", default=True,
                    help="overlay a star marker + α* label on the adjoint α-sweep "
                         "peak (default on; use --no-mark_best_alpha to disable).")
    ap.add_argument("--no-mark_best_alpha", dest="mark_best_alpha", action="store_false")
    ap.add_argument("--normalize_alpha", action="store_true", default=True,
                    help="rescale x-axis by per-method mean|I_i|, so all methods "
                         "are plotted against α_eff = α·⟨|I|⟩ (typical multiplicative "
                         "scale shift magnitude). Default on. Reads mean|I| from the "
                         "shared 52-state picks file.")
    ap.add_argument("--no-normalize_alpha", dest="normalize_alpha",
                    action="store_false")
    ap.add_argument("--picks_for_norm", type=Path, default=None,
                    help="picks JSON to compute mean|I| from (default: "
                         "<base_dir>/picks.json).")
    ap.add_argument("--alpha_naming_normalized", action="store_true",
                    help="α-sweep dirs are named training_curve_intervention_"
                         "{prefix}alphaN{XXX}_512s where XXX = α × 100 "
                         "(already normalized). Disables --normalize_alpha "
                         "rescaling since α is already in normalized units.")
    ap.add_argument("--alpha_filter", default=None,
                    help="comma-separated list of normalized α values to "
                         "include (e.g. '0.05,0.15,0.25,0.35,...'). "
                         "Default: all available α values.")
    ap.add_argument("--chunks",
                    default="1_128,129_256,257_384,385_512,513_640,641_768,769_896,897_1024",
                    help="(--source_layout v2_perseed) comma-separated list of "
                         "chunk seed-range tags to aggregate over. Default = "
                         "all 8 chunks for the full 1024-seed aggregation. "
                         "Each chunk's per-seed Δf is concatenated before "
                         "computing mean+SE.")
    ap.add_argument("--source_layout", choices=["default", "v2_perseed", "v1_avg"],
                    default="v2_perseed",
                    help="Data layout. 'default' (existing): "
                         "training_curve_{bottom,direct_bottom,hessonly_bottom,if_bottom}"
                         "*<suffix>/ and training_curve_intervention_{alphaN,direct_alphaN,"
                         "…}*<suffix>/. 'v2_perseed': read variant-2 per-seed dirs from "
                         "paired_per_seed_compare/ — variant2_perseed_{method}_bottom*/ "
                         "for K and alpha/v2_perseed_{method}_alphaN*/ for α. 'v1_avg': "
                         "read variant-1 population-mean-shared dirs — "
                         "variant1_avg_{method}_bottom*/ for K and "
                         "alpha/v1_avg_{method}_alphaN*/ for α. Both v1/v2 are 128 "
                         "seeds, REDO'd attribution data (May 21+).")
    ap.add_argument("--no_if", action="store_true",
                    help="suppress the IF method (drop its α-sweep and "
                         "K-sweep curves from the plot).")
    ap.add_argument("--show_2pass", action="store_true",
                    help="Overlay the 2nd-pass V2 diminishing-returns curves "
                         "on the α-sweep panel: dashed for multiplicative "
                         "composition, dotted for additive. Reads from "
                         "<base_dir>/2pass_v2_<method>_a1<TAG>_<m|a>_alphaN*/. "
                         "Best-α₁ per method is hardcoded (matches launcher).")
    ap.add_argument("--two_pass_compositions", default="m,a",
                    help="Comma-separated list of 2-pass compositions to overlay "
                         "('m'=multiplicative dashed, 'a'=additive dotted). "
                         "Default both.")
    ap.add_argument("--two_pass_chunks", default="1_128",
                    help="Comma-separated chunks the 2-pass overlay aggregates "
                         "over. Default '1_128' = seeds_1_128 only (matches the "
                         "single-chunk 2-pass run). Set to "
                         "'1_128,129_256,...,897_1024' once the 7-chunk extension "
                         "completes for a 1024-seed 2-pass overlay.")
    ap.add_argument("--include_alpha_zero", action="store_true", default=True,
                    help="Anchor all curves at α=0 on the α-sweep panel. For "
                         "1st-pass solid lines: anchor at (0, 0) — at α=0 the "
                         "reweighting is identity so Δf=0 by construction. "
                         "For 2-pass dashed/dotted: anchor at (0, Δf_1pass(α=best_α₁)) "
                         "using the SAME chunk count as the dashed/dotted curves "
                         "(--two_pass_chunks). xlim left edge auto-set to 0. "
                         "On by default; use --no-include_alpha_zero to disable.")
    ap.add_argument("--no-include_alpha_zero", dest="include_alpha_zero",
                    action="store_false")
    ap.add_argument("--no_if_alpha", action="store_true",
                    help="suppress IF only on the α-sweep panel; keep IF in "
                         "the K-sweep panel. Useful when IF's continuous "
                         "reweighting fails informatively but its bottom-K "
                         "ranking is still worth showing.")
    ap.add_argument("--alpha_panel_only", action="store_true",
                    help="Render ONLY the left α-sweep panel (drop the right "
                         "binary K-sweep panel). When --figsize is left at its "
                         "two-panel default, the width is halved automatically "
                         "to keep the single panel's aspect ratio.")
    ap.add_argument("--pct", action="store_true", default=True,
                    help="Plot the intervention effect as a percentage change "
                         "(Δf / mean(|b|) × 100), where mean(|b|) is the single "
                         "global reference computed over all 1024 seeds in all "
                         "chunks. Exactly a unit conversion of the raw-Δf plot. "
                         "On by default; use --no-pct to plot raw Δf instead.")
    ap.add_argument("--no-pct", dest="pct", action="store_false")
    args = ap.parse_args()
    global _PCT_MODE, _PCT_REF
    _PCT_MODE = args.pct
    if _PCT_MODE:
        _PCT_REF = _compute_global_pct_ref(args.base_dir, args.chunks)

    plt.rcParams.update({"xtick.labelsize": 12, "ytick.labelsize": 12})
    if args.tex:
        plt.rcParams.update({
            "text.usetex": True, "font.family": "serif",
            "font.serif": ["Times"], "font.size": 9,
        })

    # ---- Load data ----
    bd = args.base_dir
    sfx = args.seed_suffix
    sfx_re = re.escape(sfx)
    k_sfx = args.k_seed_suffix if args.k_seed_suffix is not None else sfx
    k_sfx_re = re.escape(k_sfx)

    # Binary K-sweep
    tracin_K = []
    chunks_list = [c.strip() for c in args.chunks.split(",")] if args.chunks else None
    if args.source_layout == "v2_perseed" and chunks_list:
        # Aggregate per-seed Δf across multiple chunks.
        K_VALUES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
        adj_K   = _load_v2_K_aggregated(bd, "adjoint",  K_VALUES, chunks_list)
        dir_K   = _load_v2_K_aggregated(bd, "direct",   K_VALUES, chunks_list)
        hess_K  = _load_v2_K_aggregated(bd, "hessonly", K_VALUES, chunks_list)
        if_K_v2 = _load_v2_K_aggregated(bd, "if",       K_VALUES, chunks_list)
        tracin_K = _load_v2_K_aggregated(bd, "tracin",  K_VALUES, chunks_list)
    elif args.source_layout == "v1_avg" and chunks_list:
        # Aggregate per-seed Δf across all 8 chunks of V1 (population-mean
        # picks within each chunk; per-seed Δf still concatenable across
        # chunks for a 1024-seed aggregate).
        K_VALUES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
        adj_K   = _load_v1_K_aggregated(bd, "adjoint",  K_VALUES, chunks_list)
        dir_K   = _load_v1_K_aggregated(bd, "direct",   K_VALUES, chunks_list)
        hess_K  = _load_v1_K_aggregated(bd, "hessonly", K_VALUES, chunks_list)
        if_K_v1 = _load_v1_K_aggregated(bd, "if",       K_VALUES, chunks_list)
        tracin_K = _load_v1_K_aggregated(bd, "tracin",  K_VALUES, chunks_list)
    elif args.source_layout == "v2_perseed":
        # Read variant-2 per-seed dirs from paired_per_seed_compare/-style layout.
        # bd should point at paired_per_seed_compare. n_seeds=128 per run, REDO'd.
        adj_K  = _load_K_sweep(bd, "variant2_perseed_bottom*",
                               r"variant2_perseed_bottom(\d+)/")
        dir_K  = _load_K_sweep(bd, "variant2_perseed_direct_bottom*",
                               r"variant2_perseed_direct_bottom(\d+)/")
        hess_K = _load_K_sweep(bd, "variant2_perseed_hessonly_bottom*",
                               r"variant2_perseed_hessonly_bottom(\d+)/")
        if_K_v2 = _load_K_sweep(bd, "variant2_perseed_if_bottom*",
                                r"variant2_perseed_if_bottom(\d+)/")
        tracin_K = _load_K_sweep(bd, "variant2_perseed_tracin_bottom*",
                                 r"variant2_perseed_tracin_bottom(\d+)/")
    elif args.source_layout == "v1_avg":
        # Read variant-1 population-mean-shared dirs (single picks list per K,
        # used across all 128 intervention seeds). REDO'd attribution.
        adj_K  = _load_K_sweep(bd, "variant1_avg_bottom*",
                               r"variant1_avg_bottom(\d+)/")
        dir_K  = _load_K_sweep(bd, "variant1_avg_direct_bottom*",
                               r"variant1_avg_direct_bottom(\d+)/")
        hess_K = _load_K_sweep(bd, "variant1_avg_hessonly_bottom*",
                               r"variant1_avg_hessonly_bottom(\d+)/")
        if_K_v1 = _load_K_sweep(bd, "variant1_avg_if_bottom*",
                                r"variant1_avg_if_bottom(\d+)/")
        tracin_K = _load_K_sweep(bd, "variant1_avg_tracin_bottom*",
                                 r"variant1_avg_tracin_bottom(\d+)/")
    else:
        adj_K = _load_K_sweep(bd, f"training_curve_bottom*{k_sfx}",
                              rf"training_curve_bottom(\d+){k_sfx_re}/")
        if not k_sfx:
            # Drop the K=31 / K=32 runs captured by the glob (K=31 is merged from the clean rerun,
            # training_curve_bottom31_clean, below)
            adj_K = [(K, m, s) for (K, m, s) in adj_K if K != 31 and K != 32]
            K31_path = bd / "training_curve_bottom31_clean/training_curves"
            K31_files = list(K31_path.glob("*/f_curve.json"))
            if K31_files:
                r = _final_delta(K31_files[0])
                if r:
                    adj_K.append((31, *r))
            adj_K = sorted(adj_K)

        dir_K  = _load_K_sweep(bd, f"training_curve_direct_bottom*{k_sfx}",
                               rf"training_curve_direct_bottom(\d+){k_sfx_re}/")
        hess_K = _load_K_sweep(bd, f"training_curve_hessonly_bottom*{k_sfx}",
                               rf"training_curve_hessonly_bottom(\d+){k_sfx_re}/")
    # IF K-sweep: source depends on layout
    if args.source_layout == "v2_perseed":
        if_K = if_K_v2
    elif args.source_layout == "v1_avg":
        if_K = if_K_v1
    else:
        # Default layout: IF K-sweep was run at 512 seeds (sibling of the IF
        # α-sweep, which only exists in the normalized-naming layout).
        if_K = _load_K_sweep(bd, "training_curve_if_bottom*_512s",
                             r"training_curve_if_bottom(\d+)_512s/")

    # Continuous α-sweep
    tracin_a = []
    if args.source_layout == "v2_perseed" and chunks_list:
        # Aggregate per-seed Δf across multiple chunks for each α.
        alpha_tags = [f"{int(round(a * 100)):03d}" for a in
                      [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                       0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00,
                       1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40, 1.45, 1.50]]
        adj_a    = _load_v2_alpha_aggregated(bd, "adjoint",  alpha_tags, chunks_list)
        dir_a    = _load_v2_alpha_aggregated(bd, "direct",   alpha_tags, chunks_list)
        hess_a   = _load_v2_alpha_aggregated(bd, "hessonly", alpha_tags, chunks_list)
        if_a     = _load_v2_alpha_aggregated(bd, "if",       alpha_tags, chunks_list)
        tracin_a = _load_v2_alpha_aggregated(bd, "tracin",   alpha_tags, chunks_list)
    elif args.source_layout == "v1_avg" and chunks_list:
        # Aggregate per-seed Δf across all 8 chunks of V1 for each α.
        alpha_tags = [f"{int(round(a * 100)):03d}" for a in
                      [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                       0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00,
                       1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40, 1.45, 1.50]]
        adj_a    = _load_v1_alpha_aggregated(bd, "adjoint",  alpha_tags, chunks_list)
        dir_a    = _load_v1_alpha_aggregated(bd, "direct",   alpha_tags, chunks_list)
        hess_a   = _load_v1_alpha_aggregated(bd, "hessonly", alpha_tags, chunks_list)
        if_a     = _load_v1_alpha_aggregated(bd, "if",       alpha_tags, chunks_list)
        tracin_a = _load_v1_alpha_aggregated(bd, "tracin",   alpha_tags, chunks_list)
    elif args.source_layout == "v2_perseed":
        # alpha/v2_perseed_{method}_alphaN{NNN}/
        adj_a  = [(a / 100.0, m, s) for (a, m, s) in _load_alpha_sweep(
            bd, "alpha/v2_perseed_adjoint_alphaN*",
            r"v2_perseed_adjoint_alphaN(\d+)/")]
        dir_a  = [(a / 100.0, m, s) for (a, m, s) in _load_alpha_sweep(
            bd, "alpha/v2_perseed_direct_alphaN*",
            r"v2_perseed_direct_alphaN(\d+)/")]
        hess_a = [(a / 100.0, m, s) for (a, m, s) in _load_alpha_sweep(
            bd, "alpha/v2_perseed_hessonly_alphaN*",
            r"v2_perseed_hessonly_alphaN(\d+)/")]
        if_a   = [(a / 100.0, m, s) for (a, m, s) in _load_alpha_sweep(
            bd, "alpha/v2_perseed_if_alphaN*",
            r"v2_perseed_if_alphaN(\d+)/")]
        tracin_a = [(a / 100.0, m, s) for (a, m, s) in _load_alpha_sweep(
            bd, "alpha/v2_perseed_tracin_alphaN*",
            r"v2_perseed_tracin_alphaN(\d+)/")]
    elif args.source_layout == "v1_avg":
        # alpha/v1_avg_{method}_alphaN{NNN}/
        adj_a  = [(a / 100.0, m, s) for (a, m, s) in _load_alpha_sweep(
            bd, "alpha/v1_avg_adjoint_alphaN*",
            r"v1_avg_adjoint_alphaN(\d+)/")]
        dir_a  = [(a / 100.0, m, s) for (a, m, s) in _load_alpha_sweep(
            bd, "alpha/v1_avg_direct_alphaN*",
            r"v1_avg_direct_alphaN(\d+)/")]
        hess_a = [(a / 100.0, m, s) for (a, m, s) in _load_alpha_sweep(
            bd, "alpha/v1_avg_hessonly_alphaN*",
            r"v1_avg_hessonly_alphaN(\d+)/")]
        if_a   = [(a / 100.0, m, s) for (a, m, s) in _load_alpha_sweep(
            bd, "alpha/v1_avg_if_alphaN*",
            r"v1_avg_if_alphaN(\d+)/")]
        tracin_a = [(a / 100.0, m, s) for (a, m, s) in _load_alpha_sweep(
            bd, "alpha/v1_avg_tracin_alphaN*",
            r"v1_avg_tracin_alphaN(\d+)/")]
    elif args.alpha_naming_normalized:
        # New naming: training_curve_intervention_{prefix}alphaN{XXX}{sfx_or_512s}.
        # Default sfx="" → load _512s dirs (matches the original 512-seed
        # alphaN runs). With --seed_suffix _1024s → load _1024s dirs.
        a_sfx = sfx if sfx else "_512s"
        a_sfx_re = re.escape(a_sfx)
        adj_a  = [(a / 100.0, m, s) for (a, m, s) in _load_alpha_sweep(
            bd, f"training_curve_intervention_alphaN*{a_sfx}",
            rf"training_curve_intervention_alphaN(\d+){a_sfx_re}/")]
        dir_a  = [(a / 100.0, m, s) for (a, m, s) in _load_alpha_sweep(
            bd, f"training_curve_intervention_direct_alphaN*{a_sfx}",
            rf"training_curve_intervention_direct_alphaN(\d+){a_sfx_re}/")]
        hess_a = [(a / 100.0, m, s) for (a, m, s) in _load_alpha_sweep(
            bd, f"training_curve_intervention_hessonly_alphaN*{a_sfx}",
            rf"training_curve_intervention_hessonly_alphaN(\d+){a_sfx_re}/")]
        if_a   = [(a / 100.0, m, s) for (a, m, s) in _load_alpha_sweep(
            bd, f"training_curve_intervention_if_alphaN*{a_sfx}",
            rf"training_curve_intervention_if_alphaN(\d+){a_sfx_re}/")]
    else:
        adj_a  = _load_alpha_sweep(bd, f"training_curve_intervention_alpha*{sfx}",
                                   rf"training_curve_intervention_alpha(\d+){sfx_re}/")
        dir_a  = _load_alpha_sweep(bd, f"training_curve_intervention_direct_alpha*{sfx}",
                                   rf"training_curve_intervention_direct_alpha(\d+){sfx_re}/")
        hess_a = _load_alpha_sweep(bd, f"training_curve_intervention_hessonly_alpha*{sfx}",
                                   rf"training_curve_intervention_hessonly_alpha(\d+){sfx_re}/")
        if_a   = []   # IF α-sweep only exists in the normalized-naming layout
    if args.alpha_filter:
        keep = {round(float(s), 4) for s in args.alpha_filter.split(",") if s.strip()}
        adj_a    = [(a, m, s) for (a, m, s) in adj_a    if round(a, 4) in keep]
        dir_a    = [(a, m, s) for (a, m, s) in dir_a    if round(a, 4) in keep]
        hess_a   = [(a, m, s) for (a, m, s) in hess_a   if round(a, 4) in keep]
        if_a     = [(a, m, s) for (a, m, s) in if_a     if round(a, 4) in keep]
        tracin_a = [(a, m, s) for (a, m, s) in tracin_a if round(a, 4) in keep]
    if args.no_if:
        if_a, if_K = [], []
    elif args.no_if_alpha:
        if_a = []

    rand_m, rand_se = _load_random(bd)

    # Reparametrize the intervention as scale_i = 1 + α · I_i/⟨|I|⟩ (normalized
    # influences) instead of the raw scale_i = 1 + α_raw · I_i. The plotted x is
    # α = α_raw · ⟨|I|⟩, dimensionless and method-comparable: α=0.66 means the
    # average state's scale shifts by ~0.66 in magnitude.
    norm = {"adjoint": 1.0, "direct": 1.0, "hessonly": 1.0}
    if (args.normalize_alpha and not args.alpha_naming_normalized
            and args.source_layout not in ("v2_perseed", "v1_avg")):
        picks_path = args.picks_for_norm or (bd / "picks.json")
        items = json.load(open(picks_path))["items"]
        for k, label in [("mean_influence", "adjoint"),
                         ("mean_direct_influence", "direct"),
                         ("mean_hessonly_influence", "hessonly")]:
            v = np.array([it[k] for it in items])
            norm[label] = float(np.abs(v).mean())
        print(f"α-norm (mean|I|): adjoint={norm['adjoint']:.5f}, "
              f"direct={norm['direct']:.5f}, hessonly={norm['hessonly']:.5f}")
        adj_a  = [(a * norm["adjoint"],  m, s) for (a, m, s) in adj_a]
        dir_a  = [(a * norm["direct"],   m, s) for (a, m, s) in dir_a]
        hess_a = [(a * norm["hessonly"], m, s) for (a, m, s) in hess_a]

    print(f"K-sweep:  adj={len(adj_K)}, dir={len(dir_K)}, hess={len(hess_K)}, "
          f"IF={len(if_K)}, TracIn={len(tracin_K)}")
    print(f"α-sweep:  adj={len(adj_a)}, dir={len(dir_a)}, hess={len(hess_a)}, "
          f"IF={len(if_a)}, TracIn={len(tracin_a)}")
    print(f"random control:   Δf = {rand_m:+.4f} ± {rand_se:.4f}  (16 sets × 128 seeds)")

    # ---- Plot ----
    if args.alpha_panel_only and args.figsize == "10.31,2.91":
        # Halve the two-panel default width for a standalone α-sweep panel.
        fw, fh = 5.15, 2.91
    else:
        fw, fh = (float(x) for x in args.figsize.split(","))
    if args.alpha_panel_only:
        fig, ax_a = plt.subplots(1, 1, figsize=(fw, fh))
        ax_K = None
    else:
        fig, (ax_a, ax_K) = plt.subplots(1, 2, figsize=(fw, fh))

    if args.tex:
        lbl_adj, lbl_dir, lbl_hess, lbl_if, lbl_tracin = (
            LBL_ADJOINT_TEX, LBL_DIRECT_TEX, LBL_HESSONLY_TEX,
            LBL_IF_TEX, LBL_TRACIN_TEX)
    else:
        lbl_adj, lbl_dir, lbl_hess, lbl_if, lbl_tracin = (
            LBL_ADJOINT_PLN, LBL_DIRECT_PLN, LBL_HESSONLY_PLN,
            LBL_IF_PLN, LBL_TRACIN_PLN)

    # === Panel A: Binary K-sweep ===
    # Curves listed in legend / stacking order (front → back):
    # OnPol, OffPol, Direct, TracIn, IF. zorder by index so OnPol draws on top.
    # Skipped entirely in --alpha_panel_only mode (ax_K is None).
    if ax_K is not None:
        _K_curves = [(lbl_adj,    adj_K,    COL_ADJOINT),
                     (lbl_hess,   hess_K,   COL_HESSONLY),
                     (lbl_dir,    dir_K,    COL_DIRECT),
                     (lbl_tracin, tracin_K, COL_TRACIN),
                     (lbl_if,     if_K,     COL_IF)]
        _n_K = len(_K_curves)
        for idx, (label, rows, color) in enumerate(_K_curves):
            if rows:
                xs, means, ses = zip(*rows)
                _draw_curve(ax_K, xs, means, ses, color, label,
                            zorder=10 + (_n_K - idx))
        if args.show_random:
            # Random control: horizontal band (K=32 only — see --show_random help)
            ax_K.axhline(rand_m, color=COL_RANDOM, linewidth=1.0, linestyle="--",
                         label=f"random ({len(_load_random_paths(bd))})")
            ax_K.fill_between([adj_K[0][0] if adj_K else 0, adj_K[-1][0] if adj_K else 31],
                               [rand_m - rand_se] * 2, [rand_m + rand_se] * 2,
                               color=COL_RANDOM, alpha=0.20)
        ax_K.axhline(0, color="black", linewidth=0.5, alpha=0.3)
        ax_K.set_xlabel(r"ablation budget $K$" if args.tex else "ablation budget K", fontsize=18)
        if args.pct:
            # tick labels like "10%" instead of "10" (script already passes
            # percentage-scale numbers when --pct is on, so no extra mult here).
            # Force 5% major-tick spacing for visual consistency across panels.
            from matplotlib.ticker import FuncFormatter, MultipleLocator
            ax_K.yaxis.set_major_locator(MultipleLocator(5))
            ax_K.yaxis.set_major_formatter(
                FuncFormatter(lambda v, _: (rf"{v:g}\%" if args.tex else f"{v:g}%")))
        ax_K.set_ylabel(r"intervention effect $\Delta f$" if args.tex else "intervention effect Δf",
                        fontsize=18)
        ax_K.set_title("Binary ablation (bottom-$K$)" if args.tex else "Binary ablation (bottom-K)",
                       fontsize=20)
        ax_K.set_xscale("log")
        # Two side-by-side legends in the top-left so all 5 labels fit.
        # Layout target (top-anchored together so OnPol↔IF):
        #   OnPol      IF
        #   OffPol
        #   Direct
        #   TracIn
        K_handles, K_labels = ax_K.get_legend_handles_labels()
        _K_left_keys = ("OnPol", "OffPol", "Direct", "TracIn")
        _K_right_keys = ("IF",)
        _K_left_pairs  = [(h, l) for h, l in zip(K_handles, K_labels)
                          if any(k in l for k in _K_left_keys)]
        _K_right_pairs = [(h, l) for h, l in zip(K_handles, K_labels)
                          if any(k in l for k in _K_right_keys)]
        _K_left_leg = ax_K.legend([h for h, _ in _K_left_pairs],
                                  [l for _, l in _K_left_pairs],
                                  loc="upper left", fontsize=13, frameon=False,
                                  bbox_to_anchor=(0.0, 1.02))
        ax_K.add_artist(_K_left_leg)
        ax_K.legend([h for h, _ in _K_right_pairs],
                    [l for _, l in _K_right_pairs],
                    loc="upper left", fontsize=13, frameon=False,
                    bbox_to_anchor=(0.43, 1.02))
        ax_K.grid(True, alpha=0.2)

    # === Panel B: Continuous α-sweep ===
    # Same stacking order as Panel A.
    _a_curves = [(lbl_adj,    adj_a,    COL_ADJOINT),
                 (lbl_hess,   hess_a,   COL_HESSONLY),
                 (lbl_dir,    dir_a,    COL_DIRECT),
                 (lbl_tracin, tracin_a, COL_TRACIN),
                 (lbl_if,     if_a,     COL_IF)]
    _n_a = len(_a_curves)
    for idx, (label, rows, color) in enumerate(_a_curves):
        if rows:
            xs, means, ses = zip(*rows)
            # Filter to x ≥ 0; with --include_alpha_zero we ALSO prepend (0,0,0)
            # since at α=0 the reweighting is identity and Δf is exactly 0 by
            # construction (verified empirically max|Δf|=0 across 128 seeds).
            xs_pos = [x for x in xs if x > 0]
            means_pos = [m for x, m in zip(xs, means) if x > 0]
            ses_pos = [s/2**0.5 for x, s in zip(xs, ses) if x > 0]
            if args.include_alpha_zero:
                xs_pos = [0.0] + xs_pos
                means_pos = [0.0] + means_pos
                ses_pos = [0.0] + ses_pos
            _draw_curve(ax_a, xs_pos, means_pos, ses_pos, color, label,
                        zorder=10 + (_n_a - idx))

    # ── 2nd-pass overlay (diminishing-returns study) ───────────────────────
    # Dashed (m=multiplicative) and dotted (a=additive) per method, same
    # color as the solid 1st-pass line. The x-axis is α₂; the 1st-pass α₁
    # for each method is fixed at the per-method best from V2 1024-seed
    # single-pass and is implicit in the curve (encoded in the directory
    # name `a1<TAG>`).
    if args.show_2pass:
        _two_pass_method_to_color = {
            "adjoint":  COL_ADJOINT,
            "direct":   COL_DIRECT,
            "hessonly": COL_HESSONLY,
            "if":       COL_IF,
            "tracin":   COL_TRACIN,
        }
        _comp_to_linestyle = {"m": "--", "a": ":"}
        _comp_to_label_suffix = {"m": " (2-pass mult)", "a": " (2-pass add)"}
        _alpha_tags = [f"{int(round(a * 100)):03d}" for a in
                       [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                        0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00,
                        1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40, 1.45, 1.50]]
        _comps = [c.strip() for c in args.two_pass_compositions.split(",") if c.strip()]
        # Chunks for the 2-pass overlay (default seeds_1_128 only; can extend
        # to all 8 chunks once the 7-chunk launcher finishes).
        _2p_chunks = [c.strip() for c in args.two_pass_chunks.split(",")
                      if c.strip()]
        # Iterate in the same order as the solid curves so legend stacking
        # matches: adjoint, hessonly, direct, tracin, if.
        _2p_methods_order = ["adjoint", "hessonly", "direct", "tracin", "if"]
        for idx, m in enumerate(_2p_methods_order):
            color = _two_pass_method_to_color[m]
            for comp in _comps:
                rows = _load_2pass_alpha(bd, m, comp, _alpha_tags,
                                          chunks=_2p_chunks)
                if not rows:
                    continue
                xs, means, ses = zip(*rows)
                xs_arr = [x for x in xs if x > 0]
                means_arr = [mm for x, mm in zip(xs, means) if x > 0]
                ses_arr = [s for x, s in zip(xs, ses) if x > 0]
                if args.include_alpha_zero:
                    # α₂=0 anchor: both multiplicative (1+α₁I)(1+0·I')=(1+α₁I)
                    # and additive (1+α₁I)+(1+0·I')-1=(1+α₁I) collapse to
                    # single-pass at α₁=best_α₁(method). Load the V2 single-
                    # pass Δf at that α from the SAME chunks as the 2-pass
                    # curves so SE bands are statistically consistent.
                    _a1_norm = int(_TWO_PASS_BEST_A1_TAG[m]) / 100.0
                    _a1_tag = _TWO_PASS_BEST_A1_TAG[m]
                    _anchor_rows = _load_v2_alpha_aggregated(
                        bd, m, [_a1_tag], _2p_chunks,
                    )
                    if _anchor_rows:
                        _, _anchor_mean, _anchor_se = _anchor_rows[0]
                        xs_arr = [0.0] + xs_arr
                        means_arr = [_anchor_mean] + means_arr
                        ses_arr = [_anchor_se] + ses_arr
                xs_arr = np.array(xs_arr)
                means_arr = np.array(means_arr)
                ses_arr = np.array(ses_arr)
                ls = _comp_to_linestyle[comp]
                # No marker on overlays — keeps panel readable when stacking
                # mult + add over the solid curve.
                ax_a.plot(xs_arr, means_arr, color=color, linewidth=1.2,
                          linestyle=ls, zorder=9 + (_n_a - idx),
                          label="_nolegend_")
                ax_a.fill_between(xs_arr, means_arr - ses_arr,
                                  means_arr + ses_arr,
                                  color=color, alpha=0.10,
                                  zorder=8 + (_n_a - idx))
    if args.show_random and adj_a:
        # Random control band — span across the displayed α range (K=32 only)
        x_min = min(x for x, _, _ in adj_a if x > 0) * 0.8
        x_max = max(max(x for x, _, _ in r) for r in [adj_a, dir_a, hess_a] if r) * 1.2
        ax_a.axhline(rand_m, color=COL_RANDOM, linewidth=1.0, linestyle="--", label="random")
        ax_a.fill_between([x_min, x_max], [rand_m - rand_se] * 2, [rand_m + rand_se] * 2,
                           color=COL_RANDOM, alpha=0.20)
    ax_a.axhline(0, color="black", linewidth=0.5, alpha=0.3)
    ax_a.set_xlabel(r"intervention strength $\alpha$" if args.tex
                    else "intervention strength α", fontsize=18)
    if args.pct:
        from matplotlib.ticker import FuncFormatter, MultipleLocator
        ax_a.yaxis.set_major_locator(MultipleLocator(5))
        ax_a.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: (rf"{v:g}\%" if args.tex else f"{v:g}%")))
    ax_a.set_ylabel(r"intervention effect $\Delta f$" if args.tex else "intervention effect Δf",
                    fontsize=18)
    if args.normalize_alpha:
        ax_a.set_title(r"Continuous reweighting ($1 + \frac{\alpha}{\langle|I^i|\rangle}\, I^i$)" if args.tex
                       else "Continuous reweighting (1 + (α/⟨|I^i|⟩)·I^i)", fontsize=20)
    else:
        ax_a.set_title(r"Continuous reweighting ($1 + \alpha I$)" if args.tex
                       else "Continuous reweighting (1 + α·I)", fontsize=20)
    # Three side-by-side legends so all 5 method labels fit in the bottom-left.
    # Layout target (all bottom-anchored, so OffPol↔TracIn↔IF align at row 2):
    #   OnPol     Direct
    #   OffPol    TracIn     IF
    _a_h, _a_l = ax_a.get_legend_handles_labels()
    _a_col1_keys = ("OnPol", "OffPol")
    _a_col2_keys = ("Direct", "TracIn")
    _a_col3_keys = ("IF",)
    def _pick(h_l, keys):
        return [(h, l) for h, l in h_l if any(k in l for k in keys)]
    _a_col1_pairs = _pick(list(zip(_a_h, _a_l)), _a_col1_keys)
    _a_col2_pairs = _pick(list(zip(_a_h, _a_l)), _a_col2_keys)
    _a_col3_pairs = _pick(list(zip(_a_h, _a_l)), _a_col3_keys)
    # Spacing: col 1 at -0.02 (same as previous 2-col layout); each subsequent
    # column offset by +0.42 (matching the previous col1→col2 spacing).
    _a_col1_leg = ax_a.legend([h for h, _ in _a_col1_pairs],
                              [l for _, l in _a_col1_pairs],
                              loc="lower left", fontsize=13, frameon=False,
                              bbox_to_anchor=(0.02, -0.05))
    ax_a.add_artist(_a_col1_leg)
    _a_col2_leg = ax_a.legend([h for h, _ in _a_col2_pairs],
                              [l for _, l in _a_col2_pairs],
                              loc="lower left", fontsize=13, frameon=False,
                              bbox_to_anchor=(0.44, -0.05))
    ax_a.add_artist(_a_col2_leg)
    ax_a.legend([h for h, _ in _a_col3_pairs],
                [l for _, l in _a_col3_pairs],
                loc="lower left", fontsize=13, frameon=False,
                bbox_to_anchor=(0.76, -0.05))
    # Leave y-min auto-scaled (formerly hardcoded to -0.5).
    all_pos = [x for sweep in (adj_a, dir_a, hess_a) for (x, _, _) in sweep if x > 0]
    if all_pos:
        # Linear-symmetric margins: subtract a fixed Δ from min, add the same Δ
        # to max. Δ = 0.10 × min(α) so the left edge stays at the previous
        # min * 0.9 value. With --include_alpha_zero we anchor at 0 instead.
        _m, _M = min(all_pos), max(all_pos)
        _delta = 0.10 * _m
        if args.include_alpha_zero:
            ax_a.set_xlim(0.0, _M + _delta)
        else:
            ax_a.set_xlim(_m - _delta, _M + _delta)
    if args.mark_best_alpha and adj_a:
        # Print α* to stdout (no on-plot annotation).
        a_pos = [(x, m) for (x, m, _) in adj_a if x > 0]
        a_xs, a_ms = zip(*a_pos)
        i_star = int(np.argmax(a_ms))
        a_star, m_star = a_xs[i_star], a_ms[i_star]
        star_str = f"{a_star:.2f}" if args.normalize_alpha else f"{int(a_star)}"
        print(f"adjoint α*: α_displayed={star_str}, Δf={m_star:+.4f}")
    ax_a.grid(True, which="both", alpha=0.2)

    if args.x_max is not None:
        _x_left, _x_right = ax_a.get_xlim()
        ax_a.set_xlim(_x_left, min(_x_right, args.x_max))
    if args.y_min is not None:
        for _ax in (ax_K, ax_a):
            if _ax is None:
                continue
            _y_bot, _y_top = _ax.get_ylim()
            _ax.set_ylim(max(_y_bot, args.y_min), _y_top)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}")


def _load_random_paths(base_dir):
    return sorted(glob.glob(str(base_dir / "training_curve_random32_*/training_curves/*/f_curve.json")))


if __name__ == "__main__":
    main()
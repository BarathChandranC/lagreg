"""
combine_lagreg_ladder_beforeafter.py

n_global/n_local vs gradient steps, seed-averaged, arranged as a 2-rows x
N-columns grid: columns are training-set size N, side by side left to
right (largest N on the left, same convention as combine_loss_runs.py);
rows are "before regularization" (top) and "after regularization"
(bottom). Each cell plots both n_global and n_local as two lines, same as
combine_lagreg_ladder.py.

LAYOUT (this revision): transposed from the previous N-rows x 2-columns
grid (which stacked N values vertically, getting tall fast) to 2-rows x
N-columns instead, so N values sit side by side horizontally and the
figure stays wide/short rather than narrow/tall regardless of how many N
values are in --n-vals.

Run once with --source pop for the population-ladder comparison, once with
--source emp for the training-block one -- --source is a single selector, not
a third grid dimension, matching how combine_lagreg_ladder.py already does it.

CHANGED FROM THE PREVIOUS VERSION: both columns now come from the SAME
sweep's output. run_lagreg_nsweep_full.sh's LAMBDAS array includes 0.0
alongside 0.1 -- reg_lambda=0.0 through train_and_eval.py already IS the
unregularized run, tagged _reg0p0.json exactly like any other lambda,
written into --results-dir by the SAME script. There is no longer a
separate untagged pipeline to point at: --before-root and discover_before()
are gone, replaced by --reg-lambda-before (default 0.0), read via the same
discover() call as --reg-lambda-after against the same --results-root.

This also resolves the previous CAVEAT about whether the "before" column's
rows would even contain n_global/n_local: since both columns are now
produced by the identical train_and_eval.py -> LadderEvaluator.evaluate()
-> run_eval() code path (just called with a different --reg-lambda), the
grouped-computation question that applied to analyze_checkpoints.py's
separate, unverified output no longer applies here.

Usage (run from scripts/, no GPU needed)::

    python combine_lagreg_ladder_beforeafter.py \\
        --results-root ../results_lagreg_sweep \\
        --reg-lambda-before 0.0 --reg-lambda-after 0.1 \\
        --source pop --n-vals 512,1024,2048,4096,8192,16384,65536 --require-seeds 2
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

_HALO = [pe.withStroke(linewidth=3.0, foreground="white")]


def reg_tag(reg_lambda: float) -> str:
    return str(reg_lambda).replace(".", "p")


def build_tagged_re(source: str, tag: str) -> re.Pattern:
    return re.compile(rf"^ladder_{source}_seed(\d+)_N(\d+)_reg{re.escape(tag)}\.json$")


def expected_n_iter(N: int, target_steps: int, batch: int) -> int:
    """OPTIONAL CONVENIENCE ONLY -- reproduces run_lagreg_nsweep_full.sh's
    own arithmetic to auto-generate an --n-iter-map without typing one N at
    a time. NOT the authoritative check: n_iter is already legible directly
    in the path (test_model_script_<n_iter>_<N>_...), so matching it
    literally (see --n-iter-map) is the real mechanism and cannot go stale
    if this formula or BATCH ever changes in a future sweep script."""
    steps_per_epoch = -(-N // batch)   # ceil division, matches bash's (N+BATCH-1)/BATCH
    return target_steps // steps_per_epoch


PATH_N_ITER_RE = re.compile(r"test_model_script_(\d+)_\d+_")
PATH_SEED_DIR_RE = re.compile(r"models_\w+_continuous(?:_rescaled)?_(\d+)")
PATH_N_RE = re.compile(r"test_model_script_(\d+)_(\d+)_")


def discover_train_eval(roots, source: str, reg_lambda: float, n_vals=None,
                        path_filter=None, n_iter_map=None, seeds=None):
    """Same contract as discover(), but reading train_eval_log_reg<tag>.json.

    The ladder quantities live in BOTH places: train_and_eval.py writes
    <source>_n_global / <source>_n_local into the train_eval log at every eval
    step, and LadderEvaluator additionally writes the standalone
    ladder_<source>_seed<S>_N<M>_reg<tag>.json. A run can have the first
    without the second -- results_lagreg_200k holds 14 train_eval logs per
    lambda and no ladder files at all -- so a figure restricted to ladder
    files silently loses those seeds.

    Unlike the ladder filename, the train_eval filename carries only the
    lambda tag, so the seed and N come from the PATH
    (models_*_continuous_<seed> / test_model_script_<n_iter>_<N>_), exactly
    as combine_lagreg_composition.py reads them.
    """
    tag = reg_tag(reg_lambda)
    runs = {}
    filtered_out_n_iter = []
    for root, root_seeds in roots:
        for f in sorted(Path(root).rglob(f"train_eval_log_reg{tag}.json")):
            if path_filter is not None and path_filter not in str(f):
                continue
            m_seed = PATH_SEED_DIR_RE.search(str(f))
            m_n = PATH_N_RE.search(str(f))
            if not (m_seed and m_n):
                continue
            seed = int(m_seed.group(1))
            n_iter, N = int(m_n.group(1)), int(m_n.group(2))
            if n_vals is not None and N not in n_vals:
                continue
            if seeds is not None and seed not in seeds:
                continue
            if root_seeds is not None and seed not in root_seeds:
                continue
            if n_iter_map is not None and N in n_iter_map and n_iter != n_iter_map[N]:
                filtered_out_n_iter.append((f, n_iter, n_iter_map[N]))
                continue
            runs.setdefault(N, []).append((seed, f))
    if filtered_out_n_iter:
        print(f"filtered out {len(filtered_out_n_iter)} file(s) whose own n_iter "
              f"(read from the path) didn't match --n-iter-map:")
        for f, found, want in filtered_out_n_iter:
            print(f"    {f}  (n_iter={found}, wanted {want})")
    for N, seed_paths in runs.items():
        seen = {}
        for seed, f in seed_paths:
            seen.setdefault(seed, []).append(f)
        dupes = {sd: ps for sd, ps in seen.items() if len(ps) > 1}
        if dupes:
            lines = "\n".join(f"  seed={sd}:\n" + "\n".join(f"    {q}" for q in ps)
                              for sd, ps in dupes.items())
            raise ValueError(
                f"N={N}, reg_lambda={reg_lambda}: duplicate seed(s) across "
                f"{[str(r) for r, _ in roots]}:\n{lines}\n"
                f"Pin seeds per tree (--results-root 'A@0+1,B@2+3+4') or use "
                f"--n-iter-map.")
    return dict(sorted(runs.items()))


def parse_roots(spec):
    """'A' -> [(Path(A), None)];  'A@0+1,B@2+3' -> [(Path(A), {0,1}), ...].

    Same syntax as combine_lagreg_composition.py. Needed because the ten seeds
    do not live in one tree: results_lagreg_200k holds seeds 0-1 and
    results_lagreg_sweep holds 2-9, and a seed present in both would otherwise
    be a duplicate-seed error rather than a choice.
    """
    out = []
    for entry in str(spec).split(","):
        entry = entry.strip()
        if not entry:
            continue
        if "@" in entry:
            path, seeds = entry.split("@", 1)
            out.append((Path(path.strip()),
                        {int(x) for x in re.split(r"[+|]", seeds) if x.strip()}))
        else:
            out.append((Path(entry), None))
    if not out:
        raise SystemExit("--results-root is empty")
    return out


def discover(roots, source: str, reg_lambda: float, n_vals=None,
            path_filter=None, n_iter_map=None, seeds=None):
    """Find every ladder_{source}_seed<S>_N<M>_reg{tag}.json under
    results_root for one reg_lambda. Returns {N: [(seed, path), ...]}.
    Used for BOTH the before and after columns -- they differ only in
    which reg_lambda tag is being searched for, not in file layout.

    rglob searches the ENTIRE tree under results_root, so if more than one
    sweep generation has ever written into this results_root (different
    n_iter -- e.g. a step-count change like TARGET_STEPS 100000 -> 200000
    -- changes create_save_path()'s directory but NOT the leaf filename,
    since n_iter isn't part of ladder_{source}_seed<S>_N<M>_reg{tag}.json),
    multiple genuinely different files can collide under the same (N, seed)
    key here. This is caught explicitly below (duplicate seed -> error
    naming both paths) rather than silently appended or averaged.

    path_filter, if given, keeps only paths whose str() contains it -- a
    single fixed substring, fine when only ONE N is in play.

    n_iter_map, if given ({N: n_iter}), keeps only files whose OWN n_iter
    (read directly from the path via PATH_N_ITER_RE, not predicted) equals
    n_iter_map[N] for that file's N -- the general, formula-free fix for
    multiple N, since n_iter differs per N even within one generation.
    """
    tag = reg_tag(reg_lambda)
    tagged_re = build_tagged_re(source, tag)
    runs = {}
    skipped = []
    filtered_out_n_iter = []
    for root, root_seeds in roots:
      for f in sorted(Path(root).rglob(f"ladder_{source}_seed*_N*_reg{tag}.json")):
        if path_filter is not None and path_filter not in str(f):
            continue
        m = tagged_re.match(f.name)
        if m is None:
            skipped.append(f)
            continue
        seed, N = int(m.group(1)), int(m.group(2))
        if n_vals is not None and N not in n_vals:
            continue
        if seeds is not None and seed not in seeds:
            continue
        if root_seeds is not None and seed not in root_seeds:
            continue
        if n_iter_map is not None and N in n_iter_map:
            m_iter = PATH_N_ITER_RE.search(str(f))
            if m_iter is None:
                raise ValueError(f"{f}: --n-iter-map given but no test_model_script_<n_iter>_ "
                                 f"segment found in path -- can't verify n_iter.")
            n_iter_found = int(m_iter.group(1))
            if n_iter_found != n_iter_map[N]:
                filtered_out_n_iter.append((f, n_iter_found, n_iter_map[N]))
                continue
        runs.setdefault(N, []).append((seed, f))
    if skipped:
        print(f"skipped {len(skipped)} file(s) not matching "
              f"'ladder_{source}_seed<S>_N<M>_reg{tag}.json':")
        for p in skipped:
            print(f"    {p}")
    if filtered_out_n_iter:
        print(f"filtered out {len(filtered_out_n_iter)} file(s) whose own n_iter "
              f"(read from the path) didn't match --n-iter-map:")
        for p, found, want in filtered_out_n_iter:
            print(f"    {p}  (n_iter={found}, wanted {want})")

    for N, seed_paths in runs.items():
        seen = {}
        for seed, p in seed_paths:
            seen.setdefault(seed, []).append(p)
        dupes = {seed: paths for seed, paths in seen.items() if len(paths) > 1}
        if dupes:
            lines = "\n".join(
                f"  seed={seed}:\n" + "\n".join(f"    {p}" for p in paths)
                for seed, paths in dupes.items()
            )
            raise ValueError(
                f"N={N}, reg_lambda={reg_lambda}: duplicate seed(s) found under "
                f"{[str(r) for r, _ in roots]} -- either the same seed lives in "
                f"two trees, or more than one sweep generation has written into "
                f"one of them and rglob is picking up both:\n{lines}\n"
                f"Resolve by pinning seeds per tree "
                f"(--results-root 'A@0+1,B@2+3+4'), with --n-iter-map (read the "
                f"correct n_iter for N={N} straight off one of the "
                f"test_model_script_<n_iter>_{N}_ paths above), with "
                f"--path-filter (only works for a single N), or by removing the "
                f"stale generation's directory."
            )
    return dict(sorted(runs.items()))


def load_run(seed_paths, N: int, allow_partial=False,
             keys=("n_global", "n_local")):
    """Load every seed's ladder file for this N and return seed-mean/std of
    n_global and n_local, plus the per-step seed count.

    Strict mode (default): every seed must share the same step grid, else
    raise -- averaging mismatched grids without interpolation is wrong.

    allow_partial: for runs STILL IN PROGRESS, where each seed has written a
    different number of eval rows so far. The step grid becomes the UNION of
    whatever each seed has written, missing entries are NaN, and the mean/std
    are nan-aware -- so a step reached by only one seed is that seed's value,
    not an error. `counts` says how many seeds back each step, which the caller
    reports: the right end of a partial curve is thinner evidence than the
    left. Still refuses to interpolate: a seed contributes to a step only if it
    actually evaluated at it, which holds here because every seed of one run
    shares the same log-spaced eval_steps set.
    """
    all_rows, used = [], []
    for seed, p in seed_paths:
        with open(p) as fh:
            rows = json.load(fh)
        if not rows:
            if allow_partial:
                print(f"    skipping {p.name}: no eval rows written yet")
                continue
            raise ValueError(f"{p} is empty")
        for key in keys:
            if key not in rows[0]:
                raise KeyError(f"{p}: missing {key!r}; available keys: "
                               f"{sorted(rows[0].keys())}")
        all_rows.append(sorted(rows, key=lambda r: r["step"]))
        used.append((seed, p))
    if not all_rows:
        raise ValueError(f"N={N}: every seed file is empty")

    if not allow_partial:
        steps_ref = np.array([r["step"] for r in all_rows[0]], dtype=float)
        for (seed, p), rows in zip(used[1:], all_rows[1:]):
            s = np.array([r["step"] for r in rows], dtype=float)
            if s.shape != steps_ref.shape or not np.allclose(s, steps_ref):
                raise ValueError(
                    f"{p} has a different step grid than {used[0][1]} "
                    f"({s.shape} vs {steps_ref.shape}) -- cannot average "
                    f"mismatched seeds without interpolation. If these runs are "
                    f"still in progress, pass --allow-partial."
                )
        out = {}
        for name, key in zip(("n_global", "n_local", "loss"), keys):
            vals = np.stack([[r[key] for r in rows] for rows in all_rows], axis=0)
            out[name] = (vals.mean(axis=0), vals.std(axis=0))
        return steps_ref, out, len(all_rows), np.full(len(steps_ref), len(all_rows))

    steps_ref = np.array(sorted({r["step"] for rows in all_rows for r in rows}), dtype=float)
    index = {int(s): i for i, s in enumerate(steps_ref)}
    out = {}
    for name, key in zip(("n_global", "n_local", "loss"), keys):
        vals = np.full((len(all_rows), len(steps_ref)), np.nan)
        for j, rows in enumerate(all_rows):
            for r in rows:
                vals[j, index[int(r["step"])]] = r[key]
        with np.errstate(invalid="ignore"):
            out[name] = (np.nanmean(vals, axis=0), np.nanstd(vals, axis=0))
    cov = np.zeros(len(steps_ref), dtype=int)
    for rows in all_rows:
        for r in rows:
            cov[index[int(r["step"])]] += 1
    return steps_ref, out, len(all_rows), cov



# Categorical pair validated via the dataviz skill's validate_palette.js
# (light mode: CVD dE 21.6, normal-vision dE 32.3, both well clear of the
# floors) -- blue/red, kept as a fixed assignment (n_global always blue,
# n_local always red) rather than re-cycled per plot.
COLOR_GLOBAL = "#2a78d6"
COLOR_LOCAL = "#e34948"


def onset_step(steps, values, frac=0.15, min_drop=0.0):
    """First step at which `values` has fallen `frac` of the way from its
    early-plateau level down toward its own minimum -- the operational
    definition of "onset of minimization" used for the dotted marker lines.

    frac is a fraction of EACH CURVE'S OWN drop, so T_elb and T_global are not
    a common level crossing, and `vmin` is taken over the whole run, so a run
    extended further can lower the threshold and move the marker. Both matter
    when comparing markers across runs of different length."""
    v0 = float(np.mean(values[:2]))
    vmin = float(values.min())
    if v0 <= vmin:
        return float(steps[0])
    # A curve that never really falls has no onset to mark. Without this, a
    # flat-but-noisy n_global still crosses 15% of its own tiny range almost
    # immediately and plants a marker that means nothing -- which is why the
    # small-N panels of the reference figure carry no T_global at all.
    if (v0 - vmin) < min_drop:
        return None
    thresh = v0 - frac * (v0 - vmin)
    below = np.where(values <= thresh)[0]
    idx = int(below[0]) if len(below) else len(values) - 1
    return float(steps[idx])


# The two onset markers are NOT the two curve colours. The elbow line is black
# so it reads as a reference time rather than as "the red curve's line", and
# only the global onset carries the curve's blue -- the lag is the gap between
# them, and a black-to-blue gap is easier to see than red-to-blue.
COLOR_ELB = "black"
# Test loss is a THIRD quantity on its own axis, so it is deliberately
# achromatic and dashed: it must not read as a member of the blue/red pair.
COLOR_LOSS = "#3a3a3a"
# The LABELS are darker than the lines they name. The dotted global line keeps
# the n_global curve's blue so it is read as belonging to that curve; the text
# is a darker blue because it sits on the panel, often over the grey lag band
# or a curve, where the lighter blue loses contrast. A thin white stroke behind
# both labels does the rest.
LABEL_ELB = "#000000"
LABEL_GLOBAL = "#1433cc"


def draw_onset_lines(ax, steps, g_mean, l_mean, frac=0.15, label=True,
                     fontsize=14.0, label_y=-0.085, label_global=None,
                     label_elb=None, min_drop=0.0):
    label_global = LABEL_GLOBAL if label_global is None else label_global
    label_elb = LABEL_ELB if label_elb is None else label_elb
    x_local = onset_step(steps, l_mean, frac, min_drop)
    x_global = onset_step(steps, g_mean, frac, min_drop)
    if x_local is not None:
        ax.axvline(x_local, color=COLOR_ELB, ls=":", lw=1.8, zorder=4)
    if x_global is not None:
        ax.axvline(x_global, color=COLOR_GLOBAL, ls=":", lw=1.8, zorder=4)
    if not label:
        return None, None
    # Anchored to the line in x (data) and to the axes in y, so the labels sit
    # at one height across a shared-y grid whatever each cell's onsets are.
    # Each label sits on its OUTER side (T_elb left, T_global right) so they
    # cannot collide with each other, and flips inward when its line is close
    # enough to the panel edge that the outer side would be clipped.
    # Position is taken from the STEP RANGE, not ax.get_xlim(): this runs
    # before plot_cell sets the log scale and before main() sets the shared
    # xlim, so get_xlim() here returns a linear autoscale range whose lower
    # bound is negative -- log10 of it is nan, every comparison is False, and
    # BOTH labels flip inward and collide. The step grid is the same in every
    # cell and is what the final xlim is built from, so it is the stable
    # reference.
    lo, hi = float(np.min(steps)), float(np.max(steps))
    span = np.log10(hi) - np.log10(lo)
    def axfrac(x):
        return float((np.log10(x) - np.log10(lo)) / span) if span > 0 else 0.5
    # Both labels are centred on their own line, so each reads as that line's
    # caption. Each shifts inward only when its line is almost on a spine,
    # where centring would hang half the text outside the panel.
    e_center = x_local is not None and axfrac(x_local) > 0.06
    g_center = x_global is not None and axfrac(x_global) < 0.90
    ann_e = ann_g = None
    if x_local is not None:
        ann_e = ax.annotate(
                    r"$\mathbf{T_{elb}}$", xy=(x_local, label_y),
                    xycoords=("data", "axes fraction"),
                    xytext=(0 if e_center else 4, 0),
                    textcoords="offset points",
                    ha="center" if e_center else "left",
                    va="bottom" if label_y >= 0 else "top",
                    fontsize=fontsize, color=label_elb, zorder=6,
                    fontweight="bold", annotation_clip=False,
                    path_effects=(_HALO if label_y >= 0 else None))
    if x_global is not None:
        ann_g = ax.annotate(
                r"$\mathbf{T_{global}}$", xy=(x_global, label_y),
                xycoords=("data", "axes fraction"),
                xytext=(0 if g_center else -4, 0), textcoords="offset points",
                ha="center" if g_center else "right",
                va="bottom" if label_y >= 0 else "top",
                fontsize=fontsize, color=label_global, zorder=6,
                fontweight="bold", annotation_clip=False)
    return ann_e, ann_g


def plot_cell(ax, steps, out, n_seeds, show_std, title, n_markers=9,
              box_aspect=0.85,
              show_onset=True, onset_labels=True, onset_frac=0.15,
              label_global=None, label_elb=None,
              onset_fontsize=14.0, onset_min_drop=0.0, onset_label_y=-0.085,
              loss_ylim=None,
              loss_label=False, loss_name="test loss",
              legend_fontsize=12.0, title_fontsize=13.0, tick_fontsize=12.0,
              axis_fontsize=14.0):
    g_mean, g_std = out["n_global"]
    l_mean, l_std = out["n_local"]

    # Sparse, evenly-spaced markers regardless of how many eval points there
    # are (was: a marker at every one of ~45 points, which is what made the
    # earlier version look cluttered/dense) -- markevery takes a stride, so
    # convert the desired marker COUNT into one.
    markevery = max(1, len(steps) // n_markers)

    # Shade the region BETWEEN the two curves (the lag, n_global - n_local)
    # first, so it sits behind the std ribbons and the lines themselves.
    ax.fill_between(steps, l_mean, g_mean, color="0.55", alpha=0.18, zorder=0)

    ax.plot(steps, g_mean, color=COLOR_GLOBAL, marker="o", ms=7.5, lw=2.2,
            markevery=markevery, label=r"$n_{\mathrm{global}}$", zorder=3)
    ax.plot(steps, l_mean, color=COLOR_LOCAL, marker="s", ms=7.5, lw=2.2,
            markevery=markevery, label=r"$n_{\mathrm{local}}$", zorder=3)
    if show_std and n_seeds > 1:
        ax.fill_between(steps, g_mean - g_std, g_mean + g_std, color=COLOR_GLOBAL, alpha=0.15, zorder=2)
        ax.fill_between(steps, l_mean - l_std, l_mean + l_std, color=COLOR_LOCAL, alpha=0.15, zorder=2)
    # The loss goes on its own axis, drawn FIRST so the ladder curves sit on
    # top of it, and with a shared ylim across the grid so panels compare.
    ax_loss = None
    if "loss" in out:
        ax_loss = ax.twinx()
        ax_loss.plot(steps, out["loss"][0], color=COLOR_LOSS, ls="--", lw=1.8,
                     marker="^", ms=6.5, markevery=markevery,
                     label=loss_name, zorder=1)
        if loss_ylim is not None:
            ax_loss.set_ylim(*loss_ylim)
        ax_loss.tick_params(colors=COLOR_LOSS, labelsize=tick_fontsize,
                            width=1.3)
        ax_loss.set_zorder(ax.get_zorder() - 1)
        ax.patch.set_visible(False)
        if loss_label:
            ax_loss.set_ylabel(loss_name, fontsize=axis_fontsize,
                               color=COLOR_LOSS)

    anns = (None, None)
    if show_onset:
        anns = draw_onset_lines(ax, steps, g_mean, l_mean, frac=onset_frac,
                         label_global=label_global, label_elb=label_elb,
                         label=onset_labels, fontsize=onset_fontsize,
                         label_y=onset_label_y, min_drop=onset_min_drop)

    ax.axhline(0.0, color="0.75", lw=0.8, ls=":", zorder=0)
    ax.set_xscale("log")
    # No background grid; full box (all four spines) instead of the
    # left/bottom-only minimalist look -- matches the reference style.
    # One legend for both axes -- matplotlib gives each axes its own, so the
    # loss entry would otherwise be drawn in a second box or lost entirely.
    handles, labels = ax.get_legend_handles_labels()
    if ax_loss is not None:
        h2, l2 = ax_loss.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2
    ax.legend(handles, labels, fontsize=legend_fontsize, loc="upper right",
              frameon=False)
    ax.set_title(title, fontsize=title_fontsize)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(True)
        ax.spines[s].set_color("black")
        ax.spines[s].set_linewidth(1.6)
    ax.tick_params(colors="black", labelsize=tick_fontsize, width=1.3)
    if box_aspect:
        # box_aspect, not set_aspect: the panel BOX is forced to a fixed
        # height/width while the data scales stay free. set_aspect would try to
        # equate a log step axis with a risk axis, which has no meaning.
        ax.set_box_aspect(box_aspect)
        if ax_loss is not None:
            ax_loss.set_box_aspect(box_aspect)
    return ax_loss, anns


def parse_n_iter_map(s):
    if s is None:
        return None
    out = {}
    for pair in s.split(","):
        n_str, iter_str = pair.split(":")
        out[int(n_str)] = int(iter_str)
    return out



FILE_LAMBDA_RE = re.compile(r"_reg([0-9p]+)\.json$")


def tag_lambda(tag: str) -> float:
    """'0p01' -> 0.01. Inverse of reg_tag()."""
    return float(tag.replace("p", "."))


def discover_lambdas(roots, source, from_):
    """Every reg tag present under the roots, ascending by lambda.

    Both file families end in _reg<tag>.json -- ladder_pop_seed2_N65536_reg0p1
    and train_eval_log_reg0p1 alike -- so one regex enumerates either.
    """
    pat = ("train_eval_log_reg*.json" if from_ == "train-eval"
           else f"ladder_{source}_seed*_N*_reg*.json")
    tags = set()
    for root, _ in roots:
        for f in Path(root).rglob(pat):
            m = FILE_LAMBDA_RE.search(f.name)
            if m:
                tags.add(m.group(1))
    return sorted(tag_lambda(t) for t in tags)


def separate_onset_labels(fig, label_pairs, fontsize):
    """Drop T_global one line in any panel where it actually overlaps T_elb.

    Measured, not guessed: an earlier version compared the two onsets as a
    fraction of the axis and staggered below a fixed threshold. That fires on
    panels whose labels clear each other comfortably and misses panels where
    they do not -- whether they collide depends on the rendered width of the
    two strings, not on the gap alone. One draw pass gives the real extents.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    moved = 0
    for ann_e, ann_g in label_pairs:
        if ann_e is None or ann_g is None:
            continue
        be = ann_e.get_window_extent(renderer)
        bg = ann_g.get_window_extent(renderer)
        if be.x1 + 3.0 > bg.x0 and bg.x1 + 3.0 > be.x0:
            dx, dy = ann_g.xyann
            ann_g.xyann = (dx, dy - 1.35 * fontsize)
            moved += 1
    return moved


def _repad_xlabels(fig, args, moved, layout):
    """A dropped T_global occupies the line the x label sits on, so the label
    has to move down with it -- otherwise de-colliding the two markers just
    collides one of them with 'gradient steps' instead."""
    if not moved:
        return
    for ax in fig.axes:
        if ax.get_xlabel():
            ax.xaxis.labelpad += 1.45 * args.onset_fontsize
    layout()


def save_fig(fig, args):
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"wrote {out_path}")


def make_lambda_grid(roots, finder, keys, n_iter_map, seeds, args):
    """One panel per lambda at a SINGLE N, wrapped into --ncols columns.

    A different question from the before/after grid: there the axis of
    variation is data and the comparison is two lambdas; here N is pinned and
    lambda is swept, so the grid reads as a dose-response -- how far the global
    onset moves as the regularizer is turned up.
    """
    if args.n_vals:
        Ns = [int(x) for x in args.n_vals.split(",")]
        if len(Ns) != 1:
            raise SystemExit(f"--panels lambda pins ONE training size; got "
                             f"--n-vals {args.n_vals}. Pass a single value.")
        N = Ns[0]
    else:
        N = args.n_train

    lams = ([float(x) for x in args.lambdas.split(",")] if args.lambdas
            else discover_lambdas(roots, args.source, args.from_))
    if not lams:
        raise SystemExit(f"No _reg<tag>.json files found under "
                         f"{[str(r) for r, _ in roots]}")

    print(f"source={args.source}  N={N}  lambdas={lams}  "
          f"roots={[str(r) for r, _ in roots]}")

    entries, titles = [], []
    for lam in lams:
        runs = finder(roots, args.source, lam, {N}, path_filter=None,
                      n_iter_map=n_iter_map, seeds=seeds)
        if N not in runs:
            print(f"  lambda={lam:g}: NO DATA at N={N} -- panel left blank")
            entries.append(None)
        else:
            got = sorted(sd for sd, _ in runs[N])
            if args.require_seeds is not None and len(got) < args.require_seeds:
                raise SystemExit(f"--require-seeds {args.require_seeds} but "
                                 f"lambda={lam:g} has {len(got)} seed(s) at "
                                 f"N={N}: {got}")
            print(f"  lambda={lam:g}: {len(got)} seeds {got}")
            entries.append(load_run(runs[N], N, allow_partial=args.allow_partial,
                                    keys=keys))
        titles.append(rf"$\lambda = {lam:g}$")

    if all(e is None for e in entries):
        raise SystemExit(f"No data at N={N} for any of {lams}")

    render_panel_grid(entries, titles, args)


def make_root_grid(roots, finder, keys, n_iter_map, seeds, args):
    """One panel per results TREE, at a single N and a single lambda.

    For comparing architectures trained on the same data: each tree is a
    different model, so the trees are NOT merged and the same (N, seed) living
    in both is the point rather than a duplicate-seed collision.
    """
    if args.n_vals:
        Ns = [int(x) for x in args.n_vals.split(",")]
        if len(Ns) != 1:
            raise SystemExit(f"--panels root pins ONE training size; got "
                             f"--n-vals {args.n_vals}. Pass a single value.")
        N = Ns[0]
    else:
        N = args.n_train
    lam = args.reg_lambda_before

    labels = ([x.strip() for x in args.panel_labels.split(",")]
              if args.panel_labels else [r.name for r, _ in roots])
    if len(labels) != len(roots):
        raise SystemExit(f"--panel-labels has {len(labels)} entries for "
                         f"{len(roots)} --results-root trees")

    print(f"source={args.source}  N={N}  lambda={lam:g}  "
          f"roots={[str(r) for r, _ in roots]}")

    entries, titles = [], []
    for (root, root_seeds), label in zip(roots, labels):
        runs = finder([(root, root_seeds)], args.source, lam, {N},
                      path_filter=None, n_iter_map=n_iter_map, seeds=seeds)
        if N not in runs:
            print(f"  {label}: NO DATA at N={N} -- panel left blank")
            entries.append(None)
        else:
            got = sorted(sd for sd, _ in runs[N])
            if args.require_seeds is not None and len(got) < args.require_seeds:
                raise SystemExit(f"--require-seeds {args.require_seeds} but "
                                 f"{label} has {len(got)} seed(s) at N={N}: "
                                 f"{got}")
            print(f"  {label}: {len(got)} seeds {got}")
            entries.append(load_run(runs[N], N, allow_partial=args.allow_partial,
                                    keys=keys))
        titles.append(label)

    if all(e is None for e in entries):
        raise SystemExit(f"No data at N={N}, lambda={lam:g} in any tree")
    render_panel_grid(entries, titles, args)


def render_panel_grid(entries, titles, args):
    """Lay out and save a grid of one panel per entry.

    Shared by --panels lambda and --panels root: the two differ only in
    what each panel IS, never in how the grid is drawn, so the axes
    limits, the shared loss range, the de-collision pass and the x-label
    repadding all live here once.
    """
    xmin = min(e[0].min() for e in entries if e)
    xmax = max(e[0].max() for e in entries if e)
    ymin, ymax = np.inf, -np.inf
    lmin, lmax = np.inf, -np.inf
    for e in entries:
        if e is None:
            continue
        steps, out, n_seeds, cov = e
        for key in ("n_global", "n_local"):
            mean, std = out[key]
            lo, hi = np.nanmin(mean), np.nanmax(mean)
            if args.show_std and n_seeds > 1:
                lo = min(lo, np.nanmin(mean - std))
                hi = max(hi, np.nanmax(mean + std))
            ymin, ymax = min(ymin, lo), max(ymax, hi)
        if "loss" in out:
            lmin = min(lmin, float(np.nanmin(out["loss"][0])))
            lmax = max(lmax, float(np.nanmax(out["loss"][0])))
    pad = 0.05 * (ymax - ymin)
    ylim = (ymin - pad if args.ymin is None else args.ymin,
            ymax + pad if (args.ymax is None or args.ymax < 0) else args.ymax)
    loss_ylim = None
    if np.isfinite(lmin) and lmax > lmin:
        lpad = 0.08 * (lmax - lmin)
        loss_ylim = (lmin - lpad, lmax + lpad)
    if loss_ylim is not None or args.loss_ymin is not None or args.loss_ymax is not None:
        base = loss_ylim or (0.0, 1.0)
        loss_ylim = (base[0] if args.loss_ymin is None else args.loss_ymin,
                     base[1] if args.loss_ymax is None else args.loss_ymax)

    ncols = max(1, args.ncols)
    nrows = -(-len(entries) // ncols)
    cell = 3.4
    cell_h = cell * args.box_aspect if args.box_aspect else 3.6
    fig, axes = plt.subplots(nrows, ncols, sharex=True, sharey=True,
                             figsize=(cell * ncols + 1.2, cell_h * nrows + 1.4))
    axes = np.asarray(axes).reshape(nrows, ncols)

    label_pairs = []
    for k in range(nrows * ncols):
        r, c = divmod(k, ncols)
        ax = axes[r, c]
        if k >= len(entries):
            ax.set_visible(False)
            continue
        if entries[k] is None:
            ax.text(0.5, 0.5, "no data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=11, color="0.5")
            ax.set_xscale("log")
            ax.set_title(titles[k], fontsize=args.title_fontsize)
            for sp in ("top", "right", "left", "bottom"):
                ax.spines[sp].set_visible(True)
                ax.spines[sp].set_color("black")
                ax.spines[sp].set_linewidth(1.6)
            ax.tick_params(colors="black", labelsize=args.tick_fontsize, width=1.3)
            if args.box_aspect:
                ax.set_box_aspect(args.box_aspect)
            continue
        steps, out, n_seeds, cov = entries[k]
        _, pair = plot_cell(ax, steps, out, n_seeds, args.show_std, titles[k],
                  n_markers=args.n_markers, box_aspect=args.box_aspect,
                  show_onset=args.show_onset, onset_labels=args.onset_labels,
                  onset_frac=args.onset_frac,
                  label_global=args.label_global_color,
                  label_elb=args.label_elb_color,
                  onset_fontsize=args.onset_fontsize,
                  onset_min_drop=args.onset_min_drop,
                  onset_label_y=args.onset_label_y,
                  loss_ylim=loss_ylim,
                  loss_label=(c == ncols - 1),
                  loss_name=args.test_loss_name,
                  legend_fontsize=args.legend_fontsize,
                  title_fontsize=args.title_fontsize,
                  tick_fontsize=args.tick_fontsize,
                  axis_fontsize=args.axis_fontsize)
        ax.set_ylim(*ylim)
        ax.set_xlim(xmin, xmax)
        label_pairs.append(pair)

    below = args.show_onset and args.onset_labels and args.onset_label_y < 0
    pad_x = args.xlabel_pad if args.xlabel_pad is not None else (26.0 if below else 4.0)
    # The last row can be short, so the x label goes on the LAST VISIBLE axes of
    # each column rather than on row -1, which would otherwise be an invisible
    # slot and lose both the label and the tick labels for that column.
    for c in range(ncols):
        rows_here = [r for r in range(nrows) if r * ncols + c < len(entries)]
        if not rows_here:
            continue
        ax = axes[max(rows_here), c]
        ax.set_xlabel("gradient steps", fontsize=args.axis_fontsize,
                      color="black", labelpad=pad_x)
        ax.tick_params(axis="x", labelbottom=True)

    fig.text(0.005, 0.5, "rescaled risk", fontsize=args.axis_fontsize + 1,
             color="black", rotation=90, va="center", ha="left")
    if args.suptitle:
        fig.suptitle(args.suptitle, fontsize=15, color="black")
    # Extra vertical room: with the onset labels below each panel, the default
    # pad lets a top-row label sit against the next row's title.
    fig.tight_layout(rect=(0.02, 0, 1, 0.96 if args.suptitle else 1.0),
                     h_pad=(3.2 if (nrows > 1 and below) else 1.08))
    layout = lambda: fig.tight_layout(
        rect=(0.02, 0, 1, 0.96 if args.suptitle else 1.0),
        h_pad=(3.2 if (nrows > 1 and below) else 1.08))
    moved = separate_onset_labels(fig, label_pairs, args.onset_fontsize)
    _repad_xlabels(fig, args, moved, layout)
    save_fig(fig, args)


def main(args):
    n_vals = (set(int(x) for x in args.n_vals.split(",")) if args.n_vals else None)
    roots = parse_roots(args.results_root)
    n_iter_map_before = parse_n_iter_map(args.n_iter_map_before)
    n_iter_map_after = parse_n_iter_map(args.n_iter_map_after)
    if n_iter_map_before is None and args.target_steps_before is not None:
        if not n_vals:
            raise SystemExit("--target-steps-before also needs --n-vals (to know which "
                             "N to compute n_iter for) -- or use --n-iter-map-before instead.")
        n_iter_map_before = {N: expected_n_iter(N, args.target_steps_before, args.batch)
                             for N in n_vals}
    if n_iter_map_after is None and args.target_steps_after is not None:
        if not n_vals:
            raise SystemExit("--target-steps-after also needs --n-vals (to know which "
                             "N to compute n_iter for) -- or use --n-iter-map-after instead.")
        n_iter_map_after = {N: expected_n_iter(N, args.target_steps_after, args.batch)
                            for N in n_vals}

    seeds = set(int(x) for x in args.seeds.split(",")) if args.seeds else None
    # ONE source for the whole figure, never a mix: the two files are written by
    # the same evaluator but on their own eval grids, so a cell fed by ladder
    # files for some seeds and train_eval logs for others would be averaging
    # across grids without saying so.
    if getattr(args, "from_") == "train-eval":
        finder = discover_train_eval
        keys = (f"{args.source}_n_global", f"{args.source}_n_local")
    else:
        finder = discover
        keys = ("n_global", "n_local")
    if args.test_loss:
        # The loss column lives only in the train_eval log; the standalone
        # ladder files carry n_global/n_local and nothing else.
        if args.from_ != "train-eval":
            raise SystemExit("--test-loss needs --from train-eval: the "
                             "standalone ladder_*.json files have no loss "
                             "column.")
        keys = keys + (args.test_loss_key or f"{args.source}_loss_total",)
    if args.panels == "root":
        return make_root_grid(roots, finder, keys, n_iter_map_before,
                              seeds, args)
    if args.panels == "lambda":
        # The two maps are built the same way; --panels lambda has one grid
        # of panels, so it uses the 'before' one.
        return make_lambda_grid(roots, finder, keys, n_iter_map_before,
                                seeds, args)

    runs_before = ({} if args.only == "after" else
                   finder(roots, args.source, args.reg_lambda_before, n_vals,
                          path_filter=args.path_filter_before,
                          n_iter_map=n_iter_map_before, seeds=seeds))
    runs_after = ({} if args.only == "before" else
                  finder(roots, args.source, args.reg_lambda_after, n_vals,
                         path_filter=args.path_filter_after,
                         n_iter_map=n_iter_map_after, seeds=seeds))

    if args.only == "before":
        row_specs = [("before", runs_before, args.reg_lambda_before)]
    elif args.only == "after":
        row_specs = [("after", runs_after, args.reg_lambda_after)]
    else:
        row_specs = [("before", runs_before, args.reg_lambda_before),
                     ("after", runs_after, args.reg_lambda_after)]

    all_Ns = set().union(*(set(r) for _, r, _ in row_specs))
    if not all_Ns:
        what = ("train_eval_log_reg*.json" if args.from_ == "train-eval"
                else f"ladder_{args.source}_*.json")
        lams = sorted({lam for _, _, lam in row_specs})
        raise SystemExit(
            f"No {what} found for reg_lambda in {lams} under "
            f"{[str(r) for r, _ in roots]}"
        )

    print(f"source={args.source}  results_root={[str(r) for r, _ in roots]}  "
          f"before=reg_lambda={args.reg_lambda_before}  after=reg_lambda={args.reg_lambda_after}")
    for label, runs, _lam in row_specs:
        print(f"  {label}: found N = {sorted(runs)}")
        for N, seed_paths in runs.items():
            print(f"    N={N:>6}  {len(seed_paths)} seed file(s): "
                  f"{[(s, p.name) for s, p in seed_paths]}")

    if args.require_seeds is not None:
        for label, runs, _lam in row_specs:
            short = {N: len(sp) for N, sp in runs.items() if len(sp) < args.require_seeds}
            if short:
                raise SystemExit(
                    f"--require-seeds {args.require_seeds} but {label} "
                    f"(reg_lambda={args.reg_lambda_before if label == 'before' else args.reg_lambda_after}) "
                    f"is short seeds for: {short}."
                )

    if n_vals is not None:
        missing_either = n_vals - all_Ns
        if missing_either:
            print(f"WARNING: requested N with NO data in EITHER column: "
                  f"{sorted(missing_either)} -- absent from the grid entirely.")
        for label, runs, _lam in row_specs:
            missing = (n_vals & all_Ns) - set(runs)
            if missing:
                lam = args.reg_lambda_before if label == "before" else args.reg_lambda_after
                print(f"WARNING: N present in the other column but missing from "
                      f"'{label}' (reg_lambda={lam}, under {[str(r) for r, _ in roots]}): "
                      f"{sorted(missing)} -- that cell left blank.")

    # LAYOUT: 2 ROWS (before, after) x len(Ns) COLUMNS (N values, largest on
    # the left) -- transposed from the previous len(Ns)-rows x 2-columns
    # grid, so N values sit side by side horizontally instead of stacking
    # vertically (was: len(Ns) rows x 2 cols, tall; now: 2 rows x len(Ns)
    # cols, wide). Everything below is the same computation, just addressed
    # as axes[row_for_label, col_for_N] instead of axes[row_for_N, col_for_label].
    Ns = sorted(all_Ns, reverse=True)  # largest N on the left
    nrows = len(row_specs)
    cell = 3.4
    cell_h = cell * args.box_aspect if args.box_aspect else 3.6
    fig, axes = plt.subplots(nrows, len(Ns), sharex=True, sharey=True,
                             figsize=(cell * len(Ns) + 1.2,
                                      cell_h * nrows + 1.4))
    axes = np.asarray(axes).reshape(nrows, len(Ns))

    xmin, xmax = np.inf, -np.inf
    ymin, ymax = np.inf, -np.inf
    loaded = {}  # (N, 'before'|'after') -> (steps, out, n_seeds) or None
    lmin, lmax = np.inf, -np.inf
    for N in Ns:
        for label, runs, _lam in row_specs:
            if N not in runs:
                loaded[(N, label)] = None
                continue
            steps, out, n_seeds, cov = load_run(runs[N], N,
                                               allow_partial=args.allow_partial,
                                               keys=keys)
            loaded[(N, label)] = (steps, out, n_seeds, cov)
            if args.allow_partial and cov.min() < cov.max():
                full = steps[cov == cov.max()]
                print(f"    N={N} {label}: PARTIAL -- {cov.max()} seed(s) up to "
                      f"step {int(full.max())}, then down to {cov.min()} by "
                      f"step {int(steps.max())}")
            xmin, xmax = min(xmin, steps.min()), max(xmax, steps.max())
            for key in ("n_global", "n_local"):
                mean, std = out[key]
                lo, hi = np.nanmin(mean), np.nanmax(mean)
                if args.show_std and n_seeds > 1:
                    lo = min(lo, np.nanmin(mean - std))
                    hi = max(hi, np.nanmax(mean + std))
                ymin, ymax = min(ymin, lo), max(ymax, hi)
            if "loss" in out:
                lmean = out["loss"][0]
                lmin = min(lmin, float(np.nanmin(lmean)))
                lmax = max(lmax, float(np.nanmax(lmean)))

    pad = 0.05 * (ymax - ymin)
    ylim = (ymin - pad, ymax + pad)
    ylim = (ylim[0] if args.ymin is None else args.ymin,
            ylim[1] if (args.ymax is None or args.ymax < 0) else args.ymax)
    # One loss range for the whole grid, so the right-hand axis is comparable
    # panel to panel rather than each panel autoscaling to its own curve.
    loss_ylim = None
    if np.isfinite(lmin) and np.isfinite(lmax) and lmax > lmin:
        lpad = 0.08 * (lmax - lmin)
        loss_ylim = (lmin - lpad, lmax + lpad)
    if loss_ylim is not None or args.loss_ymin is not None or args.loss_ymax is not None:
        base = loss_ylim or (0.0, 1.0)
        loss_ylim = (base[0] if args.loss_ymin is None else args.loss_ymin,
                     base[1] if args.loss_ymax is None else args.loss_ymax)

    label_pairs = []
    for col, N in enumerate(Ns):
        for row, (label, _runs, lam) in enumerate(row_specs):
            ax = axes[row, col]
            entry = loaded[(N, label)]
            row_title = ("w/o regularization" if lam == 0.0
                        else rf"with regularization ($\lambda={lam:g}$)")
            title = f"N={N:g}" if row == 0 else ""
            if entry is None:
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes, fontsize=11, color="0.5")
                ax.set_xscale("log")
                ax.set_ylim(*ylim)
                if row == 0:
                    ax.set_title(title, fontsize=args.title_fontsize)
                for s in ("top", "right", "left", "bottom"):
                    ax.spines[s].set_visible(True)
                    ax.spines[s].set_color("black")
                    ax.spines[s].set_linewidth(1.6)
                ax.tick_params(colors="black", labelsize=args.tick_fontsize, width=1.3)
                if args.box_aspect:
                    ax.set_box_aspect(args.box_aspect)
            else:
                steps, out, n_seeds, cov = entry
                _, pair = plot_cell(ax, steps, out, n_seeds, args.show_std, title,
                         n_markers=args.n_markers, show_onset=args.show_onset,
                         onset_labels=args.onset_labels,
                         onset_frac=args.onset_frac,
                         label_global=args.label_global_color,
                         label_elb=args.label_elb_color,
                         box_aspect=args.box_aspect,
                         onset_fontsize=args.onset_fontsize,
                         onset_min_drop=args.onset_min_drop,
                         onset_label_y=args.onset_label_y,
                         loss_ylim=loss_ylim,
                         loss_label=(col == len(Ns) - 1),
                         loss_name=args.test_loss_name,
                         legend_fontsize=args.legend_fontsize,
                         title_fontsize=args.title_fontsize,
                         tick_fontsize=args.tick_fontsize,
                         axis_fontsize=args.axis_fontsize)
                label_pairs.append(pair)
                ax.set_ylim(*ylim)
            # A one-row figure is one lambda, so the per-row label would just
            # stack against the shared "rescaled risk" title on the same edge.
            if col == 0 and (nrows > 1 or args.row_label):
                ax.set_ylabel(args.row_label or row_title,
                             fontsize=args.row_fontsize, color="black",
                             rotation=90, ha="center", va="center", labelpad=14)

    for ax in axes.flat:
        ax.set_xlim(xmin, xmax)
    for col in range(len(Ns)):
        # With the onset labels BELOW the axis they occupy the band the axis
        # title would otherwise sit in, so the title is pushed clear of them.
        below = (args.show_onset and args.onset_labels
                 and args.onset_label_y < 0)
        axes[-1, col].set_xlabel("gradient steps", fontsize=args.axis_fontsize,
                                 color="black",
                                 labelpad=args.xlabel_pad if args.xlabel_pad
                                 is not None else (26.0 if below else 4.0))

    # Shared y-axis title, distinct from the per-column "N=..." facet
    # labels (top row titles) and the per-row before/after ylabels.
    fig.text(0.005, 0.5, "rescaled risk", fontsize=args.axis_fontsize + 1,
             color="black", rotation=90, va="center", ha="left")

    # No heading by default: the reference figure carries none, and the row
    # labels plus the column titles already say what every panel is.
    if args.suptitle:
        fig.suptitle(args.suptitle, fontsize=15, color="black")
    layout = lambda: fig.tight_layout(
        rect=(0.02, 0, 1, 0.96 if args.suptitle else 1.0))
    layout()
    moved = separate_onset_labels(fig, label_pairs, args.onset_fontsize)
    _repad_xlabels(fig, args, moved, layout)
    save_fig(fig, args)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--results-root", type=str, required=True,
                   help="One tree, or several comma-separated, each optionally "
                        "pinned to the seeds to take from it with '@' and '+': "
                        "'../results_lagreg_200k@0+1,../results_lagreg_sweep@2+3+4'. "
                        "BOTH rows are read from the same trees, distinguished "
                        "only by --reg-lambda-before/-after.")
    p.add_argument("--reg-lambda-before", type=float, default=0.0,
                   help="The 'before' row's reg_lambda, e.g. 0.0 (unregularized). "
                        "Must be one of the LAMBDAS values the sweep actually ran.")
    p.add_argument("--reg-lambda-after", type=float, default=None,
                   help="The 'after' row's reg_lambda, e.g. 0.1. Required "
                        "unless --only before, which never draws that row.")
    p.add_argument("--path-filter-before", type=str, default=None,
                   help="Keep only 'before' paths containing this substring -- "
                        "only disambiguates a single N; for multiple N use "
                        "--n-iter-map-before instead.")
    p.add_argument("--path-filter-after", type=str, default=None,
                   help="Same as --path-filter-before, for the 'after' row.")
    p.add_argument("--n-iter-map-before", type=str, default=None,
                   help="'N:n_iter,N:n_iter,...' pinning the exact n_iter to accept "
                        "per N for the 'before' row, read straight off the paths "
                        "printed when a duplicate-seed error fires (e.g. "
                        "'512:200000,1024:100000,...'). The authoritative, formula-"
                        "free disambiguator when results_root has multiple sweep "
                        "generations.")
    p.add_argument("--n-iter-map-after", type=str, default=None,
                   help="Same as --n-iter-map-before, for the 'after' row.")
    p.add_argument("--target-steps-before", type=int, default=None,
                   help="OPTIONAL CONVENIENCE: auto-generates --n-iter-map-before "
                        "via run_lagreg_nsweep_full.sh's own arithmetic instead of "
                        "typing the map by hand. Needs --n-vals too. Prefer "
                        "--n-iter-map-before directly if unsure this formula still "
                        "matches the sweep script that produced your data.")
    p.add_argument("--target-steps-after", type=int, default=None,
                   help="Same as --target-steps-before, for the 'after' row.")
    p.add_argument("--batch", type=int, default=512,
                   help="BATCH from the sweep script (default 512) -- only used "
                        "with --target-steps-before/-after.")
    p.add_argument("--source", type=str, default="pop", choices=["emp", "pop"])
    p.add_argument("--from", dest="from_", type=str, default="ladder",
                   choices=["ladder", "train-eval"],
                   help="Where n_global/n_local come from. 'ladder' (default): "
                        "the standalone ladder_<source>_seed<S>_N<M>_reg<tag>"
                        ".json files. 'train-eval': the <source>_n_global / "
                        "<source>_n_local columns of train_eval_log_reg<tag>"
                        ".json, with the seed and N read from the path. Use "
                        "'train-eval' when a tree has train_eval logs but no "
                        "ladder files -- the figure is otherwise silently "
                        "missing those seeds.")
    p.add_argument("--n-vals", type=str, default=None,
                   help="Comma-separated N values, e.g. 512,1024,2048,4096,8192,16384,65536. "
                        "Default: all N found in either row.")
    p.add_argument("--require-seeds", type=int, default=None)
    p.add_argument("--seeds", type=str, default=None,
                   help="Comma-separated seeds to include, e.g. 2,3,4. Default: all seeds found.")
    p.add_argument("--allow-partial", action="store_true",
                   help="Plot runs that are STILL IN PROGRESS. The step grid "
                        "becomes the union over seeds and the mean/std are "
                        "nan-aware, so a step only some seeds have reached is "
                        "averaged over those seeds; coverage is printed per "
                        "cell. Without this, mismatched seed grids raise.")
    p.add_argument("--show-std", action="store_true", default=False,
                   help="Shade mean +/- 1 SD across seeds, per curve. Off by "
                        "default: with 10 seeds the ribbons are narrow enough "
                        "to read as line thickness rather than as spread, and "
                        "they sit on top of the grey lag band.")
    p.add_argument("--no-show-std", dest="show_std", action="store_false")
    p.add_argument("--n-markers", type=int, default=9,
                   help="Roughly how many markers to draw per line, evenly spaced by "
                        "index (via markevery) regardless of how many eval points the "
                        "run actually has -- keeps dense ~45-point runs from looking "
                        "cluttered without subsampling the line itself.")
    p.add_argument("--show-onset", action="store_true", default=True,
                   help="Draw dotted vertical marker lines (red for n_local, blue "
                        "for n_global) at each curve's 'onset of minimization' -- "
                        "the first step where it has dropped --onset-frac of "
                        "the way from its early plateau toward its own minimum.")
    p.add_argument("--box-aspect", type=float, default=0.85,
                   help="Panel height / width. 1.0 = square; below 1 is wider "
                        "than tall (default 0.85). This shapes the BOX only -- "
                        "the step and risk scales stay independent.")
    p.add_argument("--no-square", dest="box_aspect", action="store_const",
                   const=None, help="Let the panels take whatever shape the "
                                    "layout gives them.")
    p.add_argument("--ymin", type=float, default=None,
                   help="Lower limit of the rescaled-risk axis. Default: the "
                        "data range with 5%% padding.")
    p.add_argument("--ymax", type=float, default=2.0,
                   help="Upper limit of the rescaled-risk axis (default 2). "
                        "Pass a negative value to fall back to the data range. "
                        "Does NOT touch the test-loss axis, which has "
                        "--loss-ymin/--loss-ymax.")
    p.add_argument("--loss-ymin", type=float, default=None)
    p.add_argument("--loss-ymax", type=float, default=None)
    p.add_argument("--xlabel-pad", type=float, default=None,
                   help="Gap in points between the x tick labels and "
                        "'gradient steps'. Default: 26 when the onset labels "
                        "sit below the axis, 4 when they are inside.")
    p.add_argument("--onset-label-y", type=float, default=-0.085,
                   help="Height of the T_elb / T_global labels in axes "
                        "fractions. Negative puts them BELOW the x axis "
                        "(default), alongside the tick labels; a positive "
                        "value puts them back inside the panel, where they "
                        "get a white stroke behind them.")
    p.add_argument("--row-label", type=str, default=None,
                   help="Override the per-row left label. With --only, the "
                        "label is dropped unless you pass this.")
    p.add_argument("--panels", type=str, default="n",
                   choices=["n", "lambda", "root"],
                   help="'n' (default): the before/after rows x N columns "
                        "grid. 'lambda': one panel per regularization strength "
                        "at a single N, wrapped into --ncols columns -- "
                        "--only, --reg-lambda-before and --reg-lambda-after "
                        "are then unused. 'root': one panel per --results-root "
                        "tree at a single N and --reg-lambda-before, for "
                        "comparing architectures; the trees are NOT merged, so "
                        "the same (N, seed) in both is the comparison rather "
                        "than a collision.")
    p.add_argument("--panel-labels", type=str, default=None,
                   help="Comma-separated panel titles, for --panels root "
                        "(e.g. 'DiT,U-Net'), in --results-root order. "
                        "Default: each tree's directory name.")
    p.add_argument("--lambdas", type=str, default=None,
                   help="Comma-separated lambdas, for --panels lambda. "
                        "Default: every _reg<tag>.json tag found, ascending.")
    p.add_argument("--ncols", type=int, default=3,
                   help="Columns, for --panels lambda (default 3; six lambdas "
                        "give a 2x3 grid).")
    p.add_argument("--n-train", type=int, default=65536,
                   help="The single training size for --panels lambda, when "
                        "--n-vals is not given.")
    p.add_argument("--only", type=str, default="both",
                   choices=["both", "before", "after"],
                   help="Draw both rows (default), or just one -- a single-row "
                        "figure for one lambda across N.")
    p.add_argument("--test-loss", action="store_true",
                   help="Overlay the loss on a right-hand axis, dashed and "
                        "achromatic so it does not read as a third member of "
                        "the blue/red pair. Needs --from train-eval. The range "
                        "is shared across the whole grid.")
    p.add_argument("--test-loss-key", type=str, default=None,
                   help="Which column to draw as the loss. Default: "
                        "'<source>_loss_total', i.e. pop_loss_total with "
                        "--source pop.")
    p.add_argument("--test-loss-name", type=str, default="test loss",
                   help="Legend entry and right-hand axis label for it.")
    p.add_argument("--onset-min-drop", type=float, default=0.0,
                   help="Suppress a curve's onset marker entirely when the "
                        "curve falls by less than this in absolute terms "
                        "(plateau minus its own minimum). 0 = always draw. A "
                        "flat but noisy n_global crosses 15%% of its own tiny "
                        "range almost at once and plants a meaningless marker; "
                        "0.5 or so drops T_global from the small-N panels where "
                        "the global risk never really moves.")
    p.add_argument("--label-global-color", type=str, default=LABEL_GLOBAL,
                   help="Colour of the T_global text. Deliberately NOT the "
                        "n_global curve colour: the text sits on the panel, "
                        "often over the grey lag band, where the lighter curve "
                        "blue loses contrast.")
    p.add_argument("--label-elb-color", type=str, default=LABEL_ELB,
                   help="Colour of the T_elb text.")
    p.add_argument("--onset-frac", type=float, default=0.15,
                   help="How far a curve must fall, as a fraction of its own "
                        "plateau-to-minimum drop, to count as having started "
                        "(default 0.15). Larger pushes both markers later; it "
                        "does not change their ORDER, so the sign of the lag is "
                        "insensitive to it, but the gap's width is not.")
    p.add_argument("--no-show-onset", dest="show_onset", action="store_false")
    p.add_argument("--onset-labels", action="store_true", default=True,
                   help="Label the two onset lines T_elb (black, the local "
                        "elbow) and T_global (blue). The lag is the gap.")
    p.add_argument("--no-onset-labels", dest="onset_labels", action="store_false")
    p.add_argument("--onset-fontsize", type=float, default=17.0,
                   help="Size of the T_elb / T_global labels.")
    p.add_argument("--legend-fontsize", type=float, default=12.0)
    p.add_argument("--title-fontsize", type=float, default=13.0,
                   help="The per-column 'N=...' titles.")
    p.add_argument("--tick-fontsize", type=float, default=12.0)
    p.add_argument("--axis-fontsize", type=float, default=14.0,
                   help="'gradient steps' and 'rescaled risk'.")
    p.add_argument("--row-fontsize", type=float, default=13.0,
                   help="The per-row 'w/o regularization' labels.")
    p.add_argument("--suptitle", type=str, default="",
                   help="Figure heading. Empty (the default) draws none.")
    p.add_argument("--out", type=str, default="../plots/lagreg_ladder_beforeafter.png")
    _args = p.parse_args()
    if _args.panels == "n" and _args.only != "before" \
            and _args.reg_lambda_after is None:
        p.error("--reg-lambda-after is required unless --only before")
    if _args.only != "after" and _args.reg_lambda_before is None:
        p.error("--reg-lambda-before is required unless --only after")
    main(_args)
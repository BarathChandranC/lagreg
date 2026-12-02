#!/usr/bin/env python3
"""Paper-ready composition figure, one row per SEED (or per training size).

Examples::

    # 10 seeds at N=65536, unregularized, combining two differently-laid-out trees
    python plot_composition_seeds.py \\
        --results-root '../results_lagreg_200k/reg0p0@0+1,../results_lagreg_sweep@2+3+4+5+6+7+8+9' \\
        --reg-lambda 0.0 --rows seed --n-train 65536 --output fig_seeds_reg0p0

    # original layout: rows are training-set sizes, seeds averaged
    python plot_composition_seeds.py --results-root ../results_lagreg_sweep \\
        --reg-lambda 0.1 --rows size --output fig_sizes_reg0p1

Requires numpy, scipy, matplotlib.

The four fractions are the only plotted data: local=bad generation,
valid=generalized, global=hallucinated, memorized=memorized. They are
interpolated in log10(gradient steps) with a shape-preserving (PCHIP) spline,
optionally smoothed in log-step, then renormalised.

Rendering: the three chromatic fractions pick one of six perceptually blended
hues (RGB primaries plus yellow/cyan/magenta), each with a broad plateau and a
narrow smoothstep transition; the memorized fraction separately drives a linear
OKLab fade to near-black. The proportions are unchanged -- this is a non-linear
display mapping, and the triangle legend is the same mapping so it reads exactly.

DIFFERENCES FROM plot_composition.py, and why:

  * --rows seed makes each row ONE SEED at a single --n-train, labelled
    "seed k", instead of each row being a training-set size with seeds
    averaged. Seed-averaging a composition hides exactly the thing a seed
    spread is for: whether a transition is a property of the model or of one
    lucky run.

  * --results-root takes several trees, each pinned to the seeds to take from
    it ('A@0+1,B@2+3'). Different sweeps store the same experiment in
    different layouts -- results_lagreg_200k nests an extra reg0p0/ level above
    results_transformer_... and names its leaf 8_512_lagreg/, while
    results_lagreg_sweep has no such level and names leaves
    8_512_lagreg_reg0p0/. Both still carry models_*_continuous_<seed>,
    test_model_script_<n_iter>_<N>_ and train_eval_log_reg<tag>.json, which is
    all that is read. Pinning is required when a seed exists in both, or it is
    found twice.

  * The reg_lambda is identified from the FILENAME (train_eval_log_reg0p1.json)
    rather than from a reg0p1/ path component, so both layouts work. The
    original regex '(?:^|/)(reg0p[01])/' matches only the first.

  * One lambda per figure (--reg-lambda), rather than a vanilla/regularized
    pair hardcoded to 0.0/0.1 -- or, with --rows lambda, one ROW per lambda at
    a fixed training size, which is the sweep read the other way round: the
    hallucination window's width as a function of regularization strength,
    rather than of data.

  * --n-iter-map / --target-steps drop stale sweep generations, which share a
    results root but differ in n_iter (test_model_script_<n_iter>_<N>_).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from matplotlib.ticker import FixedLocator, FixedFormatter
import matplotlib.patheffects as pe
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

# bad generation, generalized, hallucinated, memorized
FIELDS = ("local", "valid", "global", "memorized")
TRAIN_SIZES = [512, 1024, 2048, 4096, 8192, 16384, 65536]

PALETTE_HEX = ["#E64B5D", "#25A55F", "#4587F5", "#10151C"]

# Each preset fixes the four category anchors (bad / generalized /
# hallucinated / memorized) AND the six hue anchors the chromatic plateaus
# interpolate between: the three primaries plus the three 50/50 edge mixtures.
# The two must agree or the triangle legend stops describing the panel.
SOFT_HUES = ["#E64B5D", "#C5AA21", "#25A55F", "#00AFBE", "#4587F5", "#C66ED6"]
STRIP_HUES = ["#FF2A2A", "#FFF02E", "#00FF00", "#00FFFF", "#3355FF", "#EE55FF"]

STYLE_PRESETS = {
    # Matches the additive RGB strip this script used before: pure primaries,
    # pure yellow/cyan/magenta for the pairwise mixtures, and a fade to pure
    # black for memorization -- the same gamut the peak-normalised
    # local=R / valid=G / global=B strip produced, so figures made with either
    # renderer can sit side by side.
    "strip":     {"display_sharpen": 1.00,
                  "palette": ["#FF2A2A", "#00FF00", "#3355FF", "#000000"],
                  "six_hue": STRIP_HUES},
    "subtle":    {"display_sharpen": 1.25,
                  "palette": ["#E64B5D", "#25A55F", "#4587F5", "#10151C"],
                  "six_hue": SOFT_HUES},
    "paper":     {"display_sharpen": 1.85,
                  "palette": ["#E64B5D", "#25A55F", "#4587F5", "#10151C"],
                  "six_hue": SOFT_HUES},
    "projector": {"display_sharpen": 3.00,
                  "palette": ["#F04458", "#21B66B", "#3A88FF", "#080D17"],
                  "six_hue": ["#F04458", "#D4B41E", "#21B66B", "#00C2D4",
                              "#3A88FF", "#D074E8"]},
}


# ----------------------------------------------------------------- colour

def hex_to_rgb01(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=float) / 255.0


def srgb_to_linear(c):
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=float), 0.0, None)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def linear_srgb_to_oklab(c):
    c = np.asarray(c, dtype=float)
    M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                   [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
    lms_cbrt = np.cbrt(np.clip(c @ M1.T, 0.0, None))
    M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                   [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    return lms_cbrt @ M2.T


def oklab_to_linear_srgb(lab):
    lab = np.asarray(lab, dtype=float)
    M2i = np.array([[1.0, 0.3963377774, 0.2158037573],
                    [1.0, -0.1055613458, -0.0638541728],
                    [1.0, -0.0894841775, -1.2914855480]])
    lms = (lab @ M2i.T) ** 3
    M1i = np.array([[4.0767416621, -3.3077115913, 0.2309699292],
                    [-1.2684380046, 2.6097574011, -0.3413193965],
                    [-0.0041960863, -0.7034186147, 1.7076147010]])
    return lms @ M1i.T


PALETTE_SRGB = PALETTE_LINEAR = PALETTE_OKLAB = None


def set_palette(colors):
    global PALETTE_SRGB, PALETTE_LINEAR, PALETTE_OKLAB
    PALETTE_SRGB = np.array([hex_to_rgb01(h) for h in colors])
    PALETTE_LINEAR = srgb_to_linear(PALETTE_SRGB)
    PALETTE_OKLAB = linear_srgb_to_oklab(PALETTE_LINEAR)


set_palette(PALETTE_HEX)

# cyclic order in the simplex: red -> yellow -> green -> cyan -> blue -> magenta
SIX_HUE_HEX = SOFT_HUES
SIX_HUE_LAB = None


def set_six_hue(colors):
    """Install the six chromatic anchors (3 primaries + 3 edge mixtures)."""
    global SIX_HUE_HEX, SIX_HUE_LAB
    SIX_HUE_HEX = list(colors)
    SIX_HUE_LAB = linear_srgb_to_oklab(srgb_to_linear(
        np.array([hex_to_rgb01(h) for h in SIX_HUE_HEX])))


set_six_hue(SOFT_HUES)


def six_hue_color(weights, hue_transition=0.30, chroma_radius=0.40,
                  chroma_scale=1.0, lightness=1.0, mem_gamma=1.0, mem_cap=1.0):
    """Six chromatic plateaus plus an independent fade to memorized black.

    chroma_scale / lightness tone the result down without moving any hue:
    both act on the OKLab coordinates after the hue and chroma are decided,
    so a 0.7 chroma_scale desaturates every cell equally and leaves the
    triangle legend an exact description of the panel.

    hue_transition is the share of each 60-degree sector spent moving between
    neighbouring anchors; the rest is plateau. Near the balanced three-way
    point |z| -> 0 and the ANGLE is ill-conditioned, so a trajectory passing
    close to the centre sweeps rapidly through several hues. Small values turn
    that sweep into a hard stripe; values near 1 make it a gradual wash.
    """
    w = np.clip(np.asarray(weights, dtype=float), 0.0, None)
    w = w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-12)
    mem = w[..., 3]
    chromatic = 1.0 - mem
    p = w[..., :3] / np.maximum(chromatic[..., None], 1e-12)

    z = (p[..., 0] + p[..., 1] * np.exp(2j * np.pi / 3)
         + p[..., 2] * np.exp(4j * np.pi / 3))
    phase = np.mod(np.angle(z), 2 * np.pi)
    radius = np.abs(z)

    pos = phase * (3.0 / np.pi)                 # hue index 0..6; corners at 0,2,4
    index = np.floor(pos).astype(int)
    fraction = pos - index
    left = 0.5 - hue_transition / 2.0
    t = np.clip((fraction - left) / hue_transition, 0.0, 1.0)
    easing = t * t * (3.0 - 2.0 * t)
    lab = (SIX_HUE_LAB[index % 6] * (1 - easing[..., None])
           + SIX_HUE_LAB[(index + 1) % 6] * easing[..., None])

    chroma_factor = np.clip(radius / chroma_radius, 0.0, 1.0) ** 0.8
    lab[..., 1:] *= chroma_factor[..., None] * chroma_scale
    lab[..., 0] *= lightness

    # The fade to black is driven by mem**mem_gamma, not mem: with gamma > 1 a
    # small memorized fraction barely darkens the cell, so the panel keeps its
    # hue where memorization is incidental and only goes black where it
    # dominates. mem_cap < 1 stops even mem = 1 reaching pure black, which
    # keeps a hue readable in the darkest cells. The HUE is still computed from
    # the true conditional proportions above, so only lightness is reshaped.
    m = np.clip(mem, 0.0, 1.0) ** mem_gamma * mem_cap
    lab = (1.0 - m)[..., None] * lab + m[..., None] * PALETTE_OKLAB[3]
    return np.clip(linear_to_srgb(np.clip(oklab_to_linear_srgb(lab), 0, 1)), 0, 1)


def sharpen_weights(weights, exponent=1.0):
    w = np.asarray(weights, dtype=float)
    if exponent <= 1.0:
        return w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-12)
    ws = np.power(np.clip(w, 0.0, None), exponent)
    return ws / np.maximum(ws.sum(axis=-1, keepdims=True), 1e-12)


def mix_weights_to_rgb(weights, mix_space="oklab", sharpen=1.0):
    w = sharpen_weights(weights, exponent=sharpen)
    if mix_space == "rgb":
        lin = w @ PALETTE_LINEAR
    elif mix_space == "oklab":
        lin = oklab_to_linear_srgb(w @ PALETTE_OKLAB)
    else:
        raise ValueError(f"Unknown mix space: {mix_space}")
    return np.clip(linear_to_srgb(np.clip(lin, 0.0, 1.0)), 0.0, 1.0)


def render_weights(weights, args):
    if args.color_mode == "six-hue":
        return six_hue_color(weights, args.hue_transition, args.chroma_radius,
                             args.chroma_scale, args.lightness,
                             args.mem_gamma, args.mem_cap)
    return mix_weights_to_rgb(weights, mix_space=args.mix_space,
                              sharpen=args.display_sharpen)


# ------------------------------------------------------------------ data

PATH_SEED_RE = re.compile(r"models_\w+_continuous(?:_rescaled)?_(\d+)")
PATH_N_RE = re.compile(r"test_model_script_(\d+)_(\d+)_")
FILE_TAG_RE = re.compile(r"train_eval_log_(reg[0-9p]+)\.json$")


def reg_tag(reg_lambda: float) -> str:
    return "reg" + str(reg_lambda).replace(".", "p")


def tag_lambda(tag: str) -> float:
    """'reg0p01' -> 0.01. Inverse of reg_tag, for --rows lambda."""
    return float(tag[3:].replace("p", "."))


def discover_tags(roots):
    """Every reg tag present under the roots, ordered by lambda.

    Only the FILENAME is read, so a tree that encodes the lambda as a directory
    level and one that encodes it in the leaf directory both enumerate.
    """
    tags = set()
    for root, _ in roots:
        for path in Path(root).rglob("train_eval_log_reg*.json"):
            m = FILE_TAG_RE.search(path.name)
            if m:
                tags.add(m.group(1))
    return sorted(tags, key=tag_lambda)


def parse_roots(spec):
    """'A' -> [(Path(A), None)];  'A@0+1,B@2+3' -> [(Path(A), {0,1}), ...]."""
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


def expected_n_iter(N, target_steps, batch):
    return target_steps // (-(-N // batch))


def load_logs(roots, tag, n_iter_map=None):
    """Return {(N, seed): records} for one reg tag, across several roots.

    The tag is read from the FILENAME, so a tree that encodes the lambda as a
    directory level (results_lagreg_200k/reg0p0/...) and one that encodes it in
    the leaf directory (.../8_512_lagreg_reg0p0/) both work.
    """
    logs, dupes = {}, []
    for root, root_seeds in roots:
        for path in sorted(Path(root).rglob(f"train_eval_log_{tag}.json")):
            s = str(path)
            m_seed, m_n = PATH_SEED_RE.search(s), PATH_N_RE.search(s)
            if not (m_seed and m_n):
                continue
            seed, n_iter, N = int(m_seed.group(1)), int(m_n.group(1)), int(m_n.group(2))
            if root_seeds is not None and seed not in root_seeds:
                continue
            if n_iter_map and N in n_iter_map and n_iter != n_iter_map[N]:
                continue
            records = sorted(json.loads(path.read_bytes()), key=lambda r: int(r["step"]))
            if not records:
                continue
            for r in records:
                for f in ("step", "n_distinct", *FIELDS):
                    if f not in r:
                        raise KeyError(f"{path}: missing field {f!r}")
                if abs(sum(float(r[f]) for f in FIELDS) - 1) > 0.015:
                    raise ValueError(f"{path}: composition does not sum to 1 "
                                     f"at step {r['step']}")
            if (N, seed) in logs:
                dupes.append((N, seed, path))
                continue
            logs[(N, seed)] = records
    if dupes:
        lines = "\n".join(f"    N={N} seed={s}: {p}" for N, s, p in dupes)
        raise SystemExit(
            f"Duplicate (N, seed) found for {tag} across "
            f"{[str(r) for r, _ in roots]}:\n{lines}\n"
            f"Pin seeds per root (--results-root 'A@0+1,B@2+3+4') if the same "
            f"seed lives in two trees, or --target-steps/--n-iter-map if one "
            f"tree holds several sweep generations.")
    if not logs:
        raise SystemExit(f"No train_eval_log_{tag}.json found under "
                         f"{[str(r) for r, _ in roots]}")
    return logs


def auto_xmin(selected, threshold, n_gen):
    steps = []
    for recs in selected:
        st = next((float(r["step"]) for r in recs
                   if float(r["n_distinct"]) / n_gen >= threshold), None)
        if st is None:
            raise SystemExit("A run never reaches the distinct-sample cutoff; "
                             "pass --xmin explicitly or lower --distinct-threshold.")
        steps.append(st)
    return max(steps)


def mixture_array(recs, log_grid, smooth_decades):
    x = np.log10(np.asarray([r["step"] for r in recs], dtype=float))
    data = np.asarray([[r[f] for f in FIELDS] for r in recs], dtype=float)
    y = np.array([PchipInterpolator(x, data[:, k], extrapolate=False)(log_grid)
                  for k in range(4)]).T
    y = np.maximum(np.nan_to_num(y, nan=0.0), 0.0)
    if smooth_decades > 0:
        y = gaussian_filter1d(y, sigma=smooth_decades / (log_grid[1] - log_grid[0]),
                              axis=0, mode="nearest")
    return y / np.maximum(y.sum(axis=-1, keepdims=True), 1e-12)


# -------------------------------------------------------------- plotting

def triangle_mix_rgba(args, resolution=700):
    v = np.array([[-1.0, -0.62], [1.0, -0.62], [0.0, 1.11]])
    k = v.mean(axis=0)
    xx = np.linspace(-1.03, 1.03, resolution)
    yy = np.linspace(-0.65, 1.14, resolution)
    x, y = np.meshgrid(xx, yy)
    coords = np.stack([x, y], axis=-1)
    rgba = np.zeros((resolution, resolution, 4), dtype=float)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b, c = v[i], v[j], k
        inv = np.linalg.inv(np.stack([a - c, b - c], axis=1))
        uv = (coords - c) @ inv.T
        u, w = uv[..., 0], uv[..., 1]
        h = 1.0 - u - w
        inside = (u >= -1e-7) & (w >= -1e-7) & (h >= -1e-7)
        weights = np.zeros((*u.shape, 4), dtype=float)
        weights[..., i] = u
        weights[..., j] = w
        weights[..., 3] = h
        rgba[inside, :3] = render_weights(weights[inside], args)
        rgba[inside, 3] = 1.0
    return rgba, (xx[0], xx[-1], yy[0], yy[-1]), v, k


def draw_legend(ax, args, on_panel=False, fontsize=13.0):
    """on_panel: the legend is an inset sitting ON the strip, so its labels are
    drawn white with a dark stroke instead of dark navy -- the background under
    it is whatever colour that corner of the panel happens to be."""
    txt = "white" if on_panel else "#24324a"
    # The inset is physically smaller than the side column, so the corner
    # labels collide at the original size; push them outward and scale down.
    xo = 1.72 if on_panel else 1.0
    fx = [pe.withStroke(linewidth=2.0, foreground="#00000088")] if on_panel else []
    img, extent, vertices, center = triangle_mix_rgba(args)
    ax.imshow(img, extent=extent, origin="lower", interpolation="bilinear", zorder=1)
    ax.add_patch(Polygon(vertices, closed=True, fill=False,
                         lw=2.6 if on_panel else 0.9,
                         edgecolor="white" if on_panel else "#303743",
                         zorder=3, joinstyle="round"))
    for pt in vertices:
        ax.plot([center[0], pt[0]], [center[1], pt[1]],
                color="white", lw=0.7, alpha=0.48, zorder=3)
    ax.add_patch(Circle(center, 0.085,
                        facecolor=render_weights(np.array([[0, 0, 0, 1.0]]), args)[0],
                        edgecolor="white", linewidth=1.05, zorder=5))
    ax.text(0, 1.33, "Hallucinated", ha="center", va="bottom", fontsize=fontsize,
            weight="semibold", color=txt, path_effects=fx)
    ax.text(-xo, -0.80, "Bad generation", ha="left", va="top", fontsize=fontsize,
            weight="semibold", color=txt, path_effects=fx)
    ax.text(xo, -0.80, "Generalized", ha="right", va="top", fontsize=fontsize,
            weight="semibold", color=txt, path_effects=fx)
    ax.text(0, -1.12, "Memorized", ha="center", va="top", fontsize=fontsize,
            weight="semibold", color=txt, path_effects=fx)
    ax.annotate("", xy=center, xytext=(0, -1.04),
                arrowprops={"arrowstyle": "-", "lw": 2.0,
                            "color": "white" if on_panel else "#8e98a7"}, zorder=4)
    ax.set_xlim(-1.78 if on_panel else -1.23, 1.78 if on_panel else 1.23)
    ax.set_ylim(-1.26, 1.53)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_panel(ax, rgb, xlo, xhi, row_labels, ylabel, label=None, show_xlabel=True,
               spine_color="black", spine_width=2.0):
    n = len(row_labels)
    ax.imshow(rgb, interpolation="nearest", origin="lower", aspect="auto",
              extent=[xlo, xhi, -0.5, n - 0.5], rasterized=True)
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_yticks(np.arange(n), labels=row_labels)
    ax.set_ylabel(ylabel, labelpad=12)
    decades = [d for d in range(1, 8) if xlo <= d <= xhi]
    ax.xaxis.set_major_locator(FixedLocator(decades))
    ax.xaxis.set_major_formatter(FixedFormatter([rf"$10^{d}$" for d in decades]))
    ax.set_xlabel("Gradient steps" if show_xlabel else "")
    if not show_xlabel:
        ax.tick_params(axis="x", labelbottom=False)
    for j in np.arange(0.5, n - 0.5, 1):
        ax.axhline(j, color="white", lw=0.65, alpha=0.58, zorder=2)
    for d in decades:
        ax.axvline(d, color="white", lw=0.9, alpha=0.27, zorder=2)
    for side in ax.spines.values():
        side.set_color(spine_color)
        side.set_linewidth(spine_width)
        side.set_zorder(6)
    ax.tick_params(length=0, pad=7, colors="#485463", labelsize=10.5)
    if label:
        ax.set_title(label, fontsize=12, weight="semibold", loc="left", pad=9,
                     color="#26313f")


def build_rows(logs, args):
    """-> (list of (N, seed_or_None, [records]), row_labels, ylabel)."""
    if args.rows == "root":
        N = args.n_train
        groups = sorted({g for (g, n, _) in logs if n == N})
        if not groups:
            raise SystemExit(f"No runs at N={N}. Found N values: "
                             f"{sorted({n for _, n, _ in logs})}")
        rows = []
        for g in groups:
            members = [recs for (gg, n, _), recs in sorted(logs.items())
                       if gg == g and n == N]
            rows.append((N, g, members))
        if args.row_labels:
            labels = [x.strip() for x in args.row_labels.split(",")]
            if len(labels) != len(groups):
                raise SystemExit(f"--row-labels has {len(labels)} entries for "
                                 f"{len(groups)} roots with data at N={N}")
        else:
            labels = [args.root_paths[g].name for g in groups]
        return rows, labels, "Model"

    if args.rows == "lambda":
        N = args.n_train
        lams = sorted({lam for (lam, n, _) in logs if n == N})
        if not lams:
            raise SystemExit(f"No runs at N={N}. Found N values: "
                             f"{sorted({n for _, n, _ in logs})}")
        rows = []
        for lam in lams:
            members = [recs for (l, n, _), recs in sorted(logs.items())
                       if l == lam and n == N]
            rows.append((N, lam, members))
        return (rows, [rf"$\lambda = {lam:g}$" for lam in lams],
                r"Regularization $\lambda$")

    lam0 = args.reg_lambda
    if args.rows == "seed":
        N = args.n_train
        seeds = sorted(s for (l, n, s) in logs if l == lam0 and n == N)
        if not seeds:
            raise SystemExit(f"No runs at N={N}. Found N values: "
                             f"{sorted({n for n, _ in logs})}")
        if args.seeds:
            want = {int(x) for x in args.seeds.split(",")}
            missing = want - set(seeds)
            if missing:
                raise SystemExit(f"--seeds asked for {sorted(missing)}, not present "
                                 f"at N={N} (have {seeds})")
            seeds = sorted(want)
        rows = [(N, s, [logs[(lam0, N, s)]]) for s in seeds]
        return rows, [f"seed {s}" for s in seeds], "Seed"

    sizes = ([int(x) for x in args.n_vals.split(",")] if args.n_vals
             else [n for n in TRAIN_SIZES if any(k[1] == n for k in logs)])
    rows = []
    for n in sizes:
        members = [recs for (l, nn, _), recs in sorted(logs.items())
                   if l == lam0 and nn == n]
        if not members:
            raise SystemExit(f"Missing training size {n}")
        rows.append((n, None, members))
    return rows, [f"{n:,}" for n in sizes], "Training size"


def make_figure(logs, args):
    rows, row_labels, ylabel = build_rows(logs, args)
    ylabel = args.ylabel if args.ylabel is not None else ylabel
    flat = [r for _, _, members in rows for r in members]
    xmin = (auto_xmin(flat, args.distinct_threshold, args.n_gen)
            if args.xmin == "auto" else float(args.xmin))
    xmax = min(max(r["step"] for r in recs) for recs in flat)
    if xmin >= xmax or xmin < 1:
        raise SystemExit(f"Invalid x window ({xmin} .. {xmax}); pass --xmin.")
    xgrid = np.linspace(np.log10(xmin), np.log10(xmax), args.width)

    panel = []
    for _, _, members in rows:
        avg = np.mean([mixture_array(recs, xgrid, args.smooth_decades)
                       for recs in members], axis=0)
        avg /= np.maximum(avg.sum(axis=-1, keepdims=True), 1e-12)
        panel.append(render_weights(avg, args))
    arr = np.stack(panel, axis=0)

    height = args.fig_height or max(3.0, 0.52 * len(rows) + 1.3)
    # The x ticks and label need a fixed ~0.62 in, not a fixed FRACTION: at the
    # 7-row height 0.145 is already 0.72 in, but a 2-row figure is 3.0 in tall
    # and 0.145 leaves 0.44 in, which clips "Gradient steps". The max() keeps
    # every figure of 4.3 in or taller exactly as it was.
    bot = max(0.145, 0.62 / height)
    fig = plt.figure(figsize=(args.fig_width, height), facecolor="white")
    if args.legend == "side":
        gs = fig.add_gridspec(1, 2, width_ratios=[5.6, 2.0], left=0.088, right=0.974,
                              bottom=bot, top=0.86 if args.title else 0.965, wspace=0.13)
        ax = fig.add_subplot(gs[0, 0])
        draw_legend(fig.add_subplot(gs[0, 1]), args, fontsize=args.legend_fontsize)
    else:
        # Panel fills the figure; the legend, if any, is an inset over it.
        left, bottom = 0.082, bot
        top = (0.885 if args.title else 0.975)
        bottom += 0.035 if args.note else 0.0
        ax = fig.add_axes([left, bottom, 0.985 - left, top - bottom])

    lam = args.reg_lambda
    sub = None
    if args.title:
        sub = ("Without regularization" if lam == 0
               else rf"With lag regularization ($\lambda={lam:g}$)")
        if args.rows in ("seed", "lambda", "root"):
            sub += f"  \u00b7  N = {args.n_train:,}"
        if args.rows == "lambda":
            sub = f"N = {args.n_train:,}"
    draw_panel(ax, arr, xgrid[0], xgrid[-1], row_labels, ylabel, label=sub,
               spine_color=args.spine_color, spine_width=args.spine_width)

    if args.legend == "inset":
        lax = ax.inset_axes(args.legend_box, zorder=8)
        lax.patch.set_alpha(0.0)
        draw_legend(lax, args, on_panel=True, fontsize=args.legend_fontsize)

    if args.title:
        fig.text(0.082, 0.985, args.title, fontsize=15.5, color="#1a2838",
                 weight="semibold", ha="left", va="top")
    if args.note:
        n_each = {len(m) for _, _, m in rows}
        lo, hi = min(n_each), max(n_each)
        what = ("per seed" if args.rows == "seed"
                else f"averaged over {lo} seeds" if lo == hi
                else f"averaged over {lo}\u2013{hi} seeds")
        fig.text(0.082, 0.015,
                 f"Colors: sample fractions {what} \u00b7 smoothly interpolated "
                 f"in log training steps", fontsize=9.0, color="#6b7787", ha="left")
    return fig, xmin, xmax


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-root", required=True,
                   help="One tree, or several comma-separated, each optionally "
                        "pinned to the seeds to take from it with '@' and '+': "
                        "'../results_lagreg_200k/reg0p0@0+1,../results_lagreg_sweep@2+3+4'. "
                        "Layouts may differ; only models_*_continuous_<seed>, "
                        "test_model_script_<n_iter>_<N>_ and the filename are read.")
    p.add_argument("--reg-lambda", type=float, default=0.0,
                   help="Which lambda to plot -- ONE per figure.")
    p.add_argument("--rows", choices=["seed", "size", "lambda", "root"],
                   default="seed",
                   help="'seed': one row per seed at --n-train (default). "
                        "'size': one row per training-set size, seeds averaged. "
                        "'lambda': one row per regularization strength at "
                        "--n-train, seeds averaged -- --reg-lambda is then "
                        "ignored and --lambdas selects the rows. "
                        "'root': one row per --results-root tree at --n-train "
                        "and --reg-lambda, seeds averaged -- for comparing two "
                        "architectures trained on the same data. The trees are "
                        "then NOT merged, so the same (N, seed) appearing in "
                        "both is the point rather than a collision.")
    p.add_argument("--row-labels", default=None,
                   help="Comma-separated row labels, for --rows root (e.g. "
                        "'DiT,U-Net'), bottom row first. Default: the directory "
                        "name of each tree.")
    p.add_argument("--ylabel", default=None,
                   help="Override the y-axis label.")
    p.add_argument("--lambdas", default=None,
                   help="Comma-separated lambdas to show, for --rows lambda. "
                        "Default: every train_eval_log_reg*.json tag found "
                        "under the roots, in increasing lambda.")
    p.add_argument("--n-train", type=int, default=65536,
                   help="Training-set size, for --rows seed and --rows lambda.")
    p.add_argument("--seeds", default=None,
                   help="Comma-separated seeds to show, for --rows seed. "
                        "Default: every seed found at --n-train.")
    p.add_argument("--n-vals", default=None,
                   help="Comma-separated sizes, for --rows size. Default: all found.")
    p.add_argument("--target-steps", type=int, default=None,
                   help="Keep only the sweep generation whose n_iter matches "
                        "target_steps/ceil(N/batch) -- drops stale generations "
                        "sharing a results root.")
    p.add_argument("--batch", type=int, default=512, help="Only with --target-steps.")
    p.add_argument("--n-iter-map", default=None,
                   help="'N:n_iter,...' -- explicit form of --target-steps.")
    p.add_argument("--n-gen", type=float, default=1000,
                   help="Samples per eval, for the auto --xmin cutoff.")
    p.add_argument("--xmin", default="auto",
                   help="Leftmost gradient step, or 'auto' for the first "
                        "all-distinct checkpoint.")
    p.add_argument("--distinct-threshold", type=float, default=0.995)
    p.add_argument("--mem-gamma", type=float, default=2.0,
                   help="Exponent on the memorized fraction before it drives the "
                        "fade to black. 1 = linear (every increment darkens "
                        "equally); >1 suppresses the darkening where memorization "
                        "is low, so the panel keeps its hue until memorization "
                        "actually dominates. Default 2.")
    p.add_argument("--mem-cap", type=float, default=0.92,
                   help="Darkest the fade can go (1 = pure black at mem=1). "
                        "Below 1 keeps a hue visible in the darkest cells.")
    p.add_argument("--chroma-scale", type=float, default=1.0,
                   help="Multiplies OKLab chroma. <1 desaturates every cell "
                        "equally without moving a hue -- the fix for pure "
                        "primaries glaring as a smooth wash. Try 0.7.")
    p.add_argument("--lightness", type=float, default=1.0,
                   help="Multiplies OKLab lightness. <1 darkens overall; pure "
                        "green is very light in OKLab, so 0.9 tames it.")
    p.add_argument("--smooth-decades", type=float, default=0.025,
                   help="Gaussian width in log10 steps applied to the fractions "
                        "before colouring. Larger smooths abrupt transitions.")
    p.add_argument("--width", type=int, default=1900)
    p.add_argument("--title", default="",
                   help="Figure heading. Empty (the default) draws no heading and "
                        "no per-panel subtitle, so the strip fills the figure.")
    p.add_argument("--legend", choices=["inset", "side", "none"], default="inset",
                   help="'inset' (default) puts the triangle inside the panel, "
                        "over the left edge; 'side' is the old column beside it; "
                        "'none' omits it.")
    p.add_argument("--legend-box", type=float, nargs=4,
                   default=[0.018, 0.085, 0.335, 0.84],
                   metavar=("X", "Y", "W", "H"),
                   help="Inset legend position in axes fractions.")
    p.add_argument("--spine-color", default="black",
                   help="Panel border colour (default black).")
    p.add_argument("--spine-width", type=float, default=2.0,
                   help="Panel border width in points (default 2.0).")
    p.add_argument("--legend-fontsize", type=float, default=13.0,
                   help="One size for all four legend labels (default 13).")
    p.add_argument("--fig-width", type=float, default=13.8)
    p.add_argument("--fig-height", type=float, default=None)
    p.add_argument("--output", default="composition_seeds")
    p.add_argument("--formats", nargs="+", choices=["png", "pdf", "svg"],
                   default=["png", "pdf"])
    p.add_argument("--dpi", type=int, default=230)
    p.add_argument("--color-mode", choices=["six-hue", "legacy"], default="six-hue")
    p.add_argument("--hue-transition", type=float, default=0.30,
                   help="Share of each 60-degree sector spent moving between hue "
                        "anchors (rest is plateau). Small = crisp zones and hard "
                        "edges where a trajectory crosses the simplex centre; "
                        "near 1 = continuous blend. Try 0.6-0.8 if transitions "
                        "look like stripes.")
    p.add_argument("--chroma-radius", type=float, default=0.40)
    p.add_argument("--mix-space", choices=["rgb", "oklab"], default="oklab")
    p.add_argument("--style", choices=list(STYLE_PRESETS), default="strip",
                   help="'strip' (default) reproduces the additive RGB palette "
                        "this script used before -- pure red/green/blue, pure "
                        "yellow/cyan/magenta for pairwise mixtures, fading to pure "
                        "black for memorization. 'paper'/'subtle'/'projector' are "
                        "the softer, lightness-balanced anchors.")
    p.add_argument("--display-sharpen", type=float, default=None)
    p.add_argument("--note", action="store_true")
    args = p.parse_args()

    preset = STYLE_PRESETS[args.style]
    set_palette(preset["palette"])
    set_six_hue(preset["six_hue"])
    if args.display_sharpen is None:
        args.display_sharpen = preset["display_sharpen"]
    if args.display_sharpen <= 0:
        p.error("--display-sharpen must be > 0")
    if not 0 < args.hue_transition <= 1:
        p.error("--hue-transition must be in (0,1]")
    if not 0 < args.chroma_radius <= 1:
        p.error("--chroma-radius must be in (0,1]")

    plt.rcParams.update({
        "font.family": ["Noto Sans", "DejaVu Sans", "sans-serif"],
        "font.size": 11,
        "axes.edgecolor": "#a8b2bc",
        "axes.labelcolor": "#344152",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })

    roots = parse_roots(args.results_root)
    n_iter_map = None
    if args.n_iter_map:
        n_iter_map = {int(a): int(b) for a, b in
                      (kv.split(":") for kv in args.n_iter_map.split(","))}
    elif args.target_steps:
        sizes = ([int(x) for x in args.n_vals.split(",")] if args.n_vals
                 else ([args.n_train] if args.rows in ("seed", "lambda")
                       else TRAIN_SIZES))
        n_iter_map = {N: expected_n_iter(N, args.target_steps, args.batch)
                      for N in sizes}

    if args.rows == "lambda":
        lams = ([float(x) for x in args.lambdas.split(",")] if args.lambdas
                else [tag_lambda(t) for t in discover_tags(roots)])
        if not lams:
            raise SystemExit(f"No train_eval_log_reg*.json found under "
                             f"{[str(r) for r, _ in roots]}")
    else:
        lams = [args.reg_lambda]

    args.root_paths = [r for r, _ in roots]
    logs = {}
    if args.rows == "root":
        for i, entry in enumerate(roots):
            for (N, seed), recs in load_logs([entry], reg_tag(args.reg_lambda),
                                             n_iter_map).items():
                logs[(i, N, seed)] = recs
            got = sorted(s for (g, n, s) in logs if g == i and n == args.n_train)
            print(f"{entry[0].name}: N={args.n_train}:{len(got)} seeds {got}")
    else:
        for lam in lams:
            for (N, seed), recs in load_logs(roots, reg_tag(lam),
                                             n_iter_map).items():
                logs[(lam, N, seed)] = recs

    for lam in (lams if args.rows != "root" else []):
        by_n = {}
        for (l, N, seed) in sorted(logs):
            if l == lam:
                by_n.setdefault(N, []).append(seed)
        print(f"{reg_tag(lam)}: " +
              "  ".join(f"N={N}:{len(s)} seeds {s}" for N, s in sorted(by_n.items())))

    fig, xmin, xmax = make_figure(logs, args)
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    for ext in args.formats:
        target = dest.with_suffix("." + ext)
        fig.savefig(target, dpi=args.dpi, facecolor="white")
        print("Saved:", target)
    plt.close(fig)
    print(f"Axis: {xmin:.0f} to {xmax:.0f} gradient steps")


if __name__ == "__main__":
    main()
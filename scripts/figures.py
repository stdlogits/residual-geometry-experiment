"""Figures of the coordinate sectors along depth (findings §22), from ``data/summary`` alone (no model), into
``docs/figures/`` (PNG, light), with ``docs/figures/README.md``: each figure's caption.

- ``22_sectors_depth``: each sector's size, share of the R-lens readout, share of the residual's energy, current-token
  share and persistence, at every layer of Qwen3-8B, Gemma 4 12B and Olmicro-2.7B (``sectors_profile_<model>.json``).
- ``22_sector_map``: every coordinate's sector at every layer, the coordinates that are ever outside d, sorted.
- ``22_sector_overlap``: how far the core and each lens's top 11% at one layer are the same coordinates at another
  (Jaccard, every pair of layers).
- ``22_sector_costs``: Qwen3-8B's loss with the core, d, or all but the core put at their means, at every layer
  (``sectors_depth_qwen3-8b.json``).
- ``22_held_core``: Briggs's held-block tests on each layer's core, for each model with a ``sectors_held_<model>.json``
  (one position, the copy transplant, homonyms).

They are drawn in Logprob, Standard Logits' design language, as neuron-lens's figures are (its Wix Madefor faces, at static
weights, in ``scripts/fonts``). The sectors keep one colour each: r the R-lens's cyan and s the S-lens's violet (as
neuron-lens draws the two lenses), c a deep blue between them, d the ink, n a light grey (dashed where it is a line, and
always labelled). Checked with the data-viz validator on every pair: colour-blind ΔE 12.1 or more, normal vision 18.4 or
more; n's grey is under 3:1 against the panel, so it never goes without a label.

    python scripts/figures.py              # every figure and the README
    python scripts/figures.py --only map   # just the figures whose names contain these words (README left as it is)
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.font_manager
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from neuron_lens.models import plans, registry

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "data" / "summary"
OUT = ROOT / "docs" / "figures"
MODELS = [("Qwen/Qwen3-8B", "qwen3-8b", "Qwen3-8B"), ("google/gemma-4-12B", "gemma-4-12b", "Gemma 4 12B")]
OLMICRO = ("allenai/Olmicro-2.7B-base", "olmicro-2.7b-base", "Olmicro-2.7B")  # profile, basis and held only


def _oklab(color) -> np.ndarray:
    lin = np.array([c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)])
    lms = np.cbrt(np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                            [0.0883024619, 0.2817188376, 0.6299787005]]) @ lin)
    return np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                     [0.0259040371, 0.7827717662, -0.8086757660]]) @ lms


def _from_oklab(lab) -> tuple:
    lms = np.linalg.solve(np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                                    [1.9779984951, -2.4285922050, 0.4505937099],
                                    [0.0259040371, 0.7827717662, -0.8086757660]]), lab) ** 3
    lin = np.linalg.solve(np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                                    [0.2119034982, 0.6806995451, 0.1073969566],
                                    [0.0883024619, 0.2817188376, 0.6299787005]]), lms)
    return tuple(float(np.clip(12.92 * c if c <= 0.0031308 else 1.055 * max(c, 0) ** (1 / 2.4) - 0.055, 0, 1))
                 for c in lin)


def mix(a, b, share: float) -> tuple:
    """CSS ``color-mix(in oklch, a share, b)``, as Logprob mixes its tints: lightness, chroma and hue apart."""
    (la, ca, ha), (lb, cb, hb) = [(lab[0], math.hypot(lab[1], lab[2]), math.atan2(lab[2], lab[1]))
                                  for lab in (_oklab(a), _oklab(b))]
    if ca < 0.02:  # a neutral has no hue to carry: take the other's
        ha = hb
    if cb < 0.02:
        hb = ha
    dh = (hb - ha + math.pi) % (2 * math.pi) - math.pi
    t = 1 - share
    L, C, H = la + (lb - la) * t, ca + (cb - ca) * t, ha + dh * t
    return _from_oklab(np.array([L, C * math.cos(H), C * math.sin(H)]))


# Logprob (github.com/stdlogits/logprob, DESIGN.md): white paper, two washes, three inks, the depth ramp from violet to
# cyan; no lines around anything, and colour marks data, never text.
PAPER, WASH, WASH2 = "#ffffff", "#f4f5f7", "#ebedf1"
INK, INK2, INK3 = "#0e1117", "#464f61", "#636b7d"
DEEP, LATE = "#6a4fe0", "#0b87ad"
CORE = "#0e3685"  # oklch(0.36 0.14 262): between the lenses' hues, darker than both
NORMC = "#a9afbb"
SECTOR = {"c": CORE, "r": LATE, "s": DEEP, "d": INK, "n": NORMC}
GLOSS = {"c": "core: both lenses' top 11%", "r": "R-lens's top 11% only", "s": "S-lens's top 11% only",
         "d": "dark: neither", "n": "norm coordinates"}
FONTS = Path(__file__).parent / "fonts"  # Logprob's Wix Madefor faces at static weights (SIL Open Font License)
for _f in sorted(FONTS.glob("*.ttf")):
    matplotlib.font_manager.fontManager.addfont(str(_f))
TEXT = ["Wix Madefor Text", "Arial Unicode MS", "DejaVu Sans"]
DISPLAY = ["Wix Madefor Display"] + TEXT[1:]

plt.rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": WASH, "savefig.facecolor": PAPER,
    "font.family": TEXT, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": 600,
    "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.labelcolor": INK2, "axes.labelsize": 8.5,
    "text.color": INK, "axes.edgecolor": WASH, "axes.linewidth": 0, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": PAPER, "grid.linewidth": 1.0,
    "xtick.color": INK3, "ytick.color": INK3, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.pad": 4, "ytick.major.pad": 4, "axes.titlepad": 6,
    "lines.linewidth": 1.6, "lines.solid_capstyle": "round", "legend.frameon": False, "legend.fontsize": 8,
    "legend.labelcolor": INK2, "axes.axisbelow": True,
})
CAPTIONS = []


def summary(name: str):
    return json.loads((SUMMARY / name).read_text())


def profile(stem: str) -> dict:
    return summary(f"sectors_profile_{stem}.json")


def labels(prof: dict) -> np.ndarray:
    """Every coordinate's sector at every layer, ``[layers, coordinates]`` of 'c', 'r', 's', 'd', 'n'."""
    return np.array([list(s) for s in prof["sectors"]])


def tint(color, t: float) -> tuple:
    """``color`` mixed into the paper (in oklch): 0 is the paper, 1 the full colour."""
    return mix(color, PAPER, t)


def fit(fig, text: str, width: float, **font) -> str:
    """``text`` broken between words so no line is wider than ``width`` pixels in ``font``."""
    r = fig.canvas.get_renderer()
    probe = fig.text(0, 0, "", **font)
    lines, cur = [], ""
    for word in text.split(" "):
        probe.set_text(f"{cur} {word}".strip())
        if cur and probe.get_window_extent(r).width > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    probe.remove()
    return "\n".join(lines + [cur])


def header(fig, title: str, subtitle: str, top: float = 0.99) -> float:
    """Title and subtitle at the top left; returns the figure fraction just below them."""
    width = fig.get_figwidth() * fig.dpi * 0.98
    t = fig.text(0.01, top, fit(fig, title, width, fontsize=12.5, fontweight=600, family=DISPLAY), fontsize=12.5,
                 fontweight=600, family=DISPLAY, color=INK, va="top")
    r = fig.canvas.get_renderer()
    y = fig.transFigure.inverted().transform((0, t.get_window_extent(r).y0))[1] - 0.008
    s = fig.text(0.01, y, fit(fig, subtitle, width, fontsize=9), fontsize=9, color=INK2, va="top", linespacing=1.3)
    return fig.transFigure.inverted().transform((0, s.get_window_extent(r).y0))[1]


def finish(fig, name: str, title: str, source: str, caption: str) -> None:
    for ax in fig.axes:
        ax.title.set_fontfamily(DISPLAY)
    fig.text(0.01, 0.004, source, fontsize=7.5, fontweight=500, color=INK3, va="bottom")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    CAPTIONS.append((name, title, caption))
    print(f"{name}.png", flush=True)


def end_labels(ax, items: list[tuple[float, float, str]], gap_px: float = 10) -> None:
    """Direct labels at line ends, ``(x, y, text)``, nudged apart vertically; ink, not series colour."""
    fig = ax.figure
    fig.canvas.draw()
    pts = sorted((ax.transData.transform((x, y))[1], x, y, t) for x, y, t in items)
    placed = []
    for py, *_ in pts:
        placed.append(max(py, placed[-1] + gap_px) if placed else py)
    shift = (sum(p for p, *_ in pts) - sum(placed)) / len(placed)
    for (py, x, y, t), p in zip(pts, placed):
        ax.annotate(t, (x, y), xytext=(5, (p + shift - py) * 72 / fig.dpi), textcoords="offset points", va="center",
                    ha="left", fontsize=7.5, color=INK2, annotation_clip=False)


def bands(ax, model: str, nL: int, names: bool) -> None:
    """The depth bands (neuron_lens.arch.depth_bands): a paper rule where each begins, their names above the panel."""
    for role, (lo, hi) in plans.depth_bands(model).items():
        if lo:
            ax.axvline(lo - 0.5, color=PAPER, lw=2.0, zorder=1)
        if names:
            ax.text((lo + hi) / 2, 1.04, role, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=7.5, color=INK3)


def layer_axis(ax, nL: int, label: bool) -> None:
    ax.set_xlim(-0.5, nL - 0.5)
    ax.set_xticks(range(0, nL, 4))
    ax.tick_params(axis="x", labelbottom=label)
    if label:
        ax.set_xlabel("layer")


def sector_line(ax, x, y, k: str, **kw):
    kw.setdefault("lw", 1.2 if k == "n" else 1.6)
    if k == "n":
        kw.setdefault("ls", (0, (3, 2)))
    ax.plot(x, y, color=SECTOR[k], zorder=2 if k == "n" else 3, **kw)


def legend_row(fig, y: float, keys: str, extra: list | None = None, fills: bool = False) -> None:
    handles = [Patch(fc=SECTOR[k], ec="none", label=f"{k}  {GLOSS[k]}") if fills else
               Line2D([], [], color=SECTOR[k], lw=1.2 if k == "n" else 2.2, ls=(0, (3, 2)) if k == "n" else "-",
                      label=f"{k}  {GLOSS[k]}") for k in keys] + (extra or [])
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, y), ncols=len(handles), borderaxespad=0,
               columnspacing=1.6, handlelength=1.8, frameon=False)


# ------------------------------------------------------------------------------------------------- the figures


def fig_depth() -> None:
    rows = [("size", "coordinates"), ("readout", "share of the R-lens readout"),
            ("energy", "share of the residual's energy"), ("token", "current-token share"),
            ("persist", "persistence, four layers on")]
    fig = plt.figure(figsize=(14.6, 12.6), dpi=100)
    top = header(fig, "The coordinate sectors along depth: the core holds the readout through mid-depth, then gives it "
                      "up to r and d",
                 "At every layer, each of the five sectors that the R-lens's and the S-lens's top 11% of coordinates cut "
                 "(findings §22). Size: the core's coordinates, against the 11% each lens keeps (r and s each hold the rest). "
                 "Readout: the signed share of the R-lens readout (sums to one). Energy: the share of the residual's energy, "
                 "outside the sink positions. Current token: the median coordinate's held-out R² from its token's mean (no "
                 "lens). Persistence: a coordinate's median correlation with itself four layers on.")
    legend_row(fig, top - 0.012, "crsdn")
    gs = fig.add_gridspec(len(rows), 3, left=0.055, right=0.965, top=top - 0.075, bottom=0.05, hspace=0.32, wspace=0.2)
    for j, (model, stem, name) in enumerate(MODELS + [OLMICRO]):
        P = profile(stem)
        nL = len(P["layers"])
        x = np.arange(nL)
        kk = P["layers"][0]["c"]["count"] + P["layers"][0]["r"]["count"]  # each lens's 11%
        for i, (key, ylabel) in enumerate(rows):
            ax = fig.add_subplot(gs[i, j])
            ends = []
            if key == "size":
                ax.axhline(kk, color=INK3, lw=1.0, ls=(0, (3, 2)), zorder=2)
                ax.text(nL - 0.5, kk + 8, f"each lens's 11%: {kk}", ha="right", va="bottom", fontsize=7.5, color=INK2)
                c = [e["c"]["count"] for e in P["layers"]]
                n = [e["n"]["count"] for e in P["layers"]]
                sector_line(ax, x, c, "c")
                sector_line(ax, x, n, "n")
                ax.fill_between(x, c, kk, color=tint(WASH2, 1.0), lw=0, zorder=1)
                ax.text(nL * 0.62, (c[int(nL * 0.62)] + kk) / 2, "r, s", ha="center", va="center", fontsize=7.5,
                        color=INK2)
                ends = [(nL - 1, c[-1], "c"), (nL - 1, n[-1], "n")]
                ax.set_ylim(0, kk * 1.12)
            elif key in ("readout", "energy"):
                for k in "crsdn":
                    y = [e[k][key] for e in P["layers"]]
                    sector_line(ax, x, y, k)
                    ends.append((nL - 1, y[-1], k))
                ax.axhline(0, color=INK3, lw=0.8, zorder=2)
                ax.set_ylim(-0.12 if key == "readout" else -0.02, 1.0)
            elif key == "token":
                for k in "crsdn":
                    y = [e[k]["token_free"] for e in P["layers"]]
                    sector_line(ax, x, y, k)
                    ends.append((nL - 1, y[-1], k))
                ax.axhline(0, color=INK3, lw=0.8, zorder=2)
                ax.set_ylim(-0.08, 1.02)
            else:
                xs = [e["layer"] for e in P["layers"] if e["persist4_by_sector"]]
                for k in "crsd":
                    y = [e["persist4_by_sector"][k] for e in P["layers"] if e["persist4_by_sector"]]
                    sector_line(ax, xs, y, k)
                    ends.append((xs[-1], y[-1], k))
                ax.axhline(0, color=INK3, lw=0.8, zorder=2)
                ax.set_ylim(-0.05, 1.02)
            bands(ax, model, nL, names=i == 0)
            layer_axis(ax, nL, label=i == len(rows) - 1)
            if i == 0:
                ax.set_title(name, pad=16)
            if j == 0:
                ax.set_ylabel(ylabel)
            end_labels(ax, ends)
    finish(fig, "22_sectors_depth",
           "The coordinate sectors along depth: the core holds the readout through mid-depth, then gives it up to r and d",
           "findings §22; data/summary/sectors_profile_{qwen3-8b,gemma-4-12b,olmicro-2.7b-base}.json",
           depth_caption())


def depth_caption() -> str:
    q, g, o = (profile(s)["layers"] for s in ("qwen3-8b", "gemma-4-12b", OLMICRO[1]))
    rng = lambda L, k, f, a, b: f"{min(f(L[i][k]) for i in range(a, b + 1)):.2f}-{max(f(L[i][k]) for i in range(a, b + 1)):.2f}"
    ro = lambda e: e["readout"]
    return (f"Qwen3-8B's core is {q[8]['c']['count']} coordinates at L8 and shrinks to {q[-1]['c']['count']} at L35 as "
            f"the two lenses' top coordinates part; it carries {rng(q, 'c', ro, 4, 22)} of the readout at L4-L22, then r "
            f"and d take over ({rng(q, 'r', ro, 23, 35)} and {rng(q, 'd', ro, 23, 35)} at L23-L35). Gemma 4's core "
            f"carries {rng(g, 'c', ro, 1, 7)} at L1-L7, collapses at L8-L10, and returns at L11 with its norm "
            f"coordinate, which then holds most of the residual's energy ({rng(g, 'n', lambda e: e['energy'], 12, 26)} "
            f"at L12-L26); late, d holds the most readout ({rng(g, 'd', ro, 40, 46)} at L40-L46). Of c, r, s and d, the "
            f"core is the most token-bound and the most persistent through mid-depth in all three models; Gemma's L4-L10 "
            f"keep almost nothing four layers on. Olmicro-2.7B's core, {min(e['c']['count'] for e in o[4:13])}-{max(e['c']['count'] for e in o[4:13])} "
            f"coordinates at L4-L12, carries {rng(o, 'c', ro, 1, 6)} of the readout at L1-L6 and gives it up gradually, to "
            f"{o[24]['c']['readout']:.2f} at L24. It is loud, holding about twice its share of the "
            f"residual's energy ({rng(o, 'c', lambda e: e['energy'], 4, 16)} of it at L4-L16), and it has almost no norm "
            f"coordinates: its n is {min(e['n']['count'] for e in o[:-1])}-{max(e['n']['count'] for e in o[:-1])} "
            f"coordinates a layer, massive at the sinks' positions.")


def order(S: np.ndarray) -> tuple[np.ndarray, list[tuple[str, int, int]]]:
    """Coordinates ever outside d, sorted: those ever in n first, then by the lens sector they are in most (c, r, s),
    and within each by how long they stay in it, then by the mean layer where they are. Returns the order and each
    group's (sector, first row, rows)."""
    nL, d = S.shape
    ever = (S != "d").any(0)
    cnt = {k: (S == k).sum(0) for k in "crsn"}
    L = np.arange(nL)[:, None]
    groups, out, start = [], [], 0
    taken = np.zeros(d, bool)
    nmask = ever & (cnt["n"] > 0)
    dom = np.stack([cnt[k] for k in "crs"]).argmax(0)
    for k, mask in [("n", nmask)] + [(k, ever & ~nmask & (dom == i)) for i, k in enumerate("crs")]:
        idx = np.nonzero(mask & ~taken)[0]
        taken[idx] = True
        mean_layer = ((S[:, idx] == k) * L).sum(0) / np.maximum(cnt[k][idx], 1)
        idx = idx[np.lexsort((mean_layer, -cnt[k][idx]))]
        out.append(idx)
        groups.append((k, start, len(idx)))
        start += len(idx)
    return np.concatenate(out), groups


MAP_TITLE = "The core is one block of coordinates; late, the R-lens leaves it for coordinates that were dark"


def fig_map() -> None:
    fig = plt.figure(figsize=(10.4, 9.6), dpi=100)
    top = header(fig, MAP_TITLE,
                 "Every coordinate that is ever outside d, one row each, sorted: those ever among the norm coordinates "
                 "first, then by the sector they are in most (c, r or s), and within it by how many layers they stay, "
                 "longest first. Blank: d, the rest of the coordinates at that layer. Each lens keeps 11% of the "
                 "coordinates at every layer, so a row that changes colour has moved between the lenses' sets.")
    legend_row(fig, top - 0.012, "crsn", [Patch(fc=WASH, ec="none", label="blank  d: neither")], fills=True)
    gs = fig.add_gridspec(1, 2, left=0.105, right=0.985, top=top - 0.075, bottom=0.07, wspace=0.3)
    stats = []
    for j, (model, stem, name) in enumerate(MODELS):
        S = labels(profile(stem))
        nL, d = S.shape
        idx, groups = order(S)
        rgb = {k: to_rgb(c) for k, c in SECTOR.items()} | {"d": to_rgb(WASH)}
        img = np.array([[rgb[v] for v in row] for row in S[:, idx].T])
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(img, aspect="auto", interpolation="antialiased", extent=(-0.5, nL - 0.5, len(idx), 0))
        ax.grid(False)
        for k, a, m in groups:
            if a:
                ax.axhline(a, color=PAPER, lw=1.5)
            if m >= 0.03 * len(idx):
                ax.annotate(f"mostly {k}" if k != "n" else "ever n", (-0.5, a + m / 2), xytext=(-6, 0),
                            textcoords="offset points", ha="right", va="center", fontsize=7.5, color=INK2,
                            annotation_clip=False)
        for role, (lo, hi) in plans.depth_bands(model).items():
            if lo:
                ax.axvline(lo - 0.5, color=PAPER, lw=1.5)
            ax.text((lo + hi) / 2, 1.01, role, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=7.5, color=INK3)
        ax.set_xticks(range(0, nL, 4))
        ax.set_xlabel("layer")
        ax.set_yticks([])
        ax.set_title(f"{name}: {len(idx):,} of {d:,} coordinates", pad=16)
        ax.yaxis.set_label_coords(-0.2, 0.5)
        stats.append((len(idx), d, S))
    finish(fig, "22_sector_map", MAP_TITLE,
           "findings §22; data/summary/sectors_profile_{qwen3-8b,gemma-4-12b}.json (sectors)", map_caption(stats))


def map_caption(stats) -> str:
    (qe, qd, qS), (ge, gd, gS) = stats
    qc = int(((qS == "c").sum(0) >= 0.5 * qS.shape[0]).sum())
    core, late, rq = qS[16] == "c", qS[32], qS[35] == "r"
    gcore, rg = gS[20] == "c", gS[44] == "r"
    return (f"{qe:,} of Qwen3-8B's {qd:,} coordinates are outside d at some layer, and {qc} are in the core at half its "
            f"layers or more: one block that runs the depth. Late, the R-lens's top coordinates move off it: of the "
            f"{int(core.sum())} core coordinates at L16, {int((late[core] == 's').sum())} are s at L32 (still the "
            f"S-lens's, no longer the R-lens's) and {int((late[core] == 'c').sum())} still c, while "
            f"{int((qS[16][rq] == 'd').sum())} of the {int(rq.sum())} r coordinates at L35 were d at L16. Gemma 4 draws "
            f"the lenses' sets afresh at its early layers, so {ge:,} of its {gd:,} coordinates pass through them; its "
            f"core forms at L11 and goes the same way late ({int((gS[44][gcore] == 's').sum())} of the "
            f"{int(gcore.sum())} at L20 are s at L44, and {int((gS[20][rg] == 'd').sum())} of the {int(rg.sum())} r "
            f"coordinates at L44 were d at L20).")


def jaccard(S: np.ndarray, keys: str) -> np.ndarray:
    M = np.isin(S, list(keys)).astype(np.float32)
    inter = M @ M.T
    size = M.sum(1)
    return inter / np.maximum(size[:, None] + size[None, :] - inter, 1)


OVERLAP_TITLE = "Qwen3-8B's S-lens set holds through the depth while its R-lens set drifts; Gemma 4 starts its sets over at L8 and L11"


def fig_overlap() -> None:
    sets = [("c", "the core", CORE), ("cr", "R: the R-lens's top 11% (c ∪ r)", LATE),
            ("cs", "S: the S-lens's top 11% (c ∪ s)", DEEP)]
    fig = plt.figure(figsize=(10.4, 8.4), dpi=100)
    top = header(fig, OVERLAP_TITLE,
                 "How far a set at one layer (row) is the same coordinates as at another (column): Jaccard overlap, "
                 "for every pair of layers. Chance for two random 11% sets is 0.06; for two random sets the size of a "
                 "mid-depth core, 0.03-0.04.")
    gs = fig.add_gridspec(2, 3, left=0.07, right=0.985, top=top - 0.05, bottom=0.2, hspace=0.32, wspace=0.12)
    J = {}
    for i, (model, stem, name) in enumerate(MODELS):
        S = labels(profile(stem))
        nL = S.shape[0]
        for j, (keys, title, color) in enumerate(sets):
            Jm = jaccard(S, keys)
            J[(stem, keys)] = Jm
            cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
                keys, [to_hex(tint(color, t)) for t in np.linspace(0.04, 1.0, 9)])
            ax = fig.add_subplot(gs[i, j])
            im = ax.imshow(Jm, cmap=cmap, vmin=0, vmax=1, interpolation="nearest", origin="upper",
                           extent=(-0.5, nL - 0.5, nL - 0.5, -0.5))
            ax.grid(False)
            ticks = range(0, nL, 8)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            if i == 1:
                ax.set_xlabel("layer")
            if j == 0:
                ax.set_ylabel(f"{name}\nlayer")
            if i == 0:
                ax.set_title(title, fontsize=9)
            if i == 1:
                cax = ax.inset_axes([0.0, -0.33, 1.0, 0.04])
                cb = fig.colorbar(im, cax=cax, orientation="horizontal")
                cb.outline.set_visible(False)
                cb.ax.tick_params(labelsize=7, length=0)
                cb.set_ticks([0, 0.25, 0.5, 0.75, 1])
                cax.set_xlabel("Jaccard", fontsize=7.5, color=INK2, labelpad=2)
    finish(fig, "22_sector_overlap", OVERLAP_TITLE,
           "findings §22; data/summary/sectors_profile_{qwen3-8b,gemma-4-12b}.json (sectors)", overlap_caption(J))


def overlap_caption(J) -> str:
    qc, gc = J[("qwen3-8b", "c")], J[("gemma-4-12b", "c")]
    qr, qs = J[("qwen3-8b", "cr")], J[("qwen3-8b", "cs")]
    gr, gs = J[("gemma-4-12b", "cr")], J[("gemma-4-12b", "cs")]
    four = lambda M, a, b: f"{min(M[L, L + 4] for L in range(a, b)):.2f}-{max(M[L, L + 4] for L in range(a, b)):.2f}"
    return (f"Qwen3-8B's core at L8 and L20 share {qc[8, 20]:.2f} of their coordinates (Jaccard), at L8 and L32 "
            f"{qc[8, 32]:.2f}, as the core shrinks and the R-lens moves off it. Its S-lens set barely drifts (L8 against "
            f"L32: {qs[8, 32]:.2f}) and its R-lens set does ({qr[8, 32]:.2f}). In Gemma 4 nothing carries across L8 or "
            f"L11 (the core at L4 against L12: {gc[4, 12]:.2f}); the core then holds through L28 (L12 against L28: "
            f"{gc[12, 28]:.2f}), the R-lens set turns over again from L32 into a late block (L36 against L44: "
            f"{gr[36, 44]:.2f}), and the S-lens set stays loose (four layers apart from L12: {four(gs, 12, 44)}).")


def fig_costs() -> None:
    D = summary("sectors_depth_qwen3-8b.json")
    nL = 36
    x = np.arange(nL)
    fig = plt.figure(figsize=(10.4, 4.9), dpi=100)
    top = header(fig, "What removing each sector costs Qwen3-8B, layer by layer",
                 "Loss added (nats a token, clean 2.72) when a set of the residual's coordinates is put at its mean over "
                 "other documents at one layer, at every position (solid) or at position 100 alone (thin, scored there). "
                 "n is never removed.")
    legend_row(fig, top - 0.02, "", [
        Line2D([], [], color=CORE, lw=2.2, label="c removed"),
        Line2D([], [], color=INK, lw=2.2, label="d removed"),
        Line2D([], [], color=CORE, lw=2.2, ls=(0, (4, 2)), label="r, s and d removed: only c and n kept"),
        Line2D([], [], color=INK3, lw=1.0, label="at one position")])
    gs = fig.add_gridspec(1, 1, left=0.075, right=0.94, top=top - 0.13, bottom=0.14)
    ax = fig.add_subplot(gs[0, 0])
    ends = []
    for key, color, lab, ls in (("c", CORE, "c", "-"), ("d", INK, "d", "-"), ("rsd", CORE, "only c", (0, (4, 2)))):
        y = [D["abl"][f"{key}@{L}"]["dnll"] for L in x]
        yp = [D["abl"][f"{key}@{L}"]["dnll_pos"] for L in x]
        ax.plot(x, y, color=color, lw=1.6, ls=ls, zorder=3)
        ax.plot(x, yp, color=color, lw=0.9, ls=ls, alpha=0.75, zorder=2)
        ends.append((nL - 1, y[-1], lab))
    ax.axhline(0, color=INK3, lw=0.8, zorder=2)
    bands(ax, "Qwen/Qwen3-8B", nL, names=True)
    layer_axis(ax, nL, label=True)
    ax.set_ylabel("Δ loss (nats a token)")
    end_labels(ax, ends)
    c = [D["abl"][f"c@{L}"]["dnll"] for L in x]
    r = [D["abl"][f"rsd@{L}"]["dnll"] for L in x]
    cross = next(L for L in x[12:-1] if c[L] >= r[L] and c[L + 1] < r[L + 1])
    finish(fig, "22_sector_costs", "What removing each sector costs Qwen3-8B, layer by layer",
           "findings §22; data/summary/sectors_depth_qwen3-8b.json",
           f"Removing the core costs most at L8-L12 ({min(c[8:13]):.1f}-{max(c[8:13]):.1f} nats) and at most "
           f"{max(c[29:]):.2f} from L29; keeping only the core costs least at L11-L17 and {r[-1]:.2f} at L35, and the two "
           f"cross between L{cross} and L{cross + 1}. Through L11 the core removed at one position costs that position "
           f"about what removing it everywhere does: it carries each position's own prediction. Removing d costs least "
           f"mid-depth and most at the end, where removing it at one position costs as much as removing it everywhere.")


HELD_MODELS = MODELS + [OLMICRO]


def fig_held() -> None:
    have = [(m, s, n) for m, s, n in HELD_MODELS if (SUMMARY / f"sectors_held_{s}.json").exists()]
    fig = plt.figure(figsize=(4.2 + 3.6 * len(have), 10.6), dpi=100)
    title = "The core holds the current token through mid-depth, and hands it on"
    top = header(fig, title,
                 "Briggs's tests of a held token block, run on each layer's core (findings §22). Top: one position's "
                 "prediction (position 100 of 64 held-out documents), against the clean model's, with the core put at "
                 "its means there or with everything but the core and n put at theirs. Middle: a copy prompt "
                 "(\"Word: <a>. Again:\") whose word gets coordinates from another word in another sentence, and how "
                 "often the model then copies the donor's word. Bottom: \"The <word> is a\" for 12 homonyms, the word's "
                 "coordinates taken from a context of either sense; how far the next token's odds move between the two "
                 "senses' words. Random sets are as large as the core, outside n.")
    legend_row(fig, top - 0.012, "", [
        Line2D([], [], color=CORE, lw=2.2, label="the core"),
        Line2D([], [], color=INK, lw=2.2, label="every other coordinate"),
        Line2D([], [], color=INK3, lw=1.2, ls=(0, (2, 2)), label="random, as many as the core"),
        Line2D([], [], color=INK3, lw=1.0, label="the whole residual")])
    gs = fig.add_gridspec(3, len(have), left=0.11 if len(have) == 1 else 0.07, right=0.86 if len(have) == 1 else 0.93,
                          top=top - 0.075, bottom=0.06, hspace=0.3, wspace=0.28)
    for j, (model, stem, name) in enumerate(have):
        H = summary(f"sectors_held_{stem}.json")
        one, tr, hom = H["one_position"]["layers"], H["transplant"]["layers"], H["homonyms"]["layers"]
        nL = registry.text_config(model).num_hidden_layers
        rand = lambda D, L, key: float(np.mean([D[str(L)][f"{key} {i}"]["kl"] for i in (0, 1)]))
        x = sorted(int(k) for k in one)
        ax = fig.add_subplot(gs[0, j])
        lines = [([one[str(L)]["ablate core"]["kl"] for L in x], CORE, "-", 1.6, "core removed"),
                 ([one[str(L)]["keep core"]["kl"] for L in x], CORE, (0, (4, 2)), 1.6, "only core kept"),
                 ([rand(one, L, "ablate random core") for L in x], INK3, (0, (2, 2)), 1.2, "random removed"),
                 ([rand(one, L, "keep random core") for L in x], INK3, (0, (4, 2)), 1.2, "only random kept")]
        for y, color, ls, lw, _ in lines:
            ax.plot(x, y, color=color, ls=ls, lw=lw, zorder=3 if color == CORE else 2)
        ax.set_yscale("log")
        ax.set_ylim(2e-3, 12)
        ax.set_title(name, pad=16)
        if j == 0:
            ax.set_ylabel("KL from the clean prediction (nats)")
        bands(ax, model, nL, names=True)
        layer_axis(ax, nL, label=False)
        end_labels(ax, [(x[-1], y[-1], lab) for y, *_, lab in lines])
        x = sorted(int(k) for k in tr)
        ax = fig.add_subplot(gs[1, j])
        lines = [([tr[str(L)]["core"]["donor"] for L in x], CORE, "-", 1.6, "core"),
                 ([tr[str(L)]["rest of core"]["donor"] for L in x], INK, "-", 1.6, "every other"),
                 ([float(np.mean([tr[str(L)][f"random core {i}"]["donor"] for i in (0, 1)])) for L in x], INK3, (0, (2, 2)), 1.2, "random"),
                 ([tr[str(L)]["all"]["donor"] for L in x], INK3, "-", 1.0, "whole")]
        for y, color, ls, lw, _ in lines:
            ax.plot(x, y, color=color, ls=ls, lw=lw, zorder=3 if color != INK3 else 2)
        ax.set_ylim(-0.04, 1.06)
        if j == 0:
            ax.set_ylabel(f"copies the donor's word\n(share of {H['transplant']['n']} prompts)")
        bands(ax, model, nL, names=False)
        layer_axis(ax, nL, label=False)
        x = sorted(int(k) for k in hom)
        ax = fig.add_subplot(gs[2, j])
        lines = [([hom[str(L)]["core"]["mean"] for L in x], CORE, "-", 1.6, "core"),
                 ([hom[str(L)]["rest of core"]["mean"] for L in x], INK, "-", 1.6, "every other"),
                 ([hom[str(L)]["random core 0"]["mean"] for L in x], INK3, (0, (2, 2)), 1.2, "random"),
                 ([hom[str(L)]["all"]["mean"] for L in x], INK3, "-", 1.0, "whole")]
        for y, color, ls, lw, _ in lines:
            ax.plot(x, y, color=color, ls=ls, lw=lw, zorder=3 if color != INK3 else 2)
        ax.axhline(0, color=INK3, lw=0.8, zorder=1)
        if j == 0:
            ax.set_ylabel("sense carried (nats, mean of 12)")
        bands(ax, model, nL, names=False)
        layer_axis(ax, nL, label=True)
    finish(fig, "22_held_core", title,
           "findings §22; data/summary/sectors_held_" + ("{" + ",".join(s for _, s, _ in have) + "}" if len(have) > 1 else have[0][1]) + ".json",
           held_caption(have))


def held_caption(have) -> str:
    out = []
    for model, stem, name in have:
        H = summary(f"sectors_held_{stem}.json")
        one, tr, hom = H["one_position"]["layers"], H["transplant"]["layers"], H["homonyms"]["layers"]
        Ls = sorted(int(L) for L in tr)
        held = [L for L in Ls if tr[str(L)]["core"]["donor"] >= 0.95]
        gone = next(L for L in Ls if L > max(held) and tr[str(L)]["core"]["donor"] < 0.5)
        rest = max(tr[str(L)]["rest of core"]["donor"] for L in held)
        mid = max((int(L) for L in one), key=lambda L: one[str(L)]["ablate core"]["kl"])
        cross = next(int(L) for L in sorted(one, key=int) if one[L]["keep core"]["kl"] > one[L]["ablate core"]["kl"] and int(L) > 4)
        best = max((int(L) for L in hom), key=lambda L: hom[str(L)]["core"]["mean"])
        most = max((int(L) for L in hom), key=lambda L: hom[str(L)]["all"]["mean"])
        h, m = hom[str(best)], hom[str(most)]
        rnd = lambda L, k: np.mean([one[str(L)][f"{k} random core {i}"]["kl"] for i in (0, 1)])
        out.append(f"In {name} the core's coordinates carry the word into the copy: the donor's word comes out in "
                   f"{min(tr[str(L)]['core']['donor'] for L in held):.2f} or more of the prompts at L{min(held)}-L{max(held)}, "
                   + ("and never with every other coordinate patched there. " if rest == 0 else
                      f"and in at most {rest:.2f} with every other coordinate patched there. ")
                   + f"At one position the core carries what the position predicts: at L{mid}, removing it moves the "
                   f"prediction by {one[str(mid)]['ablate core']['kl']:.2f} nats of KL and keeping only it by "
                   f"{one[str(mid)]['keep core']['kl']:.2f} (random sets of its size: {rnd(mid, 'ablate'):.3f} and "
                   f"{rnd(mid, 'keep'):.2f}). From L{cross} keeping only the core costs more than removing it, and from "
                   f"L{gone} its coordinates no longer carry the word. A homonym's sense rides on both: at L{best}, the "
                   f"core's best layer, the core carries {h['core']['mean']:.1f} nats of the whole residual's "
                   f"{h['all']['mean']:.1f} and every other coordinate {h['rest of core']['mean']:.1f}; at L{most}, where the "
                   f"whole residual carries most ({m['all']['mean']:.1f}), the core carries {m['core']['mean']:.1f}.")
    return " ".join(out)


FIGS = {"depth": fig_depth, "map": fig_map, "overlap": fig_overlap, "costs": fig_costs, "held": fig_held}


def readme() -> None:
    out = ["# Figures", "",
           ("Drawn by `scripts/figures.py` from `data/summary/` (no model). Each figure's footer names its findings "
           "section and source. They are drawn in [Logprob](https://github.com/stdlogits/logprob), as neuron-lens's figures "
           "are: r in the R-lens's cyan, s in the S-lens's violet, c, the core both lenses share, in a deep blue between "
           "them, d in the ink and the norm coordinates n in a light grey."), ""]
    for i, (name, title, caption) in enumerate(CAPTIONS, 1):
        out += [f"## {i}. {title}", "", f"![{title}]({name}.png)", "", caption, ""]
    (OUT / "README.md").write_text("\n".join(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="figures whose names contain these words")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for key, f in FIGS.items():
        if not args.only or any(w in key for w in args.only):
            f()
    if not args.only:
        readme()


if __name__ == "__main__":
    main()

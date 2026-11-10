#!/usr/bin/env python3
"""Grid plots of RMSD and MM-GBSA data for MD replicates.

Layout:
    analysis/
        analyze_trajectories.py
    data/
        mmgbsa/  cmp12_mmgbsa_1.csv, ligand1_mmgbsa_1.csv, ...
        rmsd/    cmp12_rmsd_1.dat,   ligand1_rmsd_1.dat,   ...

Filenames follow ``{ligand}_{datatype}_{replicate}.{csv|dat}``.

Outputs (written to ``--out-dir``, default ``figures/``):
    RMSD_grid.png, MMGBSA_grid.png, RMSD_KDE_grid.png, MMGBSA_KDE_grid.png

Usage:
    python run_analysis.py
    python run_analysis.py --data-dir /path/to/data --out-dir out --formats png pdf
"""

import argparse
import logging
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from scipy.stats import gaussian_kde

log = logging.getLogger("analysis")

# ---- paths ------------------------------------------------------------------
REPO = Path(__file__).resolve().parent.parent
DEFAULT_DATA = REPO / "data"
DEFAULT_OUT = REPO / "figures"

# "ligand10_mmgbsa_3.csv" -> name="ligand", num="10", kind="mmgbsa", rep="3"
FILE_PATTERN = re.compile(
    r"^(?P<name>[a-z]+)(?P<num>\d+)_(?P<kind>\w+?)_(?P<rep>\d+)\.(csv|dat)$",
    re.IGNORECASE,
)

# ---- ligands: ---------------------------------------------------------------
LIGANDS = {
    "cmp12":    {"label": "Cmp12",     "color": "#888888"},
    "ligand1":  {"label": "Ligand 1",  "color": "#D55E00"},
    "ligand4":  {"label": "Ligand 4",  "color": "#009E73"},
    "ligand5":  {"label": "Ligand 5",  "color": "#CC79A7"},
    "ligand7":  {"label": "Ligand 7",  "color": "#E69F00"},
    "ligand10": {"label": "Ligand 10", "color": "#0072B2"},
}

# ---- RMSD settings ----------------------------------------------------------
RMSD_YLABEL = "RMSD (Å)"
RMSD_YLIM = (-1, 20)
RMSD_XLIM = (0, 100)
FRAME_DT_NS = 0.1               # 100 ns / 1000 frames
LIG_COL = "Lig_wrt_Protein"     # column used for the multi-column RMSD format
RMSD_KDE_XLIM = (0, 9)          # None = auto

# ---- MM-GBSA settings -------------------------------------------------------
MMGBSA_COL = "r_psp_MMGBSA_dG_Bind"
MMGBSA_YLABEL = r"MM-GBSA $\Delta G_{\mathrm{bind}}$ (kcal/mol)"
MMGBSA_YLIM = (-100, 0)         # None = auto-scale from the data
MMGBSA_X = "time"               # "time" or "frame"
MMGBSA_START_NS = 20            # first frame corresponds to this time
MMGBSA_END_NS = 100             # last frame corresponds to this time
MMGBSA_KDE_XLIM = None          # None = auto

# ---- appearance -------------------------------------------------------------
GRID_NCOLS = 3
PANEL_SIZE = (5, 4)             # inches per panel (width, height)
DPI = 300
SHADE_RANGE = 0.40              # replicate shades span base color -/+ this fraction
DARKEN_AMOUNT = 0.55            # pooled curve / mean line darkening
FILL_ALPHA = 0.30
KDE_SHOW_REPLICATES = True      # thin per-replicate curves behind the pooled curve
KDE_POINTS = 500

# data: {ligand_key: [(replicate, DataFrame["x", "y"]), ...]}
Data = dict[str, list[tuple[int, pd.DataFrame]]]


# ---- style ------------------------------------------------------------------
def setup_style() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"


# ---- data loaders -----------------------------------------------------------
def load_rmsd(path: Path) -> pd.DataFrame:
    """Return a DataFrame of RMSD data with columns "x" (time in ns) 
    and "y" (RMSD in Angstroms)"""
    with open(path) as fh:
        header = fh.readline().lstrip("# ").split()

    df = pd.read_csv(path, sep=r"\s+", comment="#", header=None, engine="python")
    if len(header) == df.shape[1]:
        df.columns = header

    if "time_ns" in df.columns:                     
        x, y = df["time_ns"], df["rmsd_A"]
    elif LIG_COL in df.columns:                     
        x, y = df.iloc[:, 0] * FRAME_DT_NS, df[LIG_COL]
    else:
        raise ValueError(f"Unrecognized columns in {path}: {list(df.columns)}")

    return pd.DataFrame({"x": x, "y": y}).dropna()


def load_mmgbsa(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    if MMGBSA_COL not in df.columns:
        raise ValueError(f"'{MMGBSA_COL}' not found in {path.name}. "
                         f"Columns: {list(df.columns)[:15]}...")

    y = pd.to_numeric(df[MMGBSA_COL], errors="coerce").dropna().reset_index(drop=True)
    if MMGBSA_X == "time" and len(y) > 1:
        # Assumes frames are evenly spaced between START_NS and END_NS.
        x = MMGBSA_START_NS + y.index * (MMGBSA_END_NS - MMGBSA_START_NS) / (len(y) - 1)
    else:
        x = y.index
    return pd.DataFrame({"x": x, "y": y})


# ---- file discovery ---------------------------------------------------------
def collect(directory: Path, kind: str) -> dict[str, list[tuple[int, Path]]]:
    """Return {ligand_key: [(replicate, path), ...]} for one data type,
    ordered as in LIGANDS."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Data directory not found: {directory}")

    groups = defaultdict(list)
    for path in directory.iterdir():
        m = FILE_PATTERN.match(path.name)
        if not m or m["kind"].lower() != kind:
            continue
        key = f"{m['name']}{m['num']}".lower()
        groups[key].append((int(m["rep"]), path))

    if not groups:
        raise FileNotFoundError(f"No '{kind}' files found in {directory}")

    unknown = set(groups) - set(LIGANDS)
    if unknown:
        raise KeyError(f"Files found for ligands missing from LIGANDS: {sorted(unknown)}")

    counts = {k: len(v) for k, v in groups.items()}
    if len(set(counts.values())) > 1:
        log.warning("Replicate counts differ between ligands (%s): %s", kind, counts)

    return {k: sorted(groups[k]) for k in LIGANDS if k in groups}


def load_all(directory: Path, kind: str, loader: Callable[[Path], pd.DataFrame]) -> Data:
    """Read every file at once."""
    data: Data = {}
    for lig, reps in collect(directory, kind).items():
        loaded = []
        for rep, path in reps:
            try:
                loaded.append((rep, loader(path)))
            except Exception as e:
                raise RuntimeError(f"Failed reading {path}") from e
        data[lig] = loaded
    log.info("Loaded %s: %d ligands, %d files",
             kind, len(data), sum(len(v) for v in data.values()))
    return data


# ---- color and label helpers ------------------------------------------------
def base_color(lig: str) -> str: return LIGANDS[lig]["color"]


def label(lig: str) -> str: return LIGANDS[lig]["label"]


def darken(color, amount: float = DARKEN_AMOUNT):
    """Scale RGB toward black; higher amount = darker."""
    rgb = np.array(to_rgb(color))
    return tuple(np.clip(rgb * (1 - amount), 0, 1))


def ligand_shades(lig: str, n: int):
    """n shades of the ligand's base color, darkest (replicate 1) to lightest."""
    rgb = np.array(to_rgb(base_color(lig)))
    if n == 1:
        return [tuple(rgb)]
    shades = []
    for f in np.linspace(-SHADE_RANGE, SHADE_RANGE, n):
        # f < 0 blends toward black, f > 0 blends toward white
        c = rgb * (1 + f) if f < 0 else rgb + (1 - rgb) * f
        shades.append(tuple(np.clip(c, 0, 1)))
    return shades


def colored_legend(ax, lines, loc: str = "upper right") -> None:
    legend = ax.legend(handles=lines, loc=loc, handlelength=0, frameon=False,
                       prop={"weight": "bold"})
    for text, line in zip(legend.get_texts(), lines):
        text.set_color(line.get_color())


# ---- grid helpers -----------------------------------------------------------
def new_grid(n: int):
    nrows = math.ceil(n / GRID_NCOLS)
    fig, axes = plt.subplots(
        nrows, GRID_NCOLS,
        figsize=(PANEL_SIZE[0] * GRID_NCOLS, PANEL_SIZE[1] * nrows),
        sharex=True, sharey=True, squeeze=False,
    )
    return fig, axes.ravel()


def finish_grid(fig, axes, n_used: int, xlabel: str, ylabel: str,
                out_dir: Path, stem: str, formats: list[str], show: bool) -> None:
    for ax in axes[n_used:]:            # hide unused panels
        ax.set_visible(False)
    fig.supxlabel(xlabel)
    fig.supylabel(ylabel)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(out_dir / f"{stem}.{fmt}", dpi=DPI, bbox_inches="tight")
    log.info("Saved %s (%s)", stem, ", ".join(formats))

    if show:
        plt.show()
    plt.close(fig)


def global_ylim(data: Data, pad: float = 0.05, percentiles=(0, 100)):
    """Shared y-range across all ligands and replicates.
    percentiles=(1, 99) ignores extreme outliers."""
    vals = np.concatenate([d["y"].to_numpy(dtype=float)
                           for reps in data.values() for _, d in reps])
    vals = vals[np.isfinite(vals)]
    lo, hi = np.percentile(vals, percentiles)
    margin = (hi - lo) * pad
    ylim = (float(lo - margin), float(hi + margin))
    log.info("Auto y-limits: %.2f to %.2f", *ylim)
    return ylim


def _filter(d: pd.DataFrame, min_x: Optional[float]) -> pd.DataFrame:
    return d if min_x is None else d[d["x"] >= min_x]


def pooled_values(reps, min_x: Optional[float] = None) -> np.ndarray:
    """Concatenate y-values from all replicates of one ligand."""
    return np.concatenate([_filter(d, min_x)["y"].to_numpy() for _, d in reps])


# ---- plots ------------------------------------------------------------------
def grid_timeseries(data: Data, xlabel, ylabel, ylim, xlim,
                    out_dir, stem, formats, show) -> None:
    fig, axes = new_grid(len(data))
    """Overlaid line graphs per ligand."""

    for ax, (lig, reps) in zip(axes, data.items()):
        colors = ligand_shades(lig, len(reps))
        lines = []
        for color, (rep, d) in zip(colors, reps):
            line, = ax.plot(d["x"], d["y"], lw=1, color=color,
                            label=f"{label(lig)} Replicate {rep}")
            lines.append(line)
        ax.margins(x=0)
        ax.grid(False)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if xlim is not None:
            ax.set_xlim(*xlim)
        colored_legend(ax, lines)

    finish_grid(fig, axes, len(data), xlabel, ylabel, out_dir, stem, formats, show)


def grid_kde(data: Data, xlabel, xlim, out_dir, stem, formats, show,
             min_x: Optional[float] = None) -> None:
    """Pooled KDE per ligand, per-replicate curves,
    and a dashed vertical line at the pooled mean."""
    pooled = {lig: pooled_values(reps, min_x) for lig, reps in data.items()}

    all_vals = np.concatenate(list(pooled.values()))
    lo, hi = xlim if xlim else (all_vals.min(), all_vals.max())
    grid = np.linspace(lo, hi, KDE_POINTS)

    fig, axes = new_grid(len(data))
    for ax, (lig, reps) in zip(axes, data.items()):
        bc = base_color(lig)
        dark = darken(bc)
        legend_lines = []

        if KDE_SHOW_REPLICATES:
            colors = ligand_shades(lig, len(reps))
            for color, (rep, d) in zip(colors, reps):
                y = _filter(d, min_x)["y"]
                line, = ax.plot(grid, gaussian_kde(y)(grid), lw=1, alpha=0.8,
                                color=color, label=f"{label(lig)} Replicate {rep}")
                legend_lines.append(line)

        density = gaussian_kde(pooled[lig])(grid)
        ax.fill_between(grid, density, color=bc, alpha=FILL_ALPHA, linewidth=0)
        pooled_line, = ax.plot(grid, density, color=dark, lw=2.5, label="Pooled")
        legend_lines.append(pooled_line)

        ax.axvline(pooled[lig].mean(), color=dark, ls="--", lw=1.5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(bottom=0)
        ax.grid(False)
        if KDE_SHOW_REPLICATES:
            colored_legend(ax, legend_lines)

    finish_grid(fig, axes, len(data), xlabel, "Density", out_dir, stem, formats, show)


# ---- CLI --------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA,
                   help="folder containing mmgbsa/ and rmsd/ (default: ../data)")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT,
                   help="where figures are written (default: ../figures)")
    p.add_argument("--formats", nargs="+", default=["png"],
                   help="output formats, e.g. png pdf svg (default: png)")
    p.add_argument("--rmsd-kde-min-ns", type=float, default=20,
                   help="discard RMSD frames before this time in KDEs; "
                        "use a negative value to keep all (default: 20)")
    p.add_argument("--show", action="store_true", help="display figures interactively")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s: %(message)s")
    setup_style()

    kde_min = args.rmsd_kde_min_ns if args.rmsd_kde_min_ns >= 0 else None
    out, fmts, show = args.out_dir, args.formats, args.show

    mm = load_all(args.data_dir / "mmgbsa", "mmgbsa", load_mmgbsa)
    rms = load_all(args.data_dir / "rmsd", "rmsd", load_rmsd)

    mm_xlabel = "Time (ns)" if MMGBSA_X == "time" else "Frame"
    mm_xlim = (MMGBSA_START_NS, MMGBSA_END_NS) if MMGBSA_X == "time" else None
    mm_ylim = MMGBSA_YLIM or global_ylim(mm)

    # time series
    grid_timeseries(rms, "Time (ns)", RMSD_YLABEL, RMSD_YLIM, RMSD_XLIM,
                    out, "RMSD_grid", fmts, show)
    grid_timeseries(mm, mm_xlabel, MMGBSA_YLABEL, mm_ylim, mm_xlim,
                    out, "MMGBSA_grid", fmts, show)

    # KDEs with pooled mean
    grid_kde(rms, RMSD_YLABEL, RMSD_KDE_XLIM, out, "RMSD_KDE_grid", fmts, show,
             min_x=kde_min)
    grid_kde(mm, MMGBSA_YLABEL, MMGBSA_KDE_XLIM, out, "MMGBSA_KDE_grid", fmts, show)


if __name__ == "__main__":
    main()
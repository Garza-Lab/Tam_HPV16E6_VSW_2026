import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import pandas as pd

from scipy.stats import gaussian_kde
import numpy as np

# ---- general settings -----------------------------------------------------
BASE = Path(__file__).resolve().parent     # folder containing this .py file
ROOT = BASE / "E6 Data"
SHOW = False
palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
LIGAND_COLORS = {
    "Cmp12":     "#888888",
    "Ligand 1":  "#D55E00",
    "Ligand 4":  "#009E73",
    "Ligand 5":  "#CC79A7",
    "Ligand 7":  "#E69F00",
    "Ligand 10": "#0072B2",
}
FALLBACK_COLORS = ["#999999", "#000000", "#F0E442"]

# "Ligand 10 Replicate 3" -> ("Ligand 10", 3)
FOLDER_PATTERN = re.compile(r"^(?P<ligand>.+?)\s+Replicate\s+(?P<rep>\d+)$", re.IGNORECASE)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']

# ---- RMSD settings --------------------------------------------------------
RMSD_OUT = BASE / "RMSD Plots"
RMSD_GLOB = "RMSD*.dat"
RMSD_YLABEL = "RMSD (Å)"
RMSD_YLIM = (-1, 20)
FRAME_DT_NS = 0.1               # 100 ns / 1000 frames
LIG_COL = "Lig_wrt_Protein"     # column used for the multi-column RMSD format

# ---- MM-GBSA settings -----------------------------------------------------
MMGBSA_OUT = BASE / "MMGBSA Plots"
MMGBSA_GLOB = "*mmgbsa*.csv"
MMGBSA_COL = "r_psp_MMGBSA_dG_Bind"
MMGBSA_YLABEL = "MM-GBSA ΔG bind (kcal/mol)"
MMGBSA_YLIM = (-100, 0)         # None = auto-scale
MMGBSA_X = "time"               # "time" or "frame"
MMGBSA_START_NS = 20            # first frame corresponds to this time
MMGBSA_END_NS = 100             # last frame corresponds to this time

# ---- KDE settings ---------------------------------------------------------
KDE_OUT = BASE / "KDE Plots"
RMSD_KDE_MIN_NS = 20            # only use RMSD frames >= this time (None = use all)
RMSD_KDE_XLIM = (0, 9)          # None = auto
MMGBSA_KDE_XLIM = None          # None = auto

# ---- grid settings --------------------------------------------------------
GRID_OUT = BASE / "Grid Plots"
GRID_FIGSIZE = (15, 8)
KDE_SHOW_REPLICATES = True      # thin per-replicate curves behind the pooled curve
# ---------------------------------------------------------------------------


def natural_key(text: str):
    """Sort 'Ligand 2' before 'Ligand 10'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


# ---- loaders: each returns a DataFrame with columns "x" and "y" ------------
def load_rmsd(path: Path) -> pd.DataFrame:
    with open(path) as fh:
        header = fh.readline().lstrip("# ").split()

    df = pd.read_csv(path, sep=r"\s+", comment="#", header=None, engine="python")
    if len(header) == df.shape[1]:
        df.columns = header

    if "time_ns" in df.columns:                      # frame  time_ns  rmsd_A
        x, y = df["time_ns"], df["rmsd_A"]
    elif LIG_COL in df.columns:                      # frame#  Prot_CA ... Lig_wrt_Protein ...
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
        x = MMGBSA_START_NS + y.index * (MMGBSA_END_NS - MMGBSA_START_NS) / (len(y) - 1)
    else:
        x = y.index
    return pd.DataFrame({"x": x, "y": y})


# ---- shared machinery ------------------------------------------------------
def collect(root: Path, file_glob: str) -> dict[str, list[tuple[int, Path]]]:
    """Return {ligand: [(replicate, file), ...]} for the given filename pattern."""
    groups = defaultdict(list)
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        match = FOLDER_PATTERN.match(folder.name)
        if not match:
            continue
        files = sorted(folder.glob(file_glob))
        if not files:
            print(f"Warning: no {file_glob} in '{folder.name}'")
            continue
        if len(files) > 1:
            print(f"Warning: multiple matches in '{folder.name}', using {files[0].name}")
        groups[match["ligand"]].append((int(match["rep"]), files[0]))
    return {lig: sorted(reps) for lig, reps in groups.items()}

def base_color(ligand: str):
    if ligand in LIGAND_COLORS:
        return LIGAND_COLORS[ligand]
    return FALLBACK_COLORS[hash(ligand) % len(FALLBACK_COLORS)]


def ligand_shades(ligand: str, n: int = 3):
    """n shades of the ligand's base color, darkest (Run 1) to lightest."""
    rgb = np.array(to_rgb(base_color(ligand)))
    shades = []
    for f in np.linspace(-0.40, 0.40, n):
        # f < 0 blends toward black, f > 0 blends toward white
        c = rgb * (1 + f) if f < 0 else rgb + (1 - rgb) * f
        shades.append(tuple(np.clip(c, 0, 1)))
    return shades

def plot_ligand(ligand, replicates, loader, ylabel, ylim, xlabel, out_dir, suffix=""):
    plt.figure(figsize=(8, 5))

    # colors = ligand_shades(ligand, len(replicates))
    lines = []
    for i, (rep, path) in enumerate(replicates):
        try:
            data = loader(path)
        except Exception as e:
            raise RuntimeError(f"Failed reading {path}") from e
        line, = plt.plot(data["x"], data["y"],
                         label=f"{ligand} Replicate {rep}", color=palette[i % len(palette)])
        lines.append(line)

    plt.xlabel(xlabel)
    plt.ylabel(f"{ligand} {ylabel}")
    if ylim is not None:
        plt.ylim(*ylim)

    legend = plt.legend(loc="upper right", handlelength=0,
                        frameon=False, prop={"weight": "bold"})
    for text, line in zip(legend.get_texts(), lines):
        text.set_color(line.get_color())

    plt.subplots_adjust(bottom=0.2)
    plt.margins(x=0)
    plt.grid(False)

    if out_dir is not None:
        out_dir.mkdir(exist_ok=True)
        plt.savefig(out_dir / f"{ligand}{suffix}.png", dpi=300, bbox_inches="tight")

    if SHOW:
        plt.show()
    else:
        plt.close()


def run_analysis(name, file_glob, loader, ylabel, ylim, xlabel, out_dir, suffix=""):
    groups = collect(ROOT, file_glob)
    if not groups:
        print(f"[{name}] No files found in {ROOT.resolve()}")
        return
    for ligand in sorted(groups, key=natural_key):
        reps = groups[ligand]
        print(f"[{name}] Plotting {ligand} ({len(reps)} replicates)")
        plot_ligand(ligand, reps, loader, ylabel, ylim, xlabel, out_dir, suffix)

def pooled_values(replicates, loader, min_x=None):
    """Concatenate the y-values from all replicates of one ligand."""
    vals = []
    for rep, path in replicates:
        d = loader(path)
        if min_x is not None:
            d = d[d["x"] >= min_x]
        vals.append(d["y"].to_numpy())
    return np.concatenate(vals)


def kde_plot(name, file_glob, loader, xlabel, xlim, filename, min_x=None):
    groups = collect(ROOT, file_glob)
    if not groups:
        print(f"[{name}] No files found")
        return
    ligands = sorted(groups, key=natural_key)
    data = {lig: pooled_values(groups[lig], loader, min_x) for lig in ligands}

    all_vals = np.concatenate(list(data.values()))
    lo, hi = xlim if xlim else (all_vals.min(), all_vals.max())
    grid = np.linspace(lo, hi, 500)

    # cmap = plt.get_cmap("tab10")
    plt.figure(figsize=(8, 5))
    lines = []
    for i, lig in enumerate(ligands):
        color = base_color(lig) 
        density = gaussian_kde(data[lig])(grid)
        line, = plt.plot(grid, density, color=color, label=lig)
        plt.plot(grid, density, color=color, alpha=0.12)
        # Use plt.fillbetween() for shading below the curve
        lines.append(line)

    plt.xlabel(xlabel)
    plt.ylabel("Density")
    plt.xlim(lo, hi)
    plt.ylim(bottom=0)

    legend = plt.legend(loc="upper right", handlelength=0,
                        frameon=False, prop={"weight": "bold"})
    for text, line in zip(legend.get_texts(), lines):
        text.set_color(line.get_color())

    plt.subplots_adjust(bottom=0.2)
    plt.grid(False)

    KDE_OUT.mkdir(exist_ok=True)
    plt.savefig(KDE_OUT / filename, dpi=300, bbox_inches="tight")
    if SHOW:
        plt.show()
    else:
        plt.close()
    print(f"[{name}] Saved {filename} ({len(ligands)} ligands)")

def new_grid():
    fig, axes = plt.subplots(2, 3, figsize=GRID_FIGSIZE, sharex=True, sharey=True)
    return fig, axes.ravel()


def global_ylim(file_glob, loader, pad=0.05, percentiles=(0, 100)):
    """Shared y-range across all ligands and replicates.
    percentiles=(1, 99) ignores extreme outliers."""
    groups = collect(ROOT, file_glob)
    if not groups:
        raise RuntimeError(f"global_ylim: no files matched {file_glob} in {ROOT}")

    arrays = []
    for reps in groups.values():
        for _, path in reps:
            try:
                arrays.append(loader(path)["y"].to_numpy(dtype=float))
            except Exception as e:
                print(f"global_ylim: skipping {path.name}: {e}")

    vals = np.concatenate(arrays)
    vals = vals[np.isfinite(vals)]          # drop NaN / inf
    lo, hi = np.percentile(vals, percentiles)
    margin = (hi - lo) * pad
    ylim = (float(lo - margin), float(hi + margin))
    print(f"global_ylim for {file_glob}: {ylim[0]:.2f} to {ylim[1]:.2f}")
    return ylim

def finish_grid(fig, axes, n_used, xlabel, ylabel, filename):
    for ax in axes[n_used:]:            # hide unused panels if < 6 ligands
        ax.set_visible(False)
    fig.supxlabel(xlabel)
    fig.supylabel(ylabel)
    fig.tight_layout()
    GRID_OUT.mkdir(exist_ok=True)
    fig.savefig(GRID_OUT / filename, dpi=300, bbox_inches="tight")
    if SHOW:
        plt.show()
    else:
        plt.close(fig)
    print(f"Saved {filename}")


def colored_legend(ax, lines, loc="upper right"):
    legend = ax.legend(loc=loc, handlelength=0, frameon=False,
                       prop={"weight": "bold"})
    for text, line in zip(legend.get_texts(), lines):
        text.set_color(line.get_color())


def grid_timeseries(file_glob, loader, xlabel, ylabel, ylim, xlim, filename):
    groups = collect(ROOT, file_glob)
    ligands = sorted(groups, key=natural_key)[:6]
    fig, axes = new_grid()

    for ax, lig in zip(axes, ligands):
        colors = ligand_shades(lig, len(groups[lig]))
        lines = []
        for i, (rep, path) in enumerate(groups[lig]):
            d = loader(path)
            line, = ax.plot(d["x"], d["y"], lw=1, color=colors[i], label=f"{lig} Replicate {rep}")
            lines.append(line)
        # ax.set_title(lig, fontweight="bold")
        ax.margins(x=0)
        ax.grid(False)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if xlim is not None:
            ax.set_xlim(*xlim)
        colored_legend(ax, lines)

    finish_grid(fig, axes, len(ligands), xlabel, ylabel, filename)

def darken(color, amount=0.55):
    """Darken a color by scaling its RGB toward black.
    amount=0.55 removes 55% of the brightness; higher = darker."""
    rgb = np.array(to_rgb(color))
    return tuple(np.clip(rgb * (1 - amount), 0, 1))

def grid_kde(file_glob, loader, xlabel, xlim, filename, min_x=None):
    groups = collect(ROOT, file_glob)
    ligands = sorted(groups, key=natural_key)[:6]
    pooled = {lig: pooled_values(groups[lig], loader, min_x) for lig in ligands}

    all_vals = np.concatenate(list(pooled.values()))
    lo, hi = xlim if xlim else (all_vals.min(), all_vals.max())
    grid = np.linspace(lo, hi, 500)

    fig, axes = new_grid()
    for ax, lig in zip(axes, ligands):
        # thin per-replicate curves
        colors = ligand_shades(lig, len(groups[lig]))
        legend_lines = []
        if KDE_SHOW_REPLICATES:
            for i, (rep, path) in enumerate(groups[lig]):
                d = loader(path)
                if min_x is not None:
                    d = d[d["x"] >= min_x]
                line, = ax.plot(grid, gaussian_kde(d["y"])(grid), lw=1, alpha=0.8,
                        color=colors[i], label=f"{lig} Replicate {rep}")
                legend_lines.append(line)

        density = gaussian_kde(pooled[lig])(grid)
        bc = base_color(lig)
        dark = darken(bc, 0.55)

        ax.fill_between(grid, density, color=bc, alpha=0.30, linewidth=0)
        pooled_line, = ax.plot(grid, density, color=dark, lw=2.5, label="Pooled")
        legend_lines.append(pooled_line)

        mean = pooled[lig].mean()
        ax.axvline(mean, color=dark, ls="--", lw=1.5)
        # right_half = mean > (lo + hi) / 2
        # ax.annotate(f"mean = {mean:.2f}",
        #             xy=(mean, 0.95), xycoords=("data", "axes fraction"),
        #             xytext=(-5 if right_half else 5, 0), textcoords="offset points",
        #             ha="right" if right_half else "left", va="top",
        #             fontweight="bold")

        # ax.set_title(lig, fontweight="bold")
        ax.set_xlim(lo, hi)
        ax.set_ylim(bottom=0)
        ax.grid(False)
        if KDE_SHOW_REPLICATES:
            colored_legend(ax, legend_lines, loc="upper right")

    finish_grid(fig, axes, len(ligands), xlabel, "Density", filename)


def main() -> None:
    run_analysis("RMSD", RMSD_GLOB, load_rmsd,
                 RMSD_YLABEL, RMSD_YLIM, "Time (ns)", RMSD_OUT)

    mm_xlabel = "Time (ns)" if MMGBSA_X == "time" else "Frame"
    run_analysis("MMGBSA", MMGBSA_GLOB, load_mmgbsa,
                 MMGBSA_YLABEL, MMGBSA_YLIM, mm_xlabel, MMGBSA_OUT, suffix="_MMGBSA")

    kde_plot("RMSD KDE", RMSD_GLOB, load_rmsd,
             RMSD_YLABEL, RMSD_KDE_XLIM, "RMSD_KDE.png", min_x=RMSD_KDE_MIN_NS)
    kde_plot("MMGBSA KDE", MMGBSA_GLOB, load_mmgbsa,
             MMGBSA_YLABEL, MMGBSA_KDE_XLIM, "MMGBSA_KDE.png")

def main() -> None:
    mm_xlabel = "Time (ns)" if MMGBSA_X == "time" else "Frame"
    mm_ylim = MMGBSA_YLIM or global_ylim(MMGBSA_GLOB, load_mmgbsa)

    # 2x3 time series
    grid_timeseries(RMSD_GLOB, load_rmsd, "Time (ns)", RMSD_YLABEL,
                    RMSD_YLIM, (0, 100), "RMSD_grid.png")
    grid_timeseries(MMGBSA_GLOB, load_mmgbsa, mm_xlabel, MMGBSA_YLABEL,
                    mm_ylim, (MMGBSA_START_NS, MMGBSA_END_NS), "MMGBSA_grid.png")

    # 2x3 KDEs with labeled means
    grid_kde(RMSD_GLOB, load_rmsd, RMSD_YLABEL, RMSD_KDE_XLIM,
             "RMSD_KDE_grid.png", min_x=RMSD_KDE_MIN_NS)
    grid_kde(MMGBSA_GLOB, load_mmgbsa, MMGBSA_YLABEL, MMGBSA_KDE_XLIM,
             "MMGBSA_KDE_grid.png")

if __name__ == "__main__":
    main()
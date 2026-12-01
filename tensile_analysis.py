"""
Tensile test processing (MTS DAQ-Crosshead ... (Timed).txt)
 
Expected folder structure:
    Tensile Tests/
        1 PLA MAX/Test Run 1 .../DAQ- Crosshead ... (Timed).txt
        2 PLA PDT/...
        ...
 
Figures produced
    1) tensile_1_raw_data.png        Raw curves of every test, one panel per material/condition
                                     (all panels share identical x and y axes)
    2) tensile_2_peak_force_boxplot.png   Box-and-whisker plot of peak force for ALL materials,
                                     MAX and PDT side by side in one plot (same y-scale as figure 1)
    + tensile_summary.csv            Mean / SD / min / max of peak force (or stress)
"""
 
import re
import sys
from pathlib import Path
 
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
 
# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
ROOT = Path(r"Tensile Tests")   # folder containing the 12 sub-folders
L0_MM = 70.0                    # strain = crosshead displacement / L0
AREA_MM2 = 50                 # e.g. 50.0 -> plot stress [MPa] instead of force [kN]
MEAN_CUT_AT_PEAK = True         # mean curves: cut each test at its peak (avoids the fracture drop
                                # of the shortest test distorting the mean). Raw plots are NEVER cut.
N_GRID = 400                    # points in each mean curve (only used by mean_curve, kept for reference)
XMAX = None                     # common x-limit [strain]; None = automatic (largest value in the data)
YMAX = None                     # common y-limit [kN or MPa]; None = automatic, e.g. 2.5 to force it
WHISKERS = "minmax"             # "minmax": whiskers = lowest/highest test; "iqr": 1.5 x IQR (Tukey)
# ----------------------------------------------------------------------------
 
YLAB = "Stress [MPa]" if AREA_MM2 else "Force [kN]"
YUNIT = "MPa" if AREA_MM2 else "kN"
 
 
def read_test(path: Path):
    """Reads one DAQ file (tab separated, decimal comma). Returns strain, y (uncut)."""
    rows = []
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            try:
                rows.append([float(p.replace(",", ".")) for p in parts[:3]])
            except ValueError:
                continue
    a = np.asarray(rows)
    disp = a[:, 0] - a[0, 0]
    load = a[:, 1]
    y = load * 1000.0 / AREA_MM2 if AREA_MM2 else load
    return disp / L0_MM, y
 
 
def find_tests(folder: Path):
    files = sorted(p for p in folder.rglob("*.txt")
                   if "crosshead" in p.name.lower() and "timed" in p.name.lower())
    return files or sorted(folder.rglob("*.txt"))
 
 
def load_all(root: Path):
    """Returns {(material, kind): [(strain, y), ...]} in folder-number order."""
    pat = re.compile(r"^\s*(\d+)\s+(.+?)\s+(MAX|MIN)\s*$", re.IGNORECASE)
    items = []
    for folder in root.iterdir():
        m = pat.match(folder.name)
        if folder.is_dir() and m:
            items.append((int(m.group(1)), m.group(2).strip(), m.group(3).upper(), folder))
    data = {}
    for _, mat, kind, folder in sorted(items, key=lambda t: t[0]):
        tests = [read_test(f) for f in find_tests(folder)]
        if tests:
            data[(mat, kind)] = tests
            print(f"{folder.name}: {len(tests)} tests")
    return data
 
 
def cut_at_peak(x, y):
    i = int(np.argmax(y))
    return x[: i + 1], y[: i + 1]
 
 
def mean_curve(tests):
    """Mean curve on a common strain axis (up to the shortest test)."""
    if MEAN_CUT_AT_PEAK:
        tests = [cut_at_peak(x, y) for x, y in tests]
    xmax = min(t[0][-1] for t in tests)
    grid = np.linspace(0, xmax, N_GRID)
    return grid, np.mean([np.interp(grid, x, y) for x, y in tests], axis=0)
 
 
def peaks(tests):
    py = np.array([y.max() for _, y in tests])
    px = np.array([x[np.argmax(y)] for x, y in tests])
    return px, py
 
 
def style(data):
    mats = list(dict.fromkeys(m for m, _ in data))
    cmap = plt.get_cmap("tab10")
    return {m: cmap(i % 10) for i, m in enumerate(mats)}
 
 
def nice_ceil(v):
    """Rounds v up to a 'nice' axis limit (quarter steps of the leading power of ten)."""
    step = 10 ** np.floor(np.log10(v)) / 4
    return float(np.ceil(v / step) * step)
 
 
def common_limits(data):
    xm = max(x.max() for tests in data.values() for x, _ in tests)
    ym = max(y.max() for tests in data.values() for _, y in tests)
    return (XMAX if XMAX else nice_ceil(xm * 1.02)), (YMAX if YMAX else nice_ceil(ym * 1.02))
 
 
def fig_raw(data, color, xmax, ymax):
    n = len(data)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow),
                             squeeze=False, sharex=True, sharey=True)
    for ax, ((mat, kind), tests) in zip(axes.flat, data.items()):
        for i, (x, y) in enumerate(tests, 1):
            ax.plot(x, y, color=color[mat], lw=1.1, alpha=0.9, label=f"Test {i}")
        ax.set_title(f"{mat} {kind}", fontweight="bold")
        ax.grid(alpha=0.3)
        ax.set_xlabel("Strain [mm/mm]")
        ax.set_ylabel(YLAB)
        ax.legend(fontsize=7, loc="upper left")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].set_xlim(0, xmax)      # shared axes -> applies to every panel
    axes.flat[0].set_ylim(0, ymax)
    fig.suptitle("Raw data: all individual tests (identical axes in all panels)", fontsize=14)
    fig.tight_layout()
    fig.savefig("tensile_1_raw_data.png", dpi=200)
 
 
def fig_box(data, color, ymax):
    mats = list(dict.fromkeys(m for m, _ in data))
    fig, ax = plt.subplots(figsize=(13, 6.5))
    rng = np.random.default_rng(1)
    gap, off = 2.4, 0.42                      # spacing between materials / offset of MAX and PDT
    for (mat, kind), tests in data.items():
        i = mats.index(mat)
        pos = i * gap + (-off if kind == "MAX" else off)
        _, py = peaks(tests)
        bp = ax.boxplot([py], positions=[pos], widths=0.7, patch_artist=True,
                        whis=(0, 100) if WHISKERS == "minmax" else 1.5,
                        showfliers=False, manage_ticks=False,
                        medianprops=dict(color="black", lw=1.8),
                        whiskerprops=dict(color=color[mat], lw=1.5),
                        capprops=dict(color=color[mat], lw=1.5),
                        boxprops=dict(edgecolor=color[mat], lw=1.5))
        box = bp["boxes"][0]
        if kind == "MAX":
            box.set_facecolor(color[mat]); box.set_alpha(0.55)
        else:
            box.set_facecolor("white"); box.set_hatch("///")
        ax.scatter(pos + rng.uniform(-0.15, 0.15, len(py)), py, s=16, color=color[mat],
                   edgecolor="black", linewidths=0.5, zorder=4)           # individual tests
        ax.scatter(pos, py.mean(), marker="D", s=40, color="white", edgecolor="black",
                   zorder=5)                                              # mean
    ax.set_xticks([i * gap for i in range(len(mats))])
    ax.set_xticklabels(mats, fontsize=11)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("Peak " + YLAB)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Peak force per material: MAX vs MIN\n"
                 + ("(whiskers = lowest/highest test" if WHISKERS == "minmax"
                    else "(whiskers = 1.5 x IQR")
                 + ", line = median, diamond = mean, dots = individual tests)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="grey", alpha=0.55, edgecolor="grey", label="MAX"),
                       Patch(facecolor="white", hatch="///", edgecolor="grey", label="MIN")],
              loc="upper right")
    fig.tight_layout()
    fig.savefig("tensile_2_peak_force_boxplot.png", dpi=200)
 
 
def main():
    root = ROOT
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():   # ignore Jupyter's kernel argument
        root = Path(sys.argv[1])
    if not root.is_dir():
        raise FileNotFoundError(f"Cannot find '{root.resolve()}'. Set ROOT at the top of the script.")
 
    data = load_all(root)
    color = style(data)
 
    xmax, ymax = common_limits(data)
    print(f"Common axes: x 0-{xmax:.3f}, y 0-{ymax:.3f} {YUNIT}")
    fig_raw(data, color, xmax, ymax)
    fig_box(data, color, ymax)
 
    rows = []
    for (mat, kind), tests in data.items():
        px, py = peaks(tests)
        rows.append({"Material": mat, "Condition": kind, "n": len(tests),
                     f"Peak mean [{YUNIT}]": py.mean(), "Peak SD": py.std(ddof=1),
                     "Peak min": py.min(), "Peak max": py.max(),
                     "Strain at peak, mean": px.mean(), "Strain at peak, SD": px.std(ddof=1)})
    df = pd.DataFrame(rows)
    df.to_csv("tensile_summary.csv", index=False, sep=";", decimal=",")
    print("\n", df.round(4).to_string(index=False))
    plt.show()
 
 
if __name__ == "__main__":
    main()
    
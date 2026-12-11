r"""
LAI thinning test: does the right LAI cube size depend on how dense the points are? And can we pick it with a rule?

Usage (Miniforge, corn-density-env, inside D:\Christian\ForestNet\CornField, AFTER rerun_2025.py):
    python lai_density_test.py

What it does, for corn fields A, B and soybean field S (the same LAI tiles rerun_2025.py used):
  1. Randomly keeps 100%, 50%, 25%, 10%, 5%, 2% and 1% of the tile's points. (Random point loss is only a rough stand-in for flying higher: a real higher flight also changes beam footprint and angles.)
  2. Runs Benhao's LAI method (same ground removal, same cubes, same Beer-Lambert math) at 18 cube sizes, 0.25-10 cm.
  3. For each point density, finds the cube size that gives the hand-measured LAI ("best cube size").
  4. Checks the rule  cube size = sqrt(k / points per m2): if the best cube size times sqrt(point density) stays about
     the same number k, one k works for every flight height. k is fitted on the OTHER two fields each time
     (leave-one-field-out), so the rule is never graded on the field it was fitted on.
  5. Compares the LAI error of: fixed 0.5 cm, fixed 2 cm, and the rule, at every point density.

Outputs in runs_2025\lai_density\:
    lai_density_results.csv        every LAI value
    lai_vs_cube_size_<field>.png    LAI vs cube size, one line per point density, ground truth dashed
    best_cube_vs_density.png        best cube size vs point density, all fields, with the rule line
    lai_error_vs_density.png        LAI error vs point density: fixed 0.5 cm, fixed 2 cm, the rule   <- main slide
(+ .pdf of each picture)

Check: the 100% / 0.5 cm values should match rerun_2025.py (A 3.35, B 2.28, S 2.37).
"""
import io
import csv
import sys
import contextlib
from pathlib import Path
import numpy as np

HERE = Path.cwd()
sys.path.insert(0, str(HERE))
import leaf_density_estimator as lde   # Benhao's file: reuse his reader and ground removal

RUN = HERE / "runs_2025" / "mine" / "row_split_output"
OUT = HERE / "runs_2025" / "lai_density"
FIELDS = {  # letter: (file stem, LAI tile, ground truth LAI, crop)
    "A": ("ifarm_corn", "tile_1_1", 3.80522, "corn"),
    "B": ("morrow_plots", "tile_1_0", 1.58354, "corn"),
    "S": ("ifarm_soybean", "tile_1_1", 2.25595, "soybean"),
}
KEEP = [1.0, 0.5, 0.25, 0.10, 0.05, 0.02, 0.01]
SIZES = [0.0025, 0.0035, 0.005, 0.0065, 0.008, 0.01, 0.0125, 0.015, 0.0175, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.065, 0.08, 0.1]
G = 0.5             # Benhao's default
GROUND_PCT = 15.0   # Benhao's default
rng = np.random.default_rng(0)


def quiet(fn, *a, **kw):
    """Run one of Benhao's functions without its (Chinese) printing."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def lai(x, y, z, v):
    """Benhao's voxel Beer-Lambert LAI (voxelize_point_cloud + compute_gap_probability + compute_lad_beer_lambert),
    same math, but counts filled cubes per layer instead of building the full 3D grid (same answer, far less memory)."""
    x_min, y_min, z_min = x.min(), y.min(), z.min()
    nx = int(np.ceil((x.max() - x_min) / v))
    ny = int(np.ceil((y.max() - y_min) / v))
    nz = int(np.ceil((z.max() - z_min) / v))
    ix = np.clip(((x - x_min) / v).astype(int), 0, nx - 1).astype(np.int64)
    iy = np.clip(((y - y_min) / v).astype(int), 0, ny - 1).astype(np.int64)
    iz = np.clip(((z - z_min) / v).astype(int), 0, nz - 1).astype(np.int64)
    filled = np.unique((iz * nx + ix) * ny + iy)          # each filled cube once
    occupancy = np.bincount(filled // (nx * ny), minlength=nz) / (nx * ny)
    p_gap = np.ones(nz)
    for k in range(nz - 2, -1, -1):
        p_gap[k] = p_gap[k + 1] * (1.0 - occupancy[k])
    p_gap = np.clip(p_gap, 1e-6, 1.0)
    lad = np.zeros(nz)
    for k in range(nz - 1):
        lad[k] = (1.0 / G) * (np.log(p_gap[k + 1]) - np.log(p_gap[k])) / v
    lad[lad < 0] = 0
    if nz > 1:
        lad[-1] = lad[-2]
    return float(np.sum(lad) * v)


def best_size(sizes, lais, gt):
    """Cube size where LAI crosses the ground truth (LAI grows with cube size; interpolate on log scales)."""
    s, l = np.log(np.array(sizes)), np.log(np.maximum(np.array(lais), 1e-9))
    for i in range(len(s) - 1):
        if (l[i] - np.log(gt)) * (l[i + 1] - np.log(gt)) <= 0 and l[i] != l[i + 1]:
            t = (np.log(gt) - l[i]) / (l[i + 1] - l[i])
            return float(np.exp(s[i] + t * (s[i + 1] - s[i])))
    return None


OUT.mkdir(parents=True, exist_ok=True)
rows, best = [], []     # best: (field, keep, density, best size)
pts = {}                # thinned, ground-removed points, kept for the rule step
for f, (stem, tile, gt, crop) in FIELDS.items():
    tdir = RUN / stem / tile
    files = sorted(tdir.glob("*full*.las"))
    if not files:
        print(f"Field {f}: no *_full.las in {tdir}, skipped (run rerun_2025.py first)")
        continue
    x0, y0, z0 = quiet(lde.read_las_file, files[0])
    area = float((x0.max() - x0.min()) * (y0.max() - y0.min()))
    print(f"\nField {f} ({crop}, {files[0].name}): {len(x0):,} points, {area:.0f} m2, "
          f"{len(x0) / area:,.0f} points per m2, ground truth LAI {gt}")
    for keep in KEEP:
        idx = np.arange(len(x0)) if keep == 1.0 else np.sort(rng.choice(len(x0), int(len(x0) * keep), replace=False))
        dens = len(idx) / area
        x, y, z = quiet(lde.remove_ground_adaptive, x0[idx], y0[idx], z0[idx], grid_size=1.0, bottom_percentile=GROUND_PCT)
        pts[(f, keep)] = (x, y, z, dens)
        lais = [lai(x, y, z, v) for v in SIZES]
        for v, L in zip(SIZES, lais):
            rows.append([f, crop, keep, round(dens), v, L, gt, 100 * (L - gt) / gt])
        b = best_size(SIZES, lais, gt)
        best.append((f, keep, dens, b))
        at05 = lais[SIZES.index(0.005)]
        print(f"  keep {keep*100:5.1f}%  {dens:9,.0f} pts/m2   LAI at 0.5 cm {at05:6.2f}   at 2 cm {lais[SIZES.index(0.02)]:6.2f}"
              f"   best cube size {'-' if b is None else f'{b*100:.2f} cm'}")

if not best:
    sys.exit("Nothing ran.")

# the rule: cube size = sqrt(k / density). k = density x best size^2, fitted on the other fields (median)
kval = {(f, keep): d * b * b for f, keep, d, b in best if b}
print("\nk = points per m2 x (best cube size in m)^2 for each case (the rule works if these are similar):")
for f in FIELDS:
    ks = [f"{kval[(f, k)]:.2f}" for k in KEEP if (f, k) in kval]
    if ks:
        print(f"  Field {f}: " + ", ".join(ks))
k_all = float(np.median(list(kval.values())))
print(f"  median over everything: k = {k_all:.2f}  ->  cube size (cm) = 100 x sqrt({k_all:.2f} / points per m2)")

err = {"fixed 0.5 cm": [], "fixed 2 cm": [], "rule": []}   # (field, density, |error %|)
for f, keep, d, b in best:
    gt = FIELDS[f][2]
    others = [v for (g, _), v in kval.items() if g != f]
    k_f = float(np.median(others)) if others else k_all
    x, y, z, dens = pts[(f, keep)]
    v_rule = float(np.sqrt(k_f / dens))
    L_rule = lai(x, y, z, v_rule)
    rows.append([f, FIELDS[f][3], keep, round(dens), round(v_rule, 5), L_rule, gt, 100 * (L_rule - gt) / gt, "rule"])
    for name, v in (("fixed 0.5 cm", 0.005), ("fixed 2 cm", 0.02)):
        L = next(r[5] for r in rows if r[0] == f and r[2] == keep and r[4] == v)
        err[name].append((f, dens, abs(100 * (L - gt) / gt)))
    err["rule"].append((f, dens, abs(100 * (L_rule - gt) / gt)))

print("\nAverage LAI error over all fields and point densities:")
for name, e in err.items():
    print(f"  {name:13s} {np.mean([v for _, _, v in e]):8.1f}%")
print("  (rule = k fitted on the other two fields each time)")

with open(OUT / "lai_density_results.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["field", "crop", "kept_fraction", "points_per_m2", "cube_size_m", "LAI", "ground_truth", "error_pct", "note"])
    w.writerows(rows)
    w.writerow([])
    w.writerow(["rule k (median, all fields)", k_all])

# ---------------- pictures ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.ticker import FuncFormatter
plain = FuncFormatter(lambda v, _: f"{v:,.4g}")

def save(fig, name):
    for a in fig.axes:   # plain numbers on log axes (300, not 3x10^2)
        if a.get_xscale() == "log":
            a.xaxis.set_major_formatter(plain); a.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        if a.get_yscale() == "log":
            a.yaxis.set_major_formatter(plain); a.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)

cmap = plt.get_cmap("viridis")
for f, (stem, tile, gt, crop) in FIELDS.items():
    fr = [r for r in rows if r[0] == f and len(r) == 8]
    if not fr:
        continue
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, keep in enumerate(KEEP):
        rr = [r for r in fr if r[2] == keep]
        ax.plot([r[4] * 100 for r in rr], [r[5] for r in rr], "o-", ms=3, color=cmap(i / (len(KEEP) - 1)),
                label=f"{rr[0][3]:,} pts/m² ({keep*100:g}%)")
    ax.axhline(gt, ls="--", color="k", lw=1)
    ax.text(SIZES[0] * 100, gt * 1.08, f"ground truth {gt:.2f}", fontsize=8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Cube size (cm)"); ax.set_ylabel("Estimated LAI (m²/m²)")
    ax.set_title(f"Field {f} ({crop}): LAI vs cube size at each point density", fontsize=10)
    ax.legend(fontsize=7, frameon=False, title="point density", title_fontsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    save(fig, f"lai_vs_cube_size_{f}")

colors = {"A": "#1f4e8c", "B": "#5fa8d3", "S": "#dba73a"}
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for f in FIELDS:
    bb = [(d, b) for g, _, d, b in best if g == f and b]
    if bb:
        ax.plot([d for d, _ in bb], [b * 100 for _, b in bb], "o", color=colors[f],
                label=f"Field {f} ({FIELDS[f][3]})")
dd = np.logspace(np.log10(min(d for _, _, d, _ in best)), np.log10(max(d for _, _, d, _ in best)), 50)
ax.plot(dd, 100 * np.sqrt(k_all / dd), "k--", lw=1, label=f"rule: size = √({k_all:.2f} / density)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Point density (points per m²)"); ax.set_ylabel("Best cube size (cm)")
ax.set_title("Best cube size vs point density", fontsize=10)
ax.legend(fontsize=8, frameon=False)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
save(fig, "best_cube_vs_density")

fig, ax = plt.subplots(figsize=(6.5, 4.2))
style = {"fixed 0.5 cm": ("#1f4e8c", "s"), "fixed 2 cm": ("#5fa8d3", "^"), "rule": ("#c0392b", "o")}
for name, e in err.items():
    by_keep = {}
    for (f, d, v), (_, keep, _, _) in zip(e, best):
        by_keep.setdefault(keep, []).append((d, v))
    xs = [np.mean([d for d, _ in by_keep[k]]) for k in KEEP if k in by_keep]
    ys = [np.mean([v for _, v in by_keep[k]]) for k in KEEP if k in by_keep]
    c, m = style[name]
    ax.plot(xs, ys, marker=m, color=c, lw=2 if name == "rule" else 1.2,
            label="cube size from the rule" if name == "rule" else f"one {name.replace('fixed ', '')} cube size")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Point density after randomly removing points (per m²)"); ax.set_ylabel("Average LAI error (%)")
ax.set_title("LAI error vs point density", fontsize=10)
ax.legend(fontsize=8, frameon=False)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
save(fig, "lai_error_vs_density")

print(f"\nSaved results and pictures in {OUT}")
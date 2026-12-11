r"""
Make the 2025 field point clouds for rerun_2025.py from Benhao's finished Terra exports on the NAS (no Terra needed).

Usage (Miniforge, corn-density-env, inside D:\Christian\ForestNet\CornField):
    python prepare_2025.py                      fields A, B, C (corn) and S (soybean), with overview pictures
    python prepare_2025.py --size 30            side of the square cut from the middle of each field (m, default 30)
    python prepare_2025.py --center A 396620 4435716   move the square for one field (UTM x y of its middle)
    python prepare_2025.py --only A             just one field

What it does, for each field:
  1. Reads Benhao's Terra .las pieces straight from the NAS in chunks (they are ~100 million points each).
  2. Keeps a square (default 30 m x 30 m = 9 of Benhao's 10 m tiles) from the middle of the field.
     Benhao cut his own field areas by hand and those cut files are lost, so this is the closest repeatable copy.
  3. Joins the pieces and saves  data_2025\fields\<name>.las  with the names rerun_2025.py looks for.
  4. Saves  data_2025\fields\<name>_overview.png : the whole flight from above (height in color) with the square
     drawn in red, so you can check the square sits inside the crop and not on a road or the field edge.

Soybean: S is one 30 x 30 m square from the middle of Benhao's "ifarm soybean 1" flight. Which part of that flight
is the green field (D) and which the yellow field (E) is not in his files, so rerun_2025.py compares S to the
average of D and E.
"""
import sys
import glob
from pathlib import Path
import numpy as np
import laspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
NAS = os.environ.get("NAS_2025", r"L:\benhao\Benhao\DJI\DJITerra\laoluproductions@outlook.com")
FIELDS = {  # letter: (output name, Terra project folder)
    "A": ("ifarm_corn", "iFarm Corn Smooth"),
    "B": ("morrow_plots", "1022MorrowPlot"),
    "C": ("0822_corn", "0822 Corn Smooth"),
    "S": ("ifarm_soybean", "ifarm soybean 1"),
}
SOY = ("ifarm_soybean_1", "ifarm soybean 1")   # overview only, for now
OUT = Path("data_2025") / "fields"
CHUNK = 5_000_000
THUMB_EVERY = 400          # keep 1 of every N points for the overview picture


def arg(name, default, cast=float):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


SIZE = arg("--size", 30.0)
centers = {}
for i, a in enumerate(sys.argv):
    if a == "--center":
        centers[sys.argv[i + 1].upper()] = (float(sys.argv[i + 2]), float(sys.argv[i + 3]))
only = sys.argv[sys.argv.index("--only") + 1].upper() if "--only" in sys.argv else None


def sources(project):
    return sorted(glob.glob(str(Path(NAS) / project / "lidars" / "terra_las" / "*.las")))


def process(letter, name, project, crop=True):
    files = sources(project)
    if not files:
        print(f"{letter}: no .las found in {Path(NAS) / project / 'lidars' / 'terra_las'}")
        return
    heads = [laspy.open(f).header for f in files]
    mins = np.min([h.mins[:2] for h in heads], axis=0)
    maxs = np.max([h.maxs[:2] for h in heads], axis=0)
    cx, cy = centers.get(letter, ((mins[0] + maxs[0]) / 2, (mins[1] + maxs[1]) / 2))
    h2 = SIZE / 2
    box = (cx - h2, cx + h2, cy - h2, cy + h2)
    total = sum(h.point_count for h in heads)
    print(f"\nField {letter} ({name}) from '{project}': {len(files)} piece(s), {total:,} points, "
          f"flight {maxs[0]-mins[0]:.0f} x {maxs[1]-mins[1]:.0f} m")
    if crop:
        print(f"  cutting {SIZE:g} x {SIZE:g} m square centered at x {cx:.1f}, y {cy:.1f}")
    keep, thumb = [], []
    done = 0
    for f in files:
        with laspy.open(f) as r:
            for pts in r.chunk_iterator(CHUNK):
                x, y, z = np.asarray(pts.x), np.asarray(pts.y), np.asarray(pts.z)
                thumb.append(np.c_[x[::THUMB_EVERY], y[::THUMB_EVERY], z[::THUMB_EVERY]])
                if crop:
                    m = (x >= box[0]) & (x < box[1]) & (y >= box[2]) & (y < box[3])
                    if m.any():
                        keep.append(np.c_[x[m], y[m], z[m]])
                done += len(x)
                print(f"\r  read {done:,} / {total:,} points", end="", flush=True)
    print()
    OUT.mkdir(parents=True, exist_ok=True)

    # overview picture: highest point per 1 m cell (relative height), square in red
    t = np.concatenate(thumb)
    ix = ((t[:, 0] - mins[0])).astype(int)
    iy = ((t[:, 1] - mins[1])).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    grid = np.full(nx * ny, np.nan)
    zz = t[:, 2] - np.percentile(t[:, 2], 2)
    order = np.argsort(zz)
    grid[(iy * nx + ix)[order]] = zz[order]
    fig, ax = plt.subplots(figsize=(7, 7 * ny / max(nx, 1) + 0.6))
    im = ax.imshow(grid.reshape(ny, nx), origin="lower", cmap="viridis", vmin=0,
                   vmax=np.nanpercentile(grid, 98), extent=[mins[0], mins[0] + nx, mins[1], mins[1] + ny])
    if crop:
        ax.add_patch(plt.Rectangle((box[0], box[2]), SIZE, SIZE, fill=False, ec="red", lw=2))
    ax.set_title(f"Field {letter}: {project} (height, m)" + ("  red = square kept" if crop else ""), fontsize=9)
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    png = OUT / f"{name}_overview.png"
    fig.savefig(png, dpi=130)
    plt.close(fig)
    print(f"  saved {png}")

    if not crop:
        return
    if not keep:
        print("  WARNING: no points inside the square. Use --center to move it (see the overview picture).")
        return
    p = np.concatenate(keep)
    hdr = laspy.LasHeader(point_format=3, version="1.2")
    hdr.scales = [0.001, 0.001, 0.001]
    hdr.offsets = [float(np.floor(p[:, 0].min())), float(np.floor(p[:, 1].min())), float(np.floor(p[:, 2].min()))]
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = p[:, 0], p[:, 1], p[:, 2]
    out = OUT / f"{name}.las"
    las.write(out)
    print(f"  saved {out}: {len(p):,} points ({len(p)/SIZE**2:,.0f} per m2)")


for letter, (name, project) in FIELDS.items():
    if only and only != letter:
        continue
    process(letter, name, project)
if "--soy" in sys.argv or only in ("D", "E"):
    process("D/E", SOY[0], SOY[1], crop=False)
print("\nDone. Check the *_overview.png pictures, then run:  python rerun_2025.py")
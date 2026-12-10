r"""
Profile-view (side-view) pictures of the LiDAR point cloud at Luke's 5 tag locations (11/18 scans),
for the paper figure: horizontal axis = distance from the tag, vertical axis = height above the ground.

Usage (Miniforge, corn-density-env, inside D:\Christian\ForestNet\CornField):
    python profile_views.py
    python profile_views.py --dir ns            (slice runs south-north instead of west-east)
    python profile_views.py --half 10 --width 2 (slice length each side of the tag / slice thickness, meters)

Reads:  data\trees_1118_A.las ... data\trees_1118_E.las   (same files as run_tags.py)
Saves in data\profiles\:
    profile_A_ew.png / .pdf ... profile_E_ew.png / .pdf   one tall picture per location (600 dpi png + pdf)
    profiles_all_ew.png / .pdf                           all 5 side by side, sorted most open -> most dense

How it works:
  1. Converts the tag's lat/lon to the scan's UTM meters (same formula as ground_density.py).
  2. Keeps a thin slice through the tag: --width m thick (default 2 m), --half m to each side (default 10 m,
     the same as the 10 m circle).
  3. Height above ground: same ground method as ground_density.py (lowest point per 1 m cell + 7x7 grey
     opening), so the ground sits at 0 m and all 5 locations share one height scale.
  4. Points within 0.2 m of the ground are orange (counted as ground), everything else green by height.
"""
import sys
import csv
from pathlib import Path
import numpy as np
import laspy
from scipy.ndimage import grey_opening, minimum_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

TAGS = {  # Luke, 11/18 (lat, lon)
    "A": (40.1299282, -88.1473646),
    "B": (40.12940447, -88.14754453),
    "C": (40.1292752, -88.14767577),
    "D": (40.12925223, -88.14701933),
    "E": (40.12970273, -88.14561297),
}
DATA = Path("data")
OUT = DATA / "profiles"


def arg(name, default, cast=float):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


HALF = arg("--half", 10.0)        # meters each side of the tag
WIDTH = arg("--width", 2.0)       # slice thickness (meters)
DIR = arg("--dir", "ew", str).lower()
THR, CELL, WIN = 0.2, 1.0, 7      # same as ground_density.py
MAXPTS = 400_000                  # points drawn per picture (random subset if more; keeps files light)
if DIR not in ("ew", "ns"):
    sys.exit("--dir must be ew or ns")


def utm_from_latlon(lat, lon):
    """WGS84 lat/lon -> UTM easting/northing (meters). Same formula as ground_density.py."""
    a, f_ = 6378137.0, 1 / 298.257223563
    e2 = f_ * (2 - f_); ep2 = e2 / (1 - e2); k0 = 0.9996
    zone = int((lon + 180) // 6) + 1
    lon0 = np.radians((zone - 1) * 6 - 180 + 3)
    phi, lam = np.radians(lat), np.radians(lon)
    N = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    T, C = np.tan(phi) ** 2, ep2 * np.cos(phi) ** 2
    A = np.cos(phi) * (lam - lon0)
    M = a * ((1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * phi
             - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * np.sin(2 * phi)
             + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * np.sin(4 * phi)
             - (35 * e2**3 / 3072) * np.sin(6 * phi))
    E = k0 * N * (A + (1 - T + C) * A**3 / 6 + (5 - 18 * T + T**2 + 72 * C - 58 * ep2) * A**5 / 120) + 500000.0
    Nn = k0 * (M + N * np.tan(phi) * (A**2 / 2 + (5 - T + 9 * C + 4 * C**2) * A**4 / 24
                                      + (61 - 58 * T + T**2 + 600 * C - 330 * ep2) * A**6 / 720))
    return E, Nn


def slice_at_tag(las_path, lat, lon):
    las = laspy.read(las_path)
    x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
    tx, ty = utm_from_latlon(lat, lon)
    if not (x.min() <= tx <= x.max() and y.min() <= ty <= y.max()):
        print(f"  WARNING: tag is OUTSIDE this scan (x {tx:.1f}, y {ty:.1f}). Is the .las in UTM zone 16N?")
        return None
    # local area around the tag (big enough for the 7 m ground window at the slice ends)
    pad = HALF + WIN + 2
    keep = (np.abs(x - tx) <= pad) & (np.abs(y - ty) <= pad)
    x, y, z = x[keep], y[keep], z[keep]
    # ground surface, same method as ground_density.py
    ix = ((x - x.min()) / CELL).astype(int); iy = ((y - y.min()) / CELL).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    cid = iy * nx + ix
    zmin = np.full(nx * ny, np.inf); np.minimum.at(zmin, cid, z)
    has = (np.bincount(cid, minlength=nx * ny) > 0).reshape(ny, nx)
    zmin = zmin.reshape(ny, nx)
    fill_val = zmin[has].max()
    g = grey_opening(np.where(has, zmin, fill_val), size=(WIN, WIN))
    g = np.where(has, g, minimum_filter(np.where(has, zmin, np.inf), size=WIN))
    hag = z - g.ravel()[cid]
    # thin slice through the tag
    along, across = (x - tx, y - ty) if DIR == "ew" else (y - ty, x - tx)
    s = (np.abs(across) <= WIDTH / 2) & (np.abs(along) <= HALF)
    print(f"  tag x {tx:.2f}, y {ty:.2f}; slice {2*HALF:g} m long x {WIDTH:g} m thick: {s.sum():,} points")
    return along[s], hag[s]


def draw(ax, d, h, ymax, title=None, ylabel=True):
    if len(d) > MAXPTS:
        pick = np.random.default_rng(0).choice(len(d), MAXPTS, replace=False)
        d, h = d[pick], h[pick]
    order = np.argsort(h)                       # tall points drawn last
    d, h = d[order], h[order]
    gr = h < THR
    greens = LinearSegmentedColormap.from_list("g", ["#c7e9c0", "#41ab5d", "#00441b"])
    ax.scatter(d[~gr], h[~gr], c=h[~gr], cmap=greens, vmin=0, vmax=ymax, s=0.15, linewidths=0, rasterized=True)
    ax.scatter(d[gr], h[gr], c="#ff7f0e", s=0.25, linewidths=0, rasterized=True)
    ax.plot(0, 0, marker="^", color="red", markersize=7, clip_on=False, zorder=5)   # tag position
    ax.set_xlim(-HALF, HALF); ax.set_ylim(-0.5, ymax)
    ax.set_xlabel("Distance from tag (m)" + (" W-E" if DIR == "ew" else " S-N"), fontsize=8)
    if ylabel:
        ax.set_ylabel("Height above ground (m)", fontsize=8)
    ax.tick_params(labelsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if title:
        ax.set_title(title, fontsize=9)


# order: most open -> most dense, from run_tags.py results if they exist
order = list(TAGS)
res = DATA / "tags_1118_results.csv"
frac = {}
if res.exists():
    with open(res) as fh:
        for row in csv.DictReader(fh):
            frac[row["location"]] = float(row["ground_fraction"])
    order = sorted([k for k in TAGS if k in frac], key=lambda k: -frac[k]) + [k for k in TAGS if k not in frac]
    print("Order (most open -> most dense, ground fraction from tags_1118_results.csv): " + ", ".join(order))

slices = {}
for loc in order:
    p = DATA / f"trees_1118_{loc}.las"
    if not p.exists():
        print(f"{loc}: {p} not found, skipped")
        continue
    print(f"Location {loc}:")
    r = slice_at_tag(p, *TAGS[loc])
    if r is not None and len(r[0]):
        slices[loc] = r
if not slices:
    sys.exit("No profiles made.")

# one shared height scale for all locations (rounded up to the next 2 m)
top = max(np.percentile(h, 99.9) for _, h in slices.values())
ymax = float(np.ceil((top + 0.3) / 2) * 2)
print(f"Shared height scale: 0 to {ymax:g} m")

OUT.mkdir(exist_ok=True)
for loc, (d, h) in slices.items():
    fig, ax = plt.subplots(figsize=(2.4, 4.8))
    draw(ax, d, h, ymax, title=f"Location {loc}")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"profile_{loc}_{DIR}.{ext}", dpi=600)
    plt.close(fig)
    pct = f", ground fraction {100*frac[loc]:.1f}%" if loc in frac else ""
    print(f"Saved {OUT / f'profile_{loc}_{DIR}.png'} (+ .pdf){pct}")

locs = list(slices)
fig, axes = plt.subplots(1, len(locs), figsize=(2.0 * len(locs), 4.6), sharey=True)
axes = np.atleast_1d(axes)
for i, (ax, loc) in enumerate(zip(axes, locs)):
    t = f"Location {loc}" + (f"\n({100*frac[loc]:.1f}% ground)" if loc in frac else "")
    draw(ax, *slices[loc], ymax, title=t, ylabel=(i == 0))
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"profiles_all_{DIR}.{ext}", dpi=600)
print(f"Saved {OUT / f'profiles_all_{DIR}.png'} (+ .pdf)")
r"""
Ground points per m^2 for a tree plot (for Luke's radar density paper).

Usage (Miniforge, corn-density-env, inside D:\Christian\ForestNet\CornField):
    python ground_density.py G:\Christian\las_new\trees_1029.las
    python ground_density.py trees.las --thr 0.2 --cell 1.0 --win 7
    python ground_density.py trees.las --tag 40.129956324559 -88.14733142024777 --radius 10
      (--tag LAT LON marks the radar tag with a red star + circle and reports ground points within --radius m)

What it does:
  1. Splits the plot into square cells (default 1 m).
  2. Finds the ground surface: lowest point in each cell, then a "grey opening"
     over a window (default 7 x 7 m) so cells fully under a tree crown take the
     ground level from nearby gaps instead of from a branch.
  3. A point counts as GROUND if it is within --thr meters (default 0.2 m) of that surface.
  4. If DJI Terra already classified ground (LAS class 2), it also reports that count.
Prints, for the whole file:
  ground points per m2, all points per m2, ground fraction (= ground / all points),
  and the same numbers for thresholds 0.1 / 0.2 / 0.3 m so you can see how sensitive it is.
Saves next to the .las:
  <name>_ground_summary.txt   the numbers above
  <name>_ground_map.png       top view: ground fraction per cell
  <name>_ground_views.png     top + side view, GROUND POINTS IN ORANGE, everything else green by height
  <name>_ground_3d.html       interactive 3D view (open in Chrome, drag to rotate), ground in orange
  <name>_ground_colored.las   full point cloud with ground = orange, other = green (open in CloudCompare or Terra)

Why also ground FRACTION: points per m2 change with flight height and speed
(our 7/10 thinning test: 40% of the points -> LAI 4.71 to 2.15). Ground fraction
(ground / all points) cancels that out, so plots flown differently can still be compared.
"""
import sys
from pathlib import Path
import numpy as np
import laspy
from scipy.ndimage import grey_opening, minimum_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def arg(name, default):
    return float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


if len(sys.argv) < 2:
    print(__doc__)
    sys.exit(1)

f = Path(sys.argv[1])
cell, thr, win = arg("--cell", 1.0), arg("--thr", 0.2), int(arg("--win", 7))
max3d = int(arg("--max3d", 150000))   # points shown in the 3D html (speed)

las = laspy.read(f)
x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
cls = np.asarray(las.classification) if "classification" in las.point_format.dimension_names else None
print(f"{f.name}: {len(x):,} points")


def utm_from_latlon(lat, lon):
    """WGS84 lat/lon -> UTM easting/northing (meters), standard Transverse Mercator series."""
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
    return E, Nn, zone


# coordinate system of the scan (decides which way is north and where the tag goes)
crs_name = None
try:
    crs = las.header.parse_crs()
    crs_name = crs.name if crs is not None else None
except Exception:
    crs = None
print(f"Coordinate system: {crs_name or 'not stored in file (assuming UTM, meters)'}")
if np.ptp(x) < 1 and np.ptp(y) < 1:
    print("WARNING: x/y look like degrees, not meters. Export the .las from Terra in a projected (UTM) system.")
print("Pictures: x = east, y = north (north is up), if the scan is in UTM like Terra's default.")

# optional tag: --tag LAT LON  (+ --radius, default 10 m)
tag = None
if "--tag" in sys.argv:
    j = sys.argv.index("--tag")
    tlat, tlon = float(sys.argv[j + 1]), float(sys.argv[j + 2])
    radius = arg("--radius", 10.0)
    try:
        from pyproj import Transformer
        tr_ = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        tx, ty = tr_.transform(tlon, tlat)
        how = f"converted with pyproj to {crs_name}"
    except Exception:
        tx, ty, zone = utm_from_latlon(tlat, tlon)
        how = f"converted with the built-in UTM formula (zone {zone}N)"
    inside = (x.min() <= tx <= x.max()) and (y.min() <= ty <= y.max())
    print(f"Tag {tlat}, {tlon} -> x {tx:.2f}, y {ty:.2f} ({how}); "
          f"{'inside the scan' if inside else 'WARNING: OUTSIDE the scan, coordinate system may differ'}")
    tag = (tx, ty, radius)

# optional crop: --box x0 x1 y0 y1  (meters from the scan's lower-left corner, same axes as the pictures)
if "--box" in sys.argv:
    i = sys.argv.index("--box")
    x0, x1, y0, y1 = (float(v) for v in sys.argv[i + 1:i + 5])
    lx, ly = x - x.min(), y - y.min()
    keep = (lx >= x0) & (lx <= x1) & (ly >= y0) & (ly <= y1)
    las.points = las.points[keep]
    x, y, z = x[keep], y[keep], z[keep]
    cls = cls[keep] if cls is not None else None
    f = f.with_name(f"{f.stem}_box{x0:g}-{x1:g}x{y0:g}-{y1:g}.las")   # outputs get their own names
    print(f"Cropped to x {x0:g}-{x1:g} m, y {y0:g}-{y1:g} m: {len(x):,} points kept")

ix = ((x - x.min()) / cell).astype(int)
iy = ((y - y.min()) / cell).astype(int)
nx, ny = ix.max() + 1, iy.max() + 1
cid = iy * nx + ix

# lowest point per cell
zmin = np.full(nx * ny, np.inf)
np.minimum.at(zmin, cid, z)
count = np.bincount(cid, minlength=nx * ny).reshape(ny, nx)
zmin = zmin.reshape(ny, nx)
has = count > 0

# ground surface: grey opening removes "bumps" (crowns) smaller than the window
filled = np.where(has, zmin, np.nan)
fill_val = np.nanmax(filled)
g = grey_opening(np.where(has, zmin, fill_val), size=(win, win))
# cells with no points at all: use the lowest nearby value
g = np.where(has, g, minimum_filter(np.where(has, zmin, np.inf), size=win))

hag = z - g.ravel()[cid]          # height above ground for every point
area = has.sum() * cell * cell

lines = [f"File: {f}", f"Points: {len(x):,}", f"Area with points: {area:,.0f} m2 (cell {cell} m, window {win} cells)",
         f"All points per m2: {len(x)/area:,.1f}", ""]
for t in (0.1, 0.2, 0.3):
    n = int((hag < t).sum())
    lines.append(f"thr {t:.1f} m: ground points per m2 = {n/area:,.1f}   ground fraction = {n/len(x):.4f}")
if cls is not None and (cls == 2).any():
    n2 = int((cls == 2).sum())
    lines.append(f"Terra class 2 (ground): ground points per m2 = {n2/area:,.1f}   ground fraction = {n2/len(x):.4f}")
else:
    lines.append("No Terra ground class (class 2) in this file.")
if tag is not None:
    tx, ty, radius = tag
    near = np.hypot(x - tx, y - ty) <= radius
    # area inside the circle that actually has points (cell centers inside the circle)
    cx = (np.arange(nx) + 0.5) * cell + x.min(); cy = (np.arange(ny) + 0.5) * cell + y.min()
    CX, CY = np.meshgrid(cx, cy)
    in_circle = np.hypot(CX - tx, CY - ty) <= radius
    area_c = (in_circle & has).sum() * cell * cell
    cover = (in_circle & has).sum() / max(in_circle.sum(), 1) if in_circle.sum() else 0
    full_circle = np.pi * radius**2
    lines += ["", f"Within {radius:g} m of the tag ({tag[0]:.2f}, {tag[1]:.2f}): circle area {full_circle:,.0f} m2, "
              f"area with points {area_c:,.0f} m2 ({100*min(cover,1):.0f}% of the circle inside the scan)"]
    n_all = int(near.sum())
    lines.append(f"  All points: {n_all:,}  ({n_all/max(area_c,1):,.1f} per m2)")
    for t in (0.1, 0.2, 0.3):
        n = int((near & (hag < t)).sum())
        lines.append(f"  thr {t:.1f} m: ground points per m2 = {n/max(area_c,1):,.1f}   ground fraction = {n/max(n_all,1):.4f}")
out = "\n".join(lines)
print("\n" + out)
(f.parent / f"{f.stem}_ground_summary.txt").write_text(out + "\n")

# map of ground fraction per cell at the chosen threshold
gcount = np.bincount(cid[hag < thr], minlength=nx * ny).reshape(ny, nx)
frac = np.where(has, gcount / np.maximum(count, 1), np.nan)
fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
im = ax.imshow(frac, origin="lower", cmap="viridis", vmin=0, vmax=1,
               extent=[0, nx * cell, 0, ny * cell])
fig.colorbar(im, ax=ax, label=f"Ground fraction (points within {thr} m of ground)")
def mark_tag(ax):
    if tag is None: return
    rx, ry = tag[0] - x.min(), tag[1] - y.min()
    ax.add_patch(plt.Circle((rx, ry), tag[2], fill=False, ec="red", lw=1.5, ls="--", zorder=5))
    ax.plot(rx, ry, marker="*", ms=18, mfc="red", mec="white", zorder=6, label=f"tag ({tag[2]:g} m circle)")
    ax.legend(loc="upper right", fontsize=8)
mark_tag(ax)
ax.set_xlabel("m"); ax.set_ylabel("m"); ax.set_title(f"{f.stem}: ground fraction per {cell:g} m cell", loc="left")
fig.tight_layout(); fig.savefig(f.parent / f"{f.stem}_ground_map.png")

# ---------- visual check: ground points in orange ----------
isg = hag < thr
base = f.parent / f.stem
rng = np.random.default_rng(0)
hnorm = np.clip(hag / max(np.percentile(hag, 99), 1e-6), 0, 1)

# 1) top + side view PNG
k = rng.choice(len(x), size=min(len(x), 400000), replace=False)
fig, axs = plt.subplots(1, 2, figsize=(14, 6), dpi=150, gridspec_kw={"width_ratios": [1, 1.4]})
for ax, (a, b, la, lb) in zip(axs, [(x, y, "x (m)", "y (m)"), (x, z, "x (m)", "height (m)")]):
    kk = k[~isg[k]]; kg = k[isg[k]]
    off = y.min() if b is y else z.min()
    # top view: trees drawn on top (orange shows only where the ground is open); side view: ground on top
    zt, zg = (2, 1) if b is y else (1, 2)
    ax.scatter(a[kk] - x.min(), b[kk] - off, s=0.2, c=hnorm[kk], cmap="Greens", vmin=-0.3, vmax=1, rasterized=True, zorder=zt)
    ax.scatter(a[kg] - x.min(), b[kg] - off, s=0.3, c="#ff7f0e", rasterized=True, zorder=zg)
    ax.set_xlabel(la); ax.set_ylabel(lb)
    if b is y: ax.set_aspect("equal")
mark_tag(axs[0])
axs[0].set_title("Top view (orange = counted as ground)", loc="left")
axs[1].set_title(f"Side view (ground = within {thr} m of the ground surface)", loc="left")
fig.tight_layout(); fig.savefig(f"{base}_ground_views.png")

# 2) interactive 3D html (plotly.js from the web, no install needed)
import json
k3 = rng.choice(len(x), size=min(len(x), max3d), replace=False)
def tr(idx, color, name):
    return {"type": "scatter3d", "mode": "markers", "name": name,
            "x": np.round(x[idx] - x.min(), 2).tolist(), "y": np.round(y[idx] - y.min(), 2).tolist(),
            "z": np.round(z[idx] - z.min(), 2).tolist(), "marker": {"size": 1.5, "color": color}}
gi, ni = k3[isg[k3]], k3[~isg[k3]]
traces = [tr(ni, [f"rgb({int(30+60*v)},{int(110+120*v)},{int(40+40*v)})" for v in hnorm[ni]], "trees / other"),
          tr(gi, "#ff7f0e", f"ground (within {thr} m)")]
if tag is not None:
    rx, ry = tag[0] - x.min(), tag[1] - y.min()
    near_g = isg & (np.hypot(x - tag[0], y - tag[1]) <= 2)
    gz = float(np.median(z[near_g]) - z.min()) if near_g.any() else 0.0
    ang = np.linspace(0, 2 * np.pi, 120)
    traces.append({"type": "scatter3d", "mode": "markers", "name": "tag",
                   "x": [rx], "y": [ry], "z": [gz + 0.5], "marker": {"size": 10, "color": "red", "symbol": "diamond"}})
    traces.append({"type": "scatter3d", "mode": "lines", "name": f"{tag[2]:g} m circle",
                   "x": (rx + tag[2] * np.cos(ang)).round(2).tolist(), "y": (ry + tag[2] * np.sin(ang)).round(2).tolist(),
                   "z": [gz + 0.3] * len(ang), "line": {"color": "red", "width": 4}})
layout = {"title": f"{f.stem}: ground points in orange", "paper_bgcolor": "black", "font": {"color": "white"},
          "scene": {"aspectmode": "data", "bgcolor": "black"}, "legend": {"itemsizing": "constant"}}
html = ("<!doctype html><html><head><meta charset='utf-8'><title>Ground points</title>"
        "<script src='https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js'></script></head>"
        "<body style='margin:0;background:black'><div id='p' style='width:100vw;height:100vh'></div><script>"
        f"Plotly.newPlot('p',{json.dumps(traces)},{json.dumps(layout)});</script></body></html>")
open(f"{base}_ground_3d.html", "w").write(html)

# 3) full-resolution colored .las
out_las = las if "red" in las.point_format.dimension_names else laspy.convert(las, point_format_id=3)
r = np.where(isg, 255, (30 + 60 * hnorm)).astype(np.uint16) * 256
gch = np.where(isg, 127, (110 + 120 * hnorm)).astype(np.uint16) * 256
bch = np.where(isg, 14, (40 + 40 * hnorm)).astype(np.uint16) * 256
out_las.red, out_las.green, out_las.blue = r, gch, bch
out_las.write(f"{base}_ground_colored.las")
print(f"Saved next to the .las: {f.stem}_ground_summary.txt, _ground_map.png, _ground_views.png, _ground_3d.html, _ground_colored.las")

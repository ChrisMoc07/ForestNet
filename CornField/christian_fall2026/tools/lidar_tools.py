r"""
lidar_tools.py - one tool for drone LiDAR scans of crops and forests (any field, any forest, any .las file).
Christian Moczarny, iSENS Lab UIUC, Fall 2026. Builds on Benhao Lu's ForestNet crop pipeline.

Run from the Miniforge Prompt (corn-density-env) inside the CornField folder:

    python lidar_tools.py selftest                              check the tool on fake scans with known answers
    python lidar_tools.py check   scan.las                      quick health check of any scan
    python lidar_tools.py ground  scan.las --tag LAT LON --radius 6.1    ground fraction (how open the canopy is)
    python lidar_tools.py layers  scan.las --tag LAT LON --radius 6.1    vegetation by height + understory index
    python lidar_tools.py profile scan.las --tag LAT LON        side view through a spot
    python lidar_tools.py map     scan.las                      canopy height map + canopy cover map (+ QGIS grids)
    python lidar_tools.py thin    scan.las --keep 0.25          copy with randomly removed points (a rough stand-in for sparser scans)
    python lidar_tools.py lai     scan.las                      leaf area index, cube size picked from point density
    python lidar_tools.py crop    field.las --crop corn         Benhao's crop pipeline with all fixes + auto-LAI
    python lidar_tools.py sites   sites.csv                     ground + layers + profiles for many spots at once
    python lidar_tools.py stability sites.csv                   do the numbers change when points are randomly removed? (thinning test)
    python lidar_tools.py report  scan.las --tag LAT LON        one-page summary picture of a scan

sites.csv columns: name,las[,lat,lon,radius,lai_true]   (no lat/lon = the whole file; lai_true = hand-measured LAI)

Spots: --tag LAT LON (GPS, degrees) or --xy X Y (scan coordinates, meters). No spot = the whole scan.
Scans should be exported from DJI Terra in WGS 84 / UTM zone 16N (meters). `check` warns if they are not.
Results go to lidar_tools_out\<scan name>\ (change with --out). Add -h after any command for all its options.
"""
import sys
import os
import io
import re
import csv
import json
import shutil
import argparse
import subprocess
import contextlib
from pathlib import Path
import numpy as np

THR, CELL, WIN = 0.2, 1.0, 7          # ground method defaults (same as ground_density.py)
LAI_K, LAI_MIN_CUBE = 1.76, 0.005    # LAI cube-size rule from lai_density_test.py (2025 fields)
UNDER = (0.5, 3.0)                    # understory band, meters above ground


# ---------------------------------------------------------------- basics
def need(mod):
    try:
        return __import__(mod)
    except ImportError:
        sys.exit(f"This needs the '{mod}' package: conda install -c conda-forge {mod}")


def read_las(path):
    laspy = need("laspy")
    path = Path(path)
    if not path.exists():
        sys.exit(f"File not found: {path}")
    las = laspy.read(path)
    x, y, z = np.asarray(las.x, float), np.asarray(las.y, float), np.asarray(las.z, float)
    if len(x) == 0:
        sys.exit(f"{path.name} has no points.")
    return las, x, y, z


def last_returns(las):
    """Mask of LAST returns (one per laser pulse), or None if the file has no usable return numbers.
    Ground fraction from all returns = share of RETURNS on the ground. Counting only the last return of each pulse
    gives the share of PULSES whose last echo came from the ground, which is closer to 'how much laser got through'."""
    try:
        rn = np.asarray(las.return_number).astype(int)
        nr = np.asarray(las.number_of_returns).astype(int)
    except Exception:
        return None
    if len(rn) == 0 or nr.max() <= 0 or np.all(nr == 0):
        return None
    return (rn == nr) & (nr > 0)


def return_summary(las):
    try:
        nr = np.asarray(las.number_of_returns).astype(int)
    except Exception:
        return None
    if len(nr) == 0 or nr.max() <= 0:
        return None
    return dict(max_returns=int(nr.max()), multi_return_share=float(np.mean(nr > 1)),
                last_return_share=float(np.mean(last_returns(las))))


def crs_of(las):
    try:
        return las.header.parse_crs()
    except Exception:
        return None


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
    return E, Nn, zone


def spot_xy(las, x, y, a):
    """The spot asked for (--tag or --xy) in scan coordinates, or None for the whole scan."""
    if getattr(a, "xy", None):
        tx, ty = a.xy
        how = "scan coordinates"
    elif getattr(a, "tag", None):
        lat, lon = a.tag
        tx = ty = None
        crs = crs_of(las)
        if crs is not None:
            try:
                from pyproj import Transformer
                tx, ty = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
                how = f"GPS -> {crs.name}"
            except Exception:
                tx = None
        if tx is None:
            tx, ty, zone = utm_from_latlon(lat, lon)
            how = f"GPS -> UTM zone {zone}N (built-in formula)"
    else:
        return None
    inside = x.min() <= tx <= x.max() and y.min() <= ty <= y.max()
    print(f"Spot -> x {tx:.2f}, y {ty:.2f} ({how}): " +
          ("inside the scan" if inside else "WARNING: OUTSIDE the scan. Is the .las in WGS 84 / UTM zone 16N?"))
    return tx, ty, inside


def out_dir(a, las_path, sub=""):
    d = Path(a.out) if getattr(a, "out", None) else Path("lidar_tools_out") / Path(las_path).stem
    d = d / sub if sub else d
    d.mkdir(parents=True, exist_ok=True)
    return d


def plt_():
    mpl = need("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def tidy(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def save(fig, path, pdf=True):
    from matplotlib.ticker import FuncFormatter, NullFormatter
    for ax in fig.axes:   # plain numbers on log axes (100, not 10^2)
        for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if scale == "log":
                axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.4g}"))
                axis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    if pdf:
        fig.savefig(Path(path).with_suffix(".pdf"))
    import matplotlib.pyplot as plt
    plt.close(fig)


# ---------------------------------------------------------------- ground (same method as ground_density.py)
def ground_surface(x, y, z, cell=CELL, win=WIN):
    """Height above ground for every point. Ground = lowest point per cell, then a grey opening over win x win
    cells so cells under a crown take the ground level from nearby gaps. Identical to ground_density.py."""
    from scipy.ndimage import grey_opening, minimum_filter
    x0, y0 = x.min(), y.min()
    ix = ((x - x0) / cell).astype(int)
    iy = ((y - y0) / cell).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    cid = iy * nx + ix
    zmin = np.full(nx * ny, np.inf)
    np.minimum.at(zmin, cid, z)
    count = np.bincount(cid, minlength=nx * ny).reshape(ny, nx)
    zmin = zmin.reshape(ny, nx)
    has = count > 0
    fill_val = np.nanmax(np.where(has, zmin, np.nan))
    g = grey_opening(np.where(has, zmin, fill_val), size=(win, win))
    g = np.where(has, g, minimum_filter(np.where(has, zmin, np.inf), size=win))
    hag = z - g.ravel()[cid]
    grid = dict(x0=x0, y0=y0, nx=nx, ny=ny, cell=cell, cid=cid, count=count, has=has, ground=g)
    return hag, grid


def circle(x, y, spot, radius):
    if spot is None:
        return np.ones(len(x), bool)
    return np.hypot(x - spot[0], y - spot[1]) <= radius


def ground_numbers(hag, sel, grid=None, spot=None, radius=None, thr=THR):
    n = int(sel.sum())
    g = int((sel & (hag < thr)).sum())
    if grid is not None and spot is not None:
        c = grid["cell"]
        cx = (np.arange(grid["nx"]) + 0.5) * c + grid["x0"]
        cy = (np.arange(grid["ny"]) + 0.5) * c + grid["y0"]
        CX, CY = np.meshgrid(cx, cy)
        inc = np.hypot(CX - spot[0], CY - spot[1]) <= radius
        area = (inc & grid["has"]).sum() * c * c
        covered = min(area / (np.pi * radius * radius), 1.0)   # share of the FULL circle that has scan points
    elif grid is not None:
        area = grid["has"].sum() * grid["cell"] ** 2
        covered = 1.0
    else:
        area, covered = np.nan, np.nan
    return dict(points=n, ground_points=g, ground_fraction=g / n if n else np.nan, area_m2=area,
                points_per_m2=n / area if area else np.nan, ground_per_m2=g / area if area else np.nan,
                circle_covered=covered)


# ---------------------------------------------------------------- layers / understory (new)
def layer_numbers(hag, sel, under=UNDER, thr=THR, edges=(0.5, 3.0, 10.0)):
    """Vegetation by height, from the laser returns above one spot.
    P(h) = share of returns at or below height h (how much of the laser got down to h).
    Understory interception = 1 - P(0.5)/P(3): of the laser that reached 3 m, the share stopped by 0.5-3 m plants.
    Understory index = -ln(P(0.5)/P(3)) (like an optical depth; 0 = no understory). Both are ratios of returns, so
    like the ground fraction they should not depend on how many points there are (flight height)."""
    h = hag[sel]
    n = max(len(h), 1)
    lo, hi = under
    n_hi, n_lo = int((h < hi).sum()), int((h < lo).sum())
    t = n_lo / n_hi if n_hi else np.nan
    bands = [("ground", -np.inf, thr), ("near ground", thr, edges[0])]
    e = list(edges)
    for i in range(len(e) - 1):
        bands.append((f"{e[i]:g}-{e[i+1]:g} m", e[i], e[i + 1]))
    bands.append((f"above {e[-1]:g} m", e[-1], np.inf))
    shares = {name: float(((h >= a) & (h < b)).sum()) / n for name, a, b in bands}
    gf = float((h < thr).sum()) / len(h) if len(h) else np.nan
    return dict(ground_fraction=gf, n_below_3m=n_hi, lai_gap=(-np.log(gf) / 0.5 if gf > 0 else np.nan),
                understory_interception=(1 - t) if t == t else np.nan,
                understory_index=(-np.log(t) if t and t == t and t > 0 else np.nan),
                returns_below_3m=n_hi / n, top_height_p98=float(np.percentile(h, 98)) if len(h) else np.nan,
                shares=shares)


def foliage_profile(hag, sel, step=0.5, thr=THR):
    """MacArthur-Horn style profile: vegetation density per height bin = ln(P(top)/P(bottom)) / step."""
    h = hag[sel]
    if len(h) == 0:
        return np.array([]), np.array([])
    top = max(np.percentile(h, 99.5), thr + step)
    edges = np.arange(thr, top + step, step)
    P = np.array([(h < e).sum() for e in edges], float) / len(h)
    dens = np.where((P[:-1] > 0) & (P[1:] > 0), np.log(P[1:] / np.maximum(P[:-1], 1e-12)) / step, np.nan)
    return (edges[:-1] + edges[1:]) / 2, dens


# ---------------------------------------------------------------- LAI (Benhao's method, any scan)
def remove_ground_adaptive(x, y, z, grid_size=1.0, bottom_percentile=15.0):
    """Benhao's remove_ground_adaptive (leaf_density_estimator.py), same result, done per cell without loops."""
    if len(x) == 0:
        return x, y, z
    x_min, y_min = x.min(), y.min()
    nx = max(1, int(np.ceil((x.max() - x_min) / grid_size))); ny = max(1, int(np.ceil((y.max() - y_min) / grid_size)))
    ix = np.clip(((x - x_min) / grid_size).astype(int), 0, nx - 1)
    iy = np.clip(((y - y_min) / grid_size).astype(int), 0, ny - 1)
    c = ix.astype(np.int64) * ny + iy
    lo = np.full(nx * ny, np.inf, dtype=z.dtype); hi = np.full(nx * ny, -np.inf, dtype=z.dtype)
    np.minimum.at(lo, c, z); np.maximum.at(hi, c, z)
    thr = lo[c] + (hi[c] - lo[c]) * (bottom_percentile / 100.0)
    keep = z > thr
    return x[keep], y[keep], z[keep]


def lai_voxel(x, y, z, v, G=0.5):
    """Benhao's voxel Beer-Lambert LAI (voxelize + gap probability + LAD), counting filled cubes per layer.
    Returns nan (not a crash) when there is nothing to measure: no points, or a scan with no width or no height."""
    if len(x) < 2 or np.ptp(x) < v or np.ptp(y) < v or np.ptp(z) < v:
        return float("nan")
    x_min, y_min, z_min = x.min(), y.min(), z.min()
    nx = int(np.ceil((x.max() - x_min) / v)); ny = int(np.ceil((y.max() - y_min) / v))
    nz = int(np.ceil((z.max() - z_min) / v))
    ix = np.clip(((x - x_min) / v).astype(int), 0, nx - 1).astype(np.int64)
    iy = np.clip(((y - y_min) / v).astype(int), 0, ny - 1).astype(np.int64)
    iz = np.clip(((z - z_min) / v).astype(int), 0, nz - 1).astype(np.int64)
    filled = np.unique((iz * nx + ix) * ny + iy)
    occ = np.bincount(filled // (nx * ny), minlength=nz) / (nx * ny)
    p = np.ones(nz)
    for k in range(nz - 2, -1, -1):
        p[k] = p[k + 1] * (1.0 - occ[k])
    p = np.clip(p, 1e-6, 1.0)
    lad = np.zeros(nz)
    for k in range(nz - 1):
        lad[k] = (1.0 / G) * (np.log(p[k + 1]) - np.log(p[k])) / v
    lad[lad < 0] = 0
    if nz > 1:
        lad[-1] = lad[-2]
    return float(np.sum(lad) * v)


def lai_of_points(x, y, z, cube=None, k=LAI_K, min_cube=LAI_MIN_CUBE):
    """LAI like Benhao's leaf_density_estimator.py. Points are float32 like his reader; GPS-size coordinates are
    first moved to a local corner (float32 can't hold them to the cm). Cube size: given, or from the rule."""
    if abs(x.min()) > 10000 or abs(y.min()) > 10000:
        x, y, z = x - np.floor(x.min()), y - np.floor(y.min()), z - np.floor(z.min())
    x, y, z = x.astype(np.float32), y.astype(np.float32), z.astype(np.float32)
    if len(x) < 10:
        return float("nan"), cube or float("nan"), float("nan")
    area = float((x.max() - x.min()) * (y.max() - y.min()))
    if area <= 0:                       # all points on a line: no area to put leaves on
        return float("nan"), cube or float("nan"), float("nan")
    dens = len(x) / area
    v = cube if cube else max(float(np.sqrt(k / dens)), min_cube)
    xg, yg, zg = remove_ground_adaptive(x, y, z)
    return lai_voxel(xg, yg, zg, v), v, dens


# ---------------------------------------------------------------- drawing helpers
def draw_profile(ax, along, h, half, ymax, title=None, label="Distance from spot (m)"):
    from matplotlib.colors import LinearSegmentedColormap
    if len(along) > 400_000:
        pick = np.random.default_rng(0).choice(len(along), 400_000, replace=False)
        along, h = along[pick], h[pick]
    o = np.argsort(h); along, h = along[o], h[o]
    gr = h < THR
    greens = LinearSegmentedColormap.from_list("g", ["#c7e9c0", "#41ab5d", "#00441b"])
    ax.scatter(along[~gr], h[~gr], c=h[~gr], cmap=greens, vmin=0, vmax=ymax, s=0.15, linewidths=0, rasterized=True)
    ax.scatter(along[gr], h[gr], c="#ff7f0e", s=0.25, linewidths=0, rasterized=True)
    ax.plot(0, 0, marker="^", color="red", markersize=7, clip_on=False, zorder=5)
    ax.set_xlim(-half, half); ax.set_ylim(-0.5, ymax)
    ax.set_xlabel(label, fontsize=8); ax.set_ylabel("Height above ground (m)", fontsize=8)
    ax.tick_params(labelsize=7); tidy(ax)
    if title:
        ax.set_title(title, fontsize=9)


def slice_pts(x, y, hag, spot, half, width, direction):
    cx, cy = (spot[0], spot[1]) if spot else ((x.min() + x.max()) / 2, (y.min() + y.max()) / 2)
    along, across = (x - cx, y - cy) if direction == "ew" else (y - cy, x - cx)
    s = (np.abs(across) <= width / 2) & (np.abs(along) <= half)
    return along[s], hag[s]


def write_asc(path, arr, x0, y0, cell, crs=None):
    """ESRI ASCII grid (opens in QGIS / ArcGIS), row 0 = north."""
    a = np.where(np.isfinite(arr), arr, -9999.0)[::-1]
    with open(path, "w") as fh:
        fh.write(f"ncols {a.shape[1]}\nnrows {a.shape[0]}\nxllcorner {x0:.3f}\nyllcorner {y0:.3f}\n"
                 f"cellsize {cell}\nNODATA_value -9999\n")
        np.savetxt(fh, a, fmt="%.3f")
    if crs is not None:
        try:
            Path(path).with_suffix(".prj").write_text(crs.to_wkt())
        except Exception:
            pass


def maps(x, y, hag, cell):
    ix = ((x - x.min()) / cell).astype(int); iy = ((y - y.min()) / cell).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    cid = iy * nx + ix
    chm = np.full(nx * ny, -np.inf); np.maximum.at(chm, cid, hag)
    n = np.bincount(cid, minlength=nx * ny)
    up = np.bincount(cid[hag > 2.0], minlength=nx * ny)
    chm = np.where(n > 0, np.maximum(chm, 0), np.nan).reshape(ny, nx)
    cover = np.where(n > 0, up / np.maximum(n, 1), np.nan).reshape(ny, nx)
    return chm, cover


# ---------------------------------------------------------------- commands
def cmd_check(a):
    las, x, y, z = read_las(a.las)
    crs = crs_of(las)
    area = (x.max() - x.min()) * (y.max() - y.min())
    hag, grid = ground_surface(x, y, z)
    covered = grid["has"].sum() * CELL * CELL
    dens = len(x) / covered
    print(f"\n{Path(a.las).name}")
    print(f"  points:              {len(x):,}")
    print(f"  size:                {x.max()-x.min():.1f} m x {y.max()-y.min():.1f} m ({covered:,.0f} m2 with points)")
    print(f"  points per m2:       {dens:,.0f}")
    print(f"  height above ground: median {np.median(hag):.2f} m, top (98%) {np.percentile(hag, 98):.2f} m")
    print(f"  ground fraction:     {100*np.mean(hag < THR):.2f}% of points within {THR} m of the ground")
    print(f"  coordinate system:   {crs.name if crs is not None else 'not stored in the file'}")
    print(f"  LAI cube size (rule): {100*max(np.sqrt(LAI_K/dens), LAI_MIN_CUBE):.2f} cm")
    rs = return_summary(las)
    if rs:
        lr = last_returns(las)
        print(f"  laser returns:       up to {rs['max_returns']} per pulse; {100*rs['multi_return_share']:.1f}% of points "
              f"come from pulses with more than one return")
        print(f"  pulse-based ground fraction (last returns only): {100*np.mean(hag[lr] < THR):.2f}%")
    else:
        print("  laser returns:       no return numbers in this file (only the all-returns ground fraction is possible)")
    ok = True
    if np.ptp(x) < 1 and np.ptp(y) < 1:
        print("  WARNING: x/y look like degrees. Export from Terra in WGS 84 / UTM zone 16N (meters)."); ok = False
    elif abs(x.min()) < 10000 and abs(y.min()) < 10000:
        print("  WARNING: small x/y numbers: probably Terra's 'Arbitrary'/local coordinates. GPS spots (--tag) won't "
              "line up. Fine for crops (no tags); for tree tags export in WGS 84 / UTM zone 16N."); ok = False
    elif not (166000 <= x.min() <= 834000):
        print("  WARNING: x is outside the normal UTM range; check the coordinate system."); ok = False
    if dens < 100:
        print("  WARNING: very few points per m2; was the flight very high or the export thinned?"); ok = False
    print("  looks good" if ok else "  (see warnings above)")


def cmd_ground(a):
    las, x, y, z = read_las(a.las)
    spot = spot_xy(las, x, y, a)
    hag, grid = ground_surface(x, y, z, a.cell, a.win)
    sel = circle(x, y, spot, a.radius)
    r = ground_numbers(hag, sel, grid, spot, a.radius, a.thr)
    where = f"within {a.radius:g} m of the spot" if spot else "whole scan"
    lines = [f"File: {a.las}", f"Area: {where}", f"Points: {r['points']:,}  ({r['points_per_m2']:,.1f} per m2)",
             f"Ground (within {a.thr} m of the ground surface): {r['ground_points']:,} points, "
             f"{r['ground_per_m2']:,.1f} per m2",
             f"GROUND FRACTION: {100*r['ground_fraction']:.2f}%"]
    lr = last_returns(las)
    if lr is not None:
        sl = sel & lr
        lines.append(f"Pulse-based ground fraction (last return of each pulse): "
                     f"{100*np.mean(hag[sl] < a.thr) if sl.any() else float('nan'):.2f}%  ({int(sl.sum()):,} pulses)")
    if spot:
        lines.append(f"Circle covered by the scan: {100*r['circle_covered']:.0f}%" +
                     ("  WARNING: part of the circle is outside the scan" if r["circle_covered"] < 0.98 else ""))
    for t in (0.1, 0.2, 0.3):
        lines.append(f"  (cutoff {t} m: {100*np.mean(hag[sel] < t):.2f}%)")
    txt = "\n".join(lines); print("\n" + txt)
    d = out_dir(a, a.las)
    (d / "ground_summary.txt").write_text(txt + "\n")
    plt = plt_()
    gc = np.bincount(grid["cid"][hag < a.thr], minlength=grid["nx"] * grid["ny"]).reshape(grid["ny"], grid["nx"])
    frac = np.where(grid["has"], gc / np.maximum(grid["count"], 1), np.nan)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(frac, origin="lower", cmap="viridis", vmin=0, vmax=1,
                   extent=[0, grid["nx"] * a.cell, 0, grid["ny"] * a.cell])
    fig.colorbar(im, ax=ax, label="Ground fraction per cell")
    if spot:
        ax.add_patch(plt.Circle((spot[0] - x.min(), spot[1] - y.min()), a.radius, fill=False, ec="red", ls="--"))
        ax.plot(spot[0] - x.min(), spot[1] - y.min(), "r*", ms=14)
    ax.set_xlabel("m (east)"); ax.set_ylabel("m (north)")
    ax.set_title(f"{Path(a.las).stem}: ground fraction {100*r['ground_fraction']:.2f}% ({where})", fontsize=9)
    save(fig, d / "ground_map.png", pdf=False)
    print(f"Saved {d / 'ground_summary.txt'} and ground_map.png")
    return r


def cmd_layers(a):
    las, x, y, z = read_las(a.las)
    spot = spot_xy(las, x, y, a)
    hag, grid = ground_surface(x, y, z)
    sel = circle(x, y, spot, a.radius)
    L = layer_numbers(hag, sel)
    where = f"within {a.radius:g} m of the spot" if spot else "whole scan"
    lines = [f"File: {a.las}", f"Area: {where}, {int(sel.sum()):,} points",
             f"Ground fraction (canopy openness):       {100*L['ground_fraction']:.2f}%",
             f"Laser returns that reached below 3 m:     {100*L['returns_below_3m']:.1f}%",
             f"Understory interception (0.5-3 m):        {100*L['understory_interception']:.1f}% of what reached 3 m",
             f"Understory index -ln(P0.5/P3):            {L['understory_index']:.3f}",
             f"Canopy top (98th percentile):             {L['top_height_p98']:.1f} m",
             f"LAI from gap fraction -ln(GF)/0.5:        {L['lai_gap']:.2f} (for crops / leaf-on canopy)",
             "Share of returns by height:"]
    lines += [f"  {k:<14}{100*v:6.1f}%" for k, v in L["shares"].items()]
    txt = "\n".join(lines); print("\n" + txt)
    d = out_dir(a, a.las)
    (d / "layers_summary.txt").write_text(txt + "\n")
    hh, dens = foliage_profile(hag, sel)
    plt = plt_()
    fig, ax = plt.subplots(figsize=(4, 5))
    ax.plot(dens, hh, color="#2e7d32", lw=2)
    ax.axhspan(*UNDER, color="#ffb74d", alpha=0.25, label="understory 0.5-3 m")
    ax.set_xlabel("Vegetation density (relative, per m)"); ax.set_ylabel("Height above ground (m)")
    ax.set_title(f"{Path(a.las).stem}: vegetation by height", fontsize=9); ax.legend(fontsize=7, frameon=False)
    tidy(ax); save(fig, d / "layers_profile.png")
    print(f"Saved {d / 'layers_summary.txt'} and layers_profile.png")
    return L


def cmd_profile(a):
    las, x, y, z = read_las(a.las)
    spot = spot_xy(las, x, y, a)
    hag, _ = ground_surface(x, y, z)
    along, h = slice_pts(x, y, hag, spot, a.half, a.width, a.dir)
    print(f"Slice {2*a.half:g} m long x {a.width:g} m thick ({a.dir.upper()}): {len(along):,} points")
    ymax = a.ymax or max(1.0, float(np.percentile(h, 99.5)) * 1.1 if len(h) else 1.0)
    plt = plt_()
    fig, ax = plt.subplots(figsize=(4.5, 4))
    draw_profile(ax, along, h, a.half, ymax, Path(a.las).stem,
                 "Distance from spot (m) " + ("W-E" if a.dir == "ew" else "S-N"))
    d = out_dir(a, a.las)
    save(fig, d / f"profile_{a.dir}.png")
    print(f"Saved {d / f'profile_{a.dir}.png'} (+ .pdf)")


def cmd_map(a):
    las, x, y, z = read_las(a.las)
    hag, _ = ground_surface(x, y, z)
    chm, cover = maps(x, y, hag, a.cell)
    d = out_dir(a, a.las)
    crs = crs_of(las)
    write_asc(d / "canopy_height.asc", chm, x.min(), y.min(), a.cell, crs)
    write_asc(d / "canopy_cover.asc", cover, x.min(), y.min(), a.cell, crs)
    plt = plt_()
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
    ext = [0, chm.shape[1] * a.cell, 0, chm.shape[0] * a.cell]
    im = axs[0].imshow(chm, origin="lower", cmap="viridis", extent=ext)
    fig.colorbar(im, ax=axs[0], label="Canopy height (m)")
    im = axs[1].imshow(100 * cover, origin="lower", cmap="Greens", vmin=0, vmax=100, extent=ext)
    fig.colorbar(im, ax=axs[1], label="Canopy cover (% of returns above 2 m)")
    for ax, t in zip(axs, ("Canopy height", "Canopy cover")):
        ax.set_title(f"{Path(a.las).stem}: {t} ({a.cell:g} m cells)", fontsize=9)
        ax.set_xlabel("m (east)"); ax.set_ylabel("m (north)")
    save(fig, d / "maps.png")
    print(f"Canopy height: median {np.nanmedian(chm):.2f} m, max {np.nanmax(chm):.2f} m; "
          f"canopy cover: mean {100*np.nanmean(cover):.1f}%")
    print(f"Saved {d / 'maps.png'} (+ .pdf) and canopy_height.asc / canopy_cover.asc (open in QGIS or ArcGIS)")


def cmd_thin(a):
    las, x, y, z = read_las(a.las)
    hag, grid = ground_surface(x, y, z)
    dens = len(x) / (grid["has"].sum() * CELL * CELL)
    keep = a.keep if a.keep else (a.density / dens if a.density else None)
    if not keep or not 0 < keep <= 1:
        sys.exit(f"Give --keep between 0 and 1, or --density below {dens:,.0f} (this scan's points per m2).")
    idx = np.sort(np.random.default_rng(a.seed).choice(len(x), int(len(x) * keep), replace=False))
    laspy = need("laspy")
    new = laspy.LasData(las.header)
    new.points = las.points[idx]
    d = out_dir(a, a.las)
    out = d / f"{Path(a.las).stem}_keep{keep*100:.3g}pct.las"
    new.write(out)
    print(f"Kept {len(idx):,} of {len(x):,} points ({100*keep:.3g}%, about {dens*keep:,.0f} per m2). Saved {out}")


def cmd_lai(a):
    las, x, y, z = read_las(a.las)
    L, v, dens = lai_of_points(x, y, z, a.cube, a.k, a.min_cube)
    if not np.isfinite(L):
        sys.exit(f"{Path(a.las).name}: not enough data for LAI (too few points, or the scan has no width/height).")
    how = "given" if a.cube else f"rule: max(sqrt({a.k}/{dens:,.0f}), {a.min_cube*100:g} cm)"
    print(f"\n{Path(a.las).name}: {dens:,.0f} points per m2 -> cube size {v*100:.2f} cm ({how})")
    print(f"LAI (Benhao's cube method)  = {L:.3f} m2/m2")
    hag, _ = ground_surface(x, y, z)
    gl = layer_numbers(hag, np.ones(len(x), bool))
    print(f"LAI from gap fraction       = {gl['lai_gap']:.3f} m2/m2  (-ln(ground fraction {100*gl['ground_fraction']:.2f}%) / 0.5;"
          f" a ratio, so it should not change with flight height)")
    if a.sweep:
        print("Cube size sweep:")
        for s in (0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05):
            print(f"  {s*100:5.2f} cm  LAI {lai_of_points(x, y, z, s)[0]:8.3f}")
    print("Note: the rule's number (k) was fitted on three 2025 fields; one hand LAI measurement per crop makes it exact.")
    return L


CODE = ["crop_pipeline.py", "crop_row_splitter.py", "density_based_counter.py", "height_based_counter.py",
        "common.py", "config.yaml"]
BUG = "min_distance_bins = int(expected_spacing / bin_size)"
FIX = "min_distance_bins = max(1, int(round(expected_spacing / bin_size)))"


def file_fingerprint(paths, extra=None):
    """Identity of the inputs: name, size and modification time of each file, plus any settings. Cached results are
    reused only when this is unchanged."""
    import hashlib
    h = hashlib.sha256()
    for p in paths:
        p = Path(p)
        st = p.stat()
        h.update(f"{p.name}|{st.st_size}|{int(st.st_mtime)}".encode())
    h.update(json.dumps(extra or {}, sort_keys=True).encode())
    return h.hexdigest()[:16]


def code_hash(paths):
    import hashlib
    h = hashlib.sha256()
    for p in paths:
        if Path(p).exists():
            h.update(Path(p).read_bytes())
    return h.hexdigest()[:16]


def cmd_crop(a):
    """Benhao's crop pipeline, run in its own folder with every fix applied, then LAI on every tile."""
    src = Path(a.code)
    missing = [f for f in CODE if not (src / f).exists() and f != "common.py"]
    if missing:
        sys.exit(f"Benhao's code not found in {src.resolve()}: {missing}. Run this inside the CornField folder.")
    stem = Path(a.las).stem
    work = Path(a.out) if a.out else Path("lidar_tools_out") / stem / "crop"
    work.mkdir(parents=True, exist_ok=True)
    for f in CODE:
        if (src / f).exists():
            shutil.copy2(src / f, work / f)
    hb = work / "height_based_counter.py"
    t = hb.read_text(encoding="utf-8")
    if BUG in t:
        hb.write_text(t.replace(BUG, FIX), encoding="utf-8")
        print("Fix 1: soybean tile crash fixed in the run copy of height_based_counter.py")
    else:
        print("Fix 1: soybean tile crash already fixed")
    # fix 2: GPS-size coordinates break the 1 cm binning -> local copy with the corner at 0,0
    laspy = need("laspy")
    with laspy.open(a.las) as fh_:
        h = fh_.header
    inp = Path(a.las).resolve()
    if abs(h.mins[0]) > 10000 or abs(h.mins[1]) > 10000:
        inp = (work / "input" / f"{stem}.las").resolve()
        inp.parent.mkdir(exist_ok=True)
        print("Fix 2: GPS-size coordinates -> local copy with the corner at 0,0 (Benhao's 1 cm binning needs it)")
        src_fp = file_fingerprint([a.las])
        fp_file = inp.with_suffix(".source.txt")
        stale = (not inp.exists() or a.redo or not fp_file.exists() or fp_file.read_text().strip() != src_fp)
        if stale:
            x0, y0, z0 = (float(np.floor(m)) for m in h.mins)
            hdr = laspy.LasHeader(point_format=3, version="1.2"); hdr.scales = [0.001] * 3; hdr.offsets = [0.0] * 3
            with laspy.open(a.las) as r, laspy.open(inp, mode="w", header=hdr) as w:
                for p in r.chunk_iterator(5_000_000):
                    rec = laspy.ScaleAwarePointRecord.zeros(len(p), header=hdr)
                    rec.x, rec.y, rec.z = np.asarray(p.x) - x0, np.asarray(p.y) - y0, np.asarray(p.z) - z0
                    w.write_points(rec)
            fp_file.write_text(src_fp)
    else:
        print("Fix 2: coordinates already local")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")   # fix 3: Chinese printing on Windows
    print("Fix 3: UTF-8 output (no Chinese-text crash)")
    summ = work / "row_split_output" / stem / "crop_density_summary.txt"
    fp = file_fingerprint([a.las], {"crop": a.crop, "code": code_hash([work / f for f in CODE])})
    fp_path = work / "row_split_output" / stem / "fingerprint.txt"
    same = summ.exists() and fp_path.exists() and fp_path.read_text().strip() == fp
    if same and not a.redo:
        print("Density + height already done for this exact file, crop type and code, reusing it (--redo to run again)")
    else:
        print(f"Running Benhao's crop pipeline ({a.crop}) ... this takes a few minutes")
        with open(work / "log.txt", "a", encoding="utf-8", errors="replace") as fh:
            r = subprocess.run([sys.executable, "crop_pipeline.py", str(inp), "--crop", a.crop], cwd=work,
                               stdout=fh, stderr=subprocess.STDOUT, env=env)
        if r.returncode != 0 or not summ.exists():
            sys.exit(f"The crop pipeline failed. See {work / 'log.txt'}")
        fp_path.write_text(fp)
    t = summ.read_text(encoding="utf-8", errors="replace")
    num = lambda p: (float(m.group(1)) if (m := re.search(p, t)) else None)
    dens, hgt, area = num(r"Average density:\s*([\d.]+)"), num(r"Average height:\s*([\d.]+)"), num(r"Total area:\s*([\d.]+)")
    sd = num(r"Average height:\s*[\d.]+\s*\S+\s*([\d.]+)")
    rows = []
    if not a.no_lai:
        print("LAI on every tile (cube size from each tile's point density) ...")
        for td in sorted((work / "row_split_output" / stem).glob("tile_*")):
            fs = sorted(td.glob("*full*.las"))
            if not fs:
                continue
            l = laspy.read(fs[0])
            L, v, pd = lai_of_points(np.asarray(l.x, float), np.asarray(l.y, float), np.asarray(l.z, float),
                                     a.cube, a.k, a.min_cube)
            rows.append((td.name, pd, v, L))
            print(f"  {td.name}: {pd:9,.0f} pts/m2, cube {v*100:.2f} cm, LAI {L:.3f}")
    lais = np.array([r[3] for r in rows])
    lines = [f"File: {a.las}", f"Crop: {a.crop}", f"Area processed: {area} m2",
             f"Plant density: {dens} plants/m2", f"Plant height: {hgt} +/- {sd} m"]
    if len(lais):
        lines.append(f"LAI: {lais.mean():.3f} +/- {lais.std():.3f} m2/m2 (mean of {len(lais)} tiles, cube size from "
                     f"point density, k={a.k})")
    txt = "\n".join(lines); print("\n" + txt)
    res = work / f"{stem}_results.txt"
    res.write_text(txt + "\n\nPer tile: tile, points_per_m2, cube_m, LAI\n" +
                   "\n".join(f"{n}, {p:.0f}, {v:.5f}, {L:.4f}" for n, p, v, L in rows) + "\n")
    print(f"Saved {res}")


def read_sites(path, radius=None):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            r = {k.strip().lower(): (v or "").strip() for k, v in r.items() if k}
            if not r.get("name") or not r.get("las"):
                continue
            has = bool(r.get("lat")) and bool(r.get("lon"))
            rows.append(dict(name=r["name"], las=r["las"], lat=float(r["lat"]) if has else None,
                             lon=float(r["lon"]) if has else None,
                             radius=radius if radius else float(r.get("radius") or 6.1),
                             lai_true=float(r["lai_true"]) if r.get("lai_true") else None))
    if not rows:
        sys.exit(f"No sites in {path}. Columns: name,las[,lat,lon,radius,lai_true] (no lat/lon = whole file)")
    return rows


def site_spot(las, x, y, s):
    if s["lat"] is None:
        return None
    return spot_xy(las, x, y, argparse.Namespace(tag=(s["lat"], s["lon"]), xy=None))


def cmd_sites(a):
    sites = read_sites(a.csv, a.radius)
    d = Path(a.out) if a.out else Path("lidar_tools_out") / (Path(a.csv).stem + (f"_r{a.radius:g}" if a.radius else ""))
    d.mkdir(parents=True, exist_ok=True)
    cache, res, prof = {}, [], {}
    for s in sites:
        print(f"\n===== {s['name']} ({Path(s['las']).name}) =====")
        if s["las"] not in cache:
            cache.clear()
            las, x, y, z = read_las(s["las"])
            hag, grid = ground_surface(x, y, z)
            cache[s["las"]] = (las, x, y, z, hag, grid)
        las, x, y, z, hag, grid = cache[s["las"]]
        spot = site_spot(las, x, y, s)
        sel = circle(x, y, spot, s["radius"])
        g = ground_numbers(hag, sel, grid, spot, s["radius"])
        L = layer_numbers(hag, sel)
        lr = last_returns(las)
        pgf = (100 * float(np.mean(hag[sel & lr] < THR)) if lr is not None and (sel & lr).any() else float("nan"))
        res.append(dict(name=s["name"], radius_m=s["radius"] if spot else None, inside=spot[2] if spot else True,
                        circle_covered_pct=round(100 * g["circle_covered"], 1) if spot else 100.0,
                        pulse_ground_fraction_pct=round(pgf, 3),
                        points=g["points"],
                        points_per_m2=round(g["points_per_m2"], 1), ground_fraction_pct=round(100 * g["ground_fraction"], 3),
                        understory_interception_pct=round(100 * L["understory_interception"], 2),
                        understory_index=round(L["understory_index"], 4), returns_below_3m_pct=round(100 * L["returns_below_3m"], 2),
                        canopy_top_m=round(L["top_height_p98"], 2), lai_gap=round(L["lai_gap"], 3),
                        lai_true=s["lai_true"]))
        prof[s["name"]] = (slice_pts(x, y, hag, spot, a.half, a.width, "ew"), foliage_profile(hag, sel))
        if L["n_below_3m"] < 300:
            print(f"  WARNING: only {L['n_below_3m']} points below 3 m here; the understory number is not reliable")
        if spot and g["circle_covered"] < 0.98:
            print(f"  WARNING: only {100*g['circle_covered']:.0f}% of the circle is covered by the scan")
        print(f"  ground fraction {res[-1]['ground_fraction_pct']:.2f}%   understory interception "
              f"{res[-1]['understory_interception_pct']:.1f}%   understory index {res[-1]['understory_index']:.3f}   "
              f"gap-fraction LAI {res[-1]['lai_gap']:.2f}" + (f" (hand LAI {s['lai_true']})" if s["lai_true"] else "")
              + (f"   pulse-based ground {pgf:.2f}%" if pgf == pgf else ""))
    with open(d / "sites_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    print("\n================ SITES (sorted most open -> most closed) ================")
    print(f"{'site':<8}{'pts/m2':>9}{'ground %':>10}{'underst. %':>12}{'underst. idx':>14}{'top m':>8}")
    nan_last = lambda v: (v != v, -v if v == v else 0)
    srt = sorted(res, key=lambda r: nan_last(r["ground_fraction_pct"]))
    for r in srt:
        print(f"{r['name']:<8}{r['points_per_m2']:>9.0f}{r['ground_fraction_pct']:>9.2f}%{r['understory_interception_pct']:>11.1f}%"
              f"{r['understory_index']:>14.3f}{r['canopy_top_m']:>8.1f}" + ("" if r["inside"] else "  <- OUTSIDE SCAN"))
    plt = plt_()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, lab, col in ((axs[0], "ground_fraction_pct", "Ground fraction (%)", "#2a6f97"),
                              (axs[1], "understory_interception_pct", "Understory interception (%)", "#e08e0b")):
        s2 = sorted(res, key=lambda r: nan_last(r[key]))
        b = ax.bar([r["name"] for r in s2], [r[key] for r in s2], color=col, width=0.6)
        for bb, r in zip(b, s2):
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height(), f"{r[key]:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel(lab); tidy(ax)
    axs[0].set_title("Canopy openness (laser reaching the ground)", fontsize=9, loc="left")
    axs[1].set_title("Understory: share of laser below 3 m stopped at 0.5-3 m", fontsize=9, loc="left")
    save(fig, d / "sites_ranking.png")
    names = [r["name"] for r in srt]
    tops = [r["canopy_top_m"] for r in res if r["canopy_top_m"] == r["canopy_top_m"]]
    ymax = max(tops) * 1.15 if tops else 30.0
    fig, axs = plt.subplots(1, len(names), figsize=(2.6 * len(names), 4), sharey=True, squeeze=False)
    for ax, n in zip(axs[0], names):
        (al, h), _ = prof[n]
        r = next(r for r in res if r["name"] == n)
        draw_profile(ax, al, h, a.half, ymax, f"{n}: ground {r['ground_fraction_pct']:.1f}%, underst. {r['understory_interception_pct']:.0f}%")
    save(fig, d / "sites_profiles.png")
    fig, ax = plt.subplots(figsize=(5, 5))
    cm = plt.get_cmap("viridis")
    for i, n in enumerate(names):
        _, (hh, dd) = prof[n]
        ax.plot(dd, hh, lw=1.8, color=cm(i / max(len(names) - 1, 1)), label=n)
    ax.axhspan(*UNDER, color="#ffb74d", alpha=0.25, label="understory 0.5-3 m")
    ax.set_xlabel("Vegetation density (relative, per m)"); ax.set_ylabel("Height above ground (m)")
    ax.set_title("Vegetation by height at each site", fontsize=9); ax.legend(fontsize=7, frameon=False); tidy(ax)
    save(fig, d / "sites_vegetation_by_height.png")
    print(f"\nSaved in {d}: sites_results.csv, sites_ranking.png, sites_profiles.png, sites_vegetation_by_height.png (+ .pdf)")


def cmd_stability(a):
    """Thin each scan like a higher flight and recompute ground fraction and understory numbers at each site."""
    sites = read_sites(a.csv, a.radius)
    keeps = [float(k) for k in a.keeps.split(",")]
    d = Path(a.out) if a.out else Path("lidar_tools_out") / (Path(a.csv).stem + "_stability")
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = []
    by_las = {}
    for s in sites:
        by_las.setdefault(s["las"], []).append(s)
    for path, ss in by_las.items():
        las, X, Y, Z = read_las(path)
        print(f"\n===== {Path(path).name}: {len(X):,} points =====")
        spots = {s["name"]: site_spot(las, X, Y, s) for s in ss}
        for keep in keeps:
            idx = np.arange(len(X)) if keep >= 1 else np.sort(rng.choice(len(X), int(len(X) * keep), replace=False))
            x, y, z = X[idx], Y[idx], Z[idx]
            hag, grid = ground_surface(x, y, z)
            for s in ss:
                spot = spots[s["name"]]
                sel = circle(x, y, spot, s["radius"])
                g = ground_numbers(hag, sel, grid, spot, s["radius"])
                L = layer_numbers(hag, sel)
                rows.append(dict(name=s["name"], keep=keep, points_per_m2=g["points_per_m2"],
                                 ground_fraction_pct=100 * g["ground_fraction"],
                                 understory_interception_pct=100 * L["understory_interception"],
                                 lai_gap=L["lai_gap"], ground_points_per_m2=g["ground_per_m2"],
                                 lai_true=s["lai_true"]))
                print(f"  {s['name']:<6} keep {100*keep:5.1f}%  {g['points_per_m2']:9,.0f} pts/m2   ground "
                      f"{100*g['ground_fraction']:6.2f}%   understory {100*L['understory_interception']:5.1f}%   "
                      f"gap LAI {L['lai_gap']:5.2f}   ground pts/m2 {g['ground_per_m2']:8.1f}"
                      + ("   (few points below 3 m: understory unreliable)" if L["n_below_3m"] < 300 else ""))
    with open(d / "stability_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\nChange from 100% of the points to the fewest kept (relative):")
    names = list(dict.fromkeys(r["name"] for r in rows))
    for n in names:
        rr = sorted([r for r in rows if r["name"] == n], key=lambda r: -r["keep"])
        f0, f1 = rr[0], rr[-1]
        ch = lambda k: 100 * (f1[k] - f0[k]) / f0[k] if f0[k] else np.nan
        print(f"  {n:<6} ground fraction {ch('ground_fraction_pct'):+6.1f}%   understory {ch('understory_interception_pct'):+6.1f}%"
              f"   gap LAI {ch('lai_gap'):+6.1f}%   ground points per m2 {ch('ground_points_per_m2'):+6.1f}%")
        if f0["lai_true"]:
            e = [100 * abs(r["lai_gap"] - f0["lai_true"]) / f0["lai_true"] for r in rr]
            print(f"         gap LAI vs hand LAI {f0['lai_true']}: error {e[0]:.1f}% at 100% of points, "
                  f"{max(e):.1f}% worst over all thinning levels")
    plt = plt_()
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.9))
    cm = plt.get_cmap("viridis")
    for i, n in enumerate(names):
        rr = sorted([r for r in rows if r["name"] == n], key=lambda r: r["points_per_m2"])
        c = cm(i / max(len(names) - 1, 1))
        for ax, k in zip(axs, ("ground_fraction_pct", "understory_interception_pct", "lai_gap", "ground_points_per_m2")):
            ax.plot([r["points_per_m2"] for r in rr], [r[k] for r in rr], "o-", color=c, ms=4, label=n)
        if rr[0]["lai_true"]:
            axs[2].axhline(rr[0]["lai_true"], color=c, ls="--", lw=1)
    for ax, t in zip(axs, ("Ground fraction (%)", "Understory interception (%)", "LAI from gap fraction (dashed = hand)",
                           "Ground points per m² (raw count)")):
        ax.set_xscale("log"); ax.set_xlabel("Point density after randomly removing points (per m²)")
        ax.set_ylabel(t); tidy(ax)
    axs[3].set_yscale("log")
    axs[0].legend(fontsize=7, frameon=False)
    axs[0].set_title("Ratios (my metrics)", fontsize=9, loc="left")
    axs[3].set_title("A raw count, for comparison", fontsize=9, loc="left")
    save(fig, d / "stability.png")
    print(f"\nSaved in {d}: stability_results.csv, stability.png (+ .pdf)")


def cmd_report(a):
    las, x, y, z = read_las(a.las)
    spot = spot_xy(las, x, y, a)
    hag, grid = ground_surface(x, y, z)
    sel = circle(x, y, spot, a.radius)
    g = ground_numbers(hag, sel, grid, spot, a.radius)
    L = layer_numbers(hag, sel)
    chm, cover = maps(x, y, hag, 1.0)
    dens_all = len(x) / (grid["has"].sum() * CELL * CELL)
    plt = plt_()
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.2, 1.2, 0.8])
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(chm, origin="lower", cmap="viridis", extent=[0, chm.shape[1], 0, chm.shape[0]])
    fig.colorbar(im, ax=ax, label="Canopy height (m)")
    if spot:
        ax.add_patch(plt.Circle((spot[0] - x.min(), spot[1] - y.min()), a.radius, fill=False, ec="red", ls="--"))
        ax.plot(spot[0] - x.min(), spot[1] - y.min(), "r*", ms=12)
    ax.set_title("Canopy height map", fontsize=9); ax.set_xlabel("m (east)"); ax.set_ylabel("m (north)")
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(100 * cover, origin="lower", cmap="Greens", vmin=0, vmax=100, extent=[0, chm.shape[1], 0, chm.shape[0]])
    fig.colorbar(im, ax=ax, label="Canopy cover (%)")
    ax.set_title("Canopy cover map (returns above 2 m)", fontsize=9); ax.set_xlabel("m (east)")
    ax = fig.add_subplot(gs[1, :2])
    al, h = slice_pts(x, y, hag, spot, a.half, 2.0, "ew")
    draw_profile(ax, al, h, a.half, max(1.0, L["top_height_p98"] * 1.2), "Side view, west-east through the spot (orange = ground)")
    ax = fig.add_subplot(gs[1, 2])
    hh, dd = foliage_profile(hag, sel)
    ax.plot(dd, hh, color="#2e7d32", lw=2); ax.axhspan(*UNDER, color="#ffb74d", alpha=0.25)
    ax.set_title("Vegetation by height", fontsize=9); ax.set_xlabel("relative density"); ax.set_ylabel("m"); tidy(ax)
    ax = fig.add_subplot(gs[0, 2]); ax.axis("off")
    where = f"{a.radius:g} m circle" if spot else "whole scan"
    txt = (f"{Path(a.las).name}\n\nPoints: {len(x):,}\nPoints per m²: {dens_all:,.0f}\n"
           f"Coordinate system:\n  {(crs_of(las).name if crs_of(las) is not None else 'not stored')[:28]}\n\n"
           f"In the {where}:\n  Ground fraction: {100*g['ground_fraction']:.2f}%\n"
           f"  Understory interception: {100*L['understory_interception']:.1f}%\n"
           f"  Canopy top (98%): {L['top_height_p98']:.1f} m\n\nLAI cube size (rule): "
           f"{100*max(np.sqrt(LAI_K/dens_all), LAI_MIN_CUBE):.2f} cm")
    ax.text(0, 1, txt, va="top", fontsize=9, family="monospace")
    fig.suptitle(f"LiDAR scan report: {Path(a.las).stem}", fontsize=12)
    d = out_dir(a, a.las)
    save(fig, d / "report.png")
    print(f"Saved {d / 'report.png'} (+ .pdf)")


# ---------------------------------------------------------------- selftest
def fake_forest(rng, n_pulses, p_canopy, p_under, size=40.0, slope=0.05, bumps=0.2):
    """Fake forest scan with known answers. Each laser pulse comes down at a random x,y and stops at the first thing
    it hits: canopy (8-20 m, chance p_canopy), understory (0.5-3 m, chance p_under), else the ground.
    True ground fraction = (1-p_canopy)(1-p_under); true understory interception = p_under."""
    x = rng.uniform(0, size, n_pulses); y = rng.uniform(0, size, n_pulses)
    ground = 200 + slope * x + bumps * np.sin(x / 6) * np.cos(y / 7)
    u = rng.random(n_pulses)
    hit_c = u < p_canopy
    hit_u = (~hit_c) & (rng.random(n_pulses) < p_under)
    h = np.where(hit_c, rng.uniform(8, 20, n_pulses), np.where(hit_u, rng.uniform(0.5, 3, n_pulses),
                                                                  rng.normal(0, 0.03, n_pulses)))
    return x + 396000, y + 4440000, ground + h


def cmd_selftest(a):
    rng = np.random.default_rng(1)
    ok_all = True

    skipped = []

    def show(name, got, want, tol):
        nonlocal ok_all
        ok = bool(np.isfinite(got)) and abs(got - want) <= tol
        ok_all &= ok
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<46} got {got:8.3f}   expected {want:8.3f}  (+/- {tol})")

    print("1) Ground fraction on fake forests (known answers):")
    for target in (0.30, 0.20, 0.10, 0.05, 0.02):
        pu = 0.3
        pc = 1 - target / (1 - pu)
        x, y, z = fake_forest(rng, 400_000, pc, pu)
        hag, _ = ground_surface(x, y, z)
        show(f"ground fraction {100*target:g}%", 100 * np.mean(hag < THR), 100 * target, round(0.2 + 5 * target, 2))
    print("2) Understory interception on fake forests (known answers):")
    for pu in (0.6, 0.3, 0.1):
        x, y, z = fake_forest(rng, 400_000, 0.5, pu)
        hag, _ = ground_surface(x, y, z)
        L = layer_numbers(hag, np.ones(len(x), bool))
        show(f"understory {100*pu:g}%", 100 * L["understory_interception"], 100 * pu, 1.5)
    print("3) Random point loss (keeping 10% of the points) should not change the ratios:")
    x, y, z = fake_forest(rng, 600_000, 0.6, 0.3)
    hag, _ = ground_surface(x, y, z)
    L0 = layer_numbers(hag, np.ones(len(x), bool))
    k = rng.choice(len(x), len(x) // 10, replace=False)
    hag2, _ = ground_surface(x[k], y[k], z[k])
    L1 = layer_numbers(hag2, np.ones(len(k), bool))
    show("ground fraction, 10% vs 100% of points", 100 * L1["ground_fraction"], 100 * L0["ground_fraction"], 0.6)
    show("understory, 10% vs 100% of points", 100 * L1["understory_interception"], 100 * L0["understory_interception"], 2.0)
    print("4) LAI matches Benhao's method:")
    xs, ys = rng.uniform(0, 3, 300_000), rng.uniform(0, 3, 300_000)
    zs = np.where(rng.random(300_000) < 0.2, rng.normal(0, 0.01, 300_000), rng.uniform(0.1, 2, 300_000))
    xs, ys, zs = xs.astype(np.float32), ys.astype(np.float32), zs.astype(np.float32)
    try:
        sys.path.insert(0, str(Path.cwd()))
        import leaf_density_estimator as lde
        for v in (0.01, 0.02):
            with contextlib.redirect_stdout(io.StringIO()):
                xb, yb, zb = lde.remove_ground_adaptive(xs, ys, zs, 1.0, 15.0)
                vg, _ = lde.voxelize_point_cloud(xb, yb, zb, v, v, v)
                _, pg = lde.compute_gap_probability(vg)
                ref = float(np.sum(lde.compute_lad_beer_lambert(pg, v, 0.5)) * v)
            mine = lai_voxel(*remove_ground_adaptive(xs, ys, zs), v)
            show(f"LAI vs Benhao's code, {v*100:g} cm cubes", mine, ref, 1e-6)
    except ImportError:
        skipped.append("LAI vs Benhao's code")
        print("  SKIP  LAI vs Benhao's code (leaf_density_estimator.py is not in this folder)")
    print("5) LAI from gap fraction on fake crops (leaves stop the laser with chance 1-exp(-0.5 LAI)):")
    for lai_true in (1.0, 2.5, 4.0):
        x, y, z = fake_forest(rng, 300_000, 0.0, 1 - np.exp(-0.5 * lai_true))
        hag, _ = ground_surface(x, y, z)
        show(f"gap-fraction LAI {lai_true:g}", layer_numbers(hag, np.ones(len(x), bool))["lai_gap"], lai_true,
             round(0.1 * lai_true, 2))
    print("6) GPS spot -> scan coordinates:")
    E, N, zone = utm_from_latlon(40.1299282, -88.1473646)
    show("UTM zone for Urbana", zone, 16, 0)
    if not ok_all:
        print("\nSOME TESTS FAILED")
    elif skipped:
        print(f"\nALL RUN TESTS PASSED ({len(skipped)} skipped: {', '.join(skipped)})")
    else:
        print("\nALL TESTS PASSED")
    return ok_all


# ---------------------------------------------------------------- command line
def main(argv=None):
    p = argparse.ArgumentParser(prog="lidar_tools.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")

    def spot_args(q, radius=6.1):
        q.add_argument("--tag", nargs=2, type=float, metavar=("LAT", "LON"), help="spot as GPS lat lon")
        q.add_argument("--xy", nargs=2, type=float, metavar=("X", "Y"), help="spot in scan coordinates (m)")
        q.add_argument("--radius", type=float, default=radius, help=f"circle radius in m (default {radius})")

    def common(q):
        q.add_argument("--out", help="output folder (default lidar_tools_out\\<scan name>)")

    q = sub.add_parser("selftest", help="check the tool on fake scans")
    q = sub.add_parser("check", help="quick health check of a scan"); q.add_argument("las")
    q = sub.add_parser("ground", help="ground fraction"); q.add_argument("las"); spot_args(q); common(q)
    q.add_argument("--thr", type=float, default=THR); q.add_argument("--cell", type=float, default=CELL)
    q.add_argument("--win", type=int, default=WIN)
    q = sub.add_parser("layers", help="vegetation by height + understory"); q.add_argument("las"); spot_args(q); common(q)
    q = sub.add_parser("profile", help="side view"); q.add_argument("las"); spot_args(q); common(q)
    q.add_argument("--half", type=float, default=10.0); q.add_argument("--width", type=float, default=2.0)
    q.add_argument("--dir", choices=["ew", "ns"], default="ew"); q.add_argument("--ymax", type=float)
    q = sub.add_parser("map", help="canopy height + cover maps"); q.add_argument("las"); common(q)
    q.add_argument("--cell", type=float, default=1.0)
    q = sub.add_parser("thin", help="copy with fewer points"); q.add_argument("las"); common(q)
    q.add_argument("--keep", type=float); q.add_argument("--density", type=float); q.add_argument("--seed", type=int, default=0)
    q = sub.add_parser("lai", help="leaf area index"); q.add_argument("las")
    q.add_argument("--cube", type=float, help="cube size in m (default: from point density)")
    q.add_argument("--k", type=float, default=LAI_K); q.add_argument("--min-cube", type=float, default=LAI_MIN_CUBE)
    q.add_argument("--sweep", action="store_true", help="also print LAI for several cube sizes")
    q = sub.add_parser("crop", help="Benhao's crop pipeline with fixes + LAI"); q.add_argument("las")
    q.add_argument("--crop", required=True, choices=["corn", "soybean"]); common(q)
    q.add_argument("--code", default=".", help="folder with Benhao's code (default: this folder)")
    q.add_argument("--cube", type=float); q.add_argument("--k", type=float, default=LAI_K)
    q.add_argument("--min-cube", type=float, default=LAI_MIN_CUBE)
    q.add_argument("--no-lai", action="store_true"); q.add_argument("--redo", action="store_true")
    q = sub.add_parser("sites", help="many spots from a CSV"); q.add_argument("csv"); common(q)
    q.add_argument("--radius", type=float, help="use this circle radius for every site (overrides the CSV)")
    q.add_argument("--half", type=float, default=10.0); q.add_argument("--width", type=float, default=2.0)
    q = sub.add_parser("stability", help="thinning test at many spots"); q.add_argument("csv"); common(q)
    q.add_argument("--radius", type=float, help="use this circle radius for every site (overrides the CSV)")
    q.add_argument("--keeps", default="1,0.5,0.25,0.1,0.05,0.02"); q.add_argument("--seed", type=int, default=0)
    q = sub.add_parser("report", help="one-page summary"); q.add_argument("las"); spot_args(q); common(q)
    q.add_argument("--half", type=float, default=15.0)

    a = p.parse_args(argv)
    if not a.cmd:
        p.print_help(); return
    out = {"selftest": cmd_selftest, "check": cmd_check, "ground": cmd_ground, "layers": cmd_layers,
           "profile": cmd_profile, "map": cmd_map, "thin": cmd_thin, "lai": cmd_lai, "crop": cmd_crop,
           "sites": cmd_sites, "stability": cmd_stability, "report": cmd_report}[a.cmd](a)
    if a.cmd == "selftest" and not out:
        sys.exit(1)                      # a failed self-test must fail the process


if __name__ == "__main__":
    main()
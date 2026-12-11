r"""
tree_biomass.py - trees, trunk diameters (DBH) and aboveground biomass around spots in forest scans.
Christian Moczarny, iSENS Lab UIUC, Fall 2026.

How it works:
  1. Finds the trunks in each scan, with one of two trunk finders (--finder):
     stack  (default, mine) a trunk must look like a STACK of circles: a clean, hollow circle at 1.3 m (breast height)
            that shows up again with about the same center and size at 0.9, 1.7, 2.1 and 2.5 m. Shrubs and branches
            rarely do that, so they are rejected. DBH = twice the median radius. Needs nothing but lidar_tools.py.
     benhao Benhao Lu's trunk finder (ForestNet/Biomass/run_dbh_estimator.py): finds tree tops in the canopy height
            map and fits one circle at 1.3 m under each.
  2. Counts the trees inside a circle around each spot (one or more circle sizes).
  3. Turns each DBH into aboveground biomass with a published allometric equation (Jenkins et al. 2003, U.S. national
     equations, Forest Science 49:12-35): biomass (kg) = exp(b0 + b1 * ln(DBH in cm)). Pick the species group that
     fits your forest with --species.

Run from the Miniforge Prompt (corn-density-env) inside the CornField folder (needs lidar_tools.py next to it):
    python tree_biomass.py sites.csv                         circle size from the CSV
    python tree_biomass.py sites.csv --radii 6.1,10,20       several circle sizes (m)
    python tree_biomass.py sites.csv --species maple_oak_hickory_beech
    python tree_biomass.py sites.csv --biomass-code D:\path\to\ForestNet\Biomass

sites.csv columns: name,las,lat,lon[,radius]   (same file lidar_tools.py uses)

Outputs in lidar_tools_out\<csv name>_biomass\:
    biomass_results.csv     per site and circle: trees, stems per ha, mean DBH, basal area, biomass, mean height
    biomass_trees.csv       every tree near a site: position, distance, DBH, height, fit quality, biomass
    biomass_by_site.png     basal area and biomass per site
    tree_maps.png           top view of each site: trees drawn to scale by DBH
    dbh_runs\<scan>\run_*\diagnostics\   Benhao's check pictures: make sure every circle sits on a real trunk

Trunk check (benhao finder): Benhao's finder first tries a strict circle fit (RANSAC: fit error <= circle_max_rmse_meters and enough
points on the circle, from his config). When that fails it falls back to a rough guess (65th-percentile radius), which in
cluttered understory can produce huge fake trunks. By default only trunks that pass his strict check are used; the rough
guesses are listed in biomass_trees.csv (passed_fit_check = False) and drawn hollow on the maps. Use --keep-all to include them.

Honest limits: the DBH values are not yet checked against tape measurements, trees hidden under other crowns can be
missed, and the equation is for U.S. species groups (results are estimates, not weighed biomass).
"""
import sys
import os
import csv
import json
import argparse
import subprocess
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from lidar_tools import need, read_sites, spot_xy, plt_, tidy, save, file_fingerprint, code_hash
except ImportError:
    sys.exit("tree_biomass.py needs lidar_tools.py in the same folder.")

# Jenkins et al. 2003 aboveground biomass equations, kg = exp(b0 + b1 ln(DBH cm)), for DBH >= 2.5 cm
JENKINS = {"mixed_hardwood": (-2.4800, 2.4835), "maple_oak_hickory_beech": (-2.0127, 2.4342),
           "soft_maple_birch": (-1.9123, 2.3651), "aspen_alder_cottonwood_willow": (-2.2094, 2.3867),
           "pine": (-2.5356, 2.4349), "spruce": (-2.0773, 2.3323)}


# ---------------------------------------------------------------- my trunk finder: circles that stack up
SLICES = (0.9, 1.3, 1.7, 2.1, 2.5)   # slice heights above ground (m); 1.3 m = breast height


def fit_circle(x, y):
    """Least-squares circle (Kasa fit), done around the points' mean so GPS-size numbers don't lose precision."""
    mx, my = x.mean(), y.mean()
    u, v = x - mx, y - my
    A = np.c_[2 * u, 2 * v, np.ones(len(u))]
    b = u * u + v * v
    (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    return cx + mx, cy + my, float(np.sqrt(max(c + cx * cx + cy * cy, 0)))


def ransac_circle(x, y, rng, tol=0.02, iters=150, rmin=0.03, rmax=0.75):
    """Robust circle: try many 3-point circles, keep the one with most points within tol, refit on those."""
    n = len(x)
    if n < 10:
        return None
    best, best_in, best_score = None, None, None
    for _ in range(iters):
        i = rng.choice(n, 3, replace=False)
        try:
            cx, cy, r = fit_circle(x[i], y[i])
        except np.linalg.LinAlgError:
            continue
        if not rmin <= r <= rmax:
            continue
        dd = np.hypot(x - cx, y - cy) - r
        inl = np.abs(dd) <= tol
        score = inl.sum() - 3 * (dd < -2 * tol).sum()          # a trunk is hollow: points INSIDE the circle count against it
        if best_in is None or score > best_score:
            best, best_in, best_score = (cx, cy, r), inl, score
    if best is None or best_in.sum() < 10:
        return None
    cx, cy, r = fit_circle(x[best_in], y[best_in])
    if not rmin <= r <= rmax:
        return None
    d = np.hypot(x - cx, y - cy) - r
    inl = np.abs(d) <= tol
    inside = int((d < -2 * tol).sum())
    if inside > 0.15 * max(inl.sum(), 1):                        # filled blob (shrub), not a hollow ring (trunk)
        return None
    ang = np.sort(np.arctan2(y[inl] - cy, x[inl] - cx))
    gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi]) if len(ang) > 1 else np.array([2 * np.pi])
    coverage = 2 * np.pi - gaps.max()                       # how much of the circle has points on it
    return dict(cx=cx, cy=cy, r=r, rmse=float(np.sqrt(np.mean(d[inl] ** 2))), inliers=int(inl.sum()),
                inlier_ratio=float(inl.mean()), coverage_deg=float(np.degrees(coverage)))


def find_trunks_stack(las_path, min_slices=3, tol=0.02, seed=0, picture=None, min_arc=90.0):
    """Find trunks that look like a stack of circles. At 1.3 m, clumps of points are fit with a robust circle; a clump
    counts as a trunk only if circles with about the same center and size also fit at 0.9-2.5 m above ground.
    Shrubs and branches rarely make a clean, upright, round stack, so they get rejected."""
    from scipy import ndimage
    from lidar_tools import read_las, ground_surface
    rng = np.random.default_rng(seed)
    las, X, Y, Z = read_las(las_path)
    HAG, _ = ground_surface(X, Y, Z)
    band = (HAG >= SLICES[0] - 0.1) & (HAG <= SLICES[-1] + 0.1)
    x, y, h = X[band], Y[band], HAG[band]
    s13 = np.abs(h - 1.3) <= 0.1
    xs, ys = x[s13], y[s13]
    if len(xs) == 0:
        return []
    cell = 0.05                                             # clumps = connected 5 cm cells at 1.3 m
    ix = ((xs - xs.min()) / cell).astype(int); iy = ((ys - ys.min()) / cell).astype(int)
    occ = np.zeros((iy.max() + 1, ix.max() + 1), bool); occ[iy, ix] = True
    lab, nlab = ndimage.label(ndimage.binary_dilation(occ, iterations=1), structure=np.ones((3, 3)))
    pid = lab[iy, ix]
    order = np.argsort(pid); bounds = np.searchsorted(pid[order], np.arange(1, nlab + 2))
    trees = []
    for k in range(nlab):
        idx = order[bounds[k]:bounds[k + 1]]
        if len(idx) < 15:
            continue
        cx0, cy0 = xs[idx].mean(), ys[idx].mean()
        if max(np.ptp(xs[idx]), np.ptp(ys[idx])) > 1.6:        # too wide for one trunk: try the densest part only
            near = np.hypot(xs[idx] - np.median(xs[idx]), ys[idx] - np.median(ys[idx])) <= 0.8
            idx = idx[near]
            if len(idx) < 15:
                continue
        c = ransac_circle(xs[idx], ys[idx], rng, tol=tol)
        if c is None or c["coverage_deg"] < min_arc or c["rmse"] > 1.5 * tol:
            continue
        good = []
        for hh in SLICES:                                    # does the same circle show up at other heights?
            m = (np.abs(h - hh) <= 0.1) & (np.hypot(x - c["cx"], y - c["cy"]) <= c["r"] + 0.25)
            ci = ransac_circle(x[m], y[m], rng, tol=tol)
            if (ci and np.hypot(ci["cx"] - c["cx"], ci["cy"] - c["cy"]) <= max(0.1, 0.5 * c["r"])
                    and abs(ci["r"] - c["r"]) <= 0.25 * c["r"] + tol and ci["rmse"] <= 1.5 * tol and ci["coverage_deg"] >= min_arc):
                good.append(ci)
        if len(good) < min_slices:
            continue
        r = float(np.median([g["r"] for g in good]))
        trees.append(dict(x_meters=float(np.median([g["cx"] for g in good])), y_meters=float(np.median([g["cy"] for g in good])),
                          dbh_centimeters=round(200 * r, 3), height_meters=None,
                          slice_point_count=int(sum(g["inliers"] for g in good)), height_point_count=0,
                          fit_inlier_ratio=round(len(good) / len(SLICES), 4),
                          fit_rmse_meters=round(float(np.median([g["rmse"] for g in good])), 4)))
    trees.sort(key=lambda t: -t["dbh_centimeters"])
    kept = []
    for t in trees:                                          # one tree per trunk
        if all(np.hypot(t["x_meters"] - u["x_meters"], t["y_meters"] - u["y_meters"]) > 0.5 for u in kept):
            kept.append(t)
    # tree height: 99th percentile of height above ground within 1.5 m of the trunk (crowns can overlap)
    from scipy.spatial import cKDTree
    tree = cKDTree(np.c_[X, Y])
    for i, t in enumerate(kept):
        t["tree_id"] = i + 1
        nb = tree.query_ball_point([t["x_meters"], t["y_meters"]], 1.5)
        if len(nb) >= 20:
            t["height_meters"] = round(float(np.percentile(HAG[nb], 99)), 3)
            t["height_point_count"] = len(nb)
    if picture:   # check picture: the 1.3 m slice (grey) with every accepted trunk circle (red), 3x bigger than life
        plt = plt_()
        fig, ax = plt.subplots(figsize=(8, 8))
        k = np.random.default_rng(0).choice(len(xs), min(len(xs), 150_000), replace=False)
        ax.scatter(xs[k] - xs.min(), ys[k] - ys.min(), s=0.3, c="0.6", linewidths=0, rasterized=True)
        for t in kept:
            ax.add_patch(plt.Circle((t["x_meters"] - xs.min(), t["y_meters"] - ys.min()), 3 * t["dbh_centimeters"] / 200,
                                    fill=False, ec="red", lw=1.2))
            ax.text(t["x_meters"] - xs.min(), t["y_meters"] - ys.min(), f"{t['dbh_centimeters']:.0f}", fontsize=6,
                    color="red", ha="center", va="center")
        ax.set_aspect("equal"); ax.set_xlabel("m (east)"); ax.set_ylabel("m (north)")
        ax.set_title(f"{Path(las_path).stem}: points 1.2-1.4 m above ground (grey) and accepted trunks "
                     f"(red, DBH in cm, drawn 3x size)", fontsize=9)
        save(fig, picture, pdf=False)
    return [dict(tree_id=t["tree_id"], **{k: v for k, v in t.items() if k != "tree_id"}) for t in kept]


def biomass_code_dir(given=None):
    """Benhao's Biomass folder: the one given, else the Biomass folder next to this folder or next to this script."""
    here = Path(__file__).resolve().parent
    for c in ([Path(given)] if given else []) + [Path("..") / "Biomass", here.parent / "Biomass", here / "Biomass"]:
        if (c / "run_dbh_estimator.py").exists():
            return c.resolve()
    return Path(given or Path("..") / "Biomass").resolve()


def circle_in_box(cx, cy, R, mins, maxs, n=200):
    """Share of a circle's area that lies inside the scan's bounding box (grid estimate)."""
    g = (np.arange(n) + 0.5) / n * 2 * R - R
    X, Y = np.meshgrid(g, g)
    inc = X ** 2 + Y ** 2 <= R * R
    inside = (cx + X >= mins[0]) & (cx + X <= maxs[0]) & (cy + Y >= mins[1]) & (cy + Y <= maxs[1])
    return float((inc & inside).sum() / inc.sum())


def passes(t, max_rmse, min_inlier):
    return t["fit_rmse_meters"] <= max_rmse and t["fit_inlier_ratio"] >= min_inlier


def find_trees(las_path, bdir, run_root, redo, yaml):
    """Run Benhao's trunk finder on one scan (or reuse an earlier run on the exact same file and code)."""
    from lidar_tools import file_fingerprint, code_hash
    fp = file_fingerprint([las_path], {"code": code_hash(sorted(bdir.rglob("*.py")) + [bdir / "config_dbh_estimator.yaml"])})
    fp_file = run_root / "fingerprint.txt"
    found = sorted(run_root.glob("run_*/forest_tree_dbh_height.json"))
    if found and fp_file.exists() and fp_file.read_text().strip() != fp:
        found = []                       # the scan or Benhao's code changed since: run again
    if found and not redo:
        print(f"{Path(las_path).name}: trunks already found, reusing it (--redo to run again)")
    else:
        cfg = yaml.safe_load((bdir / "config_dbh_estimator.yaml").read_text(encoding="utf-8"))
        cfg["input_data"] = {"point_cloud_file_path": str(Path(las_path).resolve())}
        cfg["dbh_estimator_output"] = {"output_root_directory_path": str(run_root),
                                       "output_json_filename": "forest_tree_dbh_height.json"}
        run_root.mkdir(parents=True, exist_ok=True)
        cfg_path = run_root / "config_used.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"{Path(las_path).name}: finding trunks and fitting DBH with Benhao's trunk finder ...")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        with open(run_root / "log.txt", "a", encoding="utf-8", errors="replace") as fh:
            r = subprocess.run([sys.executable, "run_dbh_estimator.py", "--config", str(cfg_path)], cwd=bdir,
                               stdout=fh, stderr=subprocess.STDOUT, env=env)
        found = sorted(run_root.glob("run_*/forest_tree_dbh_height.json"))
        if r.returncode != 0 or not found:
            print(f"  FAILED, see {run_root / 'log.txt'}")
            return None
        fp_file.write_text(fp)
    js = json.loads(found[-1].read_text(encoding="utf-8"))
    T = js["trees"]
    rm = [t["fit_rmse_meters"] for t in T]
    print(f"  {len(T)} trees in the whole scan" +
          (f"; trunk circle fit error: median {100*np.median(rm):.1f} cm" if rm else ""))
    return T


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--radii", help="circle sizes in m, comma separated (default: the radius in the CSV)")
    p.add_argument("--species", choices=list(JENKINS), default="mixed_hardwood")
    p.add_argument("--finder", choices=["stack", "benhao"], default="stack",
                   help="trunk finder: stack (mine, default) or benhao (Benhao's run_dbh_estimator.py)")
    p.add_argument("--tol", type=float, default=0.02,
                   help="stack finder: how far (m) points may sit from the circle (default 0.02; try 0.03 for noisy scans)")
    p.add_argument("--min-arc", type=float, default=90.0,
                   help="stack finder: how much of the circle (degrees) must have points on it (default 90)")
    p.add_argument("--min-slices", type=int, default=3, help="stack finder: slices (of 5) the circle must show up in (default 3)")
    p.add_argument("--biomass-code", default=None,
                   help="folder with Benhao's run_dbh_estimator.py (default ..\\Biomass)")
    p.add_argument("--out", help="output folder")
    p.add_argument("--redo", action="store_true", help="find the trunks again instead of reusing earlier runs")
    p.add_argument("--allow-partial", action="store_true",
                   help="report per-hectare numbers for circles partly outside the scan (divided by the part inside)")
    p.add_argument("--keep-all", action="store_true",
                   help="also use trunks that failed the strict circle-fit check (rough fallback guesses)")
    a = p.parse_args(argv)

    bdir = biomass_code_dir(a.biomass_code)
    if a.finder == "benhao" and not (bdir / "run_dbh_estimator.py").exists():
        sys.exit(f"Benhao's trunk finder not found in {bdir}. It is the Biomass folder of ForestNet, next to "
                 f"CornField; give its location with --biomass-code.")
    yaml = need("yaml")
    laspy = need("laspy")
    sites = read_sites(a.csv)
    if any(s["lat"] is None for s in sites):
        sys.exit("Every site needs lat,lon for tree_biomass.py.")
    d = Path(a.out) if a.out else Path("lidar_tools_out") / (Path(a.csv).stem + "_biomass" + ("_benhao" if a.finder == "benhao" else ""))
    d.mkdir(parents=True, exist_ok=True)
    b0, b1 = JENKINS[a.species]
    if a.finder == "benhao":
        est = yaml.safe_load((bdir / "config_dbh_estimator.yaml").read_text(encoding="utf-8")).get("dbh_estimator", {})
        max_rmse = float(est.get("circle_max_rmse_meters", 0.07))
        min_inlier = float(est.get("circle_min_inlier_ratio", 0.30))
    else:   # stack finder: every trunk it keeps already passed its own (stricter) checks
        max_rmse, min_inlier = 1.5 * a.tol, 0.0
    kg = lambda dbh: np.exp(b0 + b1 * np.log(np.asarray(dbh, float)))

    trees, all_trees = {}, {}
    for path in dict.fromkeys(s["las"] for s in sites):
        if a.finder == "benhao":
            T = find_trees(path, bdir, (d / "dbh_runs" / Path(path).stem).resolve(), a.redo, yaml)
        else:
            fp = file_fingerprint([path], {"tol": a.tol, "min_arc": a.min_arc, "min_slices": a.min_slices,
                                           "code": code_hash([Path(__file__), Path(__file__).with_name("lidar_tools.py")])})
            cache = d / "stack_runs" / f"{Path(path).stem}_{fp}.json"
            if cache.exists() and not a.redo:
                print(f"{Path(path).name}: trunks already found for this exact file, settings and code, reusing it")
                T = json.loads(cache.read_text(encoding="utf-8"))
            else:
                print(f"{Path(path).name}: looking for trunks that stack up as circles from 0.9 to 2.5 m ...")
                T = find_trunks_stack(path, min_slices=a.min_slices, tol=a.tol, min_arc=a.min_arc,
                                      picture=d / f"trunk_check_{Path(path).stem}.png")
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(T, indent=1), encoding="utf-8")
            print(f"  {len(T)} trunks found in the whole scan")
        all_trees[path] = T
        if T is None:
            trees[path] = None
            continue
        good = [t for t in T if passes(t, max_rmse, min_inlier)]
        if a.finder == "benhao":
            print(f"  {len(good)} of {len(T)} trunks pass the strict circle-fit check (fit error <= {100*max_rmse:g} cm, "
                  f">= {100*min_inlier:g}% of points on the circle)" + ("" if a.keep_all else "; only those are used"))
        trees[path] = T if a.keep_all else good
    rows, tree_rows, maps = [], [], []
    for s in sites:
        T = trees.get(s["las"])
        if T is None:
            continue
        with laspy.open(s["las"]) as fh:
            hdr = fh.header
        mins, maxs = hdr.mins, hdr.maxs
        print(f"\n{s['name']}:")
        spot = spot_xy(argparse.Namespace(header=hdr), np.array([mins[0], maxs[0]]), np.array([mins[1], maxs[1]]),
                       argparse.Namespace(tag=(s["lat"], s["lon"]), xy=None))
        radii = [float(r) for r in a.radii.split(",")] if a.radii else [s["radius"]]
        dist = np.array([np.hypot(t["x_meters"] - spot[0], t["y_meters"] - spot[1]) for t in T])
        for R in radii:
            near = [t for t, dd in zip(T, dist) if dd <= R]
            area_ha = np.pi * R * R / 10000
            dbh = np.array([t["dbh_centimeters"] for t in near])
            hts = [t["height_meters"] for t in near if t["height_meters"]]
            cov = circle_in_box(spot[0], spot[1], R, mins, maxs)
            ok = cov >= 0.98 or a.allow_partial
            # incomplete circle: per-hectare numbers would be wrong (trees outside the scan are missing), so they are
            # left empty unless --allow-partial, which divides by the part of the circle inside the scan instead
            area_used = area_ha * (cov if a.allow_partial else 1.0)
            rows.append(dict(name=s["name"], radius_m=R, circle_in_scan_pct=round(100 * cov, 1), trees=len(near),
                             stems_per_ha=round(len(near) / area_used, 1) if ok else None,
                             mean_dbh_cm=round(float(dbh.mean()), 1) if len(dbh) else None,
                             basal_area_m2_per_ha=round(float(np.sum(np.pi * (dbh / 200) ** 2)) / area_used, 2) if ok else None,
                             biomass_Mg_per_ha=(round(float(kg(dbh).sum()) / 1000 / area_used, 1) if len(dbh) else 0.0) if ok else None,
                             mean_height_m=round(float(np.mean(hts)), 1) if hts else None,
                             circle_fully_in_scan=cov >= 0.98))
        Rmax = max(radii)
        A = all_trees[s["las"]]
        dist_all = np.array([np.hypot(t["x_meters"] - spot[0], t["y_meters"] - spot[1]) for t in A])
        for t, dd in zip(A, dist_all):
            if dd <= Rmax:
                tree_rows.append(dict(site=s["name"], distance_m=round(float(dd), 2), **t,
                                      passed_fit_check=passes(t, max_rmse, min_inlier),
                                      biomass_kg=round(float(kg(t["dbh_centimeters"])), 1)))
        maps.append((s["name"], [(t["x_meters"] - spot[0], t["y_meters"] - spot[1], t["dbh_centimeters"],
                                  passes(t, max_rmse, min_inlier))
                                 for t, dd in zip(A, dist_all) if dd <= Rmax + 3], radii))
    if not rows:
        sys.exit("No results.")
    for name, rr in (("biomass_results.csv", rows), ("biomass_trees.csv", tree_rows)):
        if rr:
            with open(d / name, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)

    print(f"\n================ TREES AND BIOMASS ({a.finder} finder, Jenkins 2003, {a.species}; "
          f"{'all trunks' if a.keep_all else 'checked trunks only'}) ================")
    print(f"{'site':<7}{'circle':>7}{'trees':>7}{'stems/ha':>10}{'mean DBH':>11}{'basal m2/ha':>13}"
          f"{'biomass Mg/ha':>15}{'mean ht':>9}")
    f = lambda v, w, d=1: (f"{v:>{w}.{d}f}" if v is not None else f"{'-':>{w}}")
    for r in rows:
        print(f"{r['name']:<7}{r['radius_m']:>6g}m{r['trees']:>7}{f(r['stems_per_ha'], 10, 0)}"
              f"{f(r['mean_dbh_cm'], 9)}cm{f(r['basal_area_m2_per_ha'], 13)}{f(r['biomass_Mg_per_ha'], 15)}"
              f"{f(r['mean_height_m'], 8)}m" + ("" if r["circle_fully_in_scan"] else
              f"  (only {r['circle_in_scan_pct']:.0f}% of the circle is in the scan" +
              ("; per-ha numbers use that part)" if a.allow_partial else "; per-ha numbers left out)")))

    plt = plt_()
    names = list(dict.fromkeys(r["name"] for r in rows))
    radii_all = sorted({r["radius_m"] for r in rows})
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    cols = ["#2a6f97", "#9cc5de", "#e08e0b", "#7b9e3a"]
    w = 0.8 / len(radii_all)
    for j, R in enumerate(radii_all):
        vals = {r["name"]: r for r in rows if r["radius_m"] == R}
        xs = np.arange(len(names)) + (j - (len(radii_all) - 1) / 2) * w
        for ax, key in zip(axs, ("basal_area_m2_per_ha", "biomass_Mg_per_ha")):
            ax.bar(xs, [(vals[n][key] if vals[n][key] is not None else np.nan) if n in vals else np.nan for n in names], w * 0.95, label=f"within {R:g} m",
                   color=cols[j % len(cols)])
    for ax, t in zip(axs, ("Basal area (m²/ha)", "Aboveground biomass (Mg/ha)")):
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names); ax.set_ylabel(t); tidy(ax)
        ax.legend(fontsize=8, frameon=False)
    axs[1].set_title(f"LiDAR trunk diameters + Jenkins 2003 ({a.species.replace('_', ' ')})", fontsize=9, loc="left")
    save(fig, d / "biomass_by_site.png")

    n = len(maps)
    fig, axs = plt.subplots(1, n, figsize=(3.2 * n, 3.4), squeeze=False)
    for ax, (name, pts, radii) in zip(axs[0], maps):
        Rm = max(radii)
        for R in radii:
            ax.add_patch(plt.Circle((0, 0), R, fill=False, ec="red", ls="--", lw=0.8))
        for x, y, dbh, ok in pts:   # trunks drawn 5x bigger than life so they are visible; hollow = failed check
            ax.add_patch(plt.Circle((x, y), 5 * dbh / 200, color="#6d4c41", alpha=0.8) if ok else
                         plt.Circle((x, y), 5 * dbh / 200, fill=False, ec="#6d4c41", ls=":", lw=1))
        ax.plot(0, 0, "r*", ms=10)
        ax.set_xlim(-Rm - 2, Rm + 2); ax.set_ylim(-Rm - 2, Rm + 2); ax.set_aspect("equal")
        n_ok = sum(1 for x, y, _, ok in pts if ok and np.hypot(x, y) <= Rm)
        n_all = sum(1 for x, y, _, ok in pts if np.hypot(x, y) <= Rm)
        ax.set_title(f"{name}: {n_ok} checked trunks ({n_all} found) within {Rm:g} m", fontsize=9)
        ax.set_xlabel("m east of spot", fontsize=8); ax.tick_params(labelsize=7)
    axs[0][0].set_ylabel("m north of spot", fontsize=8)
    save(fig, d / "tree_maps.png")
    print(f"\nSaved in {d}: biomass_results.csv, biomass_trees.csv, biomass_by_site.png, tree_maps.png (+ .pdf)")
    if a.finder == "stack":
        print(f"Check pictures: {d}\\trunk_check_<scan>.png (every red circle should sit on a real trunk).")
    if a.finder == "benhao":
        print("Check Benhao's pictures in dbh_runs\\<scan>\\run_*\\diagnostics: every circle should sit on a real trunk.")
    print("Tree maps: filled = passed the circle-fit check, hollow dotted = rough guess (not used unless --keep-all).")
    print("DBH is not yet checked against tape measurements; trees hidden under other crowns can be missed.")


if __name__ == "__main__":
    main()
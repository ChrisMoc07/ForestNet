r"""
Approximate replication of the GreenScatter 2025 crop results (paper Figure 21): runs Benhao's crop code two ways on
30 x 30 m squares rebuilt from his Terra exports, and makes the 3-bar-group chart (ground truth vs Benhao's settings vs
mine).

IMPORTANT (what this can and cannot show): Benhao's hand-cut evaluation areas are lost, so these squares are NOT the
exact areas behind the paper's numbers, and soybean square S is compared to the AVERAGE of the paper's two soybean
plots (D, E) because which plot it matches is unknown. The errors below are therefore an approximate check that the
pipeline still behaves like the paper, not a like-for-like comparison with it.

Usage (Miniforge, corn-density-env, inside D:\Christian\ForestNet\CornField):
    python rerun_2025.py                 run everything (both runs, all fields)
    python rerun_2025.py --skip-pipeline reuse the density/height results already made, redo only LAI + chart
    python rerun_2025.py --only benhao   (or --only mine) run just one of the two
    python rerun_2025.py --redo          recompute everything (normally finished fields and LAI results are reused)

The two runs (each in its own folder, so nothing in row_split_output\ is touched):
    runs_2025\benhao  Benhao's original code (his height_based_counter.py line from commit b4d6bf9, i.e. WITHOUT my
                      tile fix; rebuilt automatically, no backup file needed) and his LAI cube size for each field
                      (read from his saved results: A 5.5 mm, B 4.5 mm, D 5 mm, E 4.5 mm)
    runs_2025\mine    my code: tile-bug fix, and ONE cube size for every field, chosen from 0.5 / 1 / 2 cm.
                      Calibration and evaluation are kept apart: each field's LAI uses the size that worked best on the
                      OTHER fields (leave-one-field-out). With only three fields this is still a very small test.

Fields (GreenScatter paper, Figure 21) and the .las files Benhao used:
    A corn     ifarm_corn.las            B corn     morrow_plots.las        C corn  0822_corn.las
    D soybean  ifarm_soybean_green.las   E soybean  ifarm_soybean_yellow.las
    S soybean  ifarm_soybean.las  (square from the "ifarm soybean 1" flight; compared to the average of D and E)
The script looks for these files anywhere under data_2025\ and data\.

Ground truth: the exact values behind the paper's Figure 21, from Benhao's plotting script
(ForestNet/CornField/plotting/plot_bar.py).

Outputs in runs_2025\:
    results_2025.csv            every number, both runs
    bars_2025.png / .pdf        3-bar-group chart: LAI, density, height for each field
"""
import sys
import re
import csv
import shutil
import subprocess
import os
from pathlib import Path
import numpy as np

HERE = Path.cwd()
RUNS = HERE / "runs_2025"

FIELDS = {  # letter: (file stem, crop, Benhao's LAI tile, Benhao's LAI cube size in m or None)
    "A": ("ifarm_corn", "corn", "tile_1_1", 0.0055),
    "B": ("morrow_plots", "corn", "tile_1_0", 0.0045),
    "C": ("0822_corn", "corn", "tile_2_2", None),          # no LAI for field C in the paper
    "S": ("ifarm_soybean", "soybean", "tile_1_1", 0.005),   # soybean square (green/yellow parts unknown)
    "D": ("ifarm_soybean_green", "soybean", "tile_3_1", 0.005),
    "E": ("ifarm_soybean_yellow", "soybean", "tile_2_0", 0.0045),
}
GT = {  # exact ground truth from Benhao's Figure 21 script (ForestNet/CornField/plotting/plot_bar.py)
    "LAI":     {"A": 3.80522, "B": 1.58354, "D": 3.8501, "E": 0.6618, "S": 2.25595},
    "density": {"A": 7.792, "B": 7.258, "C": 10.3, "D": 18.615, "E": 19.592, "S": 19.1035},
    "height":  {"A": 2.483, "B": 2.06, "C": 2.41, "D": 0.674, "E": 0.753, "S": 0.7135},
}
# S = one 30 x 30 m soybean square from Benhao's "ifarm soybean 1" flight. Which part is the green field (D) and which
# the yellow field (E) is not in his files, so S is compared to the AVERAGE of D and E.
MY_SIZES = [0.005, 0.01, 0.02]
CODE = ["crop_pipeline.py", "crop_row_splitter.py", "density_based_counter.py", "height_based_counter.py",
        "common.py", "leaf_density_estimator.py", "config.yaml"]

skip_pipeline = "--skip-pipeline" in sys.argv
only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None


def find_las(stem):
    for root in (HERE / "data_2025", HERE / "data"):
        if root.exists():
            hits = sorted(root.rglob(f"{stem}.las"))
            if hits:
                return hits[0].resolve()
    return None


def setup(name):
    d = RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    for f in CODE:
        if (HERE / f).exists():
            shutil.copy2(HERE / f, d / f)
        else:
            print(f"  WARNING: {f} not found in {HERE}")
    hb = d / "height_based_counter.py"
    t = hb.read_text(encoding="utf-8") if hb.exists() else ""
    if name == "benhao":
        # Benhao's original line (ForestNet commit b4d6bf9), so his run really has the tile bug
        if FIXED_LINE in t:
            hb.write_text(t.replace(FIXED_LINE, ORIGINAL_LINE), encoding="utf-8")
        if ORIGINAL_LINE not in hb.read_text(encoding="utf-8"):
            sys.exit("Could not rebuild Benhao's original height_based_counter.py (line not found).")
        print("  benhao run: Benhao's original height_based_counter.py line (commit b4d6bf9, before the tile fix)")
    else:
        if ORIGINAL_LINE in t:
            hb.write_text(t.replace(ORIGINAL_LINE, FIXED_LINE), encoding="utf-8")
        print("  mine run: height_based_counter.py with the tile fix")
    return d


ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")   # Benhao's code prints Chinese text
ORIGINAL_LINE = "min_distance_bins = int(expected_spacing / bin_size)"
FIXED_LINE = "min_distance_bins = max(1, int(round(expected_spacing / bin_size)))"


def fingerprint(path, d):
    """Input file (name, size, time) + the run's code: cached results are reused only if both are unchanged."""
    import hashlib
    h = hashlib.sha256()
    st = Path(path).stat()
    h.update(f"{Path(path).name}|{st.st_size}|{int(st.st_mtime)}".encode())
    for f in CODE:
        if (d / f).exists():
            h.update((d / f).read_bytes())
    return h.hexdigest()[:16]


def run(cmd, cwd, log):
    with open(log, "a", encoding="utf-8", errors="replace") as fh:
        fh.write("\n>>> " + " ".join(map(str, cmd)) + "\n")
        fh.flush()
        r = subprocess.run([sys.executable, *map(str, cmd)], cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, env=ENV)
    return r.returncode == 0


def local_copy(path):
    """Benhao's code cuts the field into 1 cm strips; with GPS-size coordinates (x ~ 396,000 m) the computer can't
    tell neighbouring strips apart and it crashes. Make a copy moved so the corner is at (0, 0): same shape,
    same results. Done once per field, then reused."""
    import laspy
    h = laspy.open(path).header
    if abs(h.mins[0]) < 10000 and abs(h.mins[1]) < 10000:
        return path
    out = RUNS / "inputs" / path.name
    if out.exists() and out.stat().st_mtime >= path.stat().st_mtime:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    x0, y0, z0 = float(np.floor(h.mins[0])), float(np.floor(h.mins[1])), float(np.floor(h.mins[2]))
    hdr = laspy.LasHeader(point_format=3, version="1.2")
    hdr.scales = [0.001, 0.001, 0.001]
    hdr.offsets = [0.0, 0.0, 0.0]
    print(f"  moving {path.name} to local coordinates (corner at 0,0) ...")
    with laspy.open(path) as r, laspy.open(out, mode="w", header=hdr) as w:
        for pts in r.chunk_iterator(5_000_000):
            rec = laspy.ScaleAwarePointRecord.zeros(len(pts), header=hdr)
            rec.x = np.asarray(pts.x) - x0
            rec.y = np.asarray(pts.y) - y0
            rec.z = np.asarray(pts.z) - z0
            w.write_points(rec)
    return out


def read_summary(d, stem):
    f = d / "row_split_output" / stem / "crop_density_summary.txt"
    if not f.exists():
        return None, None, None
    t = f.read_text(encoding="utf-8", errors="replace")
    num = lambda pat: (float(m.group(1)) if (m := re.search(pat, t)) else None)
    return num(r"Average density:\s*([\d.]+)"), num(r"Average height:\s*([\d.]+)"), num(r"Total area:\s*([\d.]+)")


def lai(d, stem, tile, size):
    base = d / "row_split_output" / stem
    tdir = base / tile
    if not list(tdir.glob("*_full.las")):
        tiles = sorted(base.glob("tile_*"), key=lambda p: -sum(f.stat().st_size for f in p.glob("*_full.las")))
        tiles = [t for t in tiles if list(t.glob("*_full.las"))]
        if not tiles:
            return None, None
        print(f"    {tile} not found, using the biggest tile instead: {tiles[0].name}")
        tdir = tiles[0]
    s = str(size)
    ok = run(["leaf_density_estimator.py", tdir, "--vx", s, "--vy", s, "--vz", s], d, d / "log.txt")
    ys = list((tdir / "leaf_density_results").rglob("leaf_summary.yaml")) if ok else []
    if not ys:
        return None, tdir.name
    m = re.search(r"LAI_m2_m2:\s*([\d.eE+-]+)", ys[0].read_text(encoding="utf-8", errors="replace"))
    return (float(m.group(1)) if m else None), tdir.name


CACHE = RUNS / "lai_cache.json"


def lai_cached(d, stem, tile, size):
    """Same as lai(), but remembers finished results so a rerun only does what is new (delete lai_cache.json or
    use --redo to recompute everything)."""
    import json
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    tfile = sorted((d / "row_split_output" / stem / tile).glob("*_full.las"))
    tid = f"{tfile[0].stat().st_size}|{int(tfile[0].stat().st_mtime)}" if tfile else "none"
    key = f"{d.name}|{stem}|{tile}|{size}|{tid}"      # the tile file itself is part of the key
    if key in cache and "--redo" not in sys.argv:
        return cache[key][0], cache[key][1]
    v, t = lai(d, stem, tile, size)
    if v is not None:
        cache[key] = [v, t]
        RUNS.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(cache, indent=1))
    return v, t


def pct(est, gt):
    return None if est is None or gt is None else 100 * (est - gt) / gt


files = {k: find_las(v[0]) for k, v in FIELDS.items()}
for k, p in files.items():
    print(f"Field {k}: {p if p else 'NOT FOUND (' + FIELDS[k][0] + '.las), skipped'}")
fields = [k for k in FIELDS if files[k]]
if not fields:
    sys.exit("No 2025 .las files found under data_2025\\ or data\\. Unzip lidar_data.zip first.")
for k in fields:
    files[k] = local_copy(files[k])

res = {k: {} for k in fields}
for name in ("benhao", "mine"):
    if only and only != name:
        continue
    print(f"\n========== {name.upper()} run ==========")
    d = setup(name)
    for k in fields:
        stem, crop = FIELDS[k][0], FIELDS[k][1]
        fp_file = d / "row_split_output" / stem / "fingerprint.txt"
        fp = fingerprint(files[k], d)
        have = read_summary(d, stem)[0] is not None
        if have and not fp_file.exists() and "--redo" not in sys.argv:
            fp_file.write_text(fp)       # result from before fingerprints existed: adopt it once, said out loud
            print(f"  Field {k}: earlier result has no fingerprint yet; adopting it (use --redo to recompute)")
        done_before = (have and "--redo" not in sys.argv and fp_file.exists() and fp_file.read_text().strip() == fp)
        if done_before:
            print(f"  Field {k} ({stem}): density + height already done, reusing it")
        elif not skip_pipeline:
            print(f"  Field {k} ({stem}): density + height ... (several minutes)")
            if not run(["crop_pipeline.py", files[k], "--crop", crop], d, d / "log.txt"):
                print(f"    crop_pipeline FAILED, see {d / 'log.txt'}")
            else:
                fp_file.write_text(fp)
        dens, hgt, area = read_summary(d, stem)
        res[k][f"{name}_density"], res[k][f"{name}_height"], res[k][f"{name}_area"] = dens, hgt, area
        print(f"    density {dens}, height {hgt}, area {area} m2")
    print("  LAI ...")
    for k in fields:
        stem, _, tile, bsize = FIELDS[k]
        if k not in GT["LAI"]:
            continue
        if name == "benhao":
            if bsize:
                v, t = lai_cached(d, stem, tile, bsize)
                res[k]["benhao_LAI"], res[k]["benhao_LAI_size"], res[k]["LAI_tile"] = v, bsize, t
                print(f"    Field {k}: LAI {v} (cube {bsize*1000:g} mm, {t})")
        else:
            for s in MY_SIZES:
                v, t = lai_cached(d, stem, tile, s)
                res[k][f"mine_LAI_{s}"] = v
                print(f"    Field {k}: LAI {v} (cube {s*100:g} cm, {t})")

# pick my one cube size: smallest average |error| vs ground truth
best = None
if any(f"mine_LAI_{MY_SIZES[0]}" in res[k] for k in fields):
    errs = {}
    for s in MY_SIZES:
        e = [abs(pct(res[k].get(f"mine_LAI_{s}"), GT["LAI"][k])) for k in fields
             if k in GT["LAI"] and res[k].get(f"mine_LAI_{s}") is not None]
        if e:
            errs[s] = sum(e) / len(e)
    if errs:
        best = min(errs, key=errs.get)
        print("\nCube size chosen on ALL fields (calibration only, optimistic): " +
              ", ".join(f"{s*100:g} cm {v:.1f}%" for s, v in errs.items()) + f"  -> {best*100:g} cm")
        # evaluation: each field gets the size that was best on the OTHER fields (leave-one-field-out)
        lai_fields = [k for k in fields if k in GT["LAI"]]
        for k in fields:
            others = [o for o in lai_fields if o != k]
            e_o = {s: np.mean([abs(pct(res[o].get(f"mine_LAI_{s}"), GT["LAI"][o])) for o in others
                               if res[o].get(f"mine_LAI_{s}") is not None]) for s in MY_SIZES} if others else {}
            s_k = min(e_o, key=e_o.get) if e_o else best
            res[k]["mine_LAI"] = res[k].get(f"mine_LAI_{s_k}")
            res[k]["mine_LAI_size"] = s_k
            if k in GT["LAI"]:
                print(f"  leave-one-field-out: field {k} uses {s_k*100:g} cm (chosen on {', '.join(others)})")

# table + csv
RUNS.mkdir(exist_ok=True)
rows = []
print("\n================ RESULTS (error vs ground truth; approximate replication, see the note at the top) ================")
for metric in ("LAI", "density", "height"):
    print(f"\n{metric}:   field   ground truth   Benhao's settings   my settings")
    for k in fields:
        g = GT[metric].get(k)
        b, m = res[k].get(f"benhao_{metric}"), res[k].get(f"mine_{metric}")
        f = lambda v: "   -   " if v is None else f"{v:7.2f}"
        e = lambda v: "" if pct(v, g) is None else f" ({pct(v, g):+.0f}%)"
        print(f"            {k}       {f(g)}       {f(b)}{e(b):8}     {f(m)}{e(m)}")
        rows.append([metric, k, FIELDS[k][0], g, b, pct(b, g), m, pct(m, g)])
    for who in ("benhao", "mine"):
        es = [abs(pct(res[k].get(f"{who}_{metric}"), GT[metric].get(k))) for k in fields
              if pct(res[k].get(f"{who}_{metric}"), GT[metric].get(k)) is not None]
        if es:
            print(f"   average error, {who}: {sum(es)/len(es):.1f}%")
with open(RUNS / "results_2025.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["metric", "field", "file", "ground_truth", "benhao_settings", "benhao_err_pct",
                "my_settings", "my_err_pct"])
    w.writerows(rows)
    w.writerow([])
    w.writerow(["my LAI cube size (m)", best])
print(f"\nSaved {RUNS / 'results_2025.csv'}")

# 3-bar-group chart
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
labels = {"LAI": "Leaf area index (m²/m²)", "density": "Density (plants/m²)", "height": "Average height (m)"}
fig, axes = plt.subplots(3, 1, figsize=(7.5, 9.5))
for ax, metric in zip(axes, ("LAI", "density", "height")):
    ks = [k for k in fields if k in GT[metric]]
    x = np.arange(len(ks))
    vals = [[GT[metric][k] for k in ks],
            [res[k].get(f"benhao_{metric}") or 0 for k in ks],
            [res[k].get(f"mine_{metric}") or 0 for k in ks]]
    names = ["Ground truth", "Benhao's settings", "My settings" + (f" ({best*100:g} cm cubes)" if metric == "LAI" and best else "")]
    for i, (v, n, c) in enumerate(zip(vals, names, ["#dba73a", "#1f4e8c", "#5fa8d3"])):
        ax.bar(x + (i - 1) * 0.27, v, 0.27, label=n, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Field {k}\n{FIELDS[k][1].capitalize()}" for k in ks])
    ax.set_ylabel(labels[metric])
    ax.legend(fontsize=8, frameon=False, loc="best")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.suptitle("2025 fields: ground truth vs Benhao's code (his settings vs mine)", fontsize=11)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(RUNS / f"bars_2025.{ext}", dpi=300)
print(f"Saved {RUNS / 'bars_2025.png'} (+ .pdf)")

# one chart per measurement, like Luke's sketch: each field = a group of 3 bars (gt, his settings, my settings)
for metric in ("LAI", "density", "height"):
    ks = [k for k in fields if k in GT[metric]]
    x = np.arange(len(ks))
    vals = [[GT[metric][k] for k in ks],
            [res[k].get(f"benhao_{metric}") or 0 for k in ks],
            [res[k].get(f"mine_{metric}") or 0 for k in ks]]
    names = ["Ground truth", "Benhao's code, his settings",
             "Benhao's code, my settings" + (f" ({best*100:g} cm cubes)" if metric == "LAI" and best else "")]
    f2, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, (v, n, c) in enumerate(zip(vals, names, ["#dba73a", "#1f4e8c", "#5fa8d3"])):
        ax.bar(x + (i - 1) * 0.27, v, 0.27, label=n, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Field {k}\n{FIELDS[k][1].capitalize()}" for k in ks])
    ax.set_ylabel(labels[metric])
    ax.legend(fontsize=8, frameon=False, loc="best")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    f2.tight_layout()
    for ext in ("png", "pdf"):
        f2.savefig(RUNS / f"bars_2025_{metric}.{ext}", dpi=300)
    plt.close(f2)
print(f"Saved one chart per measurement: bars_2025_LAI / _density / _height (.png + .pdf)")
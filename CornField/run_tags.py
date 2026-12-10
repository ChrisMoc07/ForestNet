r"""
Run ground_density.py on Luke's 5 tag locations (11/18 forest scans) and make one results table + chart.

Usage (Miniforge, corn-density-env, inside D:\Christian\ForestNet\CornField):
    python run_tags.py                 (10 m circle)
    python run_tags.py --radius 6.1    (any circle radius in meters; results saved with _r6.1 in the name)

Expects the Terra exports (WGS 84 / UTM zone 16N) saved as:
    data\trees_1118_A.las  ...  data\trees_1118_E.las
Missing files are skipped, so you can run it after each scan finishes.

Outputs (in data\):
    tags_1118_results.csv   one row per location
    tags_1118_ranking.png   locations ranked by ground fraction (most open first)
    + the usual pictures for each scan (views, map, 3D) with the tag star and circle

Altitude: A, B flown at 25 m; C, D, E at 27 m (fewer points per m2).
  - ground fraction (ground / all points) does not depend on point density -> main number, no scaling needed
  - ground points per m2 does -> also reported "scaled" two ways:
      * Luke's GSD factor: 27 m scans x (0.84 / 0.78)^2 = x 1.160
      * measured density: scaled to the average points per m2 of the 25 m scans
"""
import re
import subprocess
import sys
import os
from pathlib import Path

TAGS = {  # Luke, 11/18 (lat, lon, altitude m)
    "A": (40.1299282, -88.1473646, 25),
    "B": (40.12940447, -88.14754453, 25),
    "C": (40.1292752, -88.14767577, 27),
    "D": (40.12925223, -88.14701933, 27),
    "E": (40.12970273, -88.14561297, 27),
}
RADIUS, THR = 10.0, 0.2
if "--radius" in sys.argv:
    RADIUS = float(sys.argv[sys.argv.index("--radius") + 1])
TAG = "" if RADIUS == 10 else f"_r{RADIUS:g}"   # keeps the 10 m files; other sizes get their own names
R = f"{RADIUS:g} m"
GSD_FACTOR = (0.84 / 0.78) ** 2
DATA = Path("data")

rows = []
env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
for loc, (lat, lon, alt) in TAGS.items():
    las = DATA / f"trees_1118_{loc}.las"
    if not las.exists():
        print(f"{loc}: {las} not found, skipped")
        continue
    print(f"\n===== Location {loc} ({alt} m) =====")
    r = subprocess.run([sys.executable, "ground_density.py", str(las), "--tag", str(lat), str(lon),
                        "--radius", str(RADIUS), "--thr", str(THR)],
                       capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    print(r.stdout[-2500:])
    if r.returncode != 0:
        print(r.stderr[-1500:])
        continue
    out = r.stdout
    inside = "inside the scan" in out
    cover = re.search(r"\((\d+)% of the circle inside the scan\)", out)
    dens = re.search(r"All points: [\d,]+\s+\(([\d,\.]+) per m2\)", out)
    g = re.search(rf"  thr {THR:.1f} m: ground points per m2 = ([\d,\.]+)\s+ground fraction = ([\d\.]+)", out)
    if not (dens and g):
        print(f"{loc}: could not read the circle results (is the tag outside the scan?)")
        continue
    rows.append(dict(loc=loc, alt=alt, inside=inside, cover=int(cover.group(1)) if cover else None,
                     dens=float(dens.group(1).replace(",", "")),
                     gpm2=float(g.group(1).replace(",", "")), frac=float(g.group(2))))

if not rows:
    sys.exit("No results yet.")

ref = [r["dens"] for r in rows if r["alt"] == 25]
ref_dens = sum(ref) / len(ref) if ref else max(r["dens"] for r in rows)
for r in rows:
    r["gpm2_gsd"] = r["gpm2"] * (GSD_FACTOR if r["alt"] == 27 else 1.0)
    r["gpm2_dens"] = r["gpm2"] * ref_dens / r["dens"] if r["dens"] else 0.0

hdr = ("location,altitude_m,tag_inside,circle_covered_pct,points_per_m2,ground_per_m2,ground_fraction,"
       "ground_per_m2_scaled_gsd,ground_per_m2_scaled_density")
lines = [hdr] + [f"{r['loc']},{r['alt']},{r['inside']},{r['cover']},{r['dens']:.1f},{r['gpm2']:.1f},"
                 f"{r['frac']:.4f},{r['gpm2_gsd']:.1f},{r['gpm2_dens']:.1f}" for r in rows]
(DATA / f"tags_1118_results{TAG}.csv").write_text("\n".join(lines) + "\n")

print(f"\n================ SUMMARY (within {R} of each tag, 20 cm cutoff) ================")
print(f"{'Loc':<4}{'Alt':>5}{'Pts/m2':>9}{'Ground/m2':>11}{'Ground %':>10}{'GSD-scaled':>12}{'Dens-scaled':>13}")
for r in sorted(rows, key=lambda r: -r["frac"]):
    print(f"{r['loc']:<4}{r['alt']:>5}{r['dens']:>9.0f}{r['gpm2']:>11.1f}{100*r['frac']:>9.2f}%"
          f"{r['gpm2_gsd']:>12.1f}{r['gpm2_dens']:>13.1f}" + ("" if r["inside"] else "   <-- TAG OUTSIDE SCAN"))
print(f"\nSaved {DATA / f'tags_1118_results{TAG}.csv'}  (ranked most open -> most closed by ground %)")

# ranking chart
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
s = sorted(rows, key=lambda r: -r["frac"])
fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=150)
cols = ["#2a6f97" if r["alt"] == 25 else "#61a5c2" for r in s]
bars = ax.bar([r["loc"] for r in s], [100 * r["frac"] for r in s], color=cols, width=0.6)
for b, r in zip(bars, s):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{100*r['frac']:.1f}%", ha="center", va="bottom", fontsize=9)
ax.set_ylabel(f"Ground fraction within {R} of tag (%)")
ax.set_xlabel("Tag location (dark = 25 m flight, light = 27 m)")
ax.set_title("Canopy openness at each tag (higher = more open)", loc="left", fontsize=10)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(DATA / f"tags_1118_ranking{TAG}.png")
print(f"Saved {DATA / f'tags_1118_ranking{TAG}.png'}")
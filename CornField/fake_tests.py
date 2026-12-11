r"""
fake_tests.py - tests every method on FAKE scans where the right answer is known, and saves the results as
pictures and tables for the README. Christian Moczarny, iSENS Lab UIUC, Fall 2026.

Run from the Miniforge Prompt (corn-density-env) inside the CornField folder:
    python fake_tests.py
    python fake_tests.py --biomass-code ..\Biomass      (also tests Benhao's trunk finder; default ..\Biomass)

Saves:
    fake_tests_out\fake_tests.csv          every test: what it should be, what the method found
    fake_tests_out\fake_tests.png          ground fraction, understory, thinning and gap-LAI tests
    fake_tests_out\fake_trunks.png         fake cluttered forest: true trunks vs my trunk finder vs Benhao's
    fake_tests_out\fake_trunks.csv         trunk finder scores
    fake_tests_out\trunk_check_fake_forest.png

The fake forest/fields are random but fixed (same seed), so everyone gets the same numbers.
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
from lidar_tools import (fake_forest, ground_surface, layer_numbers, lai_voxel, remove_ground_adaptive,
                         utm_from_latlon, plt_, tidy, save, need)
from tree_biomass import find_trunks_stack, JENKINS, biomass_code_dir

OUT = Path("fake_tests_out")


def make_cluttered_forest(path, seed=7, noise=0.008):
    """50 x 50 m fake forest: 25 trees (DBH 12-70 cm, only ~70% of each trunk visible, slight lean, branches),
    250 shrub clumps 0.2-3.5 m tall, crowns, and ground. Returns the true trees."""
    laspy = need("laspy")
    rng = np.random.default_rng(seed)
    E, N, _ = utm_from_latlon(40.1299282, -88.1473646)
    S = 50
    pts, trees, xs = [], [], []
    while len(trees) < 25:
        p = rng.uniform(4, S - 4, 2)
        if all(np.hypot(*(p - q)) > 5 for q in xs):
            xs.append(p); trees.append((p[0], p[1], rng.uniform(0.12, 0.7), rng.uniform(12, 22)))
    gx, gy = rng.uniform(0, S, 600000), rng.uniform(0, S, 600000)
    pts.append(np.c_[gx, gy, rng.normal(0, 0.02, len(gx))])
    for tx, ty, d, h in trees:
        n = int(2500 * d / 0.3 * h / 15)
        a = rng.uniform(-0.3 * np.pi, 1.1 * np.pi, n)
        zz = rng.uniform(0, h * 0.6, n)
        pts.append(np.c_[tx + 0.02 * zz + d / 2 * np.cos(a) + rng.normal(0, noise, n),
                         ty + d / 2 * np.sin(a) + rng.normal(0, noise, n), zz])
        m = 20000
        r = rng.uniform(0, 1, m) ** 0.5 * h * 0.3; a = rng.uniform(0, 2 * np.pi, m)
        pts.append(np.c_[tx + r * np.cos(a), ty + r * np.sin(a), h * 0.55 + rng.uniform(0, h * 0.45, m) * (1 - r / (h * 0.3))])
        for _ in range(3):
            b0 = rng.uniform(1, 3); ang = rng.uniform(0, 2 * np.pi); L = rng.uniform(0.5, 2); t = rng.uniform(0, 1, 400)
            pts.append(np.c_[tx + np.cos(ang) * (d / 2 + L * t) + rng.normal(0, 0.02, 400),
                             ty + np.sin(ang) * (d / 2 + L * t) + rng.normal(0, 0.02, 400), b0 + 0.5 * L * t])
    for _ in range(250):
        c = rng.uniform(0, S, 2); R = rng.uniform(0.3, 1.2); H = rng.uniform(0.8, 3.5); m = 1500
        r = R * rng.uniform(0, 1, m) ** 0.5; a = rng.uniform(0, 2 * np.pi, m)
        pts.append(np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a), rng.uniform(0.2, H, m)])
    P = np.vstack(pts); P[:, 0] += E - S / 2; P[:, 1] += N - S / 2; P[:, 2] += 200
    hdr = laspy.LasHeader(point_format=3, version="1.2"); hdr.scales = [0.001] * 3
    hdr.offsets = [float(np.floor(P[:, 0].min())), float(np.floor(P[:, 1].min())), 0.0]
    las = laspy.LasData(hdr); las.x, las.y, las.z = P.T; las.write(path)
    return [dict(x=t[0] + E - S / 2, y=t[1] + N - S / 2, dbh=t[2] * 100) for t in trees], (E, N)


def score(found, truth):
    hit, errs = 0, []
    for t in found:
        d = [np.hypot(t["x_meters"] - q["x"], t["y_meters"] - q["y"]) for q in truth]
        i = int(np.argmin(d))
        if d[i] < 0.5:
            hit += 1; errs.append(t["dbh_centimeters"] - truth[i]["dbh"])
    return hit, len(found) - hit, (float(np.median(np.abs(errs))) if errs else np.nan), (float(np.max(np.abs(errs))) if errs else np.nan)


def biomass_within(trees, cx, cy, R, key_x, key_y, key_d):
    b0, b1 = JENKINS["mixed_hardwood"]
    sel = [t for t in trees if np.hypot(t[key_x] - cx, t[key_y] - cy) <= R]
    return sum(np.exp(b0 + b1 * np.log(t[key_d])) for t in sel) / 1000 / (np.pi * R * R / 10000)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--biomass-code", default=None)
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(1)
    rows = []

    print("1) Ground fraction on fake forests")
    gf = []
    for target in (0.30, 0.20, 0.10, 0.05, 0.02):
        x, y, z = fake_forest(rng, 400_000, 1 - target / 0.7, 0.3)
        hag, _ = ground_surface(x, y, z)
        got = 100 * np.mean(hag < 0.2); gf.append((100 * target, got))
        rows.append(["ground fraction (%)", 100 * target, round(got, 2)]); print(f"   should be {100*target:5.1f}%  found {got:6.2f}%")

    print("2) Understory on fake forests")
    us = []
    for pu in (0.6, 0.45, 0.3, 0.2, 0.1):
        x, y, z = fake_forest(rng, 400_000, 0.5, pu)
        hag, _ = ground_surface(x, y, z)
        got = 100 * layer_numbers(hag, np.ones(len(x), bool))["understory_interception"]; us.append((100 * pu, got))
        rows.append(["understory interception (%)", 100 * pu, round(got, 2)]); print(f"   should be {100*pu:5.1f}%  found {got:6.2f}%")

    print("3) Flying higher: thinning one fake forest")
    x, y, z = fake_forest(rng, 1_000_000, 0.6, 0.3)
    area = 40 * 40
    th = []
    for keep in (1, 0.5, 0.25, 0.1, 0.05, 0.02):
        k = np.arange(len(x)) if keep == 1 else rng.choice(len(x), int(len(x) * keep), replace=False)
        hag, _ = ground_surface(x[k], y[k], z[k])
        L = layer_numbers(hag, np.ones(len(k), bool))
        th.append((len(k) / area, 100 * L["ground_fraction"], 100 * L["understory_interception"], (hag < 0.2).sum() / area))
        rows.append([f"thinning {100*keep:g}%: ground fraction (%)", 28.0, round(th[-1][1], 2)])
        rows.append([f"thinning {100*keep:g}%: understory (%)", 30.0, round(th[-1][2], 2)])
        print(f"   {len(k)/area:6.0f} pts/m2: ground {th[-1][1]:5.2f}%  understory {th[-1][2]:5.2f}%  ground pts/m2 {th[-1][3]:6.1f}")

    print("4) LAI from gap fraction on fake crops")
    gl = []
    for lai in (0.5, 1, 2, 3, 4, 5):
        x, y, z = fake_forest(rng, 300_000, 0.0, 1 - np.exp(-0.5 * lai))
        hag, _ = ground_surface(x, y, z)
        got = layer_numbers(hag, np.ones(len(x), bool))["lai_gap"]; gl.append((lai, got))
        rows.append(["gap-fraction LAI", lai, round(got, 3)]); print(f"   should be {lai:4.1f}  found {got:5.2f}")

    print("5) Cube LAI matches Benhao's code")
    try:
        import io, contextlib
        sys.path.insert(0, str(Path.cwd()))
        import leaf_density_estimator as lde
        xs, ys = rng.uniform(0, 3, 300_000).astype(np.float32), rng.uniform(0, 3, 300_000).astype(np.float32)
        zs = np.where(rng.random(300_000) < 0.2, rng.normal(0, 0.01, 300_000), rng.uniform(0.1, 2, 300_000)).astype(np.float32)
        for v in (0.005, 0.01, 0.02):
            with contextlib.redirect_stdout(io.StringIO()):
                xb, yb, zb = lde.remove_ground_adaptive(xs, ys, zs, 1.0, 15.0)
                vg, _ = lde.voxelize_point_cloud(xb, yb, zb, v, v, v)
                _, pg = lde.compute_gap_probability(vg)
                ref = float(np.sum(lde.compute_lad_beer_lambert(pg, v, 0.5)) * v)
            mine = lai_voxel(*remove_ground_adaptive(xs, ys, zs), v)
            rows.append([f"cube LAI, {v*100:g} cm cubes (Benhao's code = expected)", round(ref, 6), round(mine, 6)])
            print(f"   {v*100:g} cm: Benhao {ref:.6f}  mine {mine:.6f}")
    except ImportError:
        print("   (leaf_density_estimator.py not here, skipped)")

    with open(OUT / "fake_tests.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["test", "should_be", "found"]); w.writerows(rows)

    plt = plt_()
    fig, axs = plt.subplots(1, 4, figsize=(17, 4))
    for ax, data, t, lab in ((axs[0], gf, "Ground fraction", "%"), (axs[1], us, "Understory interception", "%"),
                             (axs[3], gl, "LAI from gap fraction", "m²/m²")):
        e, g = zip(*data)
        m = max(max(e), max(g)) * 1.1
        ax.plot([0, m], [0, m], "--", color="0.6", lw=1, label="perfect")
        ax.plot(e, g, "o", color="#2a6f97", ms=7, label="found")
        ax.set_xlabel(f"Right answer ({lab})"); ax.set_ylabel(f"Found ({lab})"); ax.set_title(f"Fake test: {t}", fontsize=10, loc="left")
        ax.legend(fontsize=8, frameon=False); tidy(ax)
    d, g1, u1, gp = zip(*th)
    ax = axs[2]
    ax.plot(d, g1, "o-", color="#2a6f97", label="ground fraction (%)")
    ax.plot(d, u1, "s-", color="#e08e0b", label="understory (%)")
    ax.plot(d, gp, "^--", color="0.5", label="ground points per m² (raw count)")
    ax.set_xscale("log"); ax.set_xlabel("Points per m² (fewer = flying higher)")
    ax.set_title("Fake test: thinning the points", fontsize=10, loc="left"); ax.legend(fontsize=8, frameon=False); tidy(ax)
    save(fig, OUT / "fake_tests.png")

    print("6) Trunk finders on a fake cluttered forest (25 trees, 250 shrubs, branches)")
    las = OUT / "fake_forest.las"
    truth, (E, N) = make_cluttered_forest(las)
    found = {"Stack of circles (mine)": find_trunks_stack(las, picture=OUT / "trunk_check_fake_forest.png")}
    bdir = biomass_code_dir(a.biomass_code)
    if (bdir / "run_dbh_estimator.py").exists():
        yaml = need("yaml")
        cfg = yaml.safe_load((bdir / "config_dbh_estimator.yaml").read_text(encoding="utf-8"))
        root = (OUT / "benhao_run").resolve()
        cfg["input_data"] = {"point_cloud_file_path": str(las.resolve())}
        cfg["dbh_estimator_output"] = {"output_root_directory_path": str(root), "output_json_filename": "trees.json"}
        root.mkdir(exist_ok=True)
        (root / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        with open(root / "log.txt", "w", encoding="utf-8", errors="replace") as fh:
            subprocess.run([sys.executable, "run_dbh_estimator.py", "--config", str(root / "config_used.yaml")],
                           cwd=bdir, stdout=fh, stderr=subprocess.STDOUT, env=env)
        js = sorted(root.glob("run_*/trees.json"))
        if js:
            B = json.loads(js[-1].read_text())["trees"]
            found["Benhao's (everything it returns)"] = B
            found["Benhao's (strict fits only)"] = [t for t in B if t["fit_rmse_meters"] <= 0.07 and t["fit_inlier_ratio"] >= 0.3]
    else:
        print("   (Benhao's Biomass folder not found: only my finder is tested)")
    cx, cy = E, N
    true_bm = biomass_within(truth, cx, cy, 20, "x", "y", "dbh")
    trows = []
    for name, T in found.items():
        hit, fake, med, mx = score(T, truth)
        bm = biomass_within(T, cx, cy, 20, "x_meters", "y_meters", "dbh_centimeters")
        trows.append([name, hit, fake, round(med, 2), round(mx, 2), round(bm, 1)])
        print(f"   {name:34s} real {hit:2d}/25  fake {fake:2d}  DBH error median {med:5.1f} cm (worst {mx:5.1f})  "
              f"biomass within 20 m {bm:6.1f} Mg/ha (true {true_bm:.1f})")
    with open(OUT / "fake_trunks.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["finder", "real_trunks_found_of_25", "fake_trunks", "dbh_error_median_cm", "dbh_error_worst_cm",
                    "biomass_within_20m_Mg_per_ha"])
        w.writerows(trows); w.writerow(["TRUE", 25, 0, 0, 0, round(true_bm, 1)])

    fig, axs = plt.subplots(1, len(found), figsize=(5.2 * len(found), 6.2), squeeze=False)
    for ax, (name, T) in zip(axs[0], found.items()):
        for q in truth:
            ax.add_patch(plt.Circle((q["x"] - E, q["y"] - N), 3 * q["dbh"] / 200, color="0.8"))
        for t in T:
            real = min(np.hypot(t["x_meters"] - q["x"], t["y_meters"] - q["y"]) for q in truth) < 0.5
            ax.add_patch(plt.Circle((t["x_meters"] - E, t["y_meters"] - N), 3 * t["dbh_centimeters"] / 200, fill=False,
                                    ec="#2e7d32" if real else "#c62828", lw=1.5))
        hit, fake, med, _ = score(T, truth)
        ax.set_xlim(-26, 26); ax.set_ylim(-26, 26); ax.set_aspect("equal")
        ax.set_title(f"{name}\n{hit}/25 real (green), {fake} fake (red)", fontsize=9)
        ax.set_xlabel("m"); tidy(ax)
    axs[0][0].set_ylabel("m (grey = true trunks, drawn 3x size)")
    save(fig, OUT / "fake_trunks.png")
    print(f"\nSaved in {OUT}: fake_tests.csv, fake_tests.png, fake_trunks.csv, fake_trunks.png, trunk_check_fake_forest.png")


if __name__ == "__main__":
    main()
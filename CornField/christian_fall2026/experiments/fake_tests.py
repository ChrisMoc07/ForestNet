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
import shutil
import subprocess
from pathlib import Path
import numpy as np

_here = Path(__file__).resolve().parent
for _p in (_here, _here.parent / "tools"):          # works next to the tools or from the experiments folder
    sys.path.insert(0, str(_p))
from lidar_tools import (fake_forest, ground_surface, layer_numbers, lai_voxel, remove_ground_adaptive,
                         utm_from_latlon, plt_, tidy, save, need)
from tree_biomass import find_trunks_stack, JENKINS, biomass_code_dir

OUT = Path("fake_tests_out")


def make_cluttered_forest(path, seed=7, noise=0.008, visible=0.7, n_shrubs=250, slope=0.0, spacing=5.0, n_trees=25):
    """50 x 50 m fake forest: n_trees trees (DBH 12-70 cm, `visible` share of each trunk's circumference has points,
    slight lean, branches), n_shrubs shrub clumps 0.2-3.5 m tall, crowns, and ground tilted by `slope` (m per m).
    Simplified on purpose: every surface gets points (no shadowing by the canopy, one return per point), so it tests
    the trunk-finding logic, not how much of a real trunk a drone can see. Returns the true trees."""
    laspy = need("laspy")
    rng = np.random.default_rng(seed)
    E, N, _ = utm_from_latlon(40.1299282, -88.1473646)
    S = 50
    pts, trees, xs = [], [], []
    tries = 0
    while len(trees) < n_trees and tries < 100000:
        tries += 1
        p = rng.uniform(4, S - 4, 2)
        if all(np.hypot(*(p - q)) > spacing for q in xs):
            xs.append(p); trees.append((p[0], p[1], rng.uniform(0.12, 0.7), rng.uniform(12, 22)))
    gx, gy = rng.uniform(0, S, 600000), rng.uniform(0, S, 600000)
    pts.append(np.c_[gx, gy, rng.normal(0, 0.02, len(gx))])
    for tx, ty, d, h in trees:
        n = int(2500 * d / 0.3 * h / 15)
        start = rng.uniform(0, 2 * np.pi)
        a = start + rng.uniform(0, 2 * np.pi * visible, n)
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
    for _ in range(n_shrubs):
        c = rng.uniform(0, S, 2); R = rng.uniform(0.3, 1.2); H = rng.uniform(0.8, 3.5); m = 1500
        r = R * rng.uniform(0, 1, m) ** 0.5; a = rng.uniform(0, 2 * np.pi, m)
        pts.append(np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a), rng.uniform(0.2, H, m)])
    P = np.vstack(pts)
    P[:, 2] += slope * P[:, 0]                       # tilted ground: everything sits on the slope
    P[:, 0] += E - S / 2; P[:, 1] += N - S / 2; P[:, 2] += 200
    hdr = laspy.LasHeader(point_format=3, version="1.2"); hdr.scales = [0.001] * 3
    hdr.offsets = [float(np.floor(P[:, 0].min())), float(np.floor(P[:, 1].min())), 0.0]
    las = laspy.LasData(hdr); las.x, las.y, las.z = P.T; las.write(path)
    return [dict(x=t[0] + E - S / 2, y=t[1] + N - S / 2, dbh=t[2] * 100) for t in trees], (E, N)


def match(found, truth, max_dist=0.5):
    """One-to-one matching: each true tree can be claimed by at most one detection (closest pairs first)."""
    pairs = sorted((np.hypot(t["x_meters"] - q["x"], t["y_meters"] - q["y"]), i, j)
                   for i, t in enumerate(found) for j, q in enumerate(truth))
    used_f, used_t, m = set(), set(), []
    for d, i, j in pairs:
        if d > max_dist:
            break
        if i not in used_f and j not in used_t:
            used_f.add(i); used_t.add(j); m.append((i, j))
    return m


def score(found, truth):
    m = match(found, truth)
    errs = [found[i]["dbh_centimeters"] - truth[j]["dbh"] for i, j in m]
    return len(m), len(found) - len(m), (float(np.median(np.abs(errs))) if errs else np.nan), (float(np.max(np.abs(errs))) if errs else np.nan)


def run_benhao(las, bdir, root):
    """Benhao's trunk finder on one fake scan. Returns its trees, or None if it is not available / failed."""
    if not (bdir / "run_dbh_estimator.py").exists():
        return None
    yaml = need("yaml")
    cfg = yaml.safe_load((bdir / "config_dbh_estimator.yaml").read_text(encoding="utf-8"))
    root = Path(root).resolve()
    cfg["input_data"] = {"point_cloud_file_path": str(Path(las).resolve())}
    cfg["dbh_estimator_output"] = {"output_root_directory_path": str(root), "output_json_filename": "trees.json"}
    cfg.setdefault("dbh_estimator", {})["enable_diagnostic_plots"] = False
    root.mkdir(parents=True, exist_ok=True)
    (root / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    before = set(root.glob("run_*"))
    with open(root / "log.txt", "a", encoding="utf-8", errors="replace") as fh:
        subprocess.run([sys.executable, "run_dbh_estimator.py", "--config", str(root / "config_used.yaml")],
                       cwd=bdir, stdout=fh, stderr=subprocess.STDOUT, env=env)
    new = sorted(set(root.glob("run_*")) - before)
    js = [r / "trees.json" for r in new if (r / "trees.json").exists()]
    return json.loads(js[-1].read_text())["trees"] if js else None


def strict(B):
    return [t for t in B if t["fit_rmse_meters"] <= 0.07 and t["fit_inlier_ratio"] >= 0.3]


CONDITIONS = {   # name: settings for make_cluttered_forest
    "baseline": dict(),
    "noisy trunks (2 cm)": dict(noise=0.02),
    "less trunk visible (40%)": dict(visible=0.4),
    "dense shrubs (500)": dict(n_shrubs=500),
    "steep slope (15%)": dict(slope=0.15),
    "crowded trees (2 m apart)": dict(spacing=2.0, n_trees=40),
}


def benchmark(bdir, seeds, out):
    """Every condition x seed: precision, recall, DBH error on matched trees, and biomass error split into the part
    from missed / fake trees and the part from DBH error."""
    rows = []
    tmp = out / "benchmark_scenes"; tmp.mkdir(exist_ok=True)
    for cname, kw in CONDITIONS.items():
        for seed in seeds:
            las = tmp / "scene.las"
            truth, (E, N) = make_cluttered_forest(las, seed=seed, **kw)
            finders = {"stack (mine)": find_trunks_stack(las)}
            B = run_benhao(las, bdir, tmp / "benhao")
            if B is not None:
                finders["Benhao all"] = B
                finders["Benhao strict"] = strict(B)
            true_bm = biomass_within(truth, E, N, 20, "x", "y", "dbh")
            for fname, T in finders.items():
                m = match(T, truth)
                tp, fp, fn = len(m), len(T) - len(m), len(truth) - len(m)
                err = [T[i]["dbh_centimeters"] - truth[j]["dbh"] for i, j in m]
                bm = biomass_within(T, E, N, 20, "x_meters", "y_meters", "dbh_centimeters")
                # same detections, but with the TRUE diameters: isolates the effect of missed/fake trees
                tt = [dict(x=truth[j]["x"], y=truth[j]["y"], dbh=truth[j]["dbh"]) for i, j in m]
                bm_true_dbh = biomass_within(tt, E, N, 20, "x", "y", "dbh")
                rows.append(dict(condition=cname, seed=seed, finder=fname, true_trees=len(truth), tp=tp, fp=fp, fn=fn,
                                 precision=tp / max(tp + fp, 1), recall=tp / max(len(truth), 1),
                                 dbh_mae_cm=float(np.mean(np.abs(err))) if err else np.nan,
                                 biomass_true=true_bm, biomass_found=bm,
                                 biomass_error_pct=100 * (bm - true_bm) / true_bm if true_bm else np.nan,
                                 biomass_error_from_missing_pct=100 * (bm_true_dbh - true_bm) / true_bm if true_bm else np.nan))
            print(f"   {cname:28s} seed {seed}: " + "  ".join(
                f"{r['finder']} {r['tp']}/{r['true_trees']} found, {r['fp']} fake" for r in rows[-len(finders):]))
    shutil.rmtree(tmp, ignore_errors=True)
    with open(out / "trunk_benchmark.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # summary: mean +/- sd over seeds
    summ = []
    for cname in CONDITIONS:
        for fname in dict.fromkeys(r["finder"] for r in rows):
            rr = [r for r in rows if r["condition"] == cname and r["finder"] == fname]
            if not rr:
                continue
            ms = lambda k: (float(np.nanmean([r[k] for r in rr])), float(np.nanstd([r[k] for r in rr])))
            summ.append(dict(condition=cname, finder=fname, scenes=len(rr),
                             **{f"{k}_mean": round(ms(k)[0], 3) for k in ("precision", "recall", "dbh_mae_cm",
                                                                          "biomass_error_pct", "biomass_error_from_missing_pct")},
                             **{f"{k}_sd": round(ms(k)[1], 3) for k in ("precision", "recall", "dbh_mae_cm", "biomass_error_pct")}))
    with open(out / "trunk_benchmark_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
    print(f"\n   {'condition':28s}{'finder':16s}{'precision':>12s}{'recall':>12s}{'DBH error':>12s}{'biomass err':>13s}")
    for r in summ:
        print(f"   {r['condition']:28s}{r['finder']:16s}{r['precision_mean']:7.2f}+-{r['precision_sd']:.2f}"
              f"{r['recall_mean']:7.2f}+-{r['recall_sd']:.2f}{r['dbh_mae_cm_mean']:8.1f} cm"
              f"{r['biomass_error_pct_mean']:+9.0f}%+-{r['biomass_error_pct_sd']:.0f}")
    plt = plt_()
    fnames = list(dict.fromkeys(r["finder"] for r in summ))
    cols = {"stack (mine)": "#2e7d32", "Benhao all": "#c62828", "Benhao strict": "#9e9e9e"}
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
    x = np.arange(len(CONDITIONS)); w = 0.8 / len(fnames)
    for k, (ax, key, lab) in enumerate(zip(axs, ("precision", "recall", "biomass_error_pct"),
                                          ("Precision (share of detections that are real)",
                                           "Recall (share of real trees found)", "Biomass error within 20 m (%)"))):
        for i, fn in enumerate(fnames):
            rr = [next(r for r in summ if r["condition"] == c and r["finder"] == fn) for c in CONDITIONS]
            ax.bar(x + (i - (len(fnames) - 1) / 2) * w, [r[f"{key}_mean"] for r in rr], w * 0.95,
                   yerr=[r[f"{key}_sd"] for r in rr], capsize=2, color=cols.get(fn, "0.5"), label=fn)
        ax.set_xticks(x); ax.set_xticklabels(list(CONDITIONS), rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(lab, fontsize=9); tidy(ax)
        if key == "biomass_error_pct":
            ax.axhline(0, color="k", lw=0.8)
    axs[1].legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle(f"Trunk finders on fake cluttered forests: mean ± sd over {len(seeds)} scenes per condition", fontsize=11)
    save(fig, out / "trunk_benchmark.png")
    return summ


def biomass_within(trees, cx, cy, R, key_x, key_y, key_d):
    b0, b1 = JENKINS["mixed_hardwood"]
    sel = [t for t in trees if np.hypot(t[key_x] - cx, t[key_y] - cy) <= R]
    return sum(np.exp(b0 + b1 * np.log(t[key_d])) for t in sel) / 1000 / (np.pi * R * R / 10000)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--biomass-code", default=None)
    p.add_argument("--seeds", type=int, default=5, help="fake scenes per condition in the trunk benchmark (default 5)")
    p.add_argument("--quick", action="store_true", help="skip the trunk benchmark (only the single example scene)")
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

    print("3) Random point loss: thinning one fake forest")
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
    ax.set_xscale("log"); ax.set_xlabel("Points per m² after randomly removing points")
    ax.set_title("Fake test: thinning the points", fontsize=10, loc="left"); ax.legend(fontsize=8, frameon=False); tidy(ax)
    save(fig, OUT / "fake_tests.png")

    print("6) Trunk finders on a fake cluttered forest (25 trees, 250 shrubs, branches)")
    las = OUT / "fake_forest.las"
    truth, (E, N) = make_cluttered_forest(las)
    found = {"Stack of circles (mine)": find_trunks_stack(las, picture=OUT / "trunk_check_fake_forest.png")}
    bdir = biomass_code_dir(a.biomass_code)
    shutil.rmtree(OUT / "benhao_run", ignore_errors=True)
    B = run_benhao(las, bdir, OUT / "benhao_run")
    if B is not None:
        found["Benhao's (everything it returns)"] = B
        found["Benhao's (strict fits only)"] = strict(B)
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
    if not a.quick:
        print(f"7) Trunk benchmark: {len(CONDITIONS)} conditions x {a.seeds} fake scenes (several minutes)")
        benchmark(bdir, list(range(1, a.seeds + 1)), OUT)
    import platform
    import importlib.metadata as md
    vers = {"python": platform.python_version()}
    for pkg in ("numpy", "scipy", "laspy", "matplotlib"):
        try:
            vers[pkg] = md.version(pkg)
        except Exception:
            vers[pkg] = "?"
    (OUT / "environment.json").write_text(json.dumps(vers, indent=1))
    print(f"\nSaved in {OUT}: fake_tests.csv/.png, fake_trunks.csv/.png, trunk_check_fake_forest.png"
          + ("" if a.quick else ", trunk_benchmark.csv, trunk_benchmark_summary.csv, trunk_benchmark.png") + ", environment.json")
    print("Package versions are saved in environment.json: RANSAC uses random numbers, so other versions can differ slightly.")


if __name__ == "__main__":
    main()
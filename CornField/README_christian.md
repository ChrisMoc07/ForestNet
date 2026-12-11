# Drone LiDAR Tools — Fall 2026

**Christian Moczarny** · iSENS Lab, UIUC · Prof. Elahe Soltanaghai · Mentor: Luke Jacobs

Hi! This is my fork of [Benhao Lu's ForestNet](https://github.com/lbh930/ForestNet). I spent the fall semester
working with drone LiDAR for Luke's radar research. This page explains what I built, how I tested it, what I found
on real scans, and how you can use it on your own data.

**How I tested everything:** every method was first run on **fake scans**, where I built the forest or field myself
and knew the right answer. Only then did I run it on **real scans** from Luke's radar tags and last year's crop fields.
Each section below shows both, including the parts that didn't work.

**The short version:**

1. **`lidar_tools.py`** — one tool that works on *any* crop field or forest scan: canopy openness, understory, maps,
   side views, a one-page report, and Benhao's crop pipeline with the bugs I found already fixed.
2. **`tree_biomass.py`** — finds tree trunks, measures their diameter, and estimates biomass. It includes a new trunk
   finder I wrote after Benhao's made fake trunks in cluttered understory.
3. **`fake_tests.py`** — rebuilds every fake test on this page with one command.
4. **Results:** canopy openness that doesn't change when you fly higher, a first understory measure, a crop rerun
   that matches or beats the published paper, and a clear look at why leaf area (LAI) and trunk counting are hard.

Benhao's code is his work. I changed one line of it (a bug fix, section 7). Everything else is new.

---

## Quick start

1. Open the **Miniforge Prompt** and go to the `CornField` folder.
2. Turn on the environment: `conda activate corn-density-env` (set it up once from `environment_windows.yml`).
3. Check the tool works on your computer:

```
python lidar_tools.py selftest
```

You should see **ALL TESTS PASSED**.

4. Check your scan before anything else:

```
python lidar_tools.py check myscan.las
```

It tells you the number of points, points per m², heights, and warns you if the scan was exported in the wrong
coordinate system. For anything with GPS spots, export from DJI Terra in **WGS 84 / UTM zone 16N**.

For the full step-by-step (downloading flights, Terra settings), see the **LiDAR Processing Guide** on our lab
SharePoint page.

---

## What's in this folder

Everything I added lives in the `CornField` folder (the scripts have to sit next to Benhao's crop code to run). My
pictures and result tables are kept together in `christian_fall2026/`, so they don't mix with Benhao's files.

| Folder / file | What it is |
| :--- | :--- |
| `lidar_tools.py` | The main tool (section 1) |
| `tree_biomass.py` | Trees, trunk diameters and biomass (section 4) |
| `fake_tests.py` | Rebuilds every fake test on this page |
| `lai_density_test.py`, `prepare_2025.py`, `rerun_2025.py` | The crop and LAI experiments (sections 5–6) |
| `ground_density.py`, `run_tags.py`, `profile_views.py` | My first scripts; `lidar_tools.py` now does these jobs for any scan |
| `tags_1118.csv`, `crops_2025.csv` | The spots I used (Luke's 5 radar tags, the 2025 crop tiles) |
| `christian_fall2026/figures/` | Every picture on this page (real results, and the fake tests start with `fake_`) |
| `christian_fall2026/results/` | The numbers behind every picture, as CSV files you can open in Excel |

---

## 1. `lidar_tools.py` — one tool for any scan

Nothing is built in for one field or one day. You give it a `.las` file, and if you want, a spot
(`--tag LAT LON` for GPS, or `--xy X Y`) and a circle size (`--radius`).

| Command | What it does |
| :--- | :--- |
| `selftest` | Checks the tool on fake scans with known answers |
| `check` | Quick health check of a scan (points, density, heights, coordinate system) |
| `ground` | Ground fraction: how much of the laser reaches the ground |
| `layers` | How much vegetation is at each height, plus an understory measure |
| `profile` | Side view of the scan through a spot |
| `map` | Canopy height map and canopy cover map (also as grids that open in QGIS / ArcGIS) |
| `thin` | Copy of a scan with fewer points, to see "what if we flew higher?" |
| `lai` | Leaf area index, with the cube size picked from the point density |
| `crop` | Benhao's crop pipeline on any field, with all the fixes built in, plus LAI on every tile |
| `sites` | Runs `ground`, `layers` and `profile` for a list of spots from a CSV file |
| `stability` | Thins the scans step by step and checks whether the numbers change |
| `report` | One-page summary picture of a scan |

**Examples:**

```
python lidar_tools.py ground data\trees_1118_A.las --tag 40.1299282 -88.1473646 --radius 6.1
python lidar_tools.py crop data_2025\fields\ifarm_corn.las --crop corn
python lidar_tools.py sites tags_1118.csv
python lidar_tools.py report data\trees_1118_E.las --tag 40.12970273 -88.14561297
```

**Many spots at once:** make a CSV file like `tags_1118.csv`:

```
name,las,lat,lon,radius
A,data\trees_1118_A.las,40.1299282,-88.1473646,6.1
B,data\trees_1118_B.las,40.12940447,-88.14754453,6.1
```

Leave out `lat,lon` to use the whole file (handy for crop tiles), and add a `lai_true` column if you have a
hand-measured LAI to compare against (see `crops_2025.csv`). Results go into `lidar_tools_out\`. Add `-h` after any
command to see all its options.

**Same answers as before?** Yes. On the lab PC it reproduces my earlier results exactly: tag A ground fraction 2.69%,
and `crop` on 2025 field A gives density 6.984 plants/m² and height 2.911 m, the same as the full rerun
([`christian_fall2026/results/ifarm_corn_crop_results.txt`](christian_fall2026/results/ifarm_corn_crop_results.txt)).

![One-page report for tag E](christian_fall2026/figures/report_E.png)

---

## 2. Ground fraction — how open is the canopy?

**The idea:** when the drone's laser shoots down into a forest, some pulses make it through the gaps and hit the
ground. The more trees and leaves, the fewer make it. So the share of points that land on the ground tells you how
open the canopy is.

**How it works:**

1. Split the scan into 1 m squares and find the lowest point in each.
2. Under a thick crown the lowest point might still be a branch, so borrow the ground height from nearby gaps
   (a 7 × 7 m smoothing step).
3. Any point within **20 cm** of that ground counts as ground.
4. Ground fraction = ground points ÷ all points, inside a circle around the spot.

### Fake test

Fake forests where I set exactly how much of the laser reaches the ground (on bumpy, sloped ground):

| Right answer | 30% | 20% | 10% | 5% | 2% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Found** | 29.2% | 19.6% | 9.8% | 4.9% | 1.95% |

It reads a little low on the most open plots (bumps in the ground lift a few ground points above the 20 cm cutoff),
but it's always within 1 percentage point. I also thinned one fake forest from 625 down to 12 points per m²: the
ground fraction stayed between 27.0% and 27.6% (right answer 28%) while the raw count of ground points fell 98%.

![Fake tests](christian_fall2026/figures/fake_tests.png)

### Real result: Luke's 5 radar tags (11/18)

| Tag | Ground fraction (6.1 m circle) | Ground fraction (10 m circle) |
| :--- | :---: | :---: |
| E | 4.71% | — |
| A | 2.69% | 3.43% |
| D | 2.17% | 1.75% |
| B | 1.01% | 1.14% |
| C | 0.28% | 1.19% |

(The 10 m number for E comes from a rerun after its file was recopied.)

**Does it change when you fly higher?** I randomly removed points from the real tag scans, going from about
8,000–11,000 points per m² down to about 150–220 (2% of the points). The raw number of ground points per m² dropped
**98%**, but the ground fraction only moved **−4% to +13%** (relative). Down to about 800 points per m² it stayed
within about **±7%**.

![Thinning test on the forest tags](christian_fall2026/figures/stability_forest.png)

**What this means for flights:** about **800 points per m²** is enough for ground fraction, and about **500** for
the understory measure below.

Data: [`christian_fall2026/results/sites_results_6.1m.csv`](christian_fall2026/results/sites_results_6.1m.csv),
[`christian_fall2026/results/sites_results_10m.csv`](christian_fall2026/results/sites_results_10m.csv),
[`christian_fall2026/results/stability_forest.csv`](christian_fall2026/results/stability_forest.csv)

---

## 3. A first understory measure

Luke wanted a way to measure the **understory** (the low layer of shrubs and small trees). I used the same idea as
the ground fraction, applied to the low layer: of all the laser that made it down to 3 m, what share got stopped by
something between 0.5 and 3 m?

### Fake test

| Right answer | 60% | 45% | 30% | 20% | 10% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Found** | 59.3% | 44.2% | 29.2% | 19.3% | 9.6% |

Thinning the fake forest from 625 to 12 points per m² kept it between 29.1% and 29.7% (right answer 30%).

### Real result: Luke's 5 radar tags

| Tag | Ground fraction | Understory (0.5–3 m) | Canopy top |
| :--- | :---: | :---: | :---: |
| E | 4.7% | 11% | 16.7 m |
| A | 2.7% | 18% | 16.7 m |
| D | 2.2% | 33% | 23.9 m |
| B | 1.0% | 43% | 16.8 m |
| C | 0.3% | 84% | 24.4 m |

![Openness and understory at each tag](christian_fall2026/figures/sites_ranking.png)

The understory ranking is the **exact reverse** of the openness ranking. The side views show why: tags B and C have
a thick layer of vegetation at about 2–4 m. So part of what makes those spots so closed is the understory, not just
the tree crowns.

![Side views through each tag](christian_fall2026/figures/sites_profiles.png)

![Vegetation by height at each tag](christian_fall2026/figures/sites_vegetation_by_height.png)

On the real scans the understory number stayed steady down to about 500 points per m². Below that (tag B at 2% of the
points) it jumped, because too few points were left below 3 m; the tool now warns when that happens.

**A hint about the radar:** with only 4 tags that have radar VOD values, the understory number lines up with VOD a
bit better (r = 0.59) than ground fraction does (r = −0.41). That's far too few points to claim anything, but it fits
the idea that the radar and the LiDAR see different layers of the forest.

---

## 4. Trees and biomass: `tree_biomass.py`

```
python tree_biomass.py tags_1118.csv --radii 6.1,10,20
```

This finds the trees around each spot, measures their trunk diameter at 1.3 m (DBH), and turns that into
**aboveground biomass** with published U.S. equations (Jenkins et al. 2003; pick your forest type with `--species`).
I kept it as its own tool on purpose: it needs a species equation, while `lidar_tools.py` works on any scan as is.

### First try: Benhao's trunk finder

Benhao left a trunk finder in the `Biomass` folder. It fits one circle at 1.3 m under each tree top. If its strict
fit fails, it falls back to a rough guess. On Luke's real tag scans that fallback was used for most trees, and it
made **fake trunks 90–110 cm wide** around clumps of shrubs:

| Tag (20 m circle) | Trunks | Mean DBH | Biomass |
| :--- | :---: | :---: | :---: |
| A | 5 | 91 cm | 276 Mg/ha |
| B | 16 | 100 cm | 1,033 Mg/ha |
| C | 6 | 97 cm | 358 Mg/ha |
| D | 9 | 85 cm | 407 Mg/ha |

Real forests here are usually about 150–400 Mg/ha, and B is far above that. The check pictures showed why:

![Benhao's circle fits on tag A](christian_fall2026/figures/benhao_fit_examples_A.png)

Two of these are real trunks (clean arcs, 3–6 cm fit error). The other four are circles drawn around messy clouds of
shrub points (about 23 cm fit error).

### My trunk finder: a "stack of circles"

A real trunk is a **stack of circles**. A clump of points at 1.3 m only counts as a trunk if:

1. a clean circle fits it (most points within 2 cm of the circle, covering at least a quarter of the way around),
2. the circle is **hollow** (a trunk has no points inside it; a shrub is filled in), and
3. a circle with about the same center and size shows up again in at least 3 of 5 slices from 0.9 to 2.5 m.

Shrubs and branches almost never pass all three. It's the default (`--finder stack`); Benhao's is still there
(`--finder benhao`).

### Fake test: a cluttered forest

25 trees (12–70 cm), 250 shrubs, and branches, with only about 70% of each trunk visible:

| Trunk finder | Real trunks found | Fake trunks | DBH error (median) | Biomass within 20 m |
| :--- | :---: | :---: | :---: | :---: |
| **Right answer** | 25 | 0 | — | 103 Mg/ha |
| Benhao's, everything it returns | 8 | 7 | 6.4 cm (worst 58 cm) | 362 Mg/ha |
| Benhao's, strict fits only | 4 | 0 | 0.4 cm | 12 Mg/ha |
| **Stack of circles (mine)** | **20** | **0** | **0.1 cm** | **77 Mg/ha** |

![Trunk finders on the fake forest](christian_fall2026/figures/fake_trunks.png)

With noisier fake trunks (2 cm noise, closer to a real scanner) it still found 18 of 25 with 1 fake.

### Real result: Luke's 5 radar tags

The new finder made **no fake giant trunks**, but it found very few real ones: 7 trunks within 20 m of tag A, 2 at E,
1 at B and C, and none at D. A forest like this should have dozens within 20 m.

![Trunks found at each tag](christian_fall2026/figures/biomass_tree_maps_real.png)

The check pictures show why. At 1.2–1.4 m above the ground these scans have very few points, mostly scattered bits of
shrubs and branches, and almost no clean trunk outlines. The laser from above is mostly stopped by the canopy and the
understory before it reaches the trunks.

![Points at breast height, tag A](christian_fall2026/figures/trunk_check_trees_1118_A.png)

So the biomass numbers from these scans (0–100 Mg/ha) are **too low to trust**, and I don't report them as results.
**The real finding is about the data:** counting trunks needs scans that actually see the trunks, for example lower or
tilted flights, flights under the canopy (Yuxiang's understory path planning), or a backpack scanner. The tool is
ready for that data.

**Honest limits:** fake forests are cleaner than real ones, the diameters still need to be checked against tape
measurements, and trees hidden behind shrubs can be missed. Looser settings (`--tol 0.03 --min-arc 60`) find more
trunks but also some fake ones (fake forest: 20 real + 4 fake instead of 20 real + 0 fake).

Data: [`christian_fall2026/results/biomass_results_stack.csv`](christian_fall2026/results/biomass_results_stack.csv),
[`christian_fall2026/results/biomass_trees_stack.csv`](christian_fall2026/results/biomass_trees_stack.csv),
[`christian_fall2026/results/biomass_results_benhao_all.csv`](christian_fall2026/results/biomass_results_benhao_all.csv),
[`christian_fall2026/results/biomass_trees_benhao_all.csv`](christian_fall2026/results/biomass_trees_benhao_all.csv),
[`christian_fall2026/results/fake_trunks.csv`](christian_fall2026/results/fake_trunks.csv)

---

## 5. Rerunning the 2025 crop fields

```
python prepare_2025.py --soy
python rerun_2025.py
```

**Why:** Luke wanted to know if Benhao's pipeline still matches the paper. Benhao's cut field files were lost, so
`prepare_2025.py` rebuilds them by cutting a 30 × 30 m square out of each of his original Terra exports on the lab
NAS. Then `rerun_2025.py` runs every field twice: with Benhao's original settings, and with my fixed code and one
cube size for every field.

**The check here is the paper itself:** the ground truth comes from Benhao's own Figure 21 script
(`plotting/plot_bar.py`), and with those numbers I get the paper's LAI error (14.71%) exactly.

### Real result

| Average error | Benhao's settings | My settings | The paper |
| :--- | :---: | :---: | :---: |
| **Plant density** | 6.6% | 7.3% | 8.19% |
| **Plant height** | 10.4% | 8.9% | 8.92% |
| **Leaf area (LAI)** | 9.0% | 20.2% | 14.71% |

![2025 rerun](christian_fall2026/figures/bars_2025.png)

- Density and height are the same in both runs for corn. My bug fix matters for soybean: it measured the **whole
  field (900 m²) instead of 500 m²**, and the height error dropped from +12% to +6%.
- For LAI, Benhao picked a cube size per field, very close to the size that exactly matches the hand measurement.
  That gives low error, but you can't do it on a new field without hand measurements (section 6).

To get the pipeline running on these files I also had to fix a crash from Chinese text in the Windows console and a
crash from GPS-size coordinates (each field is moved so its corner sits at 0,0). `lidar_tools.py crop` does all of
this for you.

Data: [`christian_fall2026/results/results_2025.csv`](christian_fall2026/results/results_2025.csv)

---

## 6. Why leaf area (LAI) changes with flight height

```
python lai_density_test.py
```

**The problem:** Benhao's LAI method fills the plants with tiny cubes and counts how many have a laser point in them.
Fly higher, get fewer points, fill fewer cubes, and LAI drops, even though the plants are the same.

### Fake test

- My LAI code gives **exactly** the same answer as Benhao's (checked to 0.000001 at 0.5, 1 and 2 cm cubes), so the
  experiments below use his method, not a copy that behaves differently.
- The second LAI method below (from the ground fraction) gets the right answer on fake crops where I set the LAI:
  0.56 / 1.06 / 2.06 / 3.05 / 4.05 / 5.04 for right answers 0.5 / 1 / 2 / 3 / 4 / 5 (right panel of the fake test
  picture in section 2).

### Real result: thinning the 2025 crop tiles

I took the LAI tile of each 2025 field (70,000–231,000 points per m²), kept 50%, 25%, 10%, 5%, 2% and 1% of the
points, and ran Benhao's exact LAI math at 18 cube sizes each time.

- **Same corn, different answer.** With a fixed 0.5 cm cube, field A's LAI goes from 3.35 to 0.10 as the points
  thin out.
- **The right cube size follows the point density**, from about 0.5 cm at full density to 3–4 cm at 1% of the points.

![Best cube size vs point density](christian_fall2026/figures/best_cube_vs_density.png)

- **Picking the cube size from the point density helps:** cube size = √(1.76 ÷ points per m²). Tested fairly
  (fitted on two fields, checked on the third), it had 45% average error, against 67% for a fixed 0.5 cm cube and
  359% for a fixed 2 cm cube. On very dense scans a fixed 0.5 cm cube did best, so `lidar_tools.py` never goes below
  0.5 cm.

![LAI error vs point density](christian_fall2026/figures/lai_error_vs_density.png)

![LAI vs cube size, field A](christian_fall2026/figures/lai_vs_cube_size_A.png)

**Where it still falls short (honestly):**

- When points are sparse, this method mostly counts points, not leaves. The rule keeps LAI steady across flight
  heights, but it pulls every field toward a similar value. One hand measurement per crop is still needed.
- The second LAI method (LAI = −ln(ground fraction) ÷ 0.5) passed the fake test and barely changes with flight height
  on the real tiles (1–13%), but it was off against the hand data: corn A +50%, corn B +88%, soybean −25%. On fake
  crops every laser pulse gives one point and the leaves are spread evenly; real scans have several returns per pulse,
  corn grows in clumped rows, and low soybean leaves fall inside the 20 cm ground cutoff. It would need calibration
  with more hand-measured fields.

![Thinning test on the 2025 crop tiles](christian_fall2026/figures/stability_crops.png)

Data: [`christian_fall2026/results/lai_density_results.csv`](christian_fall2026/results/lai_density_results.csv),
[`christian_fall2026/results/stability_crops.csv`](christian_fall2026/results/stability_crops.csv)

---

## 7. The bug fix in Benhao's code

In `height_based_counter.py`, one line:

```diff
- min_distance_bins = int(expected_spacing / bin_size)
+ min_distance_bins = max(1, int(round(expected_spacing / bin_size)))
```

On some soybean tiles this number came out as 0, and the code crashed with *"distance must be greater or equal to
1"*, so those tiles were quietly skipped. With the fix every tile gets processed: **35–67% more of each 2026 soybean
scan, and 80% more of the 2025 soybean field** (900 m² vs 500 m²). `lidar_tools.py crop` applies this fix
automatically, even on an unfixed copy of the code.

---

## Rebuild every fake test yourself

```
python fake_tests.py
```

About a minute. It writes `fake_tests_out\` with the same tables and pictures as on this page
([`christian_fall2026/results/fake_tests.csv`](christian_fall2026/results/fake_tests.csv), [`christian_fall2026/results/fake_trunks.csv`](christian_fall2026/results/fake_trunks.csv)). The fake
scans use a fixed random seed, so you get the same numbers.

---

## What's next

- **Check against hand measurements:** tape-measured trunk sizes near each tag would check the trunk diameters,
  the biomass, and the understory measure all at once.
- **Scans that see the trunks:** lower, tilted or under-canopy flights, then rerun `tree_biomass.py`.
- **Combine radar and LiDAR** (Prof. Soltanaghai's idea): LiDAR sees the gaps between leaves, while the radar is
  weakened mostly by branches and trunks. Ground fraction, understory and trunks together, at more tags, could
  explain the radar better than any one of them alone.
- **More hand-measured crop fields** to calibrate the LAI methods, including the 2026 season.
- **Run the tools on Yuxiang's Trelease Woods scans** for the understory work with his group.

Questions? Reach me on the lab Slack.

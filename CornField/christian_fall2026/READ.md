# Drone LiDAR measurements for radar sensing (Fall 2026)

**Christian Moczarny** · iSENS Lab, UIUC · Prof. Elahe Soltanaghai · Mentor: Luke Jacobs

This is my independent-study work from Fall 2026. It lives inside [Benhao Lu's ForestNet](https://github.com/lbh930/ForestNet).
Benhao's crop pipeline (the files directly in `CornField/`) is his. Everything in this `christian_fall2026/` folder is
mine, plus a one-line fix I made to his `height_based_counter.py` (section 7).

## What's in this folder

| Folder | What's inside |
| :--- | :--- |
| `tools/` | The two tools you can reuse: `lidar_tools.py` (scan measurements) and `tree_biomass.py` (trunks and biomass) |
| `experiments/` | The scripts behind each result: `fake_tests.py`, `prepare_2025.py`, `rerun_2025.py`, `lai_density_test.py` |
| `early_scripts/` | My first scripts from the semester (`ground_density.py`, `run_tags.py`, `profile_views.py`). The tools do these jobs now |
| `sites/` | The spot lists I used: `tags_1118.csv` for Luke's 5 radar tags, `crops_2025.csv` for the crop tiles |
| `tests/` | Regression tests |
| `figures/` | Every picture on this page |
| `results/` | The numbers behind every picture (CSV files), plus the full run log |

**Run every command from the `CornField` folder.** The tools use Benhao's crop code next to them, and the data paths in
the spot lists start there.

---

## At a glance

**The question.** The lab's radar measures soil moisture and vegetation by sending a signal through the plants to a tag
on the ground. To make sense of the radar, we need to know how much vegetation is in the way. Drone LiDAR (DJI Zenmuse
L2) gives us a 3D point cloud of the plants. So my question was: **which LiDAR measurements of crops and forest canopies
are reliable enough to use next to the radar, and how can anyone compute them the same way every time?**

**Where things stand:**

| Result | How sure we are |
| :--- | :--- |
| Ground fraction (the share of returns near the ground) gets the right answer on fake plots, and barely changes when I randomly remove points from the real tag scans | Works on fake data. Removing points was my attempt to copy what flying higher does, to see if it would still work. It still needs to be compared to real flights at different heights, and to a field measurement of how open the canopy is |
| The five radar tags differ clearly in ground fraction (E most open, C most closed) and in an understory index (exactly the reverse order) | Measured on real scans. The understory index is a **stand-in**; nobody has checked it in the field yet |
| My new trunk finder ("stack of circles") beats the one I inherited on fake cluttered forests (6 conditions × 5 scenes) | Fake data only |
| On the real 11/18 tag scans, very few trunks are visible at chest height, so biomass from trunks doesn't work with these scans | Seen on real scans |
| I reran the 2025 crop pipeline using **one** LAI setting for all the fields, instead of a number tuned for each field. Density and height errors came out about the same as in the paper | **Approximate rerun only**: the paper's exact test areas are lost, so I had to cut new ones |
| Voxel LAI depends a lot on how many points the scan has. Picking the cube size from the point density helps, but doesn't fix it completely | Shown by randomly removing points on 3 fields (so only 3 test cases) |
| A crash in Benhao's soybean code skipped 4 of the 9 tiles in the 2025 soybean field. I fixed it | Checked by running both the old and the fixed code |

---

## What I did

| Type | What | Where |
| :--- | :--- | :--- |
| New method | Ground fraction that borrows the ground level from nearby gaps when a crown hides the ground | `lidar_tools.py ground`, section 2 |
| New method | Understory index (of the returns that reach 3 m, the share that stops between 0.5 and 3 m) and a vegetation-by-height profile | `lidar_tools.py layers`, section 3 |
| New method | "Stack of circles" trunk finder | `tree_biomass.py`, section 4 |
| Tool | One command-line tool: scan check, ground fraction, layers, side views, maps, thinning, LAI, a wrapper for the crop pipeline, many sites at once, a one-page report | `lidar_tools.py`, section 1 |
| Tool | Trunk sizes and biomass around each site (with Benhao's trunk finder or mine) | `tree_biomass.py` |
| Testing | Self-test, regression tests, fake-forest benchmark | `lidar_tools.py selftest`, `tests/`, `fake_tests.py` |
| Bug fix | Soybean tile crash in Benhao's `height_based_counter.py` (one line) | section 7 |
| Bug fix | A Windows crash caused by Chinese text in the console, and a crash caused by large GPS coordinates in the 1 cm grid | built into `lidar_tools.py crop` and `rerun_2025.py` |
| Rerun | Approximate rerun of the 2025 crop results (paper Figure 21) | `prepare_2025.py`, `rerun_2025.py`, section 5 |
| Experiment | LAI vs point density, a rule for the cube size, tested by leaving one field out | `lai_density_test.py`, section 6 |
| Experiment | Whether ground fraction and the understory index hold up when points are randomly removed from the real tag scans | `lidar_tools.py stability`, section 2 |
| Figures for Luke's paper | Side views through each radar tag | `early_scripts/profile_views.py` |

---

## The data

| Data | Details | Used for |
| :--- | :--- | :--- |
| Forest radar tags A–E, flown 11/18/2026 | DJI L2, about 25–27 m above the ground, three passes (straight down, tilted east, tilted south) merged in DJI Terra and exported in WGS 84 / UTM 16N. About 5,400–10,900 points/m² near the tags. The exported files store **one return per point** (no multi-return information) | Ground fraction, understory index, trunks |
| 2025 crop fields | 30 × 30 m squares cut from Benhao's original Terra exports (lab NAS): corn A (iFarm), corn B (Morrow Plots), corn C, soybean S (iFarm). 70,000–231,000 points/m² in the LAI tiles. No return numbers stored | The 2025 rerun, LAI tests |
| Crop hand measurements | The exact Figure 21 values from Benhao's plotting script (`plotting/plot_bar.py`) | Sections 5–6 |
| Radar VOD | 4 values from Luke (tags A, B, D, E) | One comparison only (section 3) |
| Forest field measurements | **None yet** (no tape-measured trunks, no understory survey, no canopy photos) | — |
| Fake scenes | Made by `fake_tests.py` and `lidar_tools.py selftest`, with fixed random seeds | Every "fake data" result |

The real scans are lab data, so they aren't in this repository. The tables and figures made from them are in
`results/` and `figures/`. `results/run_log.txt` is the full output of the run that made them, with the package
versions at the top.

---

## Install and run

1. Open the **Miniforge Prompt**, go to the `CornField` folder, and run `conda activate corn-density-env`.
   (Set it up once from `environment_windows.yml`. I tested it with Python 3.10, numpy 2.2, scipy 1.15 and laspy 2.7.)
2. Check that everything works:

```
python christian_fall2026\tools\lidar_tools.py selftest
python christian_fall2026\tests\test_regressions.py
```

Both should end with everything passing. If the self-test fails, it returns exit code 1.

3. Try it without any lab data (fake scenes, takes about a minute):

```
python christian_fall2026\experiments\fake_tests.py --quick
```

4. Run it on your own scan (export from DJI Terra in WGS 84 / UTM zone 16N if you're using GPS spots):

```
python christian_fall2026\tools\lidar_tools.py check myscan.las
python christian_fall2026\tools\lidar_tools.py ground myscan.las --tag LAT LON --radius 6.1
python christian_fall2026\tools\lidar_tools.py report myscan.las --tag LAT LON
```

For the DJI Terra steps, see the **LiDAR Processing Guide** on the lab SharePoint page.

---

## 1. `lidar_tools.py`

Give it a `.las` file and, if you want, a spot (`--tag LAT LON` or `--xy X Y`) and a circle size (`--radius`).
Nothing is hard-coded for one field or one day. For runs over many sites, the spots come from a CSV file like
`tags_1118.csv`.

| Command | What it does |
| :--- | :--- |
| `selftest` | Tests the methods on fake scans where the right answer is known (exit code 1 if anything fails) |
| `check` | Points, density, heights, coordinate system, and whether the file has return numbers |
| `ground` | Ground fraction in a circle, plus how much of the circle the scan actually covers |
| `layers` | Vegetation by height and the understory index |
| `profile` | Side view through a spot |
| `map` | Canopy height and canopy cover maps (also saved as grids for QGIS / ArcGIS) |
| `thin` | A copy of the scan with points randomly removed |
| `lai` | Benhao's voxel LAI, with the cube size picked from the point density |
| `crop` | Benhao's crop pipeline with my fixes built in, plus LAI for each tile |
| `sites` | `ground`, `layers` and `profile` for many spots from a CSV |
| `stability` | Repeats the measurements while randomly removing more and more points |
| `report` | A one-page summary picture |

**What "ground fraction" means here.** It's the share of **returns** within 20 cm of the ground. That isn't quite the
same as the share of laser **pulses** that reached the ground, because one pulse can come back as several returns.
When a file stores return numbers, `ground`, `check` and `sites` also report the pulse version (using the last return
of each pulse). The 11/18 tag scans store every point as a single return, so the two numbers are the same for them,
and I couldn't test the difference with this data.

Results are saved and reused, but only if the input file (name, size, date), the settings and the code are all
unchanged. Add `--redo` to force a fresh run.

![One-page report for tag E](figures/report_E.png)

---

## 2. Ground fraction

**How it works.** Split the scan into 1 m cells and take the lowest point in each one. Under a crown, that lowest point
might be a branch instead of the ground, so a 7 × 7 m filter (a grey opening) borrows the ground level from nearby
gaps. Points within 20 cm of that ground surface count as ground. Ground fraction = ground returns ÷ all returns in the
circle.

**Fake-data test.** Fake single-return forests on bumpy, sloped ground, where I set how much of the laser reaches the
ground:

| Right answer | 30% | 20% | 10% | 5% | 2% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Found** | 29.2% | 19.6% | 9.8% | 4.9% | 1.95% |

It reads a little low on open plots, because bumps in the ground push some ground points above the 20 cm cutoff.

![Fake-data tests](figures/fake_tests.png)

**Real result, Luke's tags (11/18):**

| Tag | 6.1 m circle | 10 m circle |
| :--- | :---: | :---: |
| E | 4.71% | 9.86% |
| A | 2.69% | 3.43% |
| D | 2.17% | 1.75% |
| B | 1.01% | 1.14% |
| C | 0.28% | 1.19% |

**Trying to copy a higher flight by removing points.** Flying higher gives fewer points per m². As an attempt to copy
that and see if the method still works, I randomly removed points from the real tag scans, going from about
8,000–11,000 down to about 150–220 points/m². The ground fraction moved by −4% to +13% (relative to its own value).
Down to about 800 points/m² it stayed within about ±8%. Meanwhile, the raw number of ground points per m² fell by 98%.

![Random point loss on the forest tags](figures/stability_forest.png)

- **What this shows:** the method gets known answers right on fake plots, and the result doesn't depend on how many
  points the scan has.
- **What still needs real data:** removing points only imitates flying higher. A real higher flight also changes the
  size of the laser spot and the viewing angles, so it still needs to be compared to real data: the same area flown at
  two heights on the same day. The "about 800 points/m²" number is an early observation from these five scans, not a
  flight rule. It also hasn't been compared to a field measure of how open the canopy is yet (for example, fisheye
  photos at each tag).

Data: [`sites_results_6.1m.csv`](results/sites_results_6.1m.csv),
[`sites_results_10m.csv`](results/sites_results_10m.csv),
[`stability_forest.csv`](results/stability_forest.csv)

---

## 3. Understory index (a stand-in)

**How it works.** Of the returns that reach 3 m above the ground, the share that stops between 0.5 and 3 m.

**Fake-data test:**

| Right answer | 60% | 45% | 30% | 20% | 10% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Found** | 59.3% | 44.2% | 29.2% | 19.3% | 9.6% |

**Real result (6.1 m circle):**

| Tag | Ground fraction | Understory index (0.5–3 m) | Canopy top |
| :--- | :---: | :---: | :---: |
| E | 4.7% | 11% | 16.7 m |
| A | 2.7% | 18% | 16.7 m |
| D | 2.2% | 33% | 23.9 m |
| B | 1.0% | 43% | 16.8 m |
| C | 0.3% | 84% | 24.4 m |

![Openness and understory at each tag](figures/sites_ranking.png)

The understory order is the exact reverse of the openness order, and the side views show a thick layer at about 2–4 m
at B and C. So part of what closes in those spots is the understory, not just the tree crowns.

![Side views through each tag](figures/sites_profiles.png)

![Vegetation by height](figures/sites_vegetation_by_height.png)

- **What this shows:** the index gets known answers right on fake scenes and clearly separates the five real tags. It
  held steady when I randomly removed points, down to about 500 points/m². Below that, the tool prints a warning.
- **What it doesn't show:** that it really measures how dense the understory is. With only 4 VOD values, it lines up
  with VOD a bit better (r = 0.59) than ground fraction does (r = −0.41), but that's a hint at most. To check it
  properly, someone needs to survey the understory at each tag (for example, count shrub stems or measure cover between
  0.5 and 3 m).

---

## 4. Trunks and biomass (`tree_biomass.py`)

```
python christian_fall2026\tools\tree_biomass.py christian_fall2026\sites\tags_1118.csv --radii 6.1,10
```

This finds trunks, measures each trunk's width at 1.3 m (DBH), and turns DBH into aboveground biomass using the
Jenkins et al. (2003) U.S. equations (`--species`). Per-hectare numbers are only given for circles that are completely
inside the scan. `--allow-partial` divides by the covered part instead.

**The trunk finder I inherited (Benhao's).** It fits one circle at 1.3 m under each tree top. If the careful fit fails,
it falls back to a rough guess. On the real tag scans, most trunks came from that rough guess:

| Tag (10 m circle) | Trunks | Average DBH | Biomass | Trunks that pass its own careful check (whole scan) |
| :--- | :---: | :---: | :---: | :---: |
| A | 1 | 43 cm | 30 Mg/ha | 2 of 6 |
| B | 5 | 102 cm | 1,335 Mg/ha | 0 of 16 |
| C | 2 | 111 cm | 646 Mg/ha | 0 of 7 |
| D | 2 | 61 cm | 171 Mg/ha | 1 of 13 |
| E | 1 | 60 cm | 69 Mg/ha | 2 of 4 |

![Benhao's circle fits on tag A](figures/benhao_fit_examples_A.png)

The rough-guess circles get drawn around clumps of shrub points (about 21–23 cm of fit error), which is how you end up
with "trunks" about 1 m wide.

**My trunk finder: "stack of circles."** A clump at 1.3 m only counts as a trunk if (1) a clean circle fits it, (2) the
circle is hollow (shrubs are filled in, trunks aren't), and (3) a similar circle shows up in at least 3 of 5 slices
between 0.9 and 2.5 m.

**Fake-forest benchmark.** 6 conditions × 5 scenes (seeds 1–5), with 25 trees per scene (40 in the crowded one). Each
real tree can match at most one found trunk, within 0.5 m. Average ± spread over the 5 scenes:

| Condition | Finder | Precision | Recall | DBH error (matched trees) | Biomass error within 20 m |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Baseline | **Stack** | **0.99 ± 0.02** | **0.82 ± 0.07** | **0.1 cm** | **−18% ± 8** |
| | Benhao, all | 0.57 ± 0.05 | 0.37 ± 0.03 | 33.7 cm | +136% ± 62 |
| | Benhao, careful fits only | 0.83 ± 0.14 | 0.10 ± 0.02 | 0.3 cm | −76% ± 31 |
| Noisy trunks (2 cm) | **Stack** | **1.00 ± 0.00** | **0.68 ± 0.04** | **0.6 cm** | **−31% ± 13** |
| | Benhao, all | 0.84 ± 0.10 | 0.56 ± 0.10 | 30.1 cm | +172% ± 50 |
| 40% of trunk visible | **Stack** | **0.99 ± 0.02** | **0.80 ± 0.07** | **0.7 cm** | **−20% ± 5** |
| | Benhao, all | 0.53 ± 0.05 | 0.36 ± 0.07 | 28.5 cm | +162% ± 62 |
| Dense shrubs (500) | **Stack** | **0.96 ± 0.02** | **0.68 ± 0.09** | **0.1 cm** | **−31% ± 17** |
| | Benhao, all | 0.47 ± 0.17 | 0.30 ± 0.14 | 44.0 cm | +188% ± 66 |
| Steep slope (15%) | **Stack** | **1.00 ± 0.00** | **0.85 ± 0.07** | **0.1 cm** | **−7% ± 6** |
| | Benhao, all | 0.59 ± 0.06 | 0.40 ± 0.06 | 33.1 cm | +184% ± 60 |
| Crowded (2 m apart) | **Stack** | **0.99 ± 0.01** | **0.81 ± 0.05** | **0.1 cm** | **−18% ± 7** |
| | Benhao, all | 0.59 ± 0.14 | 0.24 ± 0.10 | 32.4 cm | +43% ± 42 |

(Precision = how many of the found trunks are real. Recall = how many of the real trees were found.)

![Trunk benchmark](figures/trunk_benchmark.png)

Almost all of the stack finder's biomass error comes from trees it **missed**, so it guesses low. On the trees it does
find, DBH is within about 1 cm. The full table, including Benhao's careful fits for every condition, is in
[`trunk_benchmark_summary.csv`](results/trunk_benchmark_summary.csv).

**What the fake forests assume.** Every surface gets points, with one return per point and no shadows from the canopy.
Trunks are round with a little noise, and shrubs are filled-in clumps. Real scans from above see much less of each
trunk, so this benchmark tests the trunk-finding logic, not what a drone can actually see.

**Real result.** On the 11/18 scans, the stack finder found 7 trunks in the whole scan at A, 2 at B, 2 at E, 1 at C
and none at D, and no fake 1 m "trunks". At 1.2–1.4 m these scans have very few points, mostly bits of shrubs and
branches, so biomass from trunks is **not usable** with these scans.

![Trunks found at each tag](figures/biomass_tree_maps_real.png)

![Points at chest height, tag A](figures/trunk_check_trees_1118_A.png)

- **What this shows:** on fake forests, the stack finder avoids the huge fake trunks the old finder makes, and it finds
  more of the real trunks in every condition I tested.
- **What it doesn't show:** how accurate it is on real trees. That needs tape-measured DBH and positions for every
  tree ≥ 10 cm within 10 m of each tag, plus scans that can actually see the trunks (lower, tilted, or under-canopy
  flights).

Data: [`biomass_results_stack.csv`](results/biomass_results_stack.csv),
[`biomass_results_benhao_all.csv`](results/biomass_results_benhao_all.csv),
[`trunk_benchmark.csv`](results/trunk_benchmark.csv),
[`fake_trunks.csv`](results/fake_trunks.csv)

---

## 5. 2025 crop fields: approximate rerun

```
python christian_fall2026\experiments\prepare_2025.py --soy
python christian_fall2026\experiments\rerun_2025.py
```

**The idea.** In the paper, the LAI cube size was tuned separately for each field (4.5–5.5 mm). You can't do that on a
new field unless you already have hand measurements. So I used **one value for all the fields** instead of a specific
number for each one, to see what a new user would actually get. `rerun_2025.py` runs each field twice:

- with Benhao's original code and his per-field cube sizes (it rebuilds his original line from commit b4d6bf9, so no
  extra file is needed), and
- with my fixed code and one cube size picked using only the other fields.

The hand measurements are the exact Figure 21 data from `plotting/plot_bar.py`. Using them, the paper's own LAI error
of 14.71% comes out exactly, which is a good sign the comparison is set up right.

Benhao's hand-cut test areas are lost, so `prepare_2025.py` cuts new 30 × 30 m squares from his original Terra
exports.

| Average error | Benhao's settings | My settings (one value, left-out field) | Paper |
| :--- | :---: | :---: | :---: |
| Plant density | 6.6% | 7.3% | 8.19% |
| Plant height | 10.4% | 8.9% | 8.92% |
| LAI | 9.0% | 20.2% | 14.71% |

![2025 rerun](figures/bars_2025.png)

- **What this shows:** with one setting for all the fields, density and height errors stay about the same as in the
  paper, but the LAI error goes up (9% → 20%) once the per-field tuning is gone. My tile fix makes the whole soybean
  square usable (900 m² instead of 500 m², and the height error drops from +12% to +6%).
- **What it doesn't show:** an exact match to the paper. My squares aren't the paper's areas. Soybean square S is
  compared to the **average** of the paper's two soybean plots, because I don't know which plot it matches. And
  Benhao's per-field cube sizes were tuned on these same measurements, which makes his LAI number look better. My LAI
  uses the cube size picked from the other fields (it picked 0.5 cm every time), and with three fields that's still
  only three test cases.

Data: [`results_2025.csv`](results/results_2025.csv)

---

## 6. Voxel LAI and point density

```
python christian_fall2026\experiments\lai_density_test.py
```

Benhao's LAI method fills the plants with tiny cubes and counts how many cubes have points in them. I randomly removed
points from the LAI tile of each 2025 field (keeping 50% down to 1%) and recomputed LAI at 18 cube sizes. My version
gives the same answer as Benhao's code (to 0.000001).

- With a fixed 0.5 cm cube, field A's LAI drops from 3.35 to 0.10 as points are removed.
- The cube size that gives the right LAI grows from about 0.5 cm with all the points to 3–4 cm with 1% of them.
- The rule cube size = √(1.76 ÷ points per m²), fitted on two fields and tested on the third, gave 45% average error.
  A fixed 0.5 cm cube gave 67%, and a fixed 2 cm cube gave 359%.

![Best cube size vs point density](figures/best_cube_vs_density.png)

![LAI error vs point density](figures/lai_error_vs_density.png)

- **What this shows:** voxel LAI depends heavily on how many points the scan has, so you can't compare LAI from scans
  with different densities using one fixed cube size.
- **What it doesn't show:** a rule that works everywhere. The constant is different for each field (about 1.3, 1.8 and
  2.3) and goes up with the true LAI. There are only three fields, and randomly removing points isn't the same as
  really flying higher.

**Something that didn't work: LAI from ground fraction** (−ln(ground fraction) ÷ 0.5). It gets the right LAI on fake
single-return crops (0.56 / 1.06 / 2.06 / 3.05 / 4.05 / 5.04 for true values 0.5 to 5), and it barely changes when
points are removed from the real tiles. But against the hand measurements it was off by +50% (corn A), +88% (corn B)
and −25% (soybean). My best guesses why: corn grows in clumped rows, and low soybean leaves fall inside the 20 cm ground
cutoff. The crop files store no return numbers, so I couldn't check the multi-return effect. I've kept it only as a
rough estimate.

![Random point loss on the crop tiles](figures/stability_crops.png)

Data: [`lai_density_results.csv`](results/lai_density_results.csv),
[`stability_crops.csv`](results/stability_crops.csv)

---

## 7. Bug fix in Benhao's code

```diff
- min_distance_bins = int(expected_spacing / bin_size)
+ min_distance_bins = max(1, int(round(expected_spacing / bin_size)))
```

On some soybean tiles this value came out as 0, and the code crashed ("distance must be greater or equal to 1"), so
those tiles were skipped. With the fix, every tile gets processed. On the 2025 soybean square, 4 of the 9 tiles had been
lost (only 500 of 900 m² was processed). On the 2026 soybean scans, 35–67% more of each scan is now processed.

---

## Earlier work this semester (2026 field campaign, with Luke)

Before building the tools above, I processed the lab's 2026 crop flights and the first forest scans. These results are
in the lab's "Fall 26 Field Campaign Lidar Data" sheet. The main things I found:

- **2026 crop scans vs hand measurements.** I processed the 11 fall straight-down scans (6 soybean, 5 corn) and
  compared them with the hand measurements in the field sheet (4 dates have them). Using the 99th-percentile height for
  each plant cut the soybean height error from 26.5% to 18.0%, but didn't help corn (6.8% → 7.6%).
- **The soybean tile crash** (section 7) showed up here. Every soybean scan skipped 21–33 tiles with the error
  "distance must be ≥ 1", while corn skipped none. I traced it to a rounding bug (0.01 ÷ 0.01 came out as 0.999, and
  then `int()` turned it into 0). Fixing it processed 35–67% more of each soybean scan.
- **LAI came out way too low (about 0.1–0.4) with the 4.5 mm cubes** tuned for the 2025 data. The 2026 scans are much
  sparser, so almost every tiny cube was empty. With 2 cm cubes, soybean on 8/27 gave 5.55 against 5.69 measured, but
  corn stayed about 60% low. And soybean on 10/1 read 4.46 even though the leaves were gone (the stems and pods still
  reflect the laser). Keeping only 40% of a scan's points dropped LAI from 4.71 to 2.15, while density and height
  barely changed. This is what led to section 6.
- **Soybean height read 35–41% low on every date.** A height map of the whole field (1 m cells, top = 99th percentile)
  ruled out dirt paths (only 0–0.1% of cells were near zero) and showed two zones, about 0.6 m and 0.9 m tall. The hand
  measurements match the tall zone (0.91 vs 1.00 m on 8/19, 0.90 vs 0.91 m on 8/27), so they were probably taken
  there. The pipeline also reads about 15 cm low once the canopy closes.
- **A possible real two-height pair.** On 7/10, flights 002 and 003 were about 13 m higher than flight 001 over the
  same fields (and tilted). Processing this pair is the most direct way to test the point-density results with a real
  change in height.
- **First forest scan (10/29).** 139 ground points per m² (6.2% of points) over the tree area, and 22.6 per m² (1.6%)
  within 10 m of the tag. The first export was in DJI Terra's local coordinates, so the tag landed outside the scan.
  Every forest export since then uses WGS 84 / UTM zone 16N.
- **Radar tags (11/18).** Ground fraction for all five tags (`early_scripts/run_tags.py`) and side views through each
  tag for Luke's paper figure (`early_scripts/profile_views.py`).

---

## What didn't work, and what I learned

- **Benhao's trunk-finder fallback** turns shrub clumps into 1 m trunks → always check how well the circle fits before
  trusting a DBH.
- **Biomass from trunks in scans taken from above** → the scan has to actually see the trunks, so this has to be
  planned when the flight is planned.
- **LAI from ground fraction** → steady, but consistently off; it needs more field data to calibrate.
- **Pulse-based ground fraction** → the current exports keep one return per point, so I couldn't test it. The export
  settings need checking.

---

## Reproducibility

- `results/run_log.txt` is the full output of the run that made the current tables (package versions at the top).
  `results/environment.json` lists the versions used for the fake-data tests.
- The fake scenes use fixed seeds. The trunk finders use random sampling (RANSAC), so different package versions can
  give slightly different counts. That's why the benchmark reports averages and spreads.
- `python christian_fall2026\tests\test_regressions.py` checks for the bugs found in review: circle coverage, circles
  that are only partly inside the scan, LAI on empty or flat inputs, the self-test exit code, return numbers, one-to-one
  trunk scoring, and saved results being redone when the input changes.
- The real scans aren't included because they're lab data. A small real example could be added if the lab is okay
  with it.

---

## What would answer the open questions

1. **The same area flown at two heights on the same day** (for example 25 m and 50 m over tags A–E) → a real
   flight-height test of ground fraction and the understory index.
2. **Tape-measured DBH and positions** of every tree ≥ 10 cm within 10 m of each tag → checks trunk finding and biomass.
3. **An understory survey** at each tag (stem counts or cover between 0.5 and 3 m) → checks the understory index.
4. **Fisheye canopy photos** at each tag → a separate measure of canopy openness to compare with ground fraction.
5. **A re-export with return numbers** (if DJI Terra keeps them) → pulse-based ground fraction.
6. **More hand-measured crop fields** (for example the 2026 season) → calibrating and testing the LAI methods.
7. **More radar tags** → a real test of whether ground fraction, understory and trunks together explain the radar
   signal (Prof. Soltanaghai's suggestion).

Questions: lab Slack.
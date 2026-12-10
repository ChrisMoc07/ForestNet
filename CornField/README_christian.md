# Drone LiDAR Tools — Fall 2026

**Christian Moczarny** · iSENS Lab, UIUC · Prof. Elahe Soltanaghai · Mentor: Luke Jacobs

Hi! This is my fork of [Benhao Lu's ForestNet](https://github.com/lbh930/ForestNet). I spent the fall semester
working with drone LiDAR for Luke's radar research, and these are the tools I built along the way.

In short, I did three things:

1. **Built a way to measure how open a forest canopy is** from a drone scan (the "ground fraction").
2. **Made side-view pictures** of the forest around each radar tag for Luke's paper.
3. **Reran last year's crop fields** from the GreenScatter paper (SenSys 2026) to check that Benhao's pipeline
   still gives the same results, and fixed a bug I found along the way.

Benhao's crop pipeline is his work. The only change I made to it is a one-line bug fix, explained at the bottom.

---

## Before you start

- Everything runs from the **Miniforge Prompt**, inside the `CornField` folder, with the `corn-density-env`
  environment (set it up from `environment_windows.yml`).
- Point clouds come out of **DJI Terra** as `.las` files. Export them in **WGS 84 / UTM zone 16N**, or the tag
  locations won't line up.
- For the full step-by-step (downloading flights, Terra settings, running everything), see the
  **LiDAR Processing Guide** on our lab SharePoint page.

---

## What's in here

| Script | What it's for |
| :--- | :--- |
| `ground_density.py` | Measures how much of the laser reaches the ground (how open the canopy is) |
| `run_tags.py` | Runs that on all 5 radar tags at once and makes a results table and ranking chart |
| `profile_views.py` | Makes side-view pictures through each tag for figures |
| `prepare_2025.py` | Cuts the 2025 crop fields out of Benhao's old Terra files |
| `rerun_2025.py` | Reruns those fields and compares them to the paper's ground truth |
| `height_based_counter.py` | Benhao's file, with my fix for a soybean crash |

---

## 1. Ground fraction — how open is the canopy?

**The idea:** when the drone's laser shoots down into a forest, some pulses make it through the gaps and hit
the ground. The more trees and leaves there are, the fewer make it. So the share of points that land on the
ground tells you how open the canopy is.

**Run it:**

```
python ground_density.py data\trees.las
python ground_density.py data\trees.las --tag <lat> <lon> --radius 6.1
```

**How it works:**

1. It splits the scan into 1 m squares and finds the lowest point in each.
2. Under a thick tree crown the lowest point might still be a branch, so it borrows the ground height from
   nearby gaps (a 7 × 7 m smoothing step).
3. Any point within **20 cm** of that ground counts as a ground point.
4. If you give it a tag location, it also reports the numbers inside a circle around the tag.

**Why a fraction and not a count?** Flying higher gives fewer points overall, so a raw count changes with
flight height. A fraction (ground points ÷ all points) doesn't, so scans flown at different heights can still
be compared.

**Does it work?** I tested it on fake plots where I knew the right answer:

| Real ground | 30% | 20% | 10% | 5% | 2% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Found** | 30.1% | 19.8% | 10.0% | 4.8% | 1.9% |

Every one was within 0.2 percentage points.

**What you get** (saved next to the `.las` file): a summary text file, a top-down map, top and side views
with the ground in orange, an interactive 3D view you can open in Chrome, and a colored `.las` file.

---

## 2. The radar tags

```
python run_tags.py --radius 6.1
python profile_views.py
```

These expect the five forest scans saved as `data\trees_1118_A.las` through `data\trees_1118_E.las`.

**Results from the 11/18 forest scans** (most open first):

| Circle around the tag | E | A | D | B | C |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **6.1 m** | 4.7% | 2.7% | 2.2% | 1.0% | 0.3% |
| **10 m** | 9.9% | 3.4% | 1.8% | 1.1% | 1.2% |

`profile_views.py` cuts a 2 m thick slice through each tag (10 m on each side) and draws it from the side,
with the ground at 0 m, so all five spots share the same height scale. These are going into Luke's paper figure.

---

## 3. Rerunning the 2025 crop fields

```
python prepare_2025.py --soy
python rerun_2025.py
```

**Why:** Luke wanted to know if Benhao's pipeline still matches the paper. Benhao's cut field files were lost,
so `prepare_2025.py` rebuilds them by cutting a 30 × 30 m square out of each of his original Terra exports on
the lab NAS. It also saves an overview picture so you can check the square sits in the crop and not on a road.

`rerun_2025.py` then runs every field **twice**:

- **Benhao's settings** — his original code, with the leaf-area cube size he picked for each field.
- **My settings** — the fixed code, with one cube size for every field.

It compares both to the paper's exact ground truth (from Benhao's `plotting/plot_bar.py`) and makes bar charts
with three bars per field: ground truth, his settings, mine. Everything is saved in `runs_2025\`.

A few things had to be fixed to make the pipeline run on these files: the code prints Chinese text that crashed
the Windows console, the GPS-size coordinates broke its 1 cm binning (so each square is shifted to start at 0,0),
and finished fields are now saved and reused so reruns take minutes instead of hours.

**The big finding:** the right leaf-area (LAI) cube size depends on how dense the points are. The 2025 scans
have 66,000–109,000 points per m², and 0.5 cm cubes work. The sparser 2026 flights need about 2 cm. So LAI
changes with flight height unless the cube size is picked from the point density.

---

## 4. The bug fix

In `height_based_counter.py`, one line:

```diff
- min_distance_bins = int(expected_spacing / bin_size)
+ min_distance_bins = max(1, int(round(expected_spacing / bin_size)))
```

On some soybean tiles this number came out as 0, and the code crashed with
*"distance must be greater or equal to 1"*, so those tiles were skipped. With the fix every tile gets
processed — **35–67% more of each soybean field**.

---

## What's next

- Pick the LAI cube size automatically from the point density, so the results don't depend on flight height.
- Measure the understory (the low layer under the trees), for example by counting points between 0.5 and 3 m
  and comparing to hand-measured trunk sizes near each tag.
- Combine the radar and LiDAR: LiDAR sees the gaps between leaves, while the radar is weakened mostly by
  branches and trunks, so together they could give a better picture of the forest floor.

Questions? Reach me on the lab Slack.

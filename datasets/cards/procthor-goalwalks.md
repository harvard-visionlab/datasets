# ProcTHOR goalwalks (`procthor-goalwalks-objects`, `procthor-goalwalks-empty`)

Two datasets of the same 23,968 first-person **goal-directed walks through simulated houses**. Each walk is 1,000
frames of a camera at eye height (1.454 m) walking from one goal to the next through one procedurally generated house,
rendered as a 160×120 video, with the camera's exact position and heading at every frame. In
`procthor-goalwalks-objects` the houses are furnished; in `procthor-goalwalks-empty` they are the *same* houses with
every object removed, and the camera follows the *same* path.

It is a **drop-in replacement for [procthor-walks](procthor-walks.md)**: same houses, seeds, camera, store layout,
record fields, encoding and split tables. Only the movement differs. procthor-walks moves the camera by random steps
in any direction (Brownian). Here the camera walks forward along smooth paths at a steady pace, turns gradually, and
goes through doors into other rooms, more like a person walking around a house. 32 walks that could not be planned are
missing (listed below), so a dataset has 23,968 walks instead of 24,000.

The houses come from ProcTHOR-10k (Deitke et al., 2022), rendered in AI2-THOR 5.0.0 (Kolve et al., 2017) with the
procthor-walks camera and renderer settings of Rupert Tawiah-Quashie (Harvard Vision Lab). The walk generator is the
`goal_directed` route of [procthor-routes](procthor-routes.md), run to 1,000 frames. Built in the lab, 2026-11.

## How the walks were made

| | |
| --- | --- |
| houses | ProcTHOR-10k: 10,000 train / 1,000 val / 1,000 test (as procthor-walks) |
| walks | 2 per house (seeds 1000 and 1001), minus 32 that could not be planned: 19,974 / 1,998 / 1,996 |
| frames per walk | 1,000 |
| camera | 160×120 px, 90° horizontal field of view, 1.454 m above the floor, agent invisible (as procthor-walks) |
| lighting, materials | as shipped by ProcTHOR; identical to procthor-walks for the same house |
| empty houses | same rooms, walls, doors, windows, materials and lighting; all objects removed |

**The walk.** The camera starts at a random spot at least 0.5 m from walls and furniture, facing toward its first
goal. A goal is a random floor point 2–5 m away by walking distance; the first is within 100° of the starting
direction, and later goals never lead straight back to where the camera came from. The camera follows the shortest
path to the goal, smoothed and kept about 0.75 m from walls and furniture where the floor allows. It moves at
0.115 m per frame (procthor-walks' mean step speed), turns at most 0.15 rad (8.6°) per frame, and slows to 0.3× speed
while it is still turning toward a sharp bend. On reaching a goal it heads for the next one at once. All paths stay on
the *furnished* house's walkable floor (AI2-THOR's reachable grid, 0.25 m spacing), so the camera never passes
through furniture, and the empty-house video shows exactly the same path.

**Corrections and replanning.** When smoothing cuts a corner, the step is pulled back onto the walkable floor
(at most 0.20 m off, corrected to 0.12 m; a median of 44 corrections per walk, so about 4 % of steps). If a leg would
need a larger correction, it is abandoned and a new goal drawn ("replan"). This happens rarely: the median walk has no
replans, and 95 % have at most 3. A walk with more than 10 replans is redrawn.

**Tiny houses.** Some ProcTHOR houses have very little walkable floor (the smallest has 0.3 m²). Where no walk with
2 m goals is possible, goals may be 1 m away instead: 64 walks (`goal_min_m` = 1.0). These are kept rather than
dropped. 325 houses have less than 6.25 m² of walkable floor (`walkable_m2` < 6.25). In those houses the camera
mostly circles a small spot. Filter on `walkable_m2` if you don't want them.

**Checks.** Every frame of every kept walk passed all of these checks:
- it is on the walkable floor of the furnished house;
- it is on the walkable floor of the empty house;
- the camera is not inside any object's bounding box;
- the step is at most 0.20 m and the turn at most 0.15 rad.

**Dropped walks.** 32 walks in 17 houses could not be planned, even with 1 m goals; most of these houses have
0.25–3.75 m² of walkable floor. They are absent from the stores and from both split tables (each store keeps
`splits/dropped.json`):

| folder | houses (both seeds unless a seed is given) | walks | rtq-r160 split of the dropped walks |
| --- | --- | ---: | --- |
| train | 812, 1392, 2946, 3353, 3572, 3739, 4478, 4481 (seed 1000), 4692, 5305 (seed 1000), 5324 (seed 1000), 6553, 7966, 9074, 9714 (seed 1001) | 26 | train 23, val 3 |
| val | 993 | 2 | unused 2 (not val_unseen) |
| test | 486, 834 | 4 | test 4 |

In houses 3739 and 7966 the empty house's walkable floor does not cover all of the furnished one, so no path could be
valid in both.

## Stores and splits

| store | walks | `procthor-goalwalks-objects` | `procthor-goalwalks-empty` |
| --- | ---: | ---: | ---: |
| train | 19,974 | 49.9 GB | 38.9 GB |
| val | 1,998 | 4.9 GB | 3.8 GB |
| test | 1,996 | 4.9 GB | 3.8 GB |

The split tables are procthor-walks' tables with the dropped walks removed:

| version | train | val | other |
| --- | ---: | ---: | --- |
| **`v1`** (default) | 19,974 | 1,998 | test 1,996 |
| `rtq-r160` | 17,977 | 1,997 | val_unseen 400, test 1,996, unused 1,598 |

`val_unseen` (the first 400 val-folder walks, houses 0–199) is complete, so held-out benchmarks are unchanged.

**Pairing.** A walk has the same `clip_id` (e.g. `val/house_00007/seed_1000`) and the same `record_idx` in both
datasets. It also has the same `clip_id` as the procthor-walks walk with the same house and seed: same house, same
seed number, but a different path. `record_idx` differs from procthor-walks after the first dropped walk, so pair the
two datasets by `clip_id`.

## What a sample looks like

```python
from visionlab.datasets import load

ds = load("procthor-goalwalks-objects", split="val")
ds.clips.head()    # one row per walk
```

Each record has the same fields as procthor-walks: `video` (MP4, 1,000 frames, 160×120, h264 yuv444p CRF 10, a
keyframe every 60 frames), `positions` float32 `(1000, 2)` metres, `headings` float32 `(1000,)` radians, `fps` (30, a
convention), `num_frames`, `duration_s`. `ds.clips` has every procthor-walks column (with `motion` =
`"goal_directed"` and `step_std`/`angle_std` NaN) plus these:

| column | meaning | typical |
| --- | --- | --- |
| `walkable_m2` | walkable floor area of the furnished house (reachable grid points × 0.0625 m²) | median 47 m² (5 %: 8.9, 95 %: 165) |
| `goal_min_m` | minimum goal distance used (2.0, or 1.0 in tiny houses) | 2.0 (64 walks at 1.0) |
| `goals`, `legs` | goals reached; legs walked (the last one unfinished) | median 23 / 24 |
| `replans` | legs abandoned and redrawn | median 0, max 10 |
| `uturns` | goals after which the next leg starts more than 135° from the arrival heading | median 12 |
| `fixes` | steps pulled back onto the walkable floor | median 44 |
| `path_m` | total path length | median 87 m |
| `door_crossings` | room changes over the walk (from the floor polygons; doors and open archways) | median 8; 79 % of walks ≥ 1, 99 % in multi-room houses |

`n_reachable` comes from this build's own reachability query. In a few houses it differs by one point from
procthor-walks (e.g. 597 vs 596), because AI2-THOR's reachable-point count varies slightly between runs. All other
house facts are identical to procthor-walks.

**Ego-motion and normalisation.** The convention is procthor-walks': the step rotated into the camera's axes plus the
wrapped heading change, `(dx_ego, dy_ego, dtheta)`, with forward = −dy_ego, and a positive `dtheta` meaning a left
turn. Both sets of statistics are in `get_config(name).metadata["stats"]` (`ds.stats` holds the RGB part); they are
computed on this dataset's train walks.

| | procthor-goalwalks | procthor-walks |
| --- | --- | --- |
| RGB mean, furnished | 0.446, 0.433, 0.434 | 0.444, 0.434, 0.436 |
| RGB std, furnished | 0.188, 0.184, 0.202 | 0.189, 0.183, 0.200 |
| RGB mean, empty | 0.453, 0.439, 0.438 | 0.452, 0.441, 0.443 |
| RGB std, empty | 0.179, 0.173, 0.193 | 0.179, 0.172, 0.190 |
| ego mean (dx, dy, dθ) | 0.000, **−0.086**, 0.000 | 0.000, 0.000, 0.000 |
| ego std (dx, dy, dθ) | **0.011**, **0.037**, 0.121 | 0.105, 0.105, 0.150 |

Image statistics are within 0.005 of procthor-walks. Motion is very different: a goalwalk moves forward 0.086 m per
frame on average, almost never sideways (std 0.011 m), and turns less. A model trained on one dataset's ego-motion
normalisation will see out-of-range inputs on the other, so normalise with the statistics of the data you train on.

## Quality and diversity (honest assessment)

- **Image quality.** Against the rendered frames the MP4s average 42.6–42.7 dB PSNR furnished and 44.3–44.4 dB empty
  (verify: 256 random 61-frame windows per store), with no window below 37.7 dB. This is the same quality as
  procthor-walks.
- **Motion: purposeful, but robotic.** Paths are smooth, at a constant pace, and often pass through doors; the camera
  stays level with no head bob or sway. Speed varies only through slow-downs at sharp turns. Goals are random, so
  walks wander rather than explore systematically. About half of goals end with a turnaround (`uturns`).
- **Small houses.** The camera stays in one or two rooms of small houses, and in the ~3 % of houses with almost no
  floor it circles.
- **Poses are exact.** They are the generator's planned positions and headings, rendered exactly.

## Usage

```python
from visionlab.datasets import load
ds = load("procthor-goalwalks-objects", split="train")                              # or "procthor-goalwalks-empty"
ds = load("procthor-goalwalks-objects", split="train", split_version="rtq-r160")
```

Windows, decoding and the loader are the same as procthor-walks: 61-frame windows at starts 0, 60, …, 900, decoded
with `DecodeVideoWindow` at `t0 = (start + 0.5) / 30` (see the procthor-walks card). To train on goalwalks in place of
procthor-walks, change the dataset name and use this dataset's ego-motion normalisation.

**Where the data lives.** On FASRC, every store is in `/n/lab_storage/alvarez_lab/Lab/datasets/slipstream` (durable)
and in `/n/netscratch/alvarez_lab/Lab/datasets/slipstream` (fast). Elsewhere `load()` downloads the store it needs
from the lab's private S3 bucket.

## Methods (paste into your paper, then edit)

> We used goal-directed egocentric walks through ProcTHOR-10k houses (Deitke et al., 2022), rendered in AI2-THOR 5.0.0
> (Kolve et al., 2017) with the camera of R. Tawiah-Quashie's ProcTHOR walks (160×120 pixels, 90° horizontal field of
> view, 1.454 m above the floor). Each walk comprises 1,000 frames in which the camera travels between successive
> random goals 2–5 m away (geodesic distance) along smoothed shortest paths on the reachable floor of the furnished
> house, at 0.115 m per frame with at most 0.15 rad of rotation per frame. Two walks were generated per house in
> {furnished houses | the same houses with all objects removed | both versions, with identical camera paths}; 32 of
> 24,000 walks could not be planned and were excluded. We used {ProcTHOR's house split: 19,974 training walks from
> 10,000 houses, and 1,998 validation and 1,996 test walks from held-out houses}. Frames were stored as h264 video
> (4:4:4 chroma, CRF 10; mean PSNR {42.6 | 44.3} dB relative to the rendered frames).

Cite Deitke et al. (2022) and Kolve et al. (2017), credit R. Tawiah-Quashie for the camera and renderer setup, and
cite this repository (`harvard-visionlab/datasets`) for the stores and splits.

## Build details

`datasets/prep/procthor_routes/goalwalks.py`:
- `plan`: plans and checks the walks on Kempner A100s;
- `report`: the per-split degeneracy report;
- `render`: both cells, npz per walk.

`datasets/prep/procthor_routes/goalwalks_build.py`:
- `index`: records and split tables;
- `encode`, `verify`, `pair`, `stats`, `publish`.

Render: 4 A100s for 17.5 h. Encode and verify: 2 h 46 min on 32 CPU cores. Built 2026-11-29 with visionlab-datasets 0.27.0.

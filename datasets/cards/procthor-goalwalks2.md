# ProcTHOR goalwalks2 (`procthor-goalwalks2-objects`)

23,789 first-person **walks through simulated houses, made to move like a person filming while walking**. Each walk
is 1,000 frames of a head-mounted camera (1.454 m above the floor) walking from goal to goal through one procedurally
generated, furnished house, rendered as a 160×120 video. The camera's exact position, heading and pitch are stored for
every frame.

It has the **[procthor-goalwalks](procthor-goalwalks.md) layout**: the same houses, seeds, camera, store layout,
record fields, encoding, windows and split tables. It adds one field, `pitches`. The difference is the motion:

- **goalwalks** steps 0.115 m per frame and turns up to 0.15 rad per frame. Its view always points where it walks.
- **goalwalks2** is simulated at 15 frames per second and walks at a steady ~1.1 m/s. Its turns are smooth and
  spread over seconds. The head looks up to ~40° to either side of the walking direction, and the camera pitches and
  rolls slightly. The motion was tuned to match SpatialVID's walking videos (Wang et al., 2025).

Only furnished houses are built; an empty-house version, with identical camera poses, can be rendered later. 211
walks could not be planned and are missing (listed below).

The houses come from ProcTHOR-10k (Deitke et al., 2022), rendered in AI2-THOR 5.0.0 (Kolve et al., 2017) with the
procthor-walks camera and renderer settings of Rupert Tawiah-Quashie (Harvard Vision Lab). The motion targets were set
with the tjepa-redux project (Harvard Vision Lab), which also checked a 296-walk sample before the full build. Built in
the lab, 2026-11/12.

## How the walks were made

| | |
| --- | --- |
| houses | ProcTHOR-10k: 10,000 train / 1,000 val / 1,000 test (as procthor-walks) |
| walks | 2 per house (seeds 1000 and 1001), minus 211 that could not be planned: 19,825 / 1,983 / 1,981 |
| frames per walk | 1,000 = 66.7 s of simulated time at 15 frames/s |
| camera | 160×120 px, 90° horizontal field of view, 1.454 m above the floor, agent invisible (as procthor-walks) |
| lighting, materials | as shipped by ProcTHOR; identical to procthor-walks for the same house |

**The route.** The walker chains legs between random goals 3–25 m away by walking distance, chosen on open floor at
least 0.75 m from walls and furniture. Goals the walker has visited recently are unlikely to be chosen again
(inhibition of return), so the walk keeps moving into new parts of the house. 70 % of legs pass through a waypoint
up to 1.5 m off the shortest path, so repeated trips through a room take different lines. When the next goal lies
more than 100° behind, the walker turns around on the widest arc that fits (1.5 m radius, down to 0.3 m). The route
is then smoothed into a gently curving path and checked to stay on the furnished house's walkable floor
(AI2-THOR's reachable grid, 0.25 m spacing), at least 0.35 m from walls and furniture.

**The walker.** Speed drifts slowly around 1.3 m/s, never changes faster than 0.3 m/s², and eases to no less than
1.0 m/s where the path would otherwise turn more than 4° per frame. The median speed over a walk is 1.07 m/s
(range 0.94–1.28).

**The head.** The body faces the travel direction, smoothed over about 2 s. The head adds a slowly wandering yaw
offset (SD 15°, about 10 s per swing, held within roughly ±40°). It also adds a pitch of about 2° down
(SD 1.5°) and a roll of SD 0.6°. Stored `headings` and `pitches` are the camera's, not the body's.

**What it looks like, against SpatialVID.** In the 296-walk sample the camera turns smoothly: 1.5° per frame median,
4.1° at the 99th percentile. The view differs from the walking direction by a median of 28°, and 3.7 % of frames look
backward (more than 90° off). Turning per 40-frame window (2.7 s) is 86° median. That is far more than SpatialVID's
indoor clips (about 16°), because ProcTHOR houses are small: the median is 15.5 m across by walking distance.

**Checks.** Every kept walk passed these checks. The tjepa-redux checks are recorded in its n07 report; it ran them
on the 296-walk sample (train houses 0–99 and val houses 0–49, both seeds).

| check | result | bar |
| --- | --- | --- |
| walks complete | all 1,000 frames, finite poses that reproduce the ego-motion, no stuck runs | every sampled walk |
| image motion: share of pixel motion left after removing the camera rotation (median) | 0.56 (train sample), 0.57 (val sample) | 0.45–0.80 |
| turn predictability: R² of the summed turn over 40 frames, predicted from the past 19 moves | 0.96 | ≥ 0.80 |
| endpoint after 40 frames, predicted from the past 19 moves: median direction error | 15.5° (train), 16.2° (val) | ≤ 25° |

**Dropped walks.** 211 walks could not be planned: 97 houses lost both seeds and 17 lost one. Almost all of these
houses are too small to hold 1,000 frames of walking with 3 m goals. They are absent from the stores and from both
split tables (`splits/dropped.json`):

| folder | houses (both seeds unless a seed is given) | walks |
| --- | --- | ---: |
| train | 27, 52, 243, 355, 453, 723, 812, 954, 1030, 1168, 1392, 1590, 1637, 1663, 1741, 1749, 1788, 1845, 2027, 2230, 2355, 2401, 2414 (1001), 2508, 2825, 2896, 2934 (1000), 2946, 2975 (1001), 3055, 3250, 3353, 3497, 3520 (1000), 3572, 3632, 3666 (1001), 3682, 3839, 3972, 4210, 4478, 4609 (1001), 4692, 4823, 5122 (1001), 5155, 5245, 5249, 5262, 5526, 5552, 5574, 5619, 5639, 5640, 5762, 5919, 6030, 6146, 6450, 6494, 6553, 6653 (1000), 6869, 6900 (1001), 7026 (1000), 7096 (1001), 7220 (1001), 7240, 7466 (1000), 7537, 7618, 7872, 7899 (1001), 7983, 8024, 8060, 8105, 8172, 8383, 8512, 8592, 8605, 8678, 9049, 9074, 9161, 9253, 9360, 9457 (1000), 9459, 9510, 9593, 9652 | 175 |
| val | 66, 307, 590, 698, 805 (1001), 980, 981, 987, 993 | 17 |
| test | 42, 75, 133, 461, 486, 614 (1001), 646, 834, 856, 957 | 19 |

## Stores and splits

| store | walks | size |
| --- | ---: | ---: |
| `procthor-goalwalks2-objects-h264-160x120-train` | 19,825 | 54 GB |
| `…-val` | 1,983 | 5.3 GB |
| `…-test` | 1,981 | 5.3 GB |

The split tables are procthor-walks' tables with the dropped walks removed:

| version | train | val | other |
| --- | ---: | ---: | --- |
| **`v1`** (default) | 19,825 | 1,983 | test 1,981 |
| `rtq-r160` | 17,843 | 1,982 | val_unseen 398, test 1,981, unused 1,585 |

`val_unseen` lacks both walks of val house 66, so it has 398 walks instead of 400. A walk has the same `clip_id`
(e.g. `val/house_00007/seed_1000`) as the procthor-walks and procthor-goalwalks walks with the same house and seed,
but follows a different path. Pair datasets by `clip_id`, not `record_idx`.

## What a sample looks like

```python
from visionlab.datasets import load

ds = load("procthor-goalwalks2-objects", split="val")
ds.clips.head()    # one row per walk
```

Each record has these fields:

- `video`: MP4, 1,000 frames, 160×120, h264 yuv444p CRF 10, a keyframe every 60 frames;
- `positions`: float32 `(1000, 2)`, metres;
- `headings`: float32 `(1000,)`, radians;
- **`pitches`**: float32 `(1000,)`, radians, positive = camera looking down;
- `fps`: 30, a convention;
- `num_frames`;
- `duration_s`.

**Frame rate.** The video container and the `fps` field say 30 fps, the convention procthor-walks and goalwalks use,
so windows and loaders work unchanged. The walks were simulated at 15 frames per second (`metadata["capture_hz"]`):
one frame step is 1/15 s of walking, and `duration_s` (33.3 s) is nominal.

`ds.clips` columns:

| column | meaning | typical |
| --- | --- | --- |
| `clip_id`, `folder`, `house`, `seed` | the walk | |
| house facts | `house_idx`, `time_of_day`, `skybox`, `n_rooms`, `room_types`, `n_objects`, `n_windows`, `n_doors`, materials, `n_reachable`, `walkable_m2`, camera; copied from procthor-goalwalks (missing for train houses 3739 and 7966, which goalwalks dropped) | |
| `motion` | `"goal_directed_head"` | |
| `capture_hz` | 15 | |
| `path_m` | path length | median 73 m |
| `speed_med_mps` | median walking speed | 1.07 m/s |
| `goals` | goals reached | median 8 |
| `coverage` | share of the house's walkable grid points within 0.5 m of the path | mean 0.64 |
| `retrace` | share of frames within 0.5 m of a frame more than 10 s earlier, heading within 30° | mean 0.31, median 0.27 |
| `door_crossings` | room changes (from the floor polygons; doors and open archways) | median 9 |
| `pitch_min_rad`, `pitch_max_rad` | pitch range | about −0.00 / 0.07 |
| `mean_brightness` | mean pixel value, 0–1 | |
| `stalls` | frames without movement | 0 |

**Ego-motion and normalisation.** The 3-DoF convention is procthor-walks': `(dx_ego, dy_ego, dtheta)`. The step
between frames is rotated into frame t's camera axes; forward = −dy_ego, and a positive `dtheta` is a left turn.
`egomotion_4dof` adds `dpitch = pitch[t+1] − pitch[t]`, positive = tilting further down. Both are computed over all
19.8 M train frame pairs and stored in `get_config(name).metadata["stats"]`:

| | mean | std |
| --- | --- | --- |
| RGB | 0.445, 0.431, 0.431 | 0.189, 0.185, 0.203 |
| ego (dx, dy, dθ, dpitch) | 0.0002, **−0.056**, 0.0017, 0.0000 | **0.041**, 0.024, **0.032**, 0.00029 |

Compared with procthor-goalwalks (dy mean −0.086, dx std 0.011, dθ std 0.121), steps are shorter, because 1.07 m/s
at 15 frames/s is 0.071 m per frame. Sideways motion in camera axes is larger, because the head looks away from the
walking direction. Turns per frame are smaller. Normalise with this dataset's statistics.

## Quality and diversity (honest assessment)

- **Image quality.** Against the rendered frames the MP4s average 42.7–42.8 dB PSNR, with no window below 37.7 dB
  (verify: 256 random 61-frame windows per store). Every record's positions, headings and pitches equal the render
  exactly. This is the same quality as procthor-walks.
- **Motion: smooth, steady, a little regular.** The pace is steadier than a real walker's. There is no head bob,
  and no stops or pauses. The view swings slowly around the travel direction, not in quick glances.
- **Repetition in small houses.** About 75 m of walking does not fit in a small house without coming back. A third
  of frames retrace earlier ground (mean `retrace` 0.31), and the most repetitive 10 % of walks retrace over 60 %.
  Filter on `retrace` or `walkable_m2` if this matters.
- **More turning than real indoor video.** Houses are small, so the camera turns more per second than in SpatialVID
  (see above).
- **Poses are exact.** They are the generator's planned poses, rendered exactly.

## Usage

```python
from visionlab.datasets import load, get_config
ds = load("procthor-goalwalks2-objects", split="train")
ds = load("procthor-goalwalks2-objects", split="train", split_version="rtq-r160")
ego4 = get_config("procthor-goalwalks2-objects").metadata["stats"]["egomotion_4dof"]
```

Windows, decoding and the loader are the same as procthor-walks: 61-frame windows at starts 0, 60, …, 900, decoded
with `DecodeVideoWindow` at `t0 = (start + 0.5) / 30`. A 61-frame window spans 4 s of simulated walking.

**Where the data lives.** On FASRC, every store is in `/n/lab_storage/alvarez_lab/Lab/datasets/slipstream` (durable)
and in `/n/netscratch/alvarez_lab/Lab/datasets/slipstream` (fast). Elsewhere `load()` downloads the store it needs
from the lab's private S3 bucket.

## Methods (paste into your paper, then edit)

> We used egocentric walks through furnished ProcTHOR-10k houses (Deitke et al., 2022), rendered in AI2-THOR 5.0.0
> (Kolve et al., 2017) with the camera of R. Tawiah-Quashie's ProcTHOR walks (160×120 pixels, 90° horizontal field
> of view, 1.454 m above the floor). Each walk comprises 1,000 frames simulated at 15 frames/s. A walker travelled
> between random goals 3–25 m away (geodesic distance), with inhibition of return for recently visited goals and
> off-path waypoints, along smoothed paths on the reachable floor at a slowly varying speed (median 1.07 m/s). A
> head-mounted camera followed the smoothed travel direction with a slowly wandering yaw offset (SD 15°), a pitch of
> about 2° down (SD 1.5°) and a small roll (SD 0.6°). Two walks were generated per house; 211 of 24,000 could not be
> planned and were excluded, leaving 19,825 training walks from ProcTHOR's training houses and 1,983 validation and
> 1,981 test walks from held-out houses. Frames were stored as h264 video (4:4:4 chroma, CRF 10; mean PSNR 42.7 dB
> relative to the rendered frames).

Cite Deitke et al. (2022) and Kolve et al. (2017), and credit R. Tawiah-Quashie for the camera and renderer setup.
Cite this repository (`harvard-visionlab/datasets`) for the stores and splits.

## Build details

`datasets/prep/procthor_routes/goalwalks2.py`:
- `plan`: CPU, from the goalwalks reachable grids;
- `stats`;
- `render`: Kempner A100s, 3 renderers per GPU.

`datasets/prep/procthor_routes/goalwalks2_build.py`:
- `index`: records, split tables, stats;
- `encode`, `verify`, `publish`.

Render: up to 4 A100s for about 15 h. Index: 1 h on 32 cores. Encode and verify: about 2 h for train on 32 cores.
Code 4e8869b–ac448a7. Built 2026-12-01 with visionlab-datasets 0.28.0.

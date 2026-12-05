# ProcTHOR goalwalks2 gaze (`procthor-goalwalks2-gaze-objects`)

23,789 first-person **walks through simulated houses, seen through a moving eye**. The walks are exactly those of
[procthor-goalwalks2-objects](procthor-goalwalks2.md): same houses, seeds, routes, head and body motion, splits and
store layout. The camera is no longer the head, though. It is an eye that fixates objects in the scene and jumps
between them with saccades, while the head carries it along the walk. Each walk is 1,000 frames of 160×120 video
from that eye, with the eye's, head's and body's poses stored for every frame.

The video and the main pose fields (`positions`, `headings`, `pitches`) describe the **eye camera**, so loaders and
ego-motion code written for goalwalks2 work unchanged. Head, body and eye-in-head motion, the saccade flag and the
fixation index are extra per-frame fields. One row per fixation (what was looked at, why the eye moved, how far) is
in a side table.

Houses from ProcTHOR-10k (Deitke et al., 2022), rendered in AI2-THOR 5.0.0 (Kolve et al., 2017) with the
procthor-walks camera and renderer settings of Rupert Tawiah-Quashie (Harvard Vision Lab). The gaze policy and its
checks were agreed with the tjepa-redux project (Harvard Vision Lab), which tested a 10-walk preview and a 296-walk
sample before the full build. Built in the lab, 2026-12.

## How the eye moves

The head pose at every frame is goalwalks2's. On top of it, a simple model of human gaze picks where the eye looks:

| | |
| --- | --- |
| fixation | the eye locks onto a 3-D point in the scene and stays on it exactly while the head moves (perfect stabilisation) |
| fixation duration | Gamma-distributed (shape 4), mean 300 ms |
| target choice (`objects_in`) | visible AI2-THOR objects, including doors, windows and wall art (not walls, floors or ceilings), sampled from pixels inside each object's mask (2-pixel erosion, so not on edges); weight √(visible area) × exp(−A/12°), where A is the saccade amplitude; amplitudes below 2° are not chosen |
| inhibition of return | the last 3 targets are not chosen again |
| saccade | minimum-jerk path, duration 21 + 2.2·A ms (a 20° saccade lasts 65 ms, about one frame) |
| eye-in-head limits | yaw ±40°, pitch −20° (up) to +50° (down), checked on every frame |
| nothing to look at | the eye looks 5 m straight ahead along the head direction (`kind = "ahead"`, 10 % of fixations) |

**Limits hold on every frame.** If the head turns so far that the current target would leave the limits, the
fixation ends at once and the eye jumps to a target in range (`cause = "limit"`). A new target must also still be in
range when the saccade lands. Saccades are interpolated in eye-in-head coordinates. No frame in the dataset
exceeds the limits (`frames_over_limit` = 0 for every walk).

A fixation ends either when its time is up (`cause = "timer"`, 80 %) or when the head turns the target out of range
(`"limit"`, 18–20 % of saccades). Limit-forced saccades are the large ones: median 40.6°, against 21.4° for timed ones.

**What it looks like.** Over the whole dataset:

| | median | 10–90 % |
| --- | ---: | --- |
| fixations per walk | 150 | 118–171 |
| mean fixation duration per walk | 444 ms | 390–565 ms |
| saccade amplitude (all saccades) | 24.4° | 7.8–43.9° |
| nearest eligible target at each saccade | 16.5° | 5.3–39.8° |
| saccade frames per walk | 191 of 1,000 | 159–215 |

Saccades are larger than in free viewing of photographs (typically 5–10°) for two reasons. Rooms in ProcTHOR are
sparse, so the nearest eligible object is often far away (median 16.5°). And about a fifth of saccades are forced by
the head turning, and those are long. The per-walk `fix_ms_mean` (median 444 ms) is walk time divided by fixations: it includes
saccade time, whole-frame (66.7 ms) timing, and fixations held a frame at a time while no new target is in range, so
it is longer than the 300 ms drawn.

**Checks.** tjepa-redux ran its checks on the 10-walk preview and the 296-walk sample (train houses 0–99 and val
houses 0–49, both seeds). All passed. Turn predictability (R² of the summed turn over 40 frames, predicted from the
past 19 moves) is 0.96 for the head, and 0.25 (train) / 0.27 (val) for the eye camera. The eye's saccades are not
predictable from the past moves, by design.

## Stores and splits

| store | walks | size |
| --- | ---: | ---: |
| `procthor-goalwalks2-gaze-objects-h264-160x120-train` | 19,825 | 51 GB |
| `…-val` | 1,983 | 5.0 GB |
| `…-test` | 1,981 | 5.0 GB |

The split tables (`v1` default, `rtq-r160`) and the 211 dropped walks are those of procthor-goalwalks2-objects (see
[its card](procthor-goalwalks2.md)). A walk has the same `clip_id` (e.g. `val/house_00007/seed_1000`) as the
goalwalks2 walk with the same house and seed, and follows the same path with the same head. Pair by `clip_id`.

## What a sample looks like

```python
from visionlab.datasets import load

ds = load("procthor-goalwalks2-gaze-objects", split="val")
ds.clips.head()    # one row per walk
```

Each record has these fields:

- `video`: MP4 from the eye, 1,000 frames, 160×120, h264 yuv444p CRF 10, a keyframe every 60 frames;
- `positions`: float32 `(1000, 2)`, metres (the eye sits at the head position);
- `headings`: float32 `(1000,)`, radians, the **eye camera**'s heading;
- `pitches`: float32 `(1000,)`, radians, the eye camera's pitch, positive = looking down;
- `head_headings`, `head_pitches`, `head_rolls`: float32 `(1000,)`, radians, the head (equal to goalwalks2's
  `headings` and `pitches`). The rendered eye view keeps the head's roll;
- `body_headings`: float32 `(1000,)`, radians, see below;
- `eye_in_head`: float32 `(1000, 2)`, radians, (yaw, pitch) of the eye relative to the head, see below;
- `saccade`: bool `(1000,)`, true on frames where the eye is mid-saccade;
- `fixation_idx`: int16 `(1000,)`, the fixation (row of the side table for this walk) the frame belongs to;
- `fps`: 30, a convention; `num_frames`; `duration_s`.

**Signs, read carefully.**

- `eye_in_head[:, 0] = wrap(headings − head_headings)`: **positive = eye turned LEFT** of the head (headings follow
  procthor-walks' convention, where a heading increase is a left turn). The preview render files (`.npz`,
  `eye_in_head_deg`) used the opposite sign (+ = right); the stores use this one.
- `eye_in_head[:, 1] = pitches − head_pitches`: positive = eye looking further down than the head.
- `body_headings` is the **planned path's tangent, the travel direction**, not a body orientation. It jumps where
  the path bends sharply. Every frame moves (speed ≥ 1.0 m/s), so it is defined on every frame and nothing is carried
  forward.

**Frame rate.** As in goalwalks2: the container and `fps` say 30, the walks are simulated at 15 frames per second
(`metadata["capture_hz"]`). One frame is 66.7 ms of walking; a 300 ms fixation is about 4.5 frames.

`ds.clips` has all goalwalks2 columns (house facts, `path_m`, `speed_med_mps`, `goals`, `coverage`, `retrace`,
`door_crossings`, …) plus:

| column | meaning | typical |
| --- | --- | --- |
| `policy` | gaze policy | `"objects_in"` |
| `fixations` | fixations in the walk | median 150 |
| `fix_ms_mean` | mean fixation duration | median 444 ms |
| `saccade_frames` | frames mid-saccade | median 191 |
| `amp_deg_median` | median saccade amplitude | 24.1° |
| `share_limit_forced` | share of saccades forced by the limits | median 0.18 |
| `eye_in_head_max_abs_yaw_deg`, `eye_in_head_pitch_min_deg`, `eye_in_head_pitch_max_deg` | range used | ≤ 40, ≥ −20, ≤ 50 |
| `frames_over_limit` | frames outside the limits | 0 |

**The fixation table.** 3,480,782 rows, one per fixation, in `index/fixations.parquet` (44 MB, private). Columns:
`clip_id`, `fixation_idx`, `frame` (the frame the target was chosen and the saccade starts), `kind` (`object` or
`ahead`), `target_id` (AI2-THOR object id, e.g. `Painting|2|6`), `cause` (`start`, `timer`, `limit`), `amp_deg`,
`nearest_candidate_deg` (the smallest amplitude among eligible targets at that moment), and `target_x_u`,
`target_y_u`, `target_z_u` (the fixated point, metres, in AI2-THOR's Unity coordinates, not the habitat coordinates
of `positions`). A few points lie far outside the house (up to tens of metres away); treat outliers with care.

```python
import pandas as pd
from visionlab.datasets import get_config
f = get_config("procthor-goalwalks2-gaze-objects").metadata["files"]["fixations"]
# On FASRC: /n/lab_storage/alvarez_lab/Lab/datasets/slipstream/<f["path"]> (also on the shared netscratch tree).
# Elsewhere: s5cmd cp f["url"] . ; check f["sha256"].
fx = pd.read_parquet("/n/lab_storage/alvarez_lab/Lab/datasets/slipstream/" + f["path"])
```

**Ego-motion and normalisation.** All in procthor-walks' convention: `(dx_ego, dy_ego, dθ)` with the step rotated
into frame t's yaw axes, forward = −dy_ego, positive dθ = left turn; `dpitch = pitch[t+1] − pitch[t]`, positive =
tilting further down. Over all 19.8 M train frame pairs (`metadata["stats"]`):

| | mean | std |
| --- | --- | --- |
| RGB | 0.448, 0.430, 0.429 | 0.190, 0.187, 0.206 |
| `egomotion_4dof`, eye camera (dx, dy, dθ, dpitch) | 0.0000, −0.051, 0.0017, 0.0002 | 0.044, 0.029, **0.137**, **0.078** |
| `egomotion_head_4dof`, head (= goalwalks2) | 0.0002, −0.056, 0.0017, 0.0000 | 0.041, 0.024, 0.032, 0.00029 |
| `egomotion_body`, travel direction (dx, dy, dθ) | 0.0000, −0.073, 0.0017 | 0.004, 0.009, 0.146 |

`egomotion` is the first three columns of `egomotion_4dof`. The eye camera turns about four times as much per
frame as the head (dθ std 0.137 against 0.032 rad), almost all of it in saccades, and its pitch now moves. Normalise
with the statistics of the frame you train on. `egomotion_body`'s dθ std is large because the path tangent jumps at
sharp bends (see above).

## Quality and diversity (honest assessment)

- **Image quality.** Against the rendered frames the MP4s average 42.3 dB PSNR, with no window below 37.6 dB
  (verify: 256 random 61-frame windows per store). Every record's arrays equal the render, and its positions, head
  headings and head pitches equal procthor-goalwalks2-objects exactly.
- **A simple eye.** Fixations are perfectly stable (no drift, tremor or microsaccades), there are no smooth-pursuit
  phases separate from stabilisation, blinks, or vergence. Targets are AI2-THOR objects only: no walls, floors,
  people or text.
- **A third of fixations land on flat things on the walls.** Doors (13.6 % of object fixations), paintings
  (12.5 %) and windows (7.5 %) together take 34 %; window fixations land on the view outside (median 20 m). Next
  come dressers (9.2 %), dining tables, chairs, beds and TVs. Fixated points are a median 3.2 m away (10–90 %:
  1.6–6.6 m); 2 % are within 1 m, 20 % within 2 m. Look the categories up in the fixation table (`target_id`).
- **Saccades are large** (median 24°), for the reasons above. Sparse rooms push amplitudes up; filter on
  `amp_deg_median` or `n_objects` if this matters.
- **Everything else is goalwalks2's**: steady pace, no head bob, retracing in small houses, more turning than real
  indoor video. See [its card](procthor-goalwalks2.md).

## Usage

```python
from visionlab.datasets import load, get_config
ds = load("procthor-goalwalks2-gaze-objects", split="train")
stats = get_config("procthor-goalwalks2-gaze-objects").metadata["stats"]
ego_eye, ego_head = stats["egomotion_4dof"], stats["egomotion_head_4dof"]
```

Windows and decoding as procthor-walks: 61-frame windows at starts 0, 60, …, 900, decoded with `DecodeVideoWindow`
at `t0 = (start + 0.5) / 30`.

**Where the data lives.** On FASRC, stores and the fixation table are in
`/n/lab_storage/alvarez_lab/Lab/datasets/slipstream` (durable) and `/n/netscratch/alvarez_lab/Lab/datasets/slipstream`
(fast). Elsewhere `load()` downloads the store it needs from the lab's private S3 bucket.

## Methods (paste into your paper, then edit)

> We used egocentric walks through furnished ProcTHOR-10k houses (Deitke et al., 2022), rendered in AI2-THOR 5.0.0
> (Kolve et al., 2017) at 160×120 pixels (90° horizontal field of view), 1,000 frames per walk at 15 frames/s. Head
> motion followed the procthor-goalwalks2 walks (goal-directed walking at a median 1.07 m/s; head yaw wandering around
> the travel direction, SD 15°). The camera was a simulated eye: it fixated 3-D points on visible objects, sampled
> from object interiors with weight √(visible area)·exp(−A/12°) for saccade amplitude A ≥ 2°, with inhibition of
> return over the last three targets, held each fixation for a Gamma-distributed duration (shape 4, mean 300 ms)
> with perfect stabilisation, and moved between fixations by minimum-jerk saccades lasting 21 + 2.2·A ms. Eye-in-head
> rotation was limited to ±40° yaw and −20° to +50° pitch; a fixation whose target left this range ended in an
> immediate saccade. Saccade amplitudes had a median of 24°. 19,825 training walks came from ProcTHOR's training
> houses and 1,983 validation and 1,981 test walks from held-out houses. Frames were stored as h264 video (4:4:4
> chroma, CRF 10; mean PSNR 42.3 dB relative to the rendered frames).

Cite Deitke et al. (2022) and Kolve et al. (2017), and credit R. Tawiah-Quashie for the camera and renderer setup.
Cite this repository (`harvard-visionlab/datasets`) for the stores and splits.

## Build details

`datasets/prep/procthor_routes/gaze.py render2`: Kempner A100s, 3 renderers per GPU, from the goalwalks2 plans.
`datasets/prep/procthor_routes/goalwalks2_gaze_build.py`: `index` (records, fixation table, split tables, stats),
`encode`, `verify`, `publish`.

Render: 4 A100s for about 31 h (about 18 s per walk per GPU, against about 10 s for goalwalks2). 7 of 180 renderer processes crashed on AI2-THOR timeouts; their 546 walks were rendered again
(identical seeds) before the build. Index 21 min on 32 cores; encode and verify 52 min for train on 32 cores. Code
450d8c1, 5d0bbe0 (limits enforced every frame), 448c4a8. Built 2026-12-03/04 with visionlab-datasets 0.30.0.

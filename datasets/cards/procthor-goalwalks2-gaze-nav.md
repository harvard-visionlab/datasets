# ProcTHOR goalwalks2 gaze, navigation (`procthor-goalwalks2-gaze-nav`)

23,789 first-person **walks through simulated houses, seen through an eye that looks where walkers look**: the path
ahead, the direction of travel, the next doorway, obstacles near the path, where walls meet the floor, and some
objects. The walks are exactly those of [procthor-goalwalks2-objects](procthor-goalwalks2.md) (same houses, seeds,
routes, head and body motion, splits and store layout). Each walk is 1,000 frames of 160×120 video from the eye, with
the eye's, head's and body's poses for every frame.

This is the navigation twin of [procthor-goalwalks2-gaze-objects](procthor-goalwalks2-gaze.md). The two sets share
everything except **where the eye looks**: there, it fixates objects of any kind, and a third of those fixations land
on doors, paintings and windows on the walls. Here, most fixations go to the structure a walker uses to find their way,
and none to wall art. The two sets pair walk for walk by `clip_id`, so a model can be trained on one and compared with
the other on identical bodies and heads.

The record schema is that of procthor-goalwalks2-gaze-objects (the video and `headings` / `pitches` are the **eye
camera**), plus two per-frame fields: what share of the frame is floor, wall, door, furniture or other (`seg_share`),
and what kind of target the eye is on (`target_kind`).

Houses from ProcTHOR-10k (Deitke et al., 2022), rendered in AI2-THOR 5.0.0 (Kolve et al., 2017) with the
procthor-walks camera and renderer settings of Rupert Tawiah-Quashie (Harvard Vision Lab). The policy was developed with
the tjepa-redux project (Harvard Vision Lab) over five 10-walk previews and a 296-walk sample. Built in the lab, 2026-12.

## How the eye moves

Everything about the eye's mechanics is as in procthor-goalwalks2-gaze-objects: perfect stabilisation during
fixations, Gamma-distributed fixation durations (shape 4, mean 300 ms), minimum-jerk saccades of 21 + 2.2·A ms,
inhibition of return over the last 3 targets, the amplitude weight exp(−A/12°) with A ≥ 2°, and eye-in-head limits of
yaw ±40° and pitch −20° (up) to +50° (down), enforced on every frame. See [its card](procthor-goalwalks2-gaze.md).

What changes is the **target choice** (policy `nav_rf`). At each saccade the eye draws a target type from this mix,
taken from studies of gaze during walking:

| type | share drawn | the target | sources |
| --- | ---: | --- | --- |
| `path` | 25 % | a floor point on the planned path 1.5–3 m ahead (if none is eligible, any path point 1–4 m ahead) | Matthis et al. 2018 |
| `travel` | 25 % | a path point 4–8 m ahead at 1 m height (else 2.5–10 m), or the surface straight along the walking direction | Patla & Vickers 2003; Hollands et al. 2002 |
| `doorway` | 15 % | the next room change on the path within 6 m (the opening's centre), else a door the path passes; four times as likely when a room change is within 2.5 m | Hollands et al. 2002; Grasso et al. 1998 |
| `obstacle` | 15 % | the point of a visible object nearest the path ahead, if within 1 m of it | Patla & Vickers 1997 |
| `junction` | 10 % | a wall–floor boundary pixel within 1.5 m of the path ahead, else within 6 m | Hessels et al. 2020 |
| `object` | 10 % | an object, as in gaze-objects, but no flat wall items (paintings, windows, posters, mirrors, wall decor); doors stay | |

A type with no eligible target passes to another draw; `ahead` (5 m straight ahead) is used only when no type has one.
Path points beyond the edge of the frame count when the path up to them stays in the walker's room. Afterwards, each
landing is checked: the eye's centre pixel shows the target on 98–99 % of path, travel, doorway, junction and
obstacle fixations.

**Floor release.** A floor-level target (below 0.3 m: path points, junctions, low objects) closer than 1.5 m
horizontally is never chosen, and a fixation on one ends when the walker comes that close. People walking on flat
ground look about 2 m ahead (Matthis et al., 2018); without this rule the eye followed path points down to the feet and
tilted the camera steeply down. With it, gaze below the horizon is capped at about 44° for floor targets.

**What it looks like.** Over the whole dataset (fixations per type, from the fixation table):

| | |
| --- | --- |
| fixations by kind | travel 21.7 %, junction 19.5 %, path 18.9 %, object 18.4 %, obstacle 9.7 %, doorway 8.2 %, ahead 3.7 % |
| objects fixated | doors 19 % of object-kind fixations, then dressers, beds, dining tables, chairs, countertops; **no wall art** (gaze-objects: 34 % doors, paintings and windows) |
| fixations per walk | median 186 (10–90 %: 175–195) |
| mean fixation duration per walk | 358 ms (342–381) |
| saccade amplitude, all saccades | median 21.5° (10–90 %: 5.8–45.4°) |
| limit-forced saccades | 19.7 % (median 32.6°, against 19.7° for timed ones) |
| saccade frames per walk | 226 of 1,000 |
| frames over the eye-in-head limits | 0 |

Camera pitch (296-walk sample, the same 296 walks under both policies; degrees, + = down):

| | 10 % | 50 % | 90 % | 99 % | frames > 45° | > 60° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| this set (`nav_rf`) | 4.5 | 22.3 | 40.3 | 46.2 | 1.4 % | 0 |
| gaze-objects (`objects_in`) | −1.1 | 8.5 | 27.8 | 44.7 | 0.9 % | 0 |

The eye looks further down than in gaze-objects (median 22° against 8.5°), as walkers do, but rarely steeply.

**What the eye sees** (`seg_share`, mean share of the frame over all walks):

| | floor | wall | door | furniture | other |
| --- | ---: | ---: | ---: | ---: | ---: |
| this set | 30.5 % | 43.1 % | 8.3 % | 8.4 % | 9.7 % |
| gaze-objects (296-walk sample) | 18.5 % | 53.1 % | 8.3 % | 7.7 % | 12.4 % |

On the 296-walk sample, floor plus door share is 11.3 points higher than in gaze-objects (95 % CI 11.0–11.7) and
higher on every walk (tjepa-redux's check). Over 40 frames the eye sees about as much new scene as in gaze-objects
(0.654 against 0.655), and it turns slightly more per frame (5.4° against 4.5°).

## Stores and splits

| store | walks | size |
| --- | ---: | ---: |
| `procthor-goalwalks2-gaze-nav-h264-160x120-train` | 19,825 | 52 GB |
| `…-val` | 1,983 | 5.1 GB |
| `…-test` | 1,981 | 5.1 GB |

Split tables (`v1` default, `rtq-r160`), dropped walks and `clip_id`s are those of procthor-goalwalks2-objects and
procthor-goalwalks2-gaze-objects.

## What a sample looks like

```python
from visionlab.datasets import load

ds = load("procthor-goalwalks2-gaze-nav", split="val")
ds.clips.head()    # one row per walk
```

Fields: everything procthor-goalwalks2-gaze-objects has (`video`, `positions`, `headings`, `pitches`,
`head_headings`, `head_pitches`, `head_rolls`, `body_headings`, `eye_in_head`, `saccade`, `fixation_idx`, `fps`,
`num_frames`, `duration_s`; same units and signs, see [its card](procthor-goalwalks2-gaze.md): `eye_in_head` yaw
positive = **LEFT**, pitch positive = down; `body_headings` is the travel direction), plus:

- `seg_share`: float16 `(1000, 5)`, the share of each frame's pixels per class, in the order of
  `metadata["seg_classes"]` = floor (AI2-THOR ids `floor*` / `room*`), wall (`wall*`), door (`door*`: doors, doorways,
  frames), furniture (beds, sofas, chairs, tables, desks, dressers, shelves, TV stands, fridges, countertops, cabinets,
  drawers, toilets, baths, sinks, ottomans, stools, floor lamps and a few others), other (ceiling, windows, wall art,
  small objects, unlabelled pixels). Rows sum to 1.
- `target_kind`: int8 `(1000,)`, the kind of the fixation the frame belongs to, as an index into
  `metadata["target_kinds"]` = (`ahead`, `object`, `path`, `travel`, `doorway`, `obstacle`, `junction`). During a
  saccade it is the kind of the target the eye is moving to.

`ds.clips` has the gaze-objects columns (`policy` = `"nav_rf"`, `fixations`, `fix_ms_mean`, `saccade_frames`,
`amp_deg_median`, `share_limit_forced`, eye-in-head ranges, `frames_over_limit`) plus `seg_floor_mean`,
`seg_wall_mean`, `seg_door_mean`, `seg_furniture_mean`, `seg_other_mean` (per walk).

**The fixation table.** 4,408,827 rows in `index/fixations.parquet` (53 MB, private), the same columns as
gaze-objects' (`kind` takes the seven values above; `target_id` is the AI2-THOR object id for object, obstacle and
door targets, and the kind's name for path, travel, junction, room-change doorway and ahead points).

```python
import pandas as pd
from visionlab.datasets import get_config
f = get_config("procthor-goalwalks2-gaze-nav").metadata["files"]["fixations"]
fx = pd.read_parquet("/n/lab_storage/alvarez_lab/Lab/datasets/slipstream/" + f["path"])   # on FASRC; else s5cmd cp f["url"]
```

**Ego-motion and normalisation** (procthor-walks convention, over all 19.8 M train frame pairs, `metadata["stats"]`):

| | mean | std |
| --- | --- | --- |
| RGB | 0.453, 0.429, 0.426 | 0.193, 0.189, 0.210 |
| `egomotion_4dof`, eye camera (dx, dy, dθ, dpitch) | 0.0003, −0.054, 0.0017, 0.0004 | 0.041, 0.029, **0.139**, **0.098** |
| `egomotion_head_4dof`, head (= goalwalks2) | 0.0002, −0.056, 0.0017, 0.0000 | 0.041, 0.024, 0.032, 0.00029 |
| `egomotion_body`, travel direction (dx, dy, dθ) | 0.0000, −0.073, 0.0017 | 0.004, 0.009, 0.146 |

Head and body statistics equal gaze-objects' (same walks). The eye's yaw changes are like gaze-objects' (dθ std 0.139
against 0.137 rad); its pitch moves more (dpitch std 0.098 against 0.078), because targets alternate between the floor
ahead and things at eye height.

## Quality and diversity (honest assessment)

- **Image quality.** Against the rendered frames the MP4s average 42.0 dB PSNR, with no window below 37.7 dB
  (verify: 256 random 61-frame windows per store). Every record's arrays equal the render, and its positions, head
  headings and head pitches equal procthor-goalwalks2-objects exactly.
- **Saccades are still large** (median 21.5°, against about 4° in real walking: Dowiasch et al. 2015, Matthis et al.
  2022). The amplitude rule is gaze-objects', on purpose: only what is looked at changes. A policy with human-sized
  saccades collapsed to "straight ahead" in ProcTHOR's sparse rooms and was not built.
- **No head pitch.** The head keeps goalwalks2's pitch; looking at the floor is done by the eye alone (in people the
  head carries about a fifth of it). A version with head pitch made the camera too steep and was dropped.
- **A simple eye**, as in gaze-objects: no drift, tremor, microsaccades, blinks or vergence.
- **Path and junction targets are points on the floor** of the planned route, not of a visible walkway; in open rooms
  they are just floor.
- **Everything else is goalwalks2's**: steady pace, no head bob, retracing in small houses, more turning than real
  indoor video. See [its card](procthor-goalwalks2.md).

## Usage

```python
from visionlab.datasets import load, get_config
ds = load("procthor-goalwalks2-gaze-nav", split="train")
m = get_config("procthor-goalwalks2-gaze-nav").metadata
seg_classes, kinds, ego_eye = m["seg_classes"], m["target_kinds"], m["stats"]["egomotion_4dof"]
```

Windows and decoding as procthor-walks: 61-frame windows at starts 0, 60, …, 900, decoded with `DecodeVideoWindow`
at `t0 = (start + 0.5) / 30`.

**Where the data lives.** On FASRC, stores and the fixation table are in
`/n/lab_storage/alvarez_lab/Lab/datasets/slipstream` (durable) and `/n/netscratch/alvarez_lab/Lab/datasets/slipstream`
(fast). Elsewhere `load()` downloads the store it needs from the lab's private S3 bucket.

## Methods (paste into your paper, then edit)

> We used egocentric walks through furnished ProcTHOR-10k houses (Deitke et al., 2022), rendered in AI2-THOR 5.0.0
> (Kolve et al., 2017) at 160×120 pixels (90° horizontal field of view), 1,000 frames per walk at 15 frames/s, with
> head motion from the procthor-goalwalks2 walks. The camera was a simulated eye whose targets followed studies of
> gaze during locomotion: at each saccade a target type was drawn (floor points on the path 1.5–3 m ahead, 25 %; path
> points 4–8 m ahead in the travel direction, 25 %; the next doorway, 15 %, four times as likely within 2.5 m of a room
> change; the object nearest the path, 15 %; wall–floor junctions near the path, 10 %; other objects excluding wall
> art, 10 %), with weight exp(−A/12°) on saccade amplitude A ≥ 2°. Floor targets closer than 1.5 m were not fixated.
> Fixations were perfectly stabilised, lasted Gamma-distributed times (shape 4, mean 300 ms), and were joined by
> minimum-jerk saccades (21 + 2.2·A ms); eye-in-head rotation was limited to ±40° yaw and −20° to +50° pitch. Saccade
> amplitudes had a median of 21.5°. 19,825 training walks came from ProcTHOR's training houses and 1,983 validation and
> 1,981 test walks from held-out houses. Frames were stored as h264 video (4:4:4 chroma, CRF 10; mean PSNR 42.0 dB
> relative to the rendered frames).

Cite Deitke et al. (2022) and Kolve et al. (2017), and credit R. Tawiah-Quashie for the camera and renderer setup.
Cite this repository (`harvard-visionlab/datasets`) for the stores and splits.

## Build details

`datasets/prep/procthor_routes/gaze.py render2 --policies nav_rf` (783ad85): Kempner A100s, 5 renderers per GPU, from
the goalwalks2 plans; the 296 sample walks were reused unchanged. 8 of 300 renderer processes crashed on AI2-THOR
timeouts; their 530 walks were rendered again (identical seeds) before the build.
`goalwalks2_gaze_build.py --variant goalwalks2-nav` (8839cbe): `index`, `encode` (59 min for train on 32 cores),
`verify`, `publish`. Built 2026-12-06/07 with visionlab-datasets 0.32.0.

# ProcTHOR goalwalks gaze, coordinated 7° (`procthor-goalwalks-gaze-coord7`)

23,968 first-person **walks through simulated houses, seen through an eye that leads the body**: it looks along the
path ahead and at objects near the walking direction, and saccades ahead of the walker's turns. The walks are exactly
those of [procthor-goalwalks-objects](procthor-goalwalks.md): same houses, seeds, routes, splits and store layout.
Each walk is 1,000 frames of 160×120 video from the eye, with the eye's and the walker's poses stored for every frame.

It is a sibling of [procthor-goalwalks-gaze-objects](procthor-goalwalks-gaze.md) and
[procthor-goalwalks-gaze-jit7](procthor-goalwalks-gaze-jit7.md): the same walks, record fields, time base, eye
limits and fixation table, with a different gaze policy. **Read the gaze-objects card (and the goalwalks2-gaze card
it points to) first**; this one lists what differs. Together with procthor-goalwalks-objects (no eye) they compare
gaze policies on the same walks; pair records by `clip_id`.

Houses from ProcTHOR-10k (Deitke et al., 2022), rendered in AI2-THOR 5.0.0 (Kolve et al., 2017) with the
procthor-walks camera and renderer settings of Rupert Tawiah-Quashie (Harvard Vision Lab). Requested by the
tjepa-redux project (Harvard Vision Lab). Built in the lab, 2026-12.

## The gaze policy (`coord_a7`)

The eye never holds still in the world for long and never lingers on things off the walker's course. A new saccade
starts for one of four reasons:

- **timer**: the fixation time is up (Gamma, shape 4, mean 300 ms). The eye picks an object part within the 7°
  amplitude window (lognormal amplitude, median 7°, 2–10°) whose direction is within 25° of the walking direction
  or of the path 1.3 m ahead. If there is none it looks at the path ahead instead (`timer-fallback`).
- **turn**: the path 1.3 m ahead has moved more than 30° from what the eye is looking at.
- **recentre**: the eye has turned more than 30° from straight ahead in the head.
- **limit**: the target has left the eye's range (yaw ±40°, pitch −20° to +50°).

Turn, recentre and limit saccades and the fallbacks go to a point on the path 0.8–3 m ahead: either at 1 m height
(`travel`) or on the floor at least 1.5 m away (`path`). The point must be in range when the saccade lands, and
visible if it is in view (otherwise in the walker's room). Points further along are preferred (weight d²). If there
is no such point, the eye looks 3 m away in the upcoming direction, at most 30° from the head (`heading`). Turn and
recentre saccades wait at least 2 frames into a fixation. Saccades are minimum-jerk and last 21 + 2.2·A ms, as in the
other gaze sets.

Goalwalks paths wind a lot: the heading turns at its 8.6°-per-frame maximum on about 57 % of frames, and the path
1–2 m ahead is outside the ±40° eye range about half the time. So turn saccades are large, even though the timed
ones are 7°.

## What it looks like

| | median | 10–90 % |
| --- | ---: | --- |
| fixations per walk | 321 | 311–331 |
| fixation duration | 265 ms (mean 276 ms) | 90th percentile 442 ms |
| saccade amplitude, all | 18.1° | 5.6–37.3° (max 91.4°) |
| saccade amplitude, timed | 7.2° | 90th percentile 9.4° |
| saccade amplitude, turn / recentre / limit | 25.1° | 90th percentile 41.2° |
| frames in a saccade | 32 % | |
| gaze offset from the head | 24.6° | 90th percentile 42.1° |
| eye-in-head yaw, absolute | 19.9° | 90th percentile 31.1° |

The table covers 7,692,558 fixations. By what was fixated: heading 36 %, travel point 33 %, object 22 %, floor path
point 9 %. By cause: turn 38 %, timer 22 %, timer fallback 18 %, recentre 11 %, limit 11 %. 65 % of saccades are
larger than 10°. No frame exceeds the eye limits; the largest eye-in-head yaw is 40.0°.

**The eye leads the head.** Pooled over all walks, the correlation between eye-in-head yaw at time t and the head's
yaw velocity at t + lag peaks at r = 0.74 at a lag of +354 ms (0.52 at 0 ms, 0.19 at −265 ms). The eye is already
turned toward where the head turns about a third of a second later. For comparison, the peak is r ≈ 0 for jit7 at
every lag, and gaze-objects is negative (−0.61 at −265 ms: its eye is pushed back by the head's turn).

In a 300-walk sample a wall or the ceiling was at the centre of view on 39 % of fixation frames (jit7: 73 %), and
the longest such stretch in a walk had a median of 0.9 s (jit7: 2.1 s).

## Stores and splits

| store | walks | size |
| --- | ---: | ---: |
| `procthor-goalwalks-gaze-coord7-h264-160x120-train` | 19,974 | 55 GB |
| `…-val` | 1,998 | 5.4 GB |
| `…-test` | 1,996 | 5.4 GB |

The split tables `v1` (default) and `rtq-r160` are procthor-goalwalks-objects' own. Each walk has the same
`clip_id` as the goalwalks walk with the same house and seed, and follows the same path.

## Fields

As procthor-goalwalks-gaze-objects: `video` (the eye), `positions`, `headings` and `pitches` (the eye camera),
`head_headings` = `body_headings` (goalwalks' headings), `head_pitches` = `head_rolls` = 0, `eye_in_head` (radians;
**yaw + = LEFT**, pitch + = down), `saccade`, `fixation_idx`, `fps`, `num_frames`, `duration_s`. The fixation table
is `metadata["files"]["fixations"]` (75 MB, private):

- `kind` is `object`, `travel`, `path` or `heading`;
- `cause` is `timer`, `timer-fallback`, `turn`, `recentre`, `limit`, or `start` for the first fixation;
- the target columns hold the fixated point.

**Ego-motion and normalisation** (procthor-walks convention; computed over all 20.0 M train frame pairs and stored in
`metadata["stats"]`):

| | mean | std |
| --- | --- | --- |
| RGB | 0.452, 0.432, 0.430 | 0.192, 0.188, 0.208 |
| `egomotion_4dof`, eye camera (dx, dy, dθ, dpitch) | 0.0002, −0.082, −0.0000, 0.0000 | 0.031, 0.035, **0.147**, **0.116** |
| `egomotion_head_4dof` = `egomotion_body` + dpitch 0 (= goalwalks' egomotion) | 0.0000, −0.086, −0.0000, 0 | 0.011, 0.037, 0.121, 0 |

The eye's rotation per frame:

- dθ std is 0.147, against 0.121 for goalwalks itself, 0.128 for jit7 and 0.188 for gaze-objects.
- dpitch std is 0.116, against 0.036 for jit7 and 0.096 for gaze-objects. Pitch moves a lot because saccades
  alternate between the floor path and points at 1 m height.

## Quality (honest assessment)

- **Image quality.** Verify compared 256 random 61-frame windows per store against the rendered frames. The MP4s
  average 42.1–42.2 dB PSNR, and no window is below 38.3 dB. Every record's arrays equal the render, and positions
  and head_headings equal procthor-goalwalks-objects exactly. 0 frames exceed the eye limits.
- **Big saccades come from the walks.** Goalwalks headings turn fast and often, so 60 % of saccades are turn,
  recentre or limit saccades (median 25°). Only the timed saccades follow the 7° amplitude window.
- **A rule-based eye, not a model of human gaze.** Targets are only objects near the walking direction and points on
  the path, and the eye never tracks moving things. Fixation durations are shorter than typical human ones (mean
  276 ms).
- **Goalwalks' own motion**: the head is locked to a walking direction that turns at up to 8.6° per frame (see
  [its card](procthor-goalwalks.md)).

## Usage

```python
from visionlab.datasets import load, get_config
ds = load("procthor-goalwalks-gaze-coord7", split="train")
stats = get_config("procthor-goalwalks-gaze-coord7").metadata["stats"]
```

Windows and decoding as procthor-walks. On FASRC the stores and the fixation table are in
`/n/lab_storage/alvarez_lab/Lab/datasets/slipstream` and `/n/netscratch/alvarez_lab/Lab/datasets/slipstream`;
elsewhere `load()` downloads from the lab's private S3 bucket.

## Methods (paste into your paper, then edit)

> We used egocentric walks through furnished ProcTHOR-10k houses (Deitke et al., 2022), rendered in AI2-THOR 5.0.0
> (Kolve et al., 2017) at 160×120 pixels (90° horizontal field of view), 1,000 frames per walk, following the
> procthor-goalwalks routes (0.115 m per frame, taken as 88.5 ms of walking at 1.3 m/s). The camera was a simulated
> eye that led the body. After each fixation (Gamma, shape 4, mean 300 ms) it saccaded to an object within a 2–10°
> amplitude window (lognormal, median 7°) and within 25° of the travel direction or the path ahead, or else to a
> point on the path 0.8–3 m ahead. It also saccaded to the path ahead whenever the path turned more than 30° from the
> current target, the eye rotated more than 30° in the head, or the target left the eye's range (±40° yaw, −20° to
> +50° pitch). Saccades were minimum-jerk, lasting 21 + 2.2·A ms. 19,974 training walks came from ProcTHOR's
> training houses, and 1,998 validation and 1,996 test walks from held-out houses. Frames were stored as h264 video
> (4:4:4 chroma, CRF 10).

Cite Deitke et al. (2022) and Kolve et al. (2017), and credit R. Tawiah-Quashie for the camera and renderer setup.

## Build details

- Render: `datasets/prep/procthor_routes/gaze.py render --policies coord_a7` on the goalwalks plans, on 4 Kempner
  A100s with 5 renderers per GPU, each retried up to 3 times after AI2-THOR crashes. It took about 27 h.
- Build: `goalwalks2_gaze_build.py --variant goalwalks-coord7`, running `index`, `encode`, `verify` and `publish`.
- Code: 5d4b966 (gaze), 4a63b61 (build). Built 2026-12-09/10 with visionlab-datasets 0.34.0.

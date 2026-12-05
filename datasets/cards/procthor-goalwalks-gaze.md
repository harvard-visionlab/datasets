# ProcTHOR goalwalks gaze (`procthor-goalwalks-gaze-objects`)

23,968 first-person **walks through simulated houses, seen through a moving eye**. The walks are exactly those of
[procthor-goalwalks-objects](procthor-goalwalks.md): same houses, seeds, routes, splits and store layout. The
camera is an eye that fixates objects and jumps between them with saccades, while the walker carries it along the
route. Each walk is 1,000 frames of 160×120 video from that eye, with the eye's and the walker's poses stored for
every frame.

This is the goalwalks twin of [procthor-goalwalks2-gaze-objects](procthor-goalwalks2-gaze.md): the same gaze model,
policy, limits, record fields and fixation table. **Read that card first**; this one lists what differs.

Houses from ProcTHOR-10k (Deitke et al., 2022), rendered in AI2-THOR 5.0.0 (Kolve et al., 2017) with the
procthor-walks camera and renderer settings of Rupert Tawiah-Quashie (Harvard Vision Lab). Requested by the
tjepa-redux project (Harvard Vision Lab). Built in the lab, 2026-12.

## What differs from goalwalks2-gaze

- **No separate head.** goalwalks' camera always faces the planned body heading, so here the head is the body:
  `head_headings` = `body_headings` = procthor-goalwalks-objects' `headings`, and `head_pitches` = `head_rolls` = 0.
  The eye-in-head limits (yaw ±40°, pitch −20° to +50°) are therefore relative to the walking direction, and the
  eye view has no roll.
- **Time base.** goalwalks has no time axis. The gaze model takes one frame as 88.5 ms of walking (0.115 m at
  1.3 m/s; `metadata["frame_ms"]`, `capture_hz` 11.3). Fixation and saccade durations are in that time. The
  container and `fps` stay at the nominal 30.
- **More limit-forced saccades.** The goalwalks walker turns up to 0.15 rad (8.6°) per frame, and the head turns
  with it, so targets leave the limits quickly. 46 % of saccades are forced by the limits (19 % in goalwalks2-gaze)
  and saccades are larger.
- **Unlike goalwalks2,** `body_headings` is not the path tangent: it is goalwalks' walking heading (turn rate limited to
  0.15 rad per frame), which is also the camera heading of procthor-goalwalks-objects.

## What it looks like

| | median | 10–90 % |
| --- | ---: | --- |
| fixations per walk | 224 | 194–244 |
| mean fixation duration per walk (walk time / fixations) | 395 ms | 363–456 ms |
| saccade amplitude (all saccades) | 33.4° | 11.0–46.7° |
| amplitude, timed / limit-forced saccades | 23.7° / 42.4° | |
| nearest eligible target at each saccade | 22.3° | 6.6–42.5° |
| saccade frames per walk | 231 of 1,000 | 201–251 |

5,284,374 fixations: 78 % on objects, 22 % `ahead` (no eligible object in range; the eye looks 5 m ahead along the
walking direction). Of object fixations, doors (14.4 %), paintings (13.2 %) and windows (8.3 %) take 36 %, then
dressers, dining tables, beds, chairs and TVs. No frame exceeds the limits.

## Stores and splits

| store | walks | size |
| --- | ---: | ---: |
| `procthor-goalwalks-gaze-objects-h264-160x120-train` | 19,974 | 53 GB |
| `…-val` | 1,998 | 5.2 GB |
| `…-test` | 1,996 | 5.2 GB |

Split tables `v1` (default) and `rtq-r160`, and the 32 dropped walks, are procthor-goalwalks-objects' (see
[its card](procthor-goalwalks.md)). A walk has the same `clip_id` as the goalwalks walk with the same house and seed,
and follows the same path. Pair by `clip_id`.

## Fields

As procthor-goalwalks2-gaze-objects: `video` (the eye), `positions`, `headings` and `pitches` (the eye camera),
`head_headings`, `head_pitches`, `head_rolls`, `body_headings`, `eye_in_head` (radians; **yaw + = LEFT**, pitch + =
down), `saccade`, `fixation_idx`, `fps`, `num_frames`, `duration_s`. `ds.clips` has goalwalks' columns plus the gaze
columns listed in the goalwalks2-gaze card. The fixation table (`index/fixations.parquet`, 66 MB, private) is at
`get_config("procthor-goalwalks-gaze-objects").metadata["files"]["fixations"]`, with the same columns.

**Ego-motion and normalisation** (procthor-walks convention; over all 20.0 M train frame pairs,
`metadata["stats"]`):

| | mean | std |
| --- | --- | --- |
| RGB | 0.449, 0.433, 0.433 | 0.190, 0.186, 0.205 |
| `egomotion_4dof`, eye camera (dx, dy, dθ, dpitch) | 0.0000, −0.078, −0.0001, 0.0002 | 0.038, 0.036, **0.188**, **0.096** |
| `egomotion_head_4dof` = `egomotion_body` + dpitch 0 (= goalwalks' egomotion) | 0.0000, −0.086, −0.0000, 0 | 0.011, 0.037, 0.121, 0 |

## Quality (honest assessment)

- **Image quality.** Against the rendered frames the MP4s average 42.2–42.4 dB PSNR, with no window below 37.6 dB
  (verify: 256 random 61-frame windows per store). Every record's arrays equal the render; positions and
  head_headings equal procthor-goalwalks-objects exactly.
- **Everything in the goalwalks2-gaze card's assessment applies**: a simple eye (perfect stabilisation, no
  pursuit, blinks or vergence), large saccades in sparse rooms, many fixations on doors, paintings and windows.
- **Goalwalks' own motion**: a head locked to the walking direction (see [its card](procthor-goalwalks.md)), so
  here the eye does all of the looking around.

## Usage

```python
from visionlab.datasets import load, get_config
ds = load("procthor-goalwalks-gaze-objects", split="train")
stats = get_config("procthor-goalwalks-gaze-objects").metadata["stats"]
```

Windows and decoding as procthor-walks. On FASRC the stores and the fixation table are in
`/n/lab_storage/alvarez_lab/Lab/datasets/slipstream` and `/n/netscratch/alvarez_lab/Lab/datasets/slipstream`;
elsewhere `load()` downloads from the lab's private S3 bucket.

## Methods (paste into your paper, then edit)

> We used egocentric walks through furnished ProcTHOR-10k houses (Deitke et al., 2022), rendered in AI2-THOR 5.0.0
> (Kolve et al., 2017) at 160×120 pixels (90° horizontal field of view), 1,000 frames per walk, following the
> procthor-goalwalks routes (0.115 m per frame, taken as 88.5 ms of walking at 1.3 m/s). The camera was a simulated
> eye: it fixated 3-D points on visible objects, sampled from object interiors with weight √(visible area)·exp(−A/12°)
> for saccade amplitude A ≥ 2°, with inhibition of return over the last three targets, held each fixation for a
> Gamma-distributed duration (shape 4, mean 300 ms) with perfect stabilisation, and moved between fixations by
> minimum-jerk saccades lasting 21 + 2.2·A ms. Eye rotation relative to the walking direction was limited to ±40°
> yaw and −20° to +50° pitch; a fixation whose target left this range ended in an immediate saccade. Saccade
> amplitudes had a median of 33°. 19,974 training walks came from ProcTHOR's training houses and 1,998 validation
> and 1,996 test walks from held-out houses. Frames were stored as h264 video (4:4:4 chroma, CRF 10; mean PSNR
> 42.2 dB relative to the rendered frames).

Cite Deitke et al. (2022) and Kolve et al. (2017), and credit R. Tawiah-Quashie for the camera and renderer setup.

## Build details

`datasets/prep/procthor_routes/gaze.py render` (Kempner A100s, 3 renderers per GPU, each retried up to 3 times
after AI2-THOR crashes) on the goalwalks plans; `goalwalks2_gaze_build.py --variant goalwalks` `index`, `encode`,
`verify`, `publish`. Render: 4 A100s for about 31 h. Code 5d0bbe0 (gaze), 7031669 (build). Built 2026-12-04/05 with
visionlab-datasets 0.31.0.

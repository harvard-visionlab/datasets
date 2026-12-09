# ProcTHOR goalwalks gaze, jitter 7° (`procthor-goalwalks-gaze-jit7`)

23,968 first-person **walks through simulated houses, seen through an eye that looks where the walker is heading and
makes small random saccades** (about 7°) away from that direction and back. The walks are exactly those of
[procthor-goalwalks-objects](procthor-goalwalks.md): same houses, seeds, routes, splits and store layout. Each walk
is 1,000 frames of 160×120 video from the eye, with the eye's and the walker's poses stored for every frame.

It is a sibling of [procthor-goalwalks-gaze-objects](procthor-goalwalks-gaze.md): the same walks, record fields,
time base, eye limits and fixation table, with a different gaze policy. **Read that card (and the
goalwalks2-gaze card it points to) first**; this one lists what differs. Use it with procthor-goalwalks-objects
(no eye) and procthor-goalwalks-gaze-objects (large object-directed saccades) for a saccade-size comparison on the
same walks; pair records by `clip_id`.

Houses from ProcTHOR-10k (Deitke et al., 2022), rendered in AI2-THOR 5.0.0 (Kolve et al., 2017) with the
procthor-walks camera and renderer settings of Rupert Tawiah-Quashie (Harvard Vision Lab). Requested by the
tjepa-redux project (Harvard Vision Lab). Built in the lab, 2026-12.

## The gaze policy (`jit_a7`)

The eye has no targets. It rests at the centre, i.e. on the walking direction (goalwalks has no separate head: the
head is the body), for a Gamma-distributed time (shape 4, mean 600 ms, at least 2 frames). It then jumps out by an
amplitude A drawn from a lognormal with median 7° (σ 0.25 in log units), clipped to 2–10°, in a random direction
(about horizontal 50 %, about vertical 35 %, any direction 15 %). It holds there (mean 300 ms, at least 2 frames) and jumps back
to the centre. Saccades are minimum-jerk and last 21 + 2.2·A ms, as in the other gaze sets. While held, the eye
moves with the head, so the view stays locked to the walking direction plus the offset.

This is the "small saccades, no target selection" arm of the comparison. The coordinated policy at the same size,
`coord_a7` (gaze led by the walking path and nearby objects), is released separately as
`procthor-goalwalks-gaze-coord7`.

## What it looks like

| | median | 10–90 % |
| --- | ---: | --- |
| fixations per walk (centre and out holds) | 181 | 173–190 |
| mean fixation duration per walk | 489 ms | 466–511 ms |
| saccade amplitude | 7.0° | 5.1–9.6° (max 10.0°) |
| saccade frames per walk | 180 of 1,000 | 172–189 |
| largest eye-in-head yaw per walk | 10.0° | 9.6–10.0° |

4,346,194 fixations: 50 % at the centre, 50 % out. No saccade is larger than 10°, and no frame comes near the eye
limits. In a 300-walk sample, a wall or the ceiling was at the centre of view on 73 % of fixation frames, simply
because the walking direction indoors mostly faces a wall. The longest such stretch in a walk had a median of 1.2 s
(90th percentile 1.6 s).

## Stores and splits

| store | walks | size |
| --- | ---: | ---: |
| `procthor-goalwalks-gaze-jit7-h264-160x120-train` | 19,974 | 51 GB |
| `…-val` | 1,998 | 5.0 GB |
| `…-test` | 1,996 | 5.0 GB |

Split tables `v1` (default) and `rtq-r160` are procthor-goalwalks-objects'. A walk has the same `clip_id` as the
goalwalks walk with the same house and seed, and follows the same path.

## Fields

As procthor-goalwalks-gaze-objects: `video` (the eye), `positions`, `headings` and `pitches` (the eye camera),
`head_headings` = `body_headings` (goalwalks' headings), `head_pitches` = `head_rolls` = 0, `eye_in_head` (radians;
**yaw + = LEFT**, pitch + = down), `saccade`, `fixation_idx`, `fps`, `num_frames`, `duration_s`. In the fixation table
(`metadata["files"]["fixations"]`, 29 MB, private) `kind` is `centre` or `out`, `cause` is `timer` (or `start` for the first
fixation), `target_id` repeats the kind, and the target columns hold the fixated direction 5 m away; there are no
object targets.

**Ego-motion and normalisation** (procthor-walks convention; over all 20.0 M train frame pairs,
`metadata["stats"]`):

| | mean | std |
| --- | --- | --- |
| RGB | 0.446, 0.433, 0.434 | 0.188, 0.184, 0.202 |
| `egomotion_4dof`, eye camera (dx, dy, dθ, dpitch) | 0.0000, −0.086, −0.0000, −0.0000 | 0.012, 0.037, **0.128**, **0.036** |
| `egomotion_head_4dof` = `egomotion_body` + dpitch 0 (= goalwalks' egomotion) | 0.0000, −0.086, −0.0000, 0 | 0.011, 0.037, 0.121, 0 |

The eye adds little rotation to goalwalks' own: dθ std 0.128 against 0.121 (gaze-objects: 0.188).

## Quality (honest assessment)

- **Image quality.** Against the rendered frames the MP4s average 42.5–42.7 dB PSNR, with no window below 37.6 dB
  (verify: 256 random 61-frame windows per store). Every record's arrays equal the render; positions and
  head_headings equal procthor-goalwalks-objects exactly. 0 frames exceed the eye limits.
- **Not a model of natural gaze.** The direction and timing of the jumps are random: the eye never looks at
  anything in particular, never anticipates turns, and the view is the walking direction most of the time.
- **Goalwalks' own motion**: a head locked to a walking direction that turns at up to 8.6° per frame (see
  [its card](procthor-goalwalks.md)), so the camera rotation is mostly the body's.

## Usage

```python
from visionlab.datasets import load, get_config
ds = load("procthor-goalwalks-gaze-jit7", split="train")
stats = get_config("procthor-goalwalks-gaze-jit7").metadata["stats"]
```

Windows and decoding as procthor-walks. On FASRC the stores and the fixation table are in
`/n/lab_storage/alvarez_lab/Lab/datasets/slipstream` and `/n/netscratch/alvarez_lab/Lab/datasets/slipstream`;
elsewhere `load()` downloads from the lab's private S3 bucket.

## Methods (paste into your paper, then edit)

> We used egocentric walks through furnished ProcTHOR-10k houses (Deitke et al., 2022), rendered in AI2-THOR 5.0.0
> (Kolve et al., 2017) at 160×120 pixels (90° horizontal field of view), 1,000 frames per walk, following the
> procthor-goalwalks routes (0.115 m per frame, taken as 88.5 ms of walking at 1.3 m/s). The camera was a simulated
> eye that alternated between the walking direction (hold: Gamma, shape 4, mean 600 ms) and a random offset from it
> (hold: mean 300 ms), with amplitudes drawn from a lognormal distribution with median 7° clipped to 2–10°, moving by
> minimum-jerk saccades lasting 21 + 2.2·A ms. 19,974 training walks came from ProcTHOR's training houses and 1,998
> validation and 1,996 test walks from held-out houses. Frames were stored as h264 video (4:4:4 chroma, CRF 10).

Cite Deitke et al. (2022) and Kolve et al. (2017), and credit R. Tawiah-Quashie for the camera and renderer setup.

## Build details

`datasets/prep/procthor_routes/gaze.py render --policies jit_a7` (Kempner A100s, 5 renderers per GPU, each retried up
to 3 times after AI2-THOR crashes) on the goalwalks plans; `goalwalks2_gaze_build.py --variant goalwalks-jit7`
`index`, `encode`, `verify`, `publish`. Render: 4 A100s for about 26 h. Code 5d4b966 (gaze), 4a63b61 (build). Built
2026-12-08/09 with visionlab-datasets 0.33.0.

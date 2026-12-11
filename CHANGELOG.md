# Changelog

All notable changes to this project are documented here.

## [0.34.0] - 2026-12-10

### Added
- procthor-goalwalks-gaze-coord7: the 23,968 procthor-goalwalks-objects walks seen through an eye with the
  coordinated policy `coord_a7`, in which gaze leads the body. Timed fixations (mean 300 ms) go to objects in a 7°
  amplitude window within 25° of the travel direction or the path ahead, or else to the path ahead. Turn, recentre
  and limit saccades go to path points 0.8–3 m ahead. Record schema, time base, limits and fixation table as
  procthor-goalwalks-gaze-objects, pairing walk for walk by `clip_id`; head and body stats are identical.
  - Saccades: median 18.1° overall, 7.2° for timed saccades, 25.1° for turn-related ones (60 % of all saccades);
    321 fixations per walk, mean 276 ms; 0 frames over the limits.
  - The eye leads the head: eye-in-head yaw against later head yaw velocity peaks at r 0.74, +354 ms.
  - Every store verified (arrays equal the render; positions and head headings equal goalwalks; PSNR 42.1 dB
    mean).
  - Card `cards/procthor-goalwalks-gaze-coord7.md`; prep `gaze.py render --policies coord_a7`,
    `goalwalks2_gaze_build.py --variant goalwalks-coord7`. Private S3, lab_storage master, shared netscratch.

## [0.33.0] - 2026-12-09

### Added
- procthor-goalwalks-gaze-jit7: the 23,968 procthor-goalwalks-objects walks seen through an eye with the jitter
  policy `jit_a7`: no targets; the eye rests on the walking direction (mean 600 ms) and jumps out by a lognormal
  amplitude (median 7°, 2–10°) and back (mean 300 ms out), minimum-jerk saccades. Record schema, time base, limits
  and fixation table as procthor-goalwalks-gaze-objects, pairing walk for walk by `clip_id`; head and body stats
  identical. Saccade median 7.0° (max 10°), 181 fixations per walk, eye-in-head yaw ≤ 10°, 0 frames over the
  limits. Every store verified (arrays equal the render; positions and head headings equal goalwalks; PSNR 42.5 dB
  mean). Card `cards/procthor-goalwalks-gaze-jit7.md`; prep `gaze.py render --policies jit_a7`,
  `goalwalks2_gaze_build.py --variant goalwalks-jit7` (the `goalwalks-coord7` variant is in place for the coordinated
  7° set). Private S3, lab_storage master, shared netscratch.
- `gaze.py`: amplitude-window, coordinated (`coord_a{3,7,12}`) and jitter (`jit_a{3,7,12}`) policies; per-frame
  `centre_id`, `head_yaw_deg` in renders.

## [0.32.0] - 2026-12-07

### Added
- procthor-goalwalks2-gaze-nav: the 23,789 procthor-goalwalks2-objects walks seen through an eye with a navigation
  gaze policy (`nav_rf`): targets drawn from path 1.5–3 m ahead, travel direction, next doorway, obstacle near the
  path, wall–floor junction, objects without wall art (25/25/15/15/10/10 %); distance retry along the path; floor
  targets released within 1.5 m. Eye mechanics, limits, record schema and fixation table as
  procthor-goalwalks2-gaze-objects, pairing walk for walk by `clip_id`. New per-frame fields `seg_share` float16
  [1000, 5] (`metadata["seg_classes"]`) and `target_kind` int8 (`metadata["target_kinds"]`); per-walk
  `seg_*_mean` columns. Floor 30.5 % of the frame (gaze-objects 18.5 %), no wall-art fixations, camera pitch median
  22° (p99 46°), saccade median 21.5°, 0 frames over the limits. Every store verified (arrays equal the render; head
  poses equal goalwalks2; PSNR 42.0 dB mean). Card `cards/procthor-goalwalks2-gaze-nav.md`; prep `gaze.py` (render2,
  nav_rf), `goalwalks2_gaze_build.py --variant goalwalks2-nav`. Private S3, lab_storage master, shared netscratch.

## [0.31.0] - 2026-12-05

### Added
- procthor-goalwalks-gaze-objects: the 23,968 procthor-goalwalks-objects walks (same houses, seeds, splits, body
  path, store layout) seen through the procthor-goalwalks2-gaze eye (policy `objects_in`, same limits, same record
  schema and fixation table). goalwalks has no separate head: `head_headings` = `body_headings` = goalwalks'
  headings, `head_pitches` = `head_rolls` = 0; one frame = 88.5 ms (`metadata["frame_ms"]`, `capture_hz` 11.3).
  Saccade amplitude median 33°, 46 % limit-forced; 0 frames over the limits. Every store verified (arrays equal the
  render; positions and head headings equal goalwalks; PSNR 42.2 dB mean). Card `cards/procthor-goalwalks-gaze.md`;
  prep `goalwalks2_gaze_build.py --variant goalwalks`. Private S3, lab_storage master, shared netscratch.

### Changed
- procthor-goalwalks2-gaze card: targets include doors, windows and wall art; doors, paintings and windows take 34 %
  of object fixations; fixated points are a median 3.2 m away.

## [0.30.0] - 2026-12-04

### Added
- procthor-goalwalks2-gaze-objects: the 23,789 procthor-goalwalks2-objects walks (same houses, seeds, splits, head
  and body poses, store layout) seen through a simulated eye (policy `objects_in`): fixations on visible objects
  (Gamma durations, mean 300 ms; weight √area·exp(−A/12°), A ≥ 2°; inhibition of return over 3), minimum-jerk
  saccades, eye-in-head limits yaw ±40° / pitch −20..+50° enforced on every frame (0 frames over). Video and
  `headings`/`pitches` = the eye camera; extra fields `head_headings`, `head_pitches`, `head_rolls`, `body_headings`
  (travel direction), `eye_in_head` (rad, yaw + = LEFT, pitch + = down), `saccade`, `fixation_idx`. Fixation table
  (3.48 M rows) at `metadata["files"]["fixations"]`. Stats: `egomotion`/`egomotion_4dof` (eye camera),
  `egomotion_head_4dof` (= goalwalks2's), `egomotion_body`. Saccade amplitude median 24°, 19 % limit-forced. Every
  store verified (arrays equal the render; head poses equal goalwalks2; PSNR 42.3 dB mean). Card
  `cards/procthor-goalwalks2-gaze.md`; prep `prep/procthor_routes/gaze.py` (render2), `goalwalks2_gaze_build.py`.
  Private S3, lab_storage master, shared netscratch.

## [0.29.0] - 2026-12-01

### Added
- exploring-objects: the 72 object images of Konkle & Alvarez's object-exploration fMRI study, the original 500x500
  JPEG bytes (no resize / re-encode), one `test` split, no labels. Fields image, index, filename, name; sorted by
  filename (= the fMRI file's `conditions` order). `fmt` "original" and "jpeg" name the same store. The study's fMRI
  sector betas (.mat) are a private file listed in `metadata["files"]["fmri_sectors"]` (url, bytes, sha256). Card
  `cards/exploring-objects.md`; prep `prep/exploring_objects.py`.

## [0.28.0] - 2026-12-01

### Added
- procthor-goalwalks2-objects: 23,789 head-camera walks through the procthor-walks houses (furnished only), simulated
  at 15 Hz to move like SpatialVID's walking videos. Steady pace (median 1.07 m/s), smooth turns, goals 3–25 m with
  inhibition of return and off-path waypoints, a head that looks around the travel direction (yaw SD 15°), slight
  pitch and roll. procthor-goalwalks layout (same houses, seeds, store layout `-h264-160x120-{train,val,test}`, encoding,
  windows, split tables v1 / rtq-r160) plus a per-record `pitches` field (float32[1000], rad, + = down). 211
  unplannable walks absent (`splits/dropped.json`). Metadata: `capture_hz` 15 (container and `fps` stay at the nominal
  30), `stats.egomotion` (3-DoF, procthor-walks convention) and `stats.egomotion_4dof` (+ dpitch). Records add
  coverage, retrace, speed_med_mps, goals, door_crossings, pitch range. Every store verified (poses and pitches
  exact, PSNR 42.7 dB mean). Card `cards/procthor-goalwalks2.md`; prep `prep/procthor_routes/goalwalks2.py`,
  `goalwalks2_build.py`. Private S3, lab_storage master, shared netscratch.

## [0.27.0] - 2026-11-29

### Added
- procthor-goalwalks-objects / -empty: drop-in replacement for procthor-walks with goal-directed motion (the
  procthor-routes goal_directed generator run to 1,000 frames: goals 2-5 m geodesic, 0.115 m/frame, <= 0.15 rad/frame,
  replanning, 1 m goals in tiny houses). Same houses, seeds, camera, store layout (`-h264-160x120-{train,val,test}`),
  record fields, encoding and split tables (v1, rtq-r160), minus 32 unplannable walks in 17 houses (23,968 walks per
  dataset; `splits/dropped.json`). Extra record columns: walkable_m2, goal_min_m, goals, legs, replans, uturns, fixes,
  path_m, door_crossings. Own RGB / ego-motion stats (ego is forward-dominated: dy_ego mean -0.086, std 0.037). Every
  store verified (poses exact, PSNR 42.6 / 44.3 dB), cells paired. Card `cards/procthor-goalwalks.md`; prep
  `prep/procthor_routes/goalwalks.py`, `goalwalks_build.py`. Private S3, lab_storage master, shared netscratch.

## [0.26.1] - 2026-11-28

### Added
- procthor-routes-objects / -empty records: `door_crossings` (room changes over the clip, from the house floor
  polygons; doors and open archways), `door_crossings_rollout` (frame >= 20), `rooms_visited`. Data unchanged; only
  records.parquet / store_manifest.json were republished. Existing local caches keep the old table until
  `visionlab-datasets sync <name> val --deep` (a plain sync checks the manifest only). Prep: `build.py records`.

## [0.26.0] - 2026-11-28

### Added
- procthor-routes-objects / -empty: scripted camera routes through the 200 ProcTHOR val houses of procthor-walks'
  val_unseen, furnished and empty on identical paths, rendered with the procthor-walks camera (AI2-THOR 5.0.0,
  160x120, Kempner A100). `load(name, split="val", subset="<route>_<T>")`, 14 subsets: goal_directed, full_turn,
  out_and_back, loop, brownian, brownian_inertia80, brownian_inertia95 x T = 61 / 121 (20 warm-up + rollout + 1
  target); 13,602 clips per dataset. One lossless store per dataset (`-lossless-160x120-val`, 18.0 / 15.6 GB):
  H.264 RGB lossless frames (T + 4 per clip, so `eval_windows(T, rate_hz=30)` gives one window from frame 0),
  float64 positions/headings NaN-padded to 125, route/event columns in records. Every clip verified (all frames,
  eval window, poses byte-identical; cross-cell pairing identical). Normalisation = procthor-walks stats. Card
  `cards/procthor-routes.md`; prep `prep/procthor_routes/` (planner, renderer port, render-equivalence check, build,
  publish). Private S3, lab_storage master, shared netscratch.

### Changed
- Dev pin slipstream v0.18.1 (frees pinned memory at exit); range unchanged (`>=0.9,<0.19`).

## [0.25.1] - 2026-11-24

### Changed
- slipstream range widened to `>=0.9,<0.19`, dev pin v0.18.0. 0.18.0: pinned async CPU-to-GPU copies (automatic for
  `DecodeVideoWindow` with CPU decode and a cuda `output_device`, and for image decoders + `ToTorchImage` on cuda;
  output byte-identical; video CUDA frames are now a fresh tensor each batch), opt-in `SlipstreamLoader(clone=True)`.
  No API removals or changed defaults; no cache-format or cli-helper changes.

## [0.25.0] - 2026-11-19

### Added
- procthor-walks-objects / -empty: lossless stores of the rtq-r160 `val_unseen` walks (400 each; the tjepa-dev V3
  benchmark): `load(name, split="val_unseen", split_version="rtq-r160", fmt="lossless")`. Frames byte-identical to
  Rupert's H5 (H.264 RGB lossless, libx264rgb qp 0, GOP 60; 5.8 / 5.0 GB), positions and headings float64 exactly
  as stored, clip_ids as in the h264 stores (+ `h264_record_idx`). Verified for every walk: all frames, all 6,400
  benchmark windows through `DecodeVideoWindow`, positions and headings bit-identical; recorded in each store's
  `store_manifest.json` (`verify`, with per-file source sha256). Built by `prep/procthor_walks/lossless.py`. On S3
  (private), the lab_storage master and shared netscratch.

### Changed
- `load()` (video) raises when the chosen store holds only part of the requested split, instead of silently
  returning the clips it has.

## [0.24.2] - 2026-11-17

### Added
- SpatialVID-HQ `metadata["methods"]` (`{"text", "refs"}`) for model-rearing's `mr methods`: source, licence, split
  v3, person_carried_v0 / person_walking_v0 definitions, MegaSaM poses, re-encoding; refs SpatialVID (arXiv) and MegaSaM.

## [0.24.1] - 2026-11-17

### Changed
- `eval_windows`: `t0` is now the mid-point of a stored frame (was the frame's start). float32 rounding of a start
  time just below the frame's pts could make the decoder ("frame shown at t") pick the previous frame. Checked on
  machina: every val/test window's first decoded frame is the intended one. The v0 windows changed (released a day
  earlier, unused); person_walking_v0 at T=61, 15 Hz: val 10,820, test 8,480 windows.

## [0.24.0] - 2026-11-17

### Added
- `VideoDataset.eval_windows(T, rate_hz=None, version="v0")`: fixed evaluation windows, one `(record, t0)` per clip
  long enough for the window (same shape as `window_sampler(...).sample()`). `t0` is a hash of the clip id snapped
  to a stored frame, so a clip keeps its window across subsets, `where=` filters, split versions and runs. SpatialVID-HQ
  person_walking_v0 at T=61, 15 Hz: val 10,839, test 8,495 windows; all val/test windows of person_carried_v0 and
  every clip's latest possible start decoded on machina (~220 windows/s, 48 workers).
- `window_sampler(T=..., rate_hz=None)`: give the window in frames.

### Fixed
- `window_sampler` window length: slipstream's `DecodeVideoWindow` window is `T / rate_hz`; callers passing
  `window_s=(T - 1) / rate_hz` (as `prep/spatialvid_hq/ego_stats.py` did) could draw `t0` the decoder refuses on 24,
  25 and 30 fps clips. `window_sampler(T=)` computes it; tests now check sampler and eval windows against
  slipstream's own fit rule. The v0.23.0 ego stats are unaffected (they decode nothing; the window bound changes
  by one frame).

### Docs
- SpatialVID-HQ card: evaluation windows (use `drop_last=False`), `window_sampler(T=)`, stored frame rates per clip.

## [0.23.0] - 2026-11-16

### Added
- SpatialVID-HQ subset `person_walking_v0`: `person_carried_v0` minus clips where the camera mostly stands still
  (`moving_frac < 0.5`, 33,193 clips) or spins in place (`spin_frac >= 0.1`, 2,825); 177,085 clips. It carries the
  per-clip motion index columns (`moving_frac`, `spin_frac`, `step_p50`, `fwd_frac`, `turn_dps`, ...) for `where=`.
  Built by `prep/spatialvid_hq/motion_subset.py` from `index/pose_speed_v0.parquet` (`prep/spatialvid_hq/pose_speed.py`).
- Ego-motion normalisation stats for SpatialVID-HQ: `metadata["stats"]["egomotion_subsets"][<subset>]` (and
  `["egomotion"]` for the default subset), mean/std of the 6 `ego_motion_at` components at 15 Hz on train windows,
  raw pose units (no per-clip rescale). `VideoDataset.ego_stats` gives the entry for the loaded subset (None at other
  rates). Tool: `prep/spatialvid_hq/ego_stats.py`.
- Dataset card: pose scale findings (not metric, ~8 m per unit, clip speeds rank correctly).

## [0.22.1] - 2026-11-10

### Changed
- slipstream range widened to `>=0.9,<0.18`, dev pin v0.17.0. 0.17.0: `DecodeVideoWindow(transforms=...)` now needs
  `aug_mode="clip"` (one draw per window, the old behaviour) or `"frame"` (per-frame draws); datasets never passes
  `transforms`, so nothing changes here. Also cyclic DDP padding for splits smaller than half the GPU count (same
  output for real dataset sizes). No cache-format or cli-helper changes.

## [0.22.0] - 2026-11-10

### Added
- `visionlab-datasets sync` handles video datasets: it syncs the store(s) `load()` would use for the given splits,
  picked like `load()` (fmt optional; `--res`, `--fps`, `--rate-hz`, `--split-version`). Splits sharing a store
  (procthor `rtq-r160` train/val) sync it once; `all` = every part of the selected store, no split table needed.
  `--source` (lab_storage master), `--dry-run`, `--deep`, `--force` as for image caches.

### Changed
- `check`'s refill hint for video datasets is now a `visionlab-datasets sync ... --source <master>` command (was a
  `python -c "load(...)"` one-liner).

## [0.21.1] - 2026-11-10

### Added
- `visionlab-datasets check <dataset> [splits] [fmt]` (video: `--res`, `--fps`, `--rate-hz`, `--split-version`), and
  `visionlab.datasets.check.check(...)`: pre-flight for launch scripts. Checks the caches `load()` would use without
  network or downloads: complete (as `load()` checks: manifest sizes plus the master's file list), age of the oldest
  file, days until the scratch purge (`runtime_platform.purge_days_for`: 90 on netscratch, purged by last write).
  Exit 0 ready, 1 something missing (prints the refill command for a CPU-only job), 2 a cache reaches the purge age
  within `--min-days-left`. `--json` for scripts.
- `video_dataset.store_remotes(...)`: the stores `load()` would pick, without loading; the split table is read only
  for stores partitioned by folder.

### Fixed
- Dataset names with dashes (`procthor-walks-objects`, `spatialvid-hq`) were rejected by the CLI name lookup.

## [0.21.0] - 2026-11-10

### Changed
- `load()` (image and video datasets) checks the local cache on every call: every file the manifest lists, present at
  its size (`sync.cache_intact`; milliseconds). Before, it only checked that `manifest.json` existed, so a cache with
  purged data files loaded and then crashed on the first read (`FileNotFoundError`).
- Missing or partly purged caches are refilled (only what's missing) from the machine's **master copy** first, then
  S3: `ensure_cache(remote, target, master=...)`. Master = `VISIONLAB_DATASETS_MASTER` (empty = none), else
  `/n/lab_storage/alvarez_lab/Lab/datasets/slipstream` on the FAS cluster (`runtime_platform.get_master_dir`). With a
  master, an intact-looking cache is also compared against the master's file list (catches unlisted
  `<field>_index.npy`). A damaged master falls back to S3.
- S3 refills print the file count, size and estimated egress cost (`sync.S3_EGRESS_USD_PER_GB`).
- Video datasets: a partly purged store in the cache dir is repaired rather than bypassed; split/subset parquets are
  also read from the master tree before S3.

## [0.20.5] - 2026-11-05

### Changed
- slipstream range widened to `>=0.9,<0.17`, dev pin v0.16.0 (opt-in `SlipstreamLoader(group=G)` paired
  augmentation; crop decoders repeat the per-sample draw, not the pixel box, across `window`/`group`, which changes
  nothing for same-size video frames; no cache-format or cli-helper changes).

## [0.20.4] - 2026-11-04

### Changed
- slipstream range widened to `>=0.9,<0.16`, dev pin v0.15.0 (additive: CollectParams, decoder crop-box
  `last_params()`, RGBToLab; no cache-format, seed or cli-helper changes).

## [0.20.3] - 2026-11-04

### Added
- README "On the FAS cluster: quickstart": point `SLIPSTREAM_CACHE_DIR` at the shared netscratch cache, check it with
  `path`, refill from the lab_storage master with `sync --source`; login-node rules.
- Skill `skills/visionlab-datasets/SKILL.md` (also linked as `.claude/skills/visionlab-datasets`): where caches live,
  the core commands, login-node rules. Canonical copy for lab skill collections.
- `tests/test_docs.py`: every `visionlab-datasets` command in the README, the skill, the CLI docstring and the
  parser examples must parse with the real CLI.
- `status <dataset>...`: report only the named datasets (skips the other-cache scan).

### Changed
- `path` and `sync` both take the format positionally or as `--fmt` (before: `path` only `--fmt`, `sync` only
  positional).
- The CLI accepts the `original` format (ImageNet val originals); `all` still means `jpeg,yuv420`.
- CLI start-up no longer imports torch: `ConvertToRGB`/`ResizeShortCropLong` load on first access, and platform
  detection checks Lightning Studio's env vars itself instead of importing litdata (and checks for `nvidia-smi` before
  importing torch). `path` on a cluster login node: 9-14 s -> 1.1-1.8 s.

## [0.20.2] - 2026-11-03

### Changed
- slipstream range widened to `>=0.9,<0.15`, dev pin v0.14.0 (adds opt-in `crop_mode="ffcv"`; no API changes).

## [0.20.1] - 2026-10-30

### Changed
- slipstream range widened to `>=0.9,<0.14`, dev pin v0.13.0.
- `cache_identity` re-exports `slipstream.identity.store_identity` (slipstream >= 0.13; same value), with the local
  copy kept as fallback for older slipstream.

## [0.20.0] - 2026-10-30

### Added
- `sync_store(remote_prefix, target, *, source_dir=None, deep=False, force=False, ...)` (public, exported with
  `SyncResult`): the safe lock/stage/verify/commit sync for any slipstream store, not only registry caches (used by
  visionlab.worlds rollouts). Raises `RuntimeError` on failure.

## [0.19.2] - 2026-10-30

### Changed
- slipstream range widened to `>=0.9,<0.13` and dev pin v0.12.0 (adds `SourceLoader`/`BatchSource` for live sources,
  used by visionlab.worlds; cache path unchanged). README install example updated to datasets v0.19.2.

## [0.19.1] - 2026-10-25

### Changed
- Dev pin slipstream v0.11.3 (single-item reads `ds[i]` on a prebuilt cache are serial: they no longer start numba's
  parallel pool in the parent, which broke forked torch DataLoader workers, e.g. over `fmt="original"`); range
  unchanged (`>=0.9,<0.12`). README install example updated to datasets v0.19.1.

## [0.19.0] - 2026-10-25

### Added
- ImageNet val originals, `fmt="original"`: `load("imagenet1k", split="val", fmt="original")` (50,000) and
  `load("imagenet100", split="val", fmt="original")` (5,000). The ILSVRC2012 val JPEGs as distributed: no resize or
  re-encode (899 grayscale + 1 CMYK kept as-is), so a model's own test transform reproduces published accuracy.
  Fields: image, label, index, path (`<wnid>/<file>`), val_id (ground-truth line); imagenet100 adds in100_label /
  in1000_label. 6.71 / 0.69 GB, private on S3. Build / verify / accuracy check: `prep/imagenet_original*.py`; card
  `datasets/cards/imagenet-val-original.md`.
- `load()` results carry `.identity` (`cache_identity(dir)`): `"sha256:..."` over the manifest's sample count and
  per-file sha256, for pinning evaluations to exact bytes.

## [0.18.1] - 2026-10-25

### Changed
- Dev pin slipstream v0.11.2 (distributed `SlipstreamLoader` with `drop_last=True` truncates instead of padding, so no
  duplicate samples); range unchanged (`>=0.9,<0.12`).

### Added
- `prep.hash_masters --video`: hash/compare/publish/apply for the registry's video store parts (used to verify the
  procthor-walks stores on S3, lab_storage and netscratch).

## [0.18.0] - 2026-10-08

### Added
- Datasets `procthor-walks-objects` and `procthor-walks-empty`: 24,000 paired 1,000-step Brownian walks each through
  ProcTHOR-10k houses (furnished / same houses emptied), rendered in AI2-THOR 5.0.0 at 160x120 by Rupert
  Tawiah-Quashie (Harvard Vision Lab). Stores: h264 yuv444p crf 10, GOP 60, one record per walk (video + positions +
  headings), one store per source folder (objects 46.5 / 4.5 / 4.5 GB, empty 35.8 / 3.5 / 3.5 GB). Splits `v1`
  (ProcTHOR house split) and `rtq-r160` (the student's r160 runs). Card: `datasets/cards/procthor-walks.md`; demo
  notebooks `notebooks/datasets/procthor_walks_{objects,empty}.ipynb`; reproducible build
  `datasets/prep/procthor_walks/` (index, encode, verify, publish, card_figure).
- Video configs may map a store key to `{part: S3 path}`; `load()` picks the part holding the requested split
  (`video_dataset.store_part`).
- `visionlab.datasets.demo`: `download_plan` (store, S3 size, local path, before downloading) and
  `remove_local_copy` (refuses shared lab copies).
- `procthor` dependency group and ProcTHOR loader/codec benchmarks in `benchmarks/`.

### Changed
- Dev pin slipstream v0.11.1 (thread-safe `load_batch`); range unchanged (`>=0.9,<0.12`).

## [0.17.1] - 2026-09-30

### Changed
- slipstream range widened to `>=0.9,<0.12` for slipstream 0.11.0 (progressive-resolution training; no
  manifest, cache or CLI changes). Dev pin and README examples: slipstream v0.11.0.

### Added
- `visionlab.datasets.prep.hash_masters`: coordinated `file_sha256` pass for the master caches. `hash-s3`
  streams sha256 from S3; `hash-local` hashes a local master read-only; `compare` cross-checks two sources;
  `publish-s3` backs up and replaces the S3 manifest; `apply-local` writes the published manifest into a
  local master. Manifests are serialised byte-identically to `slipstream hash`.

## [0.17.0] - 2026-09-30

### Changed
- slipstream range widened to `>=0.9,<0.11` for slipstream 0.10.0: manifests carry `file_sha256`,
  `check_integrity(deep=True)` hashes, and `slipstream hash` adds hashes to an existing cache. The loader
  gains `on_invalid_cache` and raises CacheIntegrityError instead of rebuilding or wiping a cache dir
  whose data has no manifest. Dev pin and README examples: slipstream v0.10.0.
- **Upgrade before the master caches get hashes.** datasets 0.14-0.16 compare manifests byte for byte, so
  once the S3/lab_storage manifests gain `file_sha256`, re-syncing an existing (e.g. purged) local copy with
  those versions is refused as "cache rebuilt upstream" (workaround: `--force`). 0.17.0 treats the two as the
  same cache build.
- docs/plans/imagenet1k-val-slipcache-cleanup.md: marked done (lab_storage + S3 duplicates deleted, 10.3 GB each).

### Fixed
- sync no longer treats a locally hashed copy (`slipstream hash`) as a different cache build: manifests are
  compared without `file_sha256` (hashes must agree only when both sides have them). When the source has no
  hashes, the local ones verify fetched files and `--deep` repairs, and the local manifest is kept.

## [0.16.1] - 2026-09-30

### Changed
- `sync --concurrency auto` uses 32 parts (was 16) for files >= 256 MB. FASRC -> S3 measured 31.9 MB/s at 16
  vs 46.0 MB/s at 32.
- `sync --source`: new `--chunk-mb` (default 64) to tune ranged-copy job size.

## [0.16.0] - 2026-09-30

### Changed
- **sync copies only the cache's own files**: manifest.json, the files it names (`file_sizes` and each
  field's storage files), `<field>_index.npy` (slipstream `write_index` output, auto-discovered by the
  loader but not in the manifest), and datasets' video-store sidecars (`records.parquet`,
  `store_manifest.json`). Other files in the source are skipped and reported, e.g. the duplicate
  `slipcache/` copy inside the imagenet1k val caches (7.6 GB -> 3.8 GB for jpeg-val). A manifest
  with neither `fields` nor `file_sizes` keeps everything.

### Added
- `status`: flags files in a local cache that aren't part of it (`unlisted` in `--json`; informational).
- docs/plans/imagenet1k-val-slipcache-cleanup.md: S3 audit results + proposed deletion (not run).

### Fixed
- `status --deep` reports `unavailable` whenever the manifest has no `file_sha256`, even if slipstream's
  `check_integrity(deep=True)` exists (a size-only pass must not read as a passed sha256 check).
  The hash format (`file_sha256` next to `file_sizes`) is slipstream's proposal, pending George's decision.

## [0.15.0] - 2026-09-30

### Added
- `sync --source DIR`: copy caches from a local/NFS copy (e.g. the lab_storage master on FASRC) with
  parallel ranged `pread`/`pwrite` (`--readers`, default 16) into the staging dir, under the same
  lock / verify / manifest-last rules. The source copy must pass its own integrity check; otherwise
  that cache falls back to S3.
- `status`: in a group-writable cache dir, flags caches with items lacking group write (`group_writable`
  in `--json`) and prints the owner's `chmod -R g+w` fix.

### Changed
- `sync --concurrency` defaults to `auto`: 16 parts per file for files >= 256 MB, 1 below (was 1 for all;
  one 3.8 GB object from S3 went 18 -> 54 MB/s on a Mac, and FASRC saw ~nothing -> 15 MB/s).
  Pass `--concurrency 1` when writing to NFS that collapses under parallel part writes.

### Fixed
- Group-writable bases (e.g. setgid 2775 lab dirs): the lock file, the `SYNC_INCOMPLETE.json` marker and s5cmd's
  output (run with umask 002) are now group-writable too, regardless of the caller's umask 022, so
  other members can break a stale lock and resume or repair a sync. A cache dir owned by someone else
  without group write now fails with the owner's `chmod` command instead of a traceback.

## [0.14.0] - 2026-09-30

### Added
- **Safe sync onto shared cache dirs** (`visionlab.datasets.sync`, used by `visionlab-datasets sync`
  and by `load()` / video-store download when a cache is missing):
  - per-cache lock `.<cache>.sync.lock` (O_EXCL; owner/host/pid/start; 60 s heartbeat; stale when
    the process is gone or the heartbeat is > 15 min old, then broken automatically; `--break-lock`);
    a live lock makes `sync` exit 1 untouched, and `load()` waits for the other sync instead.
  - download into `.<cache>.sync.partial/`, verify (size; sha256 when the manifest has `file_sha256`),
    rename into place with `manifest.json` last. Nothing in the cache is ever deleted. On failure the
    staging dir is kept with `SYNC_INCOMPLETE.json` and the next sync resumes from it.
  - repair: only missing / wrong-size files are fetched (`--deep`: also right-size files whose sha256
    mismatches). A remote manifest that differs from the local one (cache rebuilt) is refused without `--force`.
  - group-writable files in group-writable cache dirs; progress and MB/s per sync.
- `status --deep` (sha256 against `file_sha256`; `unavailable` for manifests without hashes; mismatch
  is a problem, exit 1). `status --json` rows gain `sync_lock`, `sync_partial`, `deep_status`,
  `deep_problems`; a live sync shows as `syncing`.

### Changed
- `sync` no longer calls slipstream's `download_s3_cache` (which copied straight into the cache dir);
  it drives `s5cmd run` itself. `load()` for image and video stores uses the same path.
- Dev pin and README examples moved to slipstream v0.9.5 (0.9.3: decoder always relinked; 0.9.4: loader prefers this interpreter's decoder build; 0.9.5: fixes a 10-20x SlipstreamLoader threading slowdown under numba 0.67).
  Consumers of 0.13.1 can already use it by pinning `@v0.9.5`.
- README: netscratch guidance (sync repairs purged caches) replaces "do not use netscratch".

## [0.13.1] - 2026-09-30

### Fixed
- uv consumers can now pick any in-range slipstream tag. 0.13.0 pinned slipstream v0.9.2 in
  `[tool.uv.sources]`, which uv applies to git dependents, so a consumer pinning another tag failed
  with "conflicting URLs". datasets' own pin moved to the `dev` dependency group (lock unchanged: v0.9.2).
- README: uv install example uses `[tool.uv.sources]` and notes consumers must declare the torch indexes.

## [0.13.0] - 2026-09-30

### Changed
- **Install change: slipstream is declared as a range (`visionlab-slipstream>=0.9,<0.10`), not a git tag.**
  Consumers must now pin slipstream themselves (any in-range tag, e.g. `@v0.9.2`), since it isn't on
  PyPI; an install without that pin fails to resolve, and an out-of-range tag fails loudly. slipstream
  patch releases no longer need a datasets release. See README "Installation".
- datasets' own dev env/lock still pins slipstream v0.9.2 via `[tool.uv.sources]`. No API or stream changes.

## [0.12.1] - 2026-09-30

### Changed
- slipstream pinned to 0.9.2. Seeded streams unchanged vs 0.9.0; unseeded random decoders now draw fresh
  entropy (0.9.1); faster lazy `import slipstream`; `slipstream status` reports the decoder build.
- **Install requirement:** slipstream's build now fails (previously warned) when the libslipstream
  decoder can't be built, so TurboJPEG (libturbojpeg + `turbojpeg.h`) must be installed first, or set
  `TURBOJPEG_ROOT` / `SLIPSTREAM_SKIP_EXT=1`. See README "Installation".

## [0.12.0] - 2026-09-29

### Changed
- **Breaking (reproducibility): slipstream pinned to 0.9.0.** Seeded augmentation/shuffle streams
  differ from both 0.8.0 and 0.7.x for the same seed: every stream is keyed by `(seed, rank, epoch)`,
  the loader reseeds decoders and seeded transforms each epoch (exact resume), DDP ranks draw
  different augmentations, and per-view seeds are hashed (`slipstream.derive_seed`) instead of added.
  Stay on datasets 0.11.0 (slipstream 0.8.0) or 0.10.0 (slipstream 0.7.1) to keep older streams.
  No datasets API changes.

## [0.11.0] - 2026-09-29

### Changed
- **Breaking (reproducibility): slipstream pinned to 0.8.0**, which derives every seeded stream via a
  hashed `SeedSequence`. Sample orders, crops and other seeded augmentations differ from slipstream
  0.7.x for the same seed. Projects that must reproduce 0.7.x streams should stay on datasets 0.10.0
  (slipstream 0.7.1). No datasets API changes; 0.7.1's fixes are included.

## [0.10.0] - 2026-09-29

### Added
- Video registry: `load('spatialvid-hq')` -> `VideoDataset` (stores per format/resolution/fps, split and
  subset parquets, `fps="native"`, population subset applied by default, batched `poses_at` /
  `ego_motion_at`, `cache_path` so `SlipstreamLoader(ds, ...)` works directly, `ego_motion_transform()`).
- SpatialVID-HQ prep: fps as a store axis, fleet encode (`fleet.py`), `--retry-failed` patch pass,
  carrier review / `make_subset`, three-way `make_splits`; per-store RGB normalisation stats; dataset card.
- `cli list` shows video stores / splits / subsets.

### Changed
- slipstream pinned to 0.7.1 (0.7.0: `DecodeVideoWindow`, `sample_data`, array fields; 0.7.1: RandomRotate
  under bf16, `DecodeMultiResizeCropEmbed` with yuv420, `set_epoch` resets the embed decoder's crop counter).
  Seeded streams unchanged vs 0.7.0.

### Fixed
- `relative_motion` / `quat_to_rotmat` compute in float64 (float32 arccos error ~1e-3 rad on small rotations).

## [0.9.0] - 2026-09-12

### Added
- **SpatialVID-HQ preparation pipeline** (`datasets/prep/spatialvid_hq/`): `build_index` (metadata +
  SpatialVID-RAW source ids + per-clip annotations), `make_splits` (source-level stratified train/val),
  `encode` (640x360 and 456x256 HEVC, keyframe every 1 s, resumable per-group slipstream shards),
  `merge` (shards -> one slipstream store per resolution). Data model in that directory's README.
- `datasets/downloads/spatialvid_hq.py`: resumable, verified download of the raw HF release.
- `visionlab.datasets.video.VideoStore`: reads h265 video stores (torchcodec window decode from the
  record bytes, pose interpolation, relative camera motion). New `video` dependency group.
- `notebooks/spatialvid_hq_preview.ipynb`: record contents, frames, trajectory, window samples, loader batch.

### Changed
- slipstream pinned to 0.6.0 (indices-aware `warmup_cache`, bank-eligible `bytes` fields, owned
  `{data, sizes}` payloads for secondary bytes fields) — required for video stores.
- Lock resolves torch 2.14 on all platforms (torchcodec 0.16 needs torch >= 2.11).

## [0.7.0] - 2026-05-21

### Changed
- **Normalization stats are now keyed by decoded colorspace, not storage
  format.** The `metadata["stats"]` dict in every dataset config now uses
  `"rgb"` (decoded RGB output — the common decode path) and `"yuv420"` (raw
  YUV planes — only for niche `DecodeYUV*` consumers) keys, replacing the old
  storage-format `"jpeg"`/`"yuv420"` keys. Stat *values* are unchanged.
- `load(...)` now exposes `.stats_by_colorspace` (all colorspaces) and defaults
  `.stats` to the rgb stats regardless of the storage `fmt`.

### Fixed
- `load(fmt='yuv420').stats` previously returned raw-YUV stats, which
  mis-normalized RGB pixels (G/B channels ~3-4x off) because every `Decode*`
  decoder emits RGB. It now returns the correct rgb stats. Genuine YUV-plane
  consumers (`DecodeYUV*`) must read `.stats_by_colorspace["yuv420"]`.

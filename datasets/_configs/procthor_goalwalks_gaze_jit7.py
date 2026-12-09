"""ProcTHOR goalwalks gaze, jitter 7 deg: the procthor-goalwalks-objects walks (same houses, seeds, splits, body path and
heading) seen through an eye that stays on the walking direction and makes small random out-and-back saccades
(policy "jit_a7": amplitude ~7 deg, lognormal, 2-10 deg; ~300 ms out, ~600 ms back at the centre). Record schema of
procthor-goalwalks-gaze-objects (head = body = goalwalks' headings; head_pitches = head_rolls = 0; 88.5 ms frames).
Built by `datasets/prep/procthor_routes/gaze.py` (render) + `goalwalks2_gaze_build.py --variant goalwalks-jit7`.

    ds = load("procthor-goalwalks-gaze-jit7", split="train")                                 # 19,974 walks

Sign conventions as procthor-goalwalks2-gaze-objects: eye_in_head[:, 0] = wrap(headings - head_headings), + = LEFT;
eye_in_head[:, 1] = pitches - head_pitches, + = down.
"""
from ..registry import DatasetConfig, register

S3 = "s3://visionlab-datasets/slipstream-cache"
NAME = "procthor-goalwalks-gaze-jit7"
FRAME_MS = 0.115 / 1.3 * 1000       # 88.46 ms

# goalwalks2_gaze_build --variant goalwalks-jit7 index, all 19,974 train walks (19,954,026 frame pairs); procthor-walks
# ego convention. egomotion / egomotion_4dof: the camera (= eye). egomotion_head_4dof: the head (= body = goalwalks'
# egomotion, dpitch 0; identical to procthor-goalwalks-gaze-objects'). egomotion_body: 3-DoF, the same values.
_RGB = {"mean": (0.4455645903780649, 0.4326161265145006, 0.4335917818287271),
        "std": (0.1883959041622353, 0.18378683324082712, 0.2020975098254483)}
_EGO4 = {"mean": (-1.7858077655908913e-06, -0.08561072087801809, -4.916576039022132e-05, -1.9819950082538015e-06),
         "std": (0.011844219920564772, 0.036792904520766806, 0.12765579368050156, 0.0362623803947783)}
_HEAD4 = {"mean": (-1.6992039044280823e-06, -0.08574502865334135, -4.9434508386171656e-05, 0.0),
          "std": (0.010653478791819878, 0.03684416302518784, 0.1211396370854876, 0.0)}
_BODY = {"mean": _HEAD4["mean"][:3], "std": _HEAD4["std"][:3]}

register(DatasetConfig(
    name=NAME,
    num_classes=0,
    stores={("h264", "160x120", None): {f: f"{S3}/{NAME}/{NAME}-h264-160x120-{f}" for f in ("train", "val", "test")}},
    splits={"v1": f"{S3}/{NAME}/splits/v1.parquet", "rtq-r160": f"{S3}/{NAME}/splits/rtq-r160.parquet"},
    subsets={},
    metadata={
        "tree": NAME,
        "default_fmt": "h264", "default_res": "160x120", "default_split": "train", "default_split_version": "v1",
        "default_rate_hz": None, "default_subset": None,
        "res_aliases": {"160": "160x120", "120p": "160x120"},
        "num_records": 23_968, "num_train": 19_974, "num_val": 1_998, "num_test": 1_996,
        "num_frames": 1000, "window": {"len": 61, "stride": 60, "starts": list(range(0, 901, 60))},
        "fps_convention": 30,
        "frame_ms": FRAME_MS,
        "capture_hz": 1000.0 / FRAME_MS,
        "base_dataset": "procthor-goalwalks-objects",
        "paired_dataset": "procthor-goalwalks-gaze-objects",
        "gaze_policy": "jit_a7",
        "poses": "positions (x, y) metres; headings / pitches = the camera, i.e. the EYE (radians; pitch + = looking "
                 "down); head_headings = body_headings = procthor-goalwalks-objects' headings; head_pitches = "
                 "head_rolls = 0; eye_in_head (yaw, pitch) radians, yaw + = LEFT, pitch + = down; saccade bool per "
                 "frame; fixation_idx int16 per frame. One frame = 88.5 ms of simulated walking (videos and the fps "
                 "field use the nominal 30 fps)",
        "eye_in_head_limits_deg": {"yaw": (-40.0, 40.0), "pitch": (-20.0, 50.0)},
        "files": {"fixations": {
            "url": f"{S3}/{NAME}/index/fixations.parquet", "path": f"{NAME}/index/fixations.parquet",
            "bytes": 29_297_133, "sha256": "e6467dacd31a304d213d264ab455ef62d17bec205c77536aad2849e34ee49914"}},
        "stats": {"rgb": _RGB, "egomotion": {"mean": _EGO4["mean"][:3], "std": _EGO4["std"][:3]},
                  "egomotion_4dof": _EGO4, "egomotion_head_4dof": _HEAD4, "egomotion_body": _BODY},
    },
))

"""ProcTHOR goalwalks gaze, coordinated 7 deg: the procthor-goalwalks-objects walks (same houses, seeds, splits, body path
and heading) seen through an eye that leads the body (policy "coord_a7"): timed fixations (Gamma mean 300 ms) on object
parts in a 7 deg amplitude window near the travel direction or the path ahead, else the path ahead; turn / recentre /
limit saccades to path points 0.8-3 m ahead. Record schema of procthor-goalwalks-gaze-objects (head = body = goalwalks'
headings; head_pitches = head_rolls = 0; 88.5 ms frames).
Built by `datasets/prep/procthor_routes/gaze.py` (render) + `goalwalks2_gaze_build.py --variant goalwalks-coord7`.

    ds = load("procthor-goalwalks-gaze-coord7", split="train")                               # 19,974 walks

Sign conventions as procthor-goalwalks2-gaze-objects: eye_in_head[:, 0] = wrap(headings - head_headings), + = LEFT;
eye_in_head[:, 1] = pitches - head_pitches, + = down.
"""
from ..registry import DatasetConfig, register

S3 = "s3://visionlab-datasets/slipstream-cache"
NAME = "procthor-goalwalks-gaze-coord7"
FRAME_MS = 0.115 / 1.3 * 1000       # 88.46 ms

# goalwalks2_gaze_build --variant goalwalks-coord7 index, all 19,974 train walks (19,954,026 frame pairs); procthor-walks
# ego convention. egomotion / egomotion_4dof: the camera (= eye). egomotion_head_4dof: the head (= body = goalwalks'
# egomotion, dpitch 0; identical to procthor-goalwalks-gaze-objects'). egomotion_body: 3-DoF, the same values.
_RGB = {"mean": (0.45247595707377564, 0.4324484023629519, 0.43019540188829497),
        "std": (0.19160771139341626, 0.1875071437508884, 0.20773548935910235)}
_EGO4 = {"mean": (0.00017207344342783163, -0.08162817846349772, -4.683278206689115e-05, 3.157046444159877e-05),
         "std": (0.031114195250353544, 0.034524145556817154, 0.1474023757457488, 0.11649657377590047)}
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
        "gaze_policy": "coord_a7",
        "poses": "positions (x, y) metres; headings / pitches = the camera, i.e. the EYE (radians; pitch + = looking "
                 "down); head_headings = body_headings = procthor-goalwalks-objects' headings; head_pitches = "
                 "head_rolls = 0; eye_in_head (yaw, pitch) radians, yaw + = LEFT, pitch + = down; saccade bool per "
                 "frame; fixation_idx int16 per frame. One frame = 88.5 ms of simulated walking (videos and the fps "
                 "field use the nominal 30 fps)",
        "eye_in_head_limits_deg": {"yaw": (-40.0, 40.0), "pitch": (-20.0, 50.0)},
        "files": {"fixations": {
            "url": f"{S3}/{NAME}/index/fixations.parquet", "path": f"{NAME}/index/fixations.parquet",
            "bytes": 74_579_264, "sha256": "3ac8ab8e512ed20d37d0e26c1e0d3cd825743fdc05b3405e25b3ad652f56e776"}},
        "stats": {"rgb": _RGB, "egomotion": {"mean": _EGO4["mean"][:3], "std": _EGO4["std"][:3]},
                  "egomotion_4dof": _EGO4, "egomotion_head_4dof": _HEAD4, "egomotion_body": _BODY},
    },
))

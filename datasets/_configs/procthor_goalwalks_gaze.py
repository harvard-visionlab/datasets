"""ProcTHOR goalwalks gaze: the procthor-goalwalks-objects walks (same houses, seeds, splits, body path and heading) seen
through a simulated eye that fixates objects and makes saccades (policy "objects_in"), with the record schema of
procthor-goalwalks2-gaze-objects. goalwalks has no separate head: head_headings = body_headings = goalwalks' headings,
head_pitches = head_rolls = 0. One frame = 88.5 ms of simulated walking (0.115 m at 1.3 m/s). Built by
`datasets/prep/procthor_routes/gaze.py` (render) + `goalwalks2_gaze_build.py --variant goalwalks`.

    ds = load("procthor-goalwalks-gaze-objects", split="train")                              # 19,974 walks
    ds = load("procthor-goalwalks-gaze-objects", split="train", split_version="rtq-r160")

Sign conventions as procthor-goalwalks2-gaze-objects: eye_in_head[:, 0] = wrap(headings - head_headings), + = LEFT;
eye_in_head[:, 1] = pitches - head_pitches, + = down.
"""
from ..registry import DatasetConfig, register

S3 = "s3://visionlab-datasets/slipstream-cache"
NAME = "procthor-goalwalks-gaze-objects"
FRAME_MS = 0.115 / 1.3 * 1000       # 88.46 ms

# goalwalks2_gaze_build --variant goalwalks index, all 19,974 train walks (19,954,026 frame pairs); procthor-walks ego
# convention. egomotion / egomotion_4dof: the camera (= eye). egomotion_head_4dof: the head (= body = goalwalks'
# egomotion, dpitch 0). egomotion_body: 3-DoF, the same values.
_RGB = {"mean": (0.44908308559516413, 0.4328587483485949, 0.4327715517302528),
        "std": (0.1897096383439874, 0.18561424492654996, 0.20514953384459153)}
_EGO4 = {"mean": (1.0023399939917337e-05, -0.07828154898039097, -5.266002436003542e-05, 0.0001522796227182517),
         "std": (0.03762046139725277, 0.03577567293656258, 0.18849765763046444, 0.09560519500436519)}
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
        "gaze_policy": "objects_in",
        "poses": "positions (x, y) metres; headings / pitches = the camera, i.e. the EYE (radians; pitch + = looking "
                 "down); head_headings = body_headings = procthor-goalwalks-objects' headings; head_pitches = "
                 "head_rolls = 0; eye_in_head (yaw, pitch) radians, yaw + = LEFT, pitch + = down; saccade bool per "
                 "frame; fixation_idx int16 per frame. One frame = 88.5 ms of simulated walking (videos and the fps "
                 "field use the nominal 30 fps)",
        "eye_in_head_limits_deg": {"yaw": (-40.0, 40.0), "pitch": (-20.0, 50.0)},
        "files": {"fixations": {
            "url": f"{S3}/{NAME}/index/fixations.parquet", "path": f"{NAME}/index/fixations.parquet",
            "bytes": 66_172_253, "sha256": "e2e144ff346b41eeccde6af1ea8e974335daf9e00c28d0d884e1a4e98f82e1dd"}},
        "stats": {"rgb": _RGB, "egomotion": {"mean": _EGO4["mean"][:3], "std": _EGO4["std"][:3]},
                  "egomotion_4dof": _EGO4, "egomotion_head_4dof": _HEAD4, "egomotion_body": _BODY},
    },
))

"""ProcTHOR goalwalks2 gaze, navigation policy: the procthor-goalwalks2-objects walks (same houses, seeds, splits, head
and body poses) seen through a simulated eye that looks where walkers look (policy "nav_rf": the path ahead, the
travel direction, doorways, obstacles near the path, wall-floor junctions, objects; floor targets released within
1.5 m). Same record schema as procthor-goalwalks2-gaze-objects (video / headings / pitches = the EYE), plus per-frame
seg_share float16[1000, 5] (metadata["seg_classes"]) and target_kind int8[1000] (metadata["target_kinds"]). One row per
fixation in metadata["files"]["fixations"]. Built by `datasets/prep/procthor_routes/gaze.py` (render2) +
`goalwalks2_gaze_build.py --variant goalwalks2-nav`.

    ds = load("procthor-goalwalks2-gaze-nav", split="train")                                  # 19,825 walks

Pairs walk for walk with procthor-goalwalks2-gaze-objects (same clip_id). Sign conventions as that set.
"""
from ..registry import DatasetConfig, register

S3 = "s3://visionlab-datasets/slipstream-cache"
NAME = "procthor-goalwalks2-gaze-nav"

# goalwalks2_gaze_build index, all 19,825 train walks (19,805,175 frame pairs); conventions as procthor-goalwalks2-gaze.
_RGB = {"mean": (0.4531440892099275, 0.4294006585935377, 0.42556605484936166),
        "std": (0.19279728669755536, 0.1893177221023029, 0.21038421395705093)}
_EGO4 = {"mean": (0.000326143490611736, -0.05378862368111399, 0.0016662529317387556, 0.0003657162141272582),
         "std": (0.04113887909166489, 0.02865083560489056, 0.13895037198603594, 0.09793108986285391)}
_HEAD4 = {"mean": (0.00023405648719898792, -0.056175246545461154, 0.0016568785077735074, 1.6792984927768896e-07),
          "std": (0.040714106374975995, 0.02435669509737779, 0.031524677990125795, 0.00028935622099866555)}
_BODY = {"mean": (-4.786441851144505e-05, -0.07281587037417962, 0.0016689023415403913),
         "std": (0.004028061686027853, 0.009392635975261566, 0.14590756858128462)}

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
        "num_records": 23_789, "num_train": 19_825, "num_val": 1_983, "num_test": 1_981,
        "num_frames": 1000, "window": {"len": 61, "stride": 60, "starts": list(range(0, 901, 60))},
        "fps_convention": 30,
        "capture_hz": 15,
        "base_dataset": "procthor-goalwalks2-objects",
        "paired_dataset": "procthor-goalwalks2-gaze-objects",
        "gaze_policy": "nav_rf",
        "poses": "as procthor-goalwalks2-gaze-objects: positions (x, y) metres; headings / pitches = the camera, i.e. "
                 "the EYE (radians; pitch + = looking down); head_headings / head_pitches / head_rolls = the head; "
                 "body_headings = travel direction (planned path tangent); eye_in_head (yaw, pitch) radians, yaw + = "
                 "LEFT, pitch + = down; saccade bool; fixation_idx int16; seg_share float16 [1000, 5] (shares of the "
                 "eye frame per seg_classes, rows sum to 1); target_kind int8 (index into target_kinds). One frame = "
                 "1/15 s of simulated time (videos and the fps field use the nominal 30 fps)",
        "seg_classes": ("floor", "wall", "door", "furniture", "other"),
        "target_kinds": ("ahead", "object", "path", "travel", "doorway", "obstacle", "junction"),
        "eye_in_head_limits_deg": {"yaw": (-40.0, 40.0), "pitch": (-20.0, 50.0)},
        "files": {"fixations": {
            "url": f"{S3}/{NAME}/index/fixations.parquet", "path": f"{NAME}/index/fixations.parquet",
            "bytes": 53_068_992, "sha256": "160dc0b6225e6f9839296eb75555bcb194bde60d5c0700cf58d14656b7b032f0"}},
        "stats": {"rgb": _RGB, "egomotion": {"mean": _EGO4["mean"][:3], "std": _EGO4["std"][:3]},
                  "egomotion_4dof": _EGO4, "egomotion_head_4dof": _HEAD4, "egomotion_body": _BODY},
    },
))

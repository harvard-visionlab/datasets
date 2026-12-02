"""ProcTHOR goalwalks2: 1,000-frame head-camera walks through the procthor-walks houses, simulated at 15 Hz to move
like SpatialVID's walking videos (steady ~1.1 m/s, smooth turns, a head that looks around the travel direction, slow
pitch and roll). procthor-goalwalks layout (same houses, seeds, splits, store layout, record schema, encoding, windows)
plus a per-frame `pitches` field. Furnished houses only. Built by `datasets/prep/procthor_routes/goalwalks2.py` +
`goalwalks2_build.py`.

    ds = load("procthor-goalwalks2-objects", split="train")                              # 19,825 walks
    ds = load("procthor-goalwalks2-objects", split="train", split_version="rtq-r160")   # procthor-walks' rtq-r160 minus dropped

211 walks (97 houses + 17 single seeds) could not be planned and are absent (splits/dropped.json, card).
"""
from ..registry import DatasetConfig, register

S3 = "s3://visionlab-datasets/slipstream-cache"
NAME = "procthor-goalwalks2-objects"

# goalwalks2_build index, all 19,825 train walks (19,805,175 frame pairs). egomotion: procthor-walks convention
# (dx, dy in frame t's axes, wrapped dtheta); egomotion_4dof adds dpitch_t = pitch_{t+1} - pitch_t (rad, + = down).
_RGB = {"mean": (0.4454709066706505, 0.4308997278469925, 0.43116992162123596),
        "std": (0.1888493758798016, 0.18473245240523722, 0.2031905481927157)}
_EGO4 = {"mean": (0.00023405648719898792, -0.056175246545461154, 0.0016568785077735074, 1.6792984927768896e-07),
         "std": (0.040714106374975995, 0.02435669509737779, 0.031524677990125795, 0.00028935622099866555)}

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
        "poses": "positions (x, y) metres, headings (radians) and pitches (radians, + = camera looking down) per frame; "
                 "egomotion = step rotated into the agent's frame at t plus wrapped heading change (as procthor-walks); "
                 "egomotion_4dof adds dpitch = pitch[t+1] - pitch[t]. One frame = 1/15 s of simulated time (videos "
                 "and the fps field use the nominal 30 fps of procthor-walks)",
        "stats": {"rgb": _RGB, "egomotion": {"mean": _EGO4["mean"][:3], "std": _EGO4["std"][:3]}, "egomotion_4dof": _EGO4},
    },
))

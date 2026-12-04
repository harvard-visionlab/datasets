"""ProcTHOR goalwalks2 gaze: the procthor-goalwalks2-objects walks (same houses, seeds, splits, head and body poses)
seen through a simulated eye that fixates objects and makes saccades (policy "objects_in"). The video and the camera
fields (headings, pitches) are the EYE's, so goalwalks2 loaders work unchanged; head_headings / head_pitches /
head_rolls, body_headings, eye_in_head, saccade and fixation_idx are extra per-frame fields; one row per fixation in
metadata["files"]["fixations"]. Built by `datasets/prep/procthor_routes/gaze.py` (render2) + `goalwalks2_gaze_build.py`.

    ds = load("procthor-goalwalks2-gaze-objects", split="train")                              # 19,825 walks
    ds = load("procthor-goalwalks2-gaze-objects", split="train", split_version="rtq-r160")

Sign conventions (card): eye_in_head[:, 0] = wrap(headings - head_headings), + = LEFT; eye_in_head[:, 1] = pitches -
head_pitches, + = down. body_headings = the planned path's tangent (travel direction), not a body orientation.
"""
from ..registry import DatasetConfig, register

S3 = "s3://visionlab-datasets/slipstream-cache"
NAME = "procthor-goalwalks2-gaze-objects"

# goalwalks2_gaze_build index, all 19,825 train walks (19,805,175 frame pairs). Every ego stat uses procthor-walks'
# convention (step rotated into frame t's yaw axes, wrapped dtheta; dpitch = pitch[t+1] - pitch[t], rad, + = down).
# egomotion / egomotion_4dof: the camera (= eye). egomotion_head_4dof: the head (= procthor-goalwalks2-objects'
# egomotion_4dof). egomotion_body: 3-DoF in the travel-direction frame.
_RGB = {"mean": (0.44822449076620063, 0.42999659700483006, 0.4287069459657987),
        "std": (0.1903551348728744, 0.18659302227855634, 0.2061993049753542)}
_EGO4 = {"mean": (3.2858646927487406e-05, -0.0513037550331525, 0.0016553516089837308, 0.000180379430758697),
         "std": (0.04403194396427462, 0.028908678824820722, 0.136801859181623, 0.07838198800117402)}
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
        "gaze_policy": "objects_in",
        "poses": "positions (x, y) metres; headings / pitches = the camera, i.e. the EYE (radians; pitch + = looking "
                 "down); head_headings / head_pitches / head_rolls = the head (= procthor-goalwalks2-objects' headings "
                 "and pitches); body_headings = travel direction (planned path tangent); eye_in_head (yaw, pitch) "
                 "radians, yaw + = LEFT, pitch + = down; saccade bool per frame; fixation_idx int16 per frame. One "
                 "frame = 1/15 s of simulated time (videos and the fps field use the nominal 30 fps)",
        "eye_in_head_limits_deg": {"yaw": (-40.0, 40.0), "pitch": (-20.0, 50.0)},
        "files": {"fixations": {
            "url": f"{S3}/{NAME}/index/fixations.parquet", "path": f"{NAME}/index/fixations.parquet",
            "bytes": 44_069_230, "sha256": "8b026bacb4c704fd5e83d62cb5e4e2583cbdc8c89aa0d29001cf4571b1e95551"}},
        "stats": {"rgb": _RGB, "egomotion": {"mean": _EGO4["mean"][:3], "std": _EGO4["std"][:3]},
                  "egomotion_4dof": _EGO4, "egomotion_head_4dof": _HEAD4, "egomotion_body": _BODY},
    },
))

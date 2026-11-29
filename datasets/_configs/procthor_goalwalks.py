"""ProcTHOR goalwalks: 1,000-frame goal-directed walks through the procthor-walks houses, a drop-in for procthor-walks
(same houses, seeds, splits, store layout, record schema, encoding). Two datasets, one per cell, identical paths:

  procthor-goalwalks-objects   furnished houses
  procthor-goalwalks-empty     the same houses with no furniture

The camera walks from goal to goal (2-5 m geodesic, 1 m in tiny houses) along smoothed shortest paths at 0.115 m per
frame, turning <= 0.15 rad per frame (the procthor-routes goal_directed generator, run to 1,000 frames). 32 walks in 17
houses could not be planned and are absent (listed in splits/dropped.json and the card). Built by
`datasets/prep/procthor_routes/goalwalks.py` + `goalwalks_build.py`.

    ds = load("procthor-goalwalks-objects", split="train")                              # 19,974 walks
    ds = load("procthor-goalwalks-objects", split="train", split_version="rtq-r160")   # procthor-walks' rtq-r160 minus dropped
"""
from ..registry import DatasetConfig, register

S3 = "s3://visionlab-datasets/slipstream-cache"

# Computed on each cell's train walks (goalwalks_build stats); egomotion convention as procthor-walks.
_STATS = {
    "procthor-goalwalks-objects": {
        "rgb": {"mean": (0.4456533449215943, 0.4327118892141312, 0.433714224551165),
                "std": (0.18838647419121254, 0.18378633998421376, 0.20209690873423214)}},
    "procthor-goalwalks-empty": {
        "rgb": {"mean": (0.45298101401042257, 0.4389252053957489, 0.43805628443667305),
                "std": (0.1786924425262714, 0.17314849614337788, 0.1931161940022976)}},
}
# 19,954,026 train steps; forward-dominated (dy_ego mean -0.086 m), unlike procthor-walks' isotropic steps
_EGO = {"mean": (-1.6992039044282892e-06, -0.08574502865328915, -4.943450838617201e-05),
        "std": (0.01065347879182061, 0.03684416302517711, 0.12113963708567788)}

for _name in ("procthor-goalwalks-objects", "procthor-goalwalks-empty"):
    register(DatasetConfig(
        name=_name,
        num_classes=0,
        stores={("h264", "160x120", None): {f: f"{S3}/{_name}/{_name}-h264-160x120-{f}" for f in ("train", "val", "test")}},
        splits={"v1": f"{S3}/{_name}/splits/v1.parquet", "rtq-r160": f"{S3}/{_name}/splits/rtq-r160.parquet"},
        subsets={},
        metadata={
            "tree": _name,
            "default_fmt": "h264", "default_res": "160x120", "default_split": "train", "default_split_version": "v1",
            "default_rate_hz": None, "default_subset": None,
            "res_aliases": {"160": "160x120", "120p": "160x120"},
            "num_records": 23_968, "num_train": 19_974, "num_val": 1_998, "num_test": 1_996,
            "num_frames": 1000, "window": {"len": 61, "stride": 60, "starts": list(range(0, 901, 60))},
            "fps_convention": 30,
            "poses": "positions (x, y) metres and headings (radians) per frame; egomotion = step rotated into the "
                     "agent's frame at t plus wrapped heading change (as procthor-walks)",
            "stats": {**_STATS[_name], "egomotion": _EGO},
        },
    ))

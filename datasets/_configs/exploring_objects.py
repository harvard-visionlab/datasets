"""Exploring objects: the 72 object images of Konkle & Alvarez's object-exploration fMRI study (500x500 RGB JPEGs,
isolated objects on white), as distributed. One split, ``test``; no labels. Records are sorted by filename, the
order of ``conditions`` in the study's fMRI file.

    ds = load("exploring-objects", split="test")            # fmt "original" (= "jpeg"): the source JPEG bytes
    ds[0]  # {"image": ..., "index": 0, "filename": "alarmclock.jpg", "name": "alarmclock"}

The fMRI betas (ExploringObjectsData_SECTORS.mat, 78.7 MB, sha256 93f44e2d…9898) are not a slipstream store; they
sit privately at metadata["files"]["fmri_sectors"]. Built by `datasets/prep/exploring_objects.py`.
"""
from ..registry import DatasetConfig, register

REMOTE_CACHE_BASE = "s3://visionlab-datasets/slipstream-cache/exploring-objects"
_STORE = f"{REMOTE_CACHE_BASE}/exploring-objects-original-test"

register(DatasetConfig(
    name="exploring-objects",
    num_classes=0,
    remote_cache={("test", "original"): _STORE, ("test", "jpeg"): _STORE},
    metadata={
        "num_test": 72,
        "preprocessing": "none",
        "preprocessing_by_fmt": {"original": "none", "jpeg": "none"},
        "image_size": (500, 500),
        "order": "sorted by filename (= fMRI conditions order)",
        "files": {"fmri_sectors": {
            "url": f"{REMOTE_CACHE_BASE}/files/ExploringObjectsData_SECTORS.mat", "bytes": 78_729_969,
            "sha256": "93f44e2d63f7c58e3893de8b07528faefcadaf0fec61e44f7991475101319898"}},
    },
))

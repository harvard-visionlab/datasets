# Exploring objects (`exploring-objects`)

The 72 object images from Konkle & Alvarez's fMRI study of object representation in visual cortex. Each image is a
500×500 RGB JPEG of one everyday object (an alarm clock, an apple, an axe, …) on a white background. The images are
stored exactly as distributed: each record's `image` is the original file's bytes, with no resizing or re-encoding.

There are no labels and one split, `test`.

## Records

| field | type | example |
| --- | --- | --- |
| `image` | JPEG bytes (500×500 RGB) | |
| `index` | int, 0–71 | 0 |
| `filename` | str | `alarmclock.jpg` |
| `name` | str, filename without extension | `alarmclock` |

Records are **sorted by filename**, from `alarmclock.jpg` to `wineglass.jpg`. This is the order of `conditions` in the
study's fMRI file, so record *i* is condition *i*.

## Usage

```python
from visionlab.datasets import load, get_config

ds = load("exploring-objects", split="test")     # fmt "original" and "jpeg" are the same store
ds[0]["name"], ds[0]["filename"]                 # ('alarmclock', 'alarmclock.jpg')
```

## fMRI data

The study's sector betas (`ExploringObjectsData_SECTORS.mat`, 78.7 MB, a nested MATLAB struct) are not a slipstream
store. They are kept as a single private file:

```python
f = get_config("exploring-objects").metadata["files"]["fmri_sectors"]
# f["url"]    = s3://visionlab-datasets/slipstream-cache/exploring-objects/files/ExploringObjectsData_SECTORS.mat
# f["sha256"] = 93f44e2d63f7c58e3893de8b07528faefcadaf0fec61e44f7991475101319898
```

Download it with `s5cmd cp <url> .` or `aws s3 cp <url> .`, using lab credentials, and check the sha256.

## Storage and build

The store is `s3://visionlab-datasets/slipstream-cache/exploring-objects/exploring-objects-original-test` (5.7 MB,
private). It was built by `datasets/prep/exploring_objects.py` from the study's image folder. Every record's bytes
were checked against the source file (sha256). Built 2026-12-01 with visionlab-datasets 0.29.0.

Cite Konkle & Alvarez (Nature Communications) when you use these images or data.

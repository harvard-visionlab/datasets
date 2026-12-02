"""Build the exploring-objects cache (``exploring-objects-original-test``): the 72 object images of Konkle & Alvarez's
"exploring objects" fMRI study, as distributed (500x500 RGB JPEGs, isolated objects on white). No decode, resize or
re-encode: each record's ``image`` is the source file's bytes.

Fields: image (ImageBytes), index (0-71), filename ("alarmclock.jpg"), name (stem, "alarmclock"). Records are sorted
by filename, which is the order of ``conditions`` in the study's fMRI file (ExploringObjectsData_SECTORS.mat).

    python -m datasets.prep.exploring_objects --src <dir with the 72 .jpg> --output-base <cache base>
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

CACHE_NAME = "exploring-objects-original-test"
N_IMAGES = 72
JPEG_SOI = b"\xff\xd8\xff"


class ExploringObjects:
    def __init__(self, src: str | Path):
        self.src = Path(src)
        self.files = sorted(p for p in self.src.glob("*.jpg") if not p.name.startswith("."))
        if len(self.files) != N_IMAGES:
            raise RuntimeError(f"expected {N_IMAGES} .jpg files in {src}, found {len(self.files)}")

    @property
    def field_types(self) -> dict[str, str]:
        return {"image": "ImageBytes", "index": "int", "filename": "str", "name": "str"}

    @property
    def cache_path(self) -> Path:
        from slipstream.utils.cache_dir import get_cache_base
        h = hashlib.sha256(f"exploring-objects:{self.src}".encode()).hexdigest()[:8]
        return Path(get_cache_base()) / f"slipcache-{h}"

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> dict:
        p = self.files[i]; raw = p.read_bytes()
        if not raw.startswith(JPEG_SOI):  # slipstream would transcode it: refuse instead
            raise ValueError(f"not a JPEG: {p}")
        return {"image": raw, "index": i, "filename": p.name, "name": p.stem}


def build(src: str | Path, output_base: str | Path) -> Path:
    from slipstream.cache import OptimizedCache
    ds = ExploringObjects(src); out = Path(output_base) / CACHE_NAME
    if (out / "manifest.json").exists():
        raise FileExistsError(f"{out} already exists; remove it to rebuild")
    OptimizedCache.build(ds, output_dir=out, num_workers=1, image_format="jpeg", verbose=True)
    return out


def verify(src: str | Path, out: str | Path) -> None:
    """Every record's image bytes equal its source file; filenames in sorted order."""
    import numpy as np
    from slipstream.cache import OptimizedCache
    ds = ExploringObjects(src); c = OptimizedCache.load(Path(out), verbose=False)
    assert len(c) == N_IMAGES, len(c)
    for i in range(N_IMAGES):
        b = c.fields["image"].load_batch(np.array([i], dtype=np.int64), parallel=False)
        got = bytes(b["data"][0][: int(b["sizes"][0])])
        if hashlib.sha256(got).digest() != hashlib.sha256(ds.files[i].read_bytes()).digest():
            raise AssertionError(f"record {i}: bytes differ from {ds.files[i]}")
    print(f"VERIFY OK: {N_IMAGES} records, bytes identical to source", flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--output-base", type=Path, required=True)
    a = p.parse_args(argv)
    verify(a.src, build(a.src, a.output_base))


if __name__ == "__main__":
    main()

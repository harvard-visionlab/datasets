"""Tests for the ``visionlab-datasets`` CLI.

Offline: S3 and download calls are patched; the cache dir is a tmp_path with
fake caches (manifest + integrity patched) so local checks run for real.
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

import visionlab.datasets.cli as cli

MANIFEST = "manifest.json"


# --------------------------------------------------------------------------- #
# pure helpers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "given, expected",
    [
        ("in10", "imagenet10"),
        ("IN100", "imagenet100"),
        ("in1k", "imagenet1k"),
        ("in1000", "imagenet1k"),
        ("in100_s292", "imagenet100_s292"),
        ("in100-s292", "imagenet100_s292"),
        ("imagenet100_s292", "imagenet100_s292"),
        ("imagenet10", "imagenet10"),
        ("procthor-walks-objects", "procthor-walks-objects"),
        ("procthor_walks_empty", "procthor-walks-empty"),
        ("SpatialVID-HQ", "spatialvid-hq"),
    ],
)
def test_resolve_name(given, expected):
    assert cli.resolve_name(given) == expected


def test_resolve_name_unknown_lists_options():
    with pytest.raises(SystemExit) as ei:
        cli.resolve_name("nope")
    msg = str(ei.value)
    assert "imagenet100" in msg and "in100=imagenet100" in msg


def test_all_aliases_point_at_registered_datasets():
    from visionlab.datasets import list_datasets

    assert set(cli.ALIASES.values()) <= set(list_datasets())
    assert set(cli.PRIMARY_ALIASES) <= set(cli.ALIASES)


@pytest.mark.parametrize(
    "value, default, expected",
    [
        (None, ["val"], ["val"]),
        ("all", ["val"], ["train", "val"]),
        ("train,val", ["val"], ["train", "val"]),
        ("val,train", ["val"], ["val", "train"]),
        (" val , val ", ["val"], ["val"]),
        ("TRAIN", ["val"], ["train"]),
    ],
)
def test_parse_list_splits(value, default, expected):
    assert cli.parse_list(value, cli.SPLITS, default) == expected


def test_parse_list_rejects_unknown():
    with pytest.raises(SystemExit):
        cli.parse_list("test", cli.SPLITS, ["val"])


def test_cache_name_matches_registry_load_rule():
    from visionlab.datasets import get_config

    remote = get_config("imagenet100_s292").remote_cache[("val", "jpeg")]
    assert cli.cache_name_for(remote) == "imagenet100-s292_l584-jpeg-val"
    assert cli.cache_name_for(remote + "/") == "imagenet100-s292_l584-jpeg-val"


def test_fmt_bytes():
    assert cli.fmt_bytes(None) == "?"
    assert cli.fmt_bytes(512) == "512 B"
    assert cli.fmt_bytes(34_900_000) == "33.3 MB"


# --------------------------------------------------------------------------- #
# fixtures: fake cache dir + patched slipstream plumbing
# --------------------------------------------------------------------------- #


@dataclass
class FakeS3Info:
    s5cmd_path: str | None = "/usr/bin/s5cmd"
    s5cmd_version: str | None = "v2"
    s5cmd_error: str | None = None
    credentials_found: bool = True
    credentials_method: str | None = "env"
    profile: str | None = None
    region: str | None = "us-east-1"
    identity_arn: str | None = "arn:aws:iam::****:user/test"
    identity_error: str | None = None
    bucket_url: str | None = None
    bucket_readable: bool | None = True
    bucket_error: str | None = None
    checked: bool = True


class FakePlumbing:
    """Stands in for slipstream.cli; inspect_dir/find_other_caches are the real ones."""

    def __init__(self):
        import slipstream.cli as real

        self.inspect_dir = real.inspect_dir
        self.find_other_caches = real.find_other_caches
        self.remote_sizes: dict[str, tuple[int, int]] = {}
        self.remote_error: Exception | None = None
        self.s3 = FakeS3Info()
        self.listed: list[str] = []

    def check_s3(self, remote_base, *, check_remote=True, endpoint_url=None):
        self.s3.bucket_url = remote_base
        self.s3.checked = check_remote
        return self.s3

    def remote_listing(self, remote, *, endpoint_url=None, profile=None):
        self.listed.append(remote)
        if self.remote_error is not None:
            raise self.remote_error
        return self.remote_sizes.get(remote, (14, 889_000_000))


def make_cache(root: Path, cache_name: str, num_samples: int = 5000, nbytes: int = 1000) -> Path:
    d = root / cache_name
    d.mkdir(parents=True)
    (d / MANIFEST).write_text(json.dumps({"num_samples": num_samples}))
    (d / "data.bin").write_bytes(b"x" * nbytes)
    return d


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Cache dir -> tmp_path; slipstream plumbing faked; integrity always ok."""
    from slipstream.cache import OptimizedCache

    monkeypatch.setenv("SLIPSTREAM_CACHE_DIR", str(tmp_path))
    plumbing = FakePlumbing()
    monkeypatch.setattr(cli, "_slipstream_cli", lambda: plumbing)
    monkeypatch.setattr(OptimizedCache, "check_integrity", staticmethod(fake_integrity))
    fake = FakeS3()
    monkeypatch.setattr(cli.cache_sync, "list_remote_files", fake.list)
    monkeypatch.setattr(cli.cache_sync, "fetch_files", fake.fetch)
    monkeypatch.setattr(cli.cache_sync, "read_remote_manifest",
                        lambda remote, **kw: json.loads(fake.remote(remote)[MANIFEST]))
    plumbing.s3fake = fake
    plumbing.downloads = fake.fetched
    plumbing.root = tmp_path
    return plumbing


def fake_integrity(path):
    """Like slipstream's size check, for fake manifests that list ``_files`` {name: size}."""
    try:
        files = json.loads((Path(path) / MANIFEST).read_text()).get("_files", {})
    except (OSError, ValueError):
        return False, ["manifest.json missing"]
    probs = [f"missing: {n}" for n, sz in files.items()
             if not (Path(path) / n).exists() or (Path(path) / n).stat().st_size != sz]
    return not probs, probs


def fake_manifest(files: dict[str, bytes], **extra) -> bytes:
    sizes = {n: len(b) for n, b in files.items()}
    return json.dumps({"num_samples": 99, "fields": {"label": {"type": "int"}}, "_files": sizes,
                       "file_sizes": sizes, **extra}).encode()


class FakeS3:
    """Remote caches as {remote: {name: bytes}}; unknown remotes get a small default cache."""

    def __init__(self):
        self.objects: dict[str, dict[str, bytes]] = {}
        self.error: Exception | None = None
        self.corrupt: set[str] = set()  # names fetched with right size, wrong content
        self.fail_after: int | None = None  # fetch this many files, then report failure
        self.fetched: list[tuple[str, Path, list[str]]] = []  # (remote, dest, names)
        self.listed: list[str] = []

    def remote(self, remote: str) -> dict[str, bytes]:
        if remote not in self.objects:
            data = {"image.bin": b"i" * 3000, "image.meta.npy": b"m" * 100, "label.npy": b"l" * 50}
            self.objects[remote] = {MANIFEST: fake_manifest(data), **data}
        return self.objects[remote]

    def list(self, remote, *, endpoint_url=None, profile=None):
        self.listed.append(remote)
        if self.error is not None:
            raise self.error
        return {n: len(b) for n, b in self.remote(remote).items()}

    def fetch(self, remote, names, dest, *, total_bytes, log=print, **kw):
        self.fetched.append((remote, Path(dest), list(names)))
        objs = self.remote(remote)
        for i, n in enumerate(names):
            if self.fail_after is not None and n != MANIFEST and i >= self.fail_after:
                return False
            data = objs[n]
            if n in self.corrupt:
                data = b"X" * len(data)
            (Path(dest) / n).write_bytes(data)
        return True


# --------------------------------------------------------------------------- #
# status
# --------------------------------------------------------------------------- #


def test_status_table_and_paths(env, capsys):
    make_cache(env.root, "imagenet10-s256_l512-jpeg-val", num_samples=5000)
    make_cache(env.root, "slipcache-deadbeef")  # not in registry
    rc = cli.main(["status", "--paths", "--no-remote"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert f"path        {env.root}" in out
    assert "source      SLIPSTREAM_CACHE_DIR environment variable" in out
    assert "identity    -  (remote checks skipped)" in out
    # present entry, missing entry, remote unchecked
    assert "imagenet10         val    jpeg      ✓" in out
    assert "imagenet10         train  jpeg      ✗ missing" in out
    assert "to fetch:   visionlab-datasets sync exploring-objects test original" in out  # first missing entry
    assert "registered but no remote caches yet: imagenette" in out
    assert "Local cache paths" in out
    assert str(env.root / "imagenet10-s256_l512-jpeg-val") in out
    assert str(env.root / "imagenet10-s256_l512-jpeg-train") not in out
    assert "Other slipstream caches in cache dir" in out and "slipcache-deadbeef" in out
    assert "aliases: in10=imagenet10, in100=imagenet100" in out
    assert "✓ Everything looks good." in out


def test_status_sample_count_mismatch_warns(env, capsys):
    make_cache(env.root, "imagenet100-s292_l584-jpeg-val", num_samples=4999)
    cli.main(["status", "--no-remote"])
    out = capsys.readouterr().out
    assert "⚠ imagenet100-s292_l584-jpeg-val: sample count 4,999 != registry num_val 5,000" in out


def test_status_remote_checks(env, capsys):
    env.remote_sizes = {}
    rc = cli.main(["status"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "identity    ✓  arn:aws:iam::****:user/test" in out
    assert "read        ✓  s3://visionlab-datasets/slipstream-cache/" in out
    assert "✓  847.8 MB" in out  # 889_000_000 bytes
    assert len(env.listed) == 20  # every registered (split, fmt)


def test_status_no_credentials_is_a_problem(env, capsys):
    env.s3 = FakeS3Info(credentials_found=False, identity_arn=None, bucket_readable=False, bucket_error="no credentials")
    rc = cli.main(["status"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "Problems" in out and "No AWS credentials found" in out
    assert env.listed == []  # no remote listing without creds


def test_status_json(env, capsys):
    rc = cli.main(["status", "--json", "--no-remote"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert data["visionlab_datasets_version"] == cli.__version__
    assert data["cache"]["path"] == str(env.root)
    assert data["aliases"] == {"in10": "imagenet10", "in100": "imagenet100", "in1k": "imagenet1k", "in100_s292": "imagenet100_s292"}
    assert {d["dataset"] for d in data["datasets"]} == {"exploring-objects", "imagenet10", "imagenet100", "imagenet100_s292", "imagenet1k"}
    assert data["datasets_without_caches"] == ["imagenette"]


def test_status_missing_cache_dir_is_soft(env, capsys, monkeypatch):
    monkeypatch.setenv("SLIPSTREAM_CACHE_DIR", str(env.root / "not-yet"))
    rc = cli.main(["status", "--no-remote"])
    out = capsys.readouterr().out
    assert rc == 0  # creatable -> not a hard failure
    assert "does not exist yet (will be created on first sync)" in out


# --------------------------------------------------------------------------- #
# list / path
# --------------------------------------------------------------------------- #


def test_list_text(capsys):
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "imagenet100  (100 classes)  [in100]" in out
    assert "imagenette  (10 classes)" in out
    assert "(no remote caches registered)" in out
    assert "s3://visionlab-datasets/slipstream-cache/imagenet100/imagenet100-s292_l584-jpeg-val" in out


def test_path_prints_local_paths(env, capsys):
    make_cache(env.root, "imagenet10-s256_l512-jpeg-val")
    assert cli.main(["path", "in10", "all"]) == 0  # default: all formats
    out = capsys.readouterr().out.splitlines()
    assert out == [  # SPLITS x FMTS order
        f"✗ imagenet10 train jpeg  {env.root / 'imagenet10-s256_l512-jpeg-train'}",
        f"✗ imagenet10 train yuv420  {env.root / 'imagenet10-s256_l512-yuv420-train'}",
        f"✓ imagenet10 val jpeg  {env.root / 'imagenet10-s256_l512-jpeg-val'}",
        f"✗ imagenet10 val yuv420  {env.root / 'imagenet10-s256_l512-yuv420-val'}",
    ]


def test_path_quiet_and_dest(env, capsys):
    assert cli.main(["path", "in1k", "val", "--fmt", "yuv420", "-q", "--dest", "/x"]) == 0
    assert capsys.readouterr().out.strip() == "/x/imagenet1k-s256_l512-yuv420-val"


def test_path_no_such_combo(env):
    with pytest.raises(SystemExit) as ei:
        cli.main(["path", "imagenette", "val"])
    assert "no cache" in str(ei.value)


# --------------------------------------------------------------------------- #
# sync
# --------------------------------------------------------------------------- #


def test_sync_dry_run_expands_splits_and_fmts(env, capsys):
    make_cache(env.root, "imagenet100-s256_l512-jpeg-val")
    rc = cli.main(["sync", "imagenet100", "train,val", "all", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "✓ imagenet100-s256_l512-jpeg-val: already present" in out
    assert sorted(env.s3fake.listed) == [
        "s3://visionlab-datasets/slipstream-cache/imagenet100/imagenet100-s256_l512-jpeg-train/",
        "s3://visionlab-datasets/slipstream-cache/imagenet100/imagenet100-s256_l512-yuv420-train/",
        "s3://visionlab-datasets/slipstream-cache/imagenet100/imagenet100-s256_l512-yuv420-val/",
    ]
    assert "[dry-run] nothing downloaded" in out
    assert env.downloads == []


IN10_VAL = "imagenet10-s256_l512-jpeg-val"
IN10_VAL_REMOTE = f"s3://visionlab-datasets/slipstream-cache/imagenet10/{IN10_VAL}/"


def test_sync_downloads_and_verifies(env, capsys):
    rc = cli.main(["sync", "imagenet10", "val", "jpeg"])
    out = capsys.readouterr().out
    assert rc == 0, out
    target = env.root / IN10_VAL
    staging = env.root / f".{IN10_VAL}.sync.partial"
    # manifest first (own fetch), then the data files, all into the staging dir
    assert [(r, d, n) for r, d, n in env.downloads] == [
        (IN10_VAL_REMOTE, staging, [MANIFEST]),
        (IN10_VAL_REMOTE, staging, ["image.bin", "image.meta.npy", "label.npy"]),
    ]
    assert f"✓ {IN10_VAL} -> {target}" in out
    assert sorted(p.name for p in target.iterdir()) == ["image.bin", "image.meta.npy", "label.npy", MANIFEST]
    assert not staging.exists() and not (env.root / f".{IN10_VAL}.sync.lock").exists()


def test_sync_requires_splits_and_fmt(env, capsys):
    with pytest.raises(SystemExit) as ei:
        cli.main(["sync", "imagenet10"])
    assert ei.value.code == 2
    assert "required: splits" in capsys.readouterr().err
    with pytest.raises(SystemExit) as ei:
        cli.main(["sync", "imagenet10", "val"])
    assert "Give a format: jpeg | yuv420 | original | all" in str(ei.value)
    assert env.downloads == []


def test_fmt_positional_or_flag(env, capsys):
    """path and sync both take the format positionally or as --fmt (0.20.3)."""
    for argv in (["path", "in1k", "val", "yuv420", "-q"], ["path", "in1k", "val", "--fmt", "yuv420", "-q"]):
        assert cli.main(argv) == 0
        assert capsys.readouterr().out.strip() == str(env.root / "imagenet1k-s256_l512-yuv420-val")
    for argv in (["sync", "in10", "val", "jpeg", "--dry-run"], ["sync", "in10", "val", "--fmt", "jpeg", "--dry-run"]):
        env.s3fake.listed.clear()
        assert cli.main(argv) == 0
        assert env.s3fake.listed == [IN10_VAL_REMOTE]
    with pytest.raises(SystemExit) as ei:
        cli.main(["path", "in1k", "val", "jpeg", "--fmt", "yuv420"])
    assert "Format given twice" in str(ei.value)


def test_original_fmt(env, capsys):
    assert cli.main(["path", "in1k", "val", "original", "-q"]) == 0
    assert capsys.readouterr().out.strip() == str(env.root / "imagenet1k-original-val")


def test_status_filters_datasets(env, capsys):
    make_cache(env.root, "slipcache-deadbeef")
    assert cli.main(["status", "in10", "--no-remote"]) == 0
    out = capsys.readouterr().out
    assert "imagenet10 " in out and "imagenet100 " not in out and "imagenet1k " not in out
    assert "slipcache-deadbeef" not in out  # other-cache scan skipped when filtered


def test_sync_accepts_alias(env):
    cli.main(["sync", "in10", "val", "jpeg"])
    assert {d.name for _, d, _ in env.downloads} == {".imagenet10-s256_l512-jpeg-val.sync.partial"}


def test_sync_skips_unregistered_combo_with_warning(env, capsys):
    from visionlab.datasets import get_config, register
    from visionlab.datasets.registry import DatasetConfig, REGISTRY

    cfg = get_config("imagenet10")
    partial = DatasetConfig(
        name="partial10",
        num_classes=10,
        remote_cache={("val", "jpeg"): cfg.remote_cache[("val", "jpeg")]},
        metadata={},
    )
    register(partial)
    try:
        rc = cli.main(["sync", "partial10", "train,val", "jpeg", "--dry-run"])
        out = capsys.readouterr().out
        assert rc == 0, out
        assert "⚠ partial10: no train/jpeg cache registered, skipping" in out
    finally:
        REGISTRY.pop("partial10", None)


def test_sync_remote_denied(env, capsys):
    env.s3fake.error = Exception("AccessDenied: nope")
    rc = cli.main(["sync", "imagenet10", "val", "jpeg"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "✗ imagenet10-s256_l512-jpeg-val: remote denied" in out
    assert env.downloads == []


def test_sync_unknown_dataset(env):
    with pytest.raises(SystemExit):
        cli.main(["sync", "cifar", "val", "jpeg"])
    assert env.downloads == []


def test_sync_dataset_without_caches(env):
    with pytest.raises(SystemExit) as ei:
        cli.main(["sync", "imagenette", "val", "jpeg"])
    assert "no cache" in str(ei.value)


# --------------------------------------------------------------------------- #
# slipstream missing
# --------------------------------------------------------------------------- #


def test_missing_slipstream_cli_message(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "slipstream.cli":
            raise ImportError("no cli")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(SystemExit) as ei:
        cli._slipstream_cli()
    assert "uv lock --upgrade-package visionlab-slipstream" in str(ei.value)


def test_main_dispatch_returns_int(env):
    ns = argparse.Namespace(json=True)
    assert cli.cmd_list(ns) == 0


# --------------------------------------------------------------------------- #
# colour
# --------------------------------------------------------------------------- #


def test_colorize_paints_glyphs_only_when_enabled(monkeypatch):
    line = "  imagenet10  ✓   34.9 MB   ✗ missing   ⚠ x"
    monkeypatch.setattr(cli, "_COLOR", False)
    assert cli.colorize(line) == line
    monkeypatch.setattr(cli, "_COLOR", True)
    out = cli.colorize(line)
    assert "\033[32m✓\033[0m" in out and "\033[31m✗\033[0m" in out and "\033[33m⚠\033[0m" in out
    # padding is computed before colouring, so stripping codes gives the original line
    import re

    assert re.sub(r"\033\[[0-9;]*m", "", out) == line


def test_configure_color_modes(monkeypatch):
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    cli.configure_color("auto")
    assert cli._COLOR is False  # NO_COLOR wins in auto mode
    cli.configure_color("always")
    assert cli._COLOR is True  # explicit flag wins over NO_COLOR
    cli.configure_color("never")
    assert cli._COLOR is False
    monkeypatch.delenv("NO_COLOR")
    monkeypatch.setenv("FORCE_COLOR", "1")
    cli.configure_color("auto")
    assert cli._COLOR is True


def test_no_color_flag_and_piped_output_plain(env, capsys):
    make_cache(env.root, "imagenet10-s256_l512-jpeg-val")
    cli.main(["--no-color", "path", "in10", "val"])
    assert "\033[" not in capsys.readouterr().out
    cli.main(["path", "in10", "val"])  # capsys is not a TTY -> auto = off
    assert "\033[" not in capsys.readouterr().out
    cli.main(["--color", "always", "path", "in10", "val"])
    assert "\033[32m✓\033[0m imagenet10 val jpeg" in capsys.readouterr().out


def test_platform_dirs_are_unexpanded_and_not_printed(env, capsys, monkeypatch):
    from visionlab.datasets.runtime_platform import PLATFORM_CACHE_DIRS, Platform, get_platform_cache_dir

    assert PLATFORM_CACHE_DIRS[Platform.CPU_WORKSTATION] == "~/.slipstream"
    with monkeypatch.context() as m:
        m.delenv("SLIPSTREAM_CACHE_DIR")
        assert get_platform_cache_dir(Platform.CPU_WORKSTATION) == str(Path.home() / ".slipstream")
    cli.main(["status", "--no-remote"])
    out = capsys.readouterr().out
    assert "platforms" not in out
    assert "Cache directory  (slipstream caches on this machine live here)" in out


def test_status_reports_culled_dir_as_empty(env, capsys):
    (env.root / "imagenet10-s256_l512-jpeg-val").mkdir()  # dir survives a cull, files don't
    rc = cli.main(["status", "--no-remote"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "imagenet10         val    jpeg      ✗ empty dir" in out
    assert "1 cache dir(s) exist without manifest.json" in out


def test_sync_redownloads_empty_dir(env, capsys):
    (env.root / "imagenet10-s256_l512-jpeg-val").mkdir()
    rc = cli.main(["sync", "imagenet10", "val", "jpeg", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "dir exists but no manifest (culled?)" in out


def test_fas_cluster_default_is_persistent_storage():
    from visionlab.datasets.runtime_platform import PLATFORM_CACHE_DIRS, Platform

    assert PLATFORM_CACHE_DIRS[Platform.FAS_CLUSTER] == "/n/lab_storage/alvarez_lab/Lab/datasets/slipstream"
    assert "netscratch" not in PLATFORM_CACHE_DIRS[Platform.FAS_CLUSTER]


def test_sync_passes_s5cmd_tuning(env, monkeypatch):
    seen = {}
    real = env.s3fake.fetch

    def fetch(remote, names, dest, **kw):
        if names != [MANIFEST]:
            seen.update({k: kw[k] for k in ("concurrency", "part_size_mb", "numworkers")})
        return real(remote, names, dest, **kw)

    monkeypatch.setattr(cli.cache_sync, "fetch_files", fetch)
    assert cli.main(["sync", "imagenet10", "val", "jpeg", "--part-size", "128", "--numworkers", "8"]) == 0
    assert seen == {"concurrency": "auto", "part_size_mb": 128, "numworkers": 8}


def test_status_detects_inflight_download(env, capsys, monkeypatch):
    from slipstream.cache import OptimizedCache

    d = make_cache(env.root, "imagenet100-s256_l512-yuv420-train")
    (d / "image.bin3335549746").write_bytes(b"x" * 2048)  # s5cmd temp file
    monkeypatch.setattr(OptimizedCache, "check_integrity", staticmethod(lambda p: (False, ["missing: image.bin"])))
    cli.main(["status", "--no-remote"])
    out = capsys.readouterr().out
    assert "imagenet100        train  yuv420    ⚠ downloading" in out
    assert "download in progress: image.bin (2.0 KB so far)" in out
    assert "missing: image.bin" not in out


# --------------------------------------------------------------------------- #
# sync: shared-dir safety (lock, staging, verify, repair)
# --------------------------------------------------------------------------- #


def _synced(env) -> Path:
    assert cli.main(["sync", "imagenet10", "val", "jpeg"]) == 0
    env.downloads.clear()
    return env.root / IN10_VAL


def test_sync_repairs_only_missing_files(env, capsys):
    target = _synced(env)
    (target / "image.bin").unlink()  # scratch purge: a data file and the manifest gone
    (target / MANIFEST).unlink()
    (target / "label.npy").write_bytes(b"short")  # truncated
    rc = cli.main(["sync", "imagenet10", "val", "jpeg"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert [n for _, _, n in env.downloads] == [[MANIFEST], ["image.bin", "label.npy"]]
    assert "fetching 2 of 3 data files" in out and "1 already correct" in out
    assert (target / "label.npy").read_bytes() == b"l" * 50
    assert (target / MANIFEST).exists()


def test_sync_present_cache_skipped_unless_deep_or_force(env, capsys):
    _synced(env)
    assert cli.main(["sync", "imagenet10", "val", "jpeg"]) == 0
    assert "already present" in capsys.readouterr().out
    assert env.downloads == []


def test_sync_refuses_while_another_sync_holds_the_lock(env, capsys):
    import os
    import socket

    lock = env.root / f".{IN10_VAL}.sync.lock"
    lock.write_text(json.dumps({"user": "someone", "host": socket.gethostname(), "pid": os.getpid(),
                                "started": 0, "token": "t"}))
    rc = cli.main(["sync", "imagenet10", "val", "jpeg"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "another sync holds" in out and "someone@" in out
    assert env.downloads == [] and not (env.root / IN10_VAL).exists()
    assert lock.exists()  # not ours: left alone


def test_sync_breaks_stale_lock(env, capsys):
    import socket

    lock = env.root / f".{IN10_VAL}.sync.lock"
    lock.write_text(json.dumps({"user": "ghost", "host": socket.gethostname(), "pid": 2**22 + 12345,
                                "started": 0, "token": "t"}))
    rc = cli.main(["sync", "imagenet10", "val", "jpeg"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "broke stale sync lock" in out and "is gone" in out
    assert not lock.exists()


def test_stale_lock_by_heartbeat_age(tmp_path):
    import os
    import time

    target = tmp_path / "c"
    lp = cli.cache_sync.lock_path(target)
    lp.write_text(json.dumps({"user": "u", "host": "other-host", "pid": 1, "started": 0, "token": "t"}))
    info = cli.cache_sync.read_lock(target)
    assert cli.cache_sync.lock_stale_reason(info, lp) is None  # other host, fresh heartbeat: live
    old = time.time() - cli.cache_sync.STALE_S - 5
    os.utime(lp, (old, old))
    info = cli.cache_sync.read_lock(target)
    assert "no heartbeat" in cli.cache_sync.lock_stale_reason(info, lp)


def test_sync_failure_keeps_good_copy_and_staging(env, capsys):
    target = _synced(env)
    (target / "image.bin").unlink()
    (target / "label.npy").unlink()
    env.s3fake.fail_after = 1  # fetches image.bin, then "fails"
    rc = cli.main(["sync", "imagenet10", "val", "jpeg"])
    out = capsys.readouterr().out
    assert rc == 1
    staging = env.root / f".{IN10_VAL}.sync.partial"
    assert "staged files kept" in out
    marker = json.loads((staging / "SYNC_INCOMPLETE.json").read_text())
    assert "s5cmd reported errors" in marker["reason"]
    assert (target / "image.meta.npy").exists() and (target / MANIFEST).exists()  # untouched
    assert not (target / "image.bin").exists()  # nothing half-committed
    # status reports the unfinished sync; the rerun resumes from staging
    cli.main(["status", "--no-remote"])
    assert "unfinished sync staged in" in capsys.readouterr().out
    env.s3fake.fail_after = None
    env.downloads.clear()
    assert cli.main(["sync", "imagenet10", "val", "jpeg"]) == 0
    assert [n for _, _, n in env.downloads] == [[MANIFEST], ["label.npy"]]  # image.bin reused
    assert (target / "image.bin").exists() and not staging.exists()


def test_sync_refuses_to_mix_cache_versions(env, capsys):
    target = _synced(env)
    (target / "label.npy").unlink()
    objs = env.s3fake.objects[IN10_VAL_REMOTE]
    objs[MANIFEST] = fake_manifest({n: b for n, b in objs.items() if n != MANIFEST}, rebuilt=True)
    rc = cli.main(["sync", "imagenet10", "val", "jpeg"])
    assert rc == 1
    assert "differs from the local one" in capsys.readouterr().out
    assert "rebuilt" not in json.loads((target / MANIFEST).read_text())


def _hashed_remote(env) -> dict[str, bytes]:
    import hashlib

    objs = env.s3fake.remote(IN10_VAL_REMOTE)
    hashes = {n: hashlib.sha256(b).hexdigest() for n, b in objs.items() if n != MANIFEST}
    objs[MANIFEST] = fake_manifest({n: b for n, b in objs.items() if n != MANIFEST}, file_sha256=hashes)
    return objs


def test_sync_rejects_corrupt_download_by_sha256(env, capsys):
    _hashed_remote(env)
    env.s3fake.corrupt = {"image.bin"}
    rc = cli.main(["sync", "imagenet10", "val", "jpeg"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "sha256 mismatch: image.bin" in out
    staging = env.root / f".{IN10_VAL}.sync.partial"
    assert not (staging / "image.bin").exists() and (staging / "label.npy").exists()
    assert not (env.root / IN10_VAL).exists()


def test_status_deep_and_sync_deep_repair(env, capsys):
    _hashed_remote(env)
    target = _synced(env)
    capsys.readouterr()
    assert cli.main(["status", "--no-remote", "--deep", "--json"]) == 0
    row = next(d for d in json.loads(capsys.readouterr().out)["datasets"] if d["cache_name"] == IN10_VAL)
    assert row["deep_status"] == "ok"

    (target / "image.bin").write_bytes(b"Z" * 3000)  # same size, bad content: sizes can't see it
    assert cli.main(["status", "--no-remote", "--deep"]) == 1
    out = capsys.readouterr().out
    assert "1 mismatch" in out and "sha256 mismatch: image.bin" in out

    assert cli.main(["sync", "imagenet10", "val", "jpeg", "--deep"]) == 0
    out = capsys.readouterr().out
    assert "sha256 mismatch in cache: image.bin (will re-fetch)" in out
    assert env.downloads[-1][2] == ["image.bin"]
    assert (target / "image.bin").read_bytes() == b"i" * 3000


def test_status_deep_without_hashes_is_unavailable(env, capsys):
    _synced(env)
    capsys.readouterr()
    assert cli.main(["status", "--no-remote", "--deep", "--json"]) == 0
    row = next(d for d in json.loads(capsys.readouterr().out)["datasets"] if d["cache_name"] == IN10_VAL)
    assert row["deep_status"] == "unavailable"


def test_status_shows_live_sync(env, capsys):
    import os
    import socket

    lock = env.root / f".{IN10_VAL}.sync.lock"
    lock.write_text(json.dumps({"user": "alice", "host": socket.gethostname(), "pid": os.getpid(),
                                "started": 0, "token": "t"}))
    cli.main(["status", "--no-remote", "--json"])
    row = next(d for d in json.loads(capsys.readouterr().out)["datasets"] if d["cache_name"] == IN10_VAL)
    assert row["local_status"] == "syncing" and row["sync_lock"]["user"] == "alice"
    assert row["sync_lock"]["stale"] is None


def test_shared_dir_files_group_writable(env, capsys):
    import os
    import stat

    os.chmod(env.root, 0o2775)
    target = _synced(env)
    for p in target.iterdir():
        assert p.stat().st_mode & stat.S_IWGRP, p


def test_ensure_cache_syncs_then_is_idempotent(env):
    target = env.root / IN10_VAL
    res = cli.cache_sync.ensure_cache(IN10_VAL_REMOTE, target, log=lambda m: None)
    assert res.ok and (target / MANIFEST).exists() and res.fetched_files == 3


def test_ensure_cache_waits_for_another_sync(env):
    import os
    import socket
    import threading
    import time

    target = env.root / IN10_VAL
    lock = cli.cache_sync.lock_path(target)
    lock.write_text(json.dumps({"user": "bob", "host": socket.gethostname(), "pid": os.getpid(),
                                "started": 0, "token": "t"}))

    def other_sync_finishes():
        time.sleep(0.3)
        objs = env.s3fake.remote(IN10_VAL_REMOTE)
        target.mkdir()
        for n, b in objs.items():
            (target / n).write_bytes(b)
        lock.unlink()

    threading.Thread(target=other_sync_finishes).start()
    logs: list[str] = []
    res = cli.cache_sync.ensure_cache(IN10_VAL_REMOTE, target, poll_s=0.05, log=logs.append)
    assert res.ok
    assert any("waiting for another sync" in m and "bob@" in m for m in logs)
    assert env.downloads == []  # used bob's copy, no second download


def test_ensure_cache_raises_on_failure(env):
    env.s3fake.fail_after = 0
    with pytest.raises(RuntimeError, match="s5cmd reported errors"):
        cli.cache_sync.ensure_cache(IN10_VAL_REMOTE, env.root / IN10_VAL, log=lambda m: None)


# --------------------------------------------------------------------------- #
# sync: s5cmd concurrency, local source, shared-dir permissions
# --------------------------------------------------------------------------- #


def test_fetch_files_auto_concurrency_per_file(tmp_path, monkeypatch):
    import visionlab.datasets.sync as S

    seen = {}

    class FakeProc:
        stdout: list[str] = []

        def __init__(self, cmd, **kw):
            seen["cmd"], seen["umask"] = cmd, kw.get("umask")
            seen["lines"] = Path(cmd[-1]).read_text().splitlines()

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(S.subprocess, "Popen", FakeProc)
    sizes = {"image.bin": 4_000_000_000, "label.npy": 4096}
    assert S.fetch_files("s3://b/c/", list(sizes), tmp_path, total_bytes=1, sizes=sizes, umask=0o002)
    assert seen["lines"] == [
        f"cp --concurrency 32 s3://b/c/image.bin {tmp_path}/image.bin",
        f"cp --concurrency 1 s3://b/c/label.npy {tmp_path}/label.npy",
    ]
    assert seen["umask"] == 0o002 and seen["cmd"][:3] == ["s5cmd", "--numworkers", "32"]
    S.fetch_files("s3://b/c/", ["image.bin"], tmp_path, total_bytes=1, sizes=sizes, concurrency=4)
    assert seen["lines"] == [f"cp --concurrency 4 s3://b/c/image.bin {tmp_path}/image.bin"]
    assert cli.build_parser().parse_args(["sync", "in10", "val", "jpeg", "--concurrency", "8"]).concurrency == 8


def test_copy_local_files_ranged(tmp_path):
    import os

    import visionlab.datasets.sync as S

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    blobs = {"big.bin": os.urandom(3_500_000), "empty.npy": b"", "small.npy": b"abc"}
    for n, b in blobs.items():
        (src / n).write_bytes(b)
    sizes = {n: len(b) for n, b in blobs.items()}
    assert S.copy_local_files(src, list(blobs), dst, total_bytes=sum(sizes.values()), sizes=sizes,
                              readers=4, chunk_mb=1)
    assert {p.name: p.read_bytes() for p in dst.iterdir()} == blobs  # no .copying leftovers


def _make_source(root: Path, env) -> Path:
    src = root / "master" / IN10_VAL
    src.mkdir(parents=True)
    for n, b in env.s3fake.remote(IN10_VAL_REMOTE).items():
        (src / n).write_bytes(b)
    return src


def test_sync_from_local_source(env, capsys, tmp_path_factory):
    src = _make_source(tmp_path_factory.mktemp("lab"), env)
    rc = cli.main(["sync", "in10", "val", "jpeg", "--source", str(src.parent)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert f"Syncing {IN10_VAL} <- {src}" in out
    assert env.downloads == []  # nothing from S3
    target = env.root / IN10_VAL
    assert {p.name: p.read_bytes() for p in target.iterdir()} == env.s3fake.remote(IN10_VAL_REMOTE)
    # repair from the source copies only what's gone
    (target / "image.bin").unlink()
    assert cli.main(["sync", "in10", "val", "jpeg", "--source", str(src.parent)]) == 0
    assert "to copy 1 files" in capsys.readouterr().out


def test_sync_source_incomplete_falls_back_to_s3(env, capsys, tmp_path_factory):
    src = _make_source(tmp_path_factory.mktemp("lab"), env)
    (src / "image.bin").unlink()  # the master itself is damaged: never copy from it
    rc = cli.main(["sync", "in10", "val", "jpeg", "--source", str(src.parent)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "missing or incomplete; falling back to S3" in out
    assert env.downloads  # came from S3


def test_shared_base_group_writable_despite_umask(env, capsys):
    import os
    import stat

    os.chmod(env.root, 0o775)
    old = os.umask(0o022)
    try:
        target = env.root / IN10_VAL
        with cli.cache_sync.CacheLock(target):
            assert cli.cache_sync.lock_path(target).stat().st_mode & stat.S_IWGRP
        env.s3fake.fail_after = 0  # leave a staging dir + marker behind
        cli.main(["sync", "in10", "val", "jpeg"])
        staging = cli.cache_sync.partial_path(target)
        assert staging.stat().st_mode & stat.S_IWGRP
        assert (staging / "SYNC_INCOMPLETE.json").stat().st_mode & stat.S_IWGRP
        env.s3fake.fail_after = None
        assert cli.main(["sync", "in10", "val", "jpeg"]) == 0
        assert not cli.cache_sync.not_group_writable(target)
        capsys.readouterr()
        # a file someone synced with an old version (umask 022): status says how to fix it
        os.chmod(target / "label.npy", 0o644)
        cli.main(["status", "--no-remote", "--json"])
        row = next(d for d in json.loads(capsys.readouterr().out)["datasets"] if d["cache_name"] == IN10_VAL)
        assert row["group_writable"] is False
        assert any("chmod -R g+w" in m for m in row["local_problems"])
    finally:
        os.umask(old)


def test_personal_base_left_to_umask(env):
    import os
    import stat

    os.chmod(env.root, 0o755)
    old = os.umask(0o022)
    try:
        target = _synced(env)
        assert not (target / "label.npy").stat().st_mode & stat.S_IWGRP
    finally:
        os.umask(old)


def test_deep_check_never_ok_without_hashes(env, monkeypatch):
    from slipstream.cache import OptimizedCache

    target = _synced(env)
    monkeypatch.setattr(OptimizedCache, "check_integrity", staticmethod(lambda p, deep=False: (True, [])))
    assert cli.cache_sync.deep_check(target)[0] == "unavailable"


def test_sync_ignores_files_not_in_manifest_but_keeps_indexes(env, capsys):
    objs = env.s3fake.remote(IN10_VAL_REMOTE)
    data = {n: b for n, b in objs.items() if n != MANIFEST}
    objs[MANIFEST] = json.dumps({"num_samples": 99, "fields": {"label": {"type": "int"}},
                                 "file_sizes": {n: len(b) for n, b in data.items()}}).encode()
    objs["label_index.npy"] = b"idx"  # write_index output: not in the manifest, used by the loader
    objs["slipcache/image.bin"] = b"d" * 3000  # leftover duplicate
    objs["slipcache/manifest.json"] = b"{}"
    rc = cli.main(["sync", "in10", "val", "jpeg"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "remote has files not in its manifest, ignored (2 file(s), 0.00 GB: slipcache/)" in out
    target = env.root / IN10_VAL
    assert (target / "label_index.npy").exists() and not (target / "slipcache").exists()
    fetched = [n for _, _, names in env.downloads for n in names]
    assert not any(n.startswith("slipcache/") for n in fetched)


def test_status_flags_unlisted_extras(env, capsys):
    target = _synced(env)
    (target / "slipcache").mkdir()
    (target / "slipcache" / "image.bin").write_bytes(b"d" * 2000)
    (target / "label_index.npy").write_bytes(b"idx")  # index: not an extra
    capsys.readouterr()
    assert cli.main(["status", "--no-remote", "--json"]) == 0  # informational, not a hard problem
    row = next(d for d in json.loads(capsys.readouterr().out)["datasets"] if d["cache_name"] == IN10_VAL)
    assert row["unlisted"] == {"count": 1, "bytes": 2000, "names": ["slipcache/image.bin"]}
    assert any("safe to delete" in m for m in row["local_problems"])


def test_split_listing_keeps_everything_for_manifest_without_file_info():
    files = {"manifest.json": 10, "x.bin": 5}
    assert cli.cache_sync.split_listing(files, {"num_samples": 1}) == (files, {})


def test_split_listing_keeps_video_store_sidecars():
    man = {"fields": {"video": {"type": "bytes"}}, "file_sizes": {"video.bin": 9, "video.meta.npy": 1}}
    files = {"manifest.json": 1, "video.bin": 9, "video.meta.npy": 1, "records.parquet": 5,
             "store_manifest.json": 2, ".synced": 1, "slipcache/video.bin": 9}
    kept, extras = cli.cache_sync.split_listing(files, man)
    assert set(kept) == {"manifest.json", "video.bin", "video.meta.npy", "records.parquet", "store_manifest.json"}
    assert set(extras) == {".synced", "slipcache/video.bin"}


def test_same_cache_version_ignores_added_hashes():
    base = {"num_samples": 5, "file_sizes": {"a.bin": 1}}
    same = cli.cache_sync.same_cache_version
    assert same(base, {**base, "file_sha256": {"a.bin": "00"}})
    assert same({**base, "file_sha256": {"a.bin": "00"}}, {**base, "file_sha256": {"a.bin": "00"}})
    assert not same({**base, "file_sha256": {"a.bin": "00"}}, {**base, "file_sha256": {"a.bin": "11"}})
    assert not same(base, {**base, "num_samples": 6})


def test_sync_keeps_locally_added_hashes_and_uses_them(env, capsys):
    import hashlib

    target = _synced(env)  # remote manifest has no hashes
    m = json.loads((target / MANIFEST).read_text())
    m["file_sha256"] = {n: hashlib.sha256((target / n).read_bytes()).hexdigest()
                        for n in m["file_sizes"]}  # what `slipstream hash` does
    (target / MANIFEST).write_text(json.dumps(m))
    (target / "image.bin").write_bytes(b"Q" * 3000)  # same size, wrong content
    capsys.readouterr()
    rc = cli.main(["sync", "in10", "val", "jpeg", "--deep"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "differs from the local one" not in out
    assert "sha256 mismatch in cache: image.bin (will re-fetch)" in out
    assert (target / "image.bin").read_bytes() == b"i" * 3000
    assert json.loads((target / MANIFEST).read_text())["file_sha256"] == m["file_sha256"]  # kept


# --------------------------------------------------------------------------- #
# sync_store (public: any store, not only registry caches)
# --------------------------------------------------------------------------- #


def test_sync_store_from_s3_prefix(env, tmp_path):
    from visionlab.datasets import sync_store

    remote = "s3://visionlab-datasets/worlds-rollouts/atari-breakout/abc123/frames"
    target = tmp_path / "rollouts" / "atari-breakout" / "abc123" / "frames"
    res = sync_store(remote, target, log=lambda m: None)
    assert res.ok and res.fetched_files == 3
    assert sorted(p.name for p in target.iterdir()) == ["image.bin", "image.meta.npy", "label.npy", MANIFEST]
    assert env.s3fake.listed == [remote]
    # second run: nothing to fetch
    assert sync_store(remote, target, log=lambda m: None).fetched_files == 0


def test_sync_store_from_local_master(env, tmp_path):
    from visionlab.datasets import sync_store

    data = {"image.bin": b"i" * 30, "label.npy": b"l" * 5}
    src = tmp_path / "master" / "store"
    src.mkdir(parents=True)
    for n, b in data.items():
        (src / n).write_bytes(b)
    (src / MANIFEST).write_bytes(fake_manifest(data))
    (src / "stray.txt").write_text("not in the manifest")
    target = tmp_path / "scratch" / "store"
    res = sync_store("s3://unused", target, source_dir=src, log=lambda m: None)
    assert res.ok and not env.s3fake.listed
    assert sorted(p.name for p in target.iterdir()) == ["image.bin", "label.npy", MANIFEST]


def test_sync_store_raises_on_missing_remote(env, tmp_path, monkeypatch):
    from visionlab.datasets import sync_store

    monkeypatch.setattr(cli.cache_sync, "list_remote_files", lambda *a, **k: {})
    with pytest.raises(RuntimeError, match="No files at"):
        sync_store("s3://visionlab-datasets/nothing", tmp_path / "x", log=lambda m: None)


def test_sync_store_raises_on_corrupt_fetch(env, tmp_path):
    from visionlab.datasets import sync_store

    remote = "s3://visionlab-datasets/worlds-rollouts/x/frames"
    data = {"image.bin": b"i" * 30}
    env.s3fake.objects[remote] = {MANIFEST: fake_manifest(data, file_sha256={"image.bin": "0" * 64}), **data}
    with pytest.raises(RuntimeError, match="verification"):
        sync_store(remote, tmp_path / "frames", log=lambda m: None)


# --------------------------------------------------------------------------- #
# load() path: ensure_cache with a master copy, purge repair (0.21.0)
# --------------------------------------------------------------------------- #


def test_ensure_cache_intact_is_a_noop(env):
    target = _synced(env)
    env.s3fake.listed.clear()
    res = cli.cache_sync.ensure_cache(IN10_VAL_REMOTE, target, log=lambda m: None)
    assert res.ok and env.s3fake.listed == [] and env.downloads == []  # no network at all


def test_ensure_cache_repairs_purge_from_s3_with_cost(env):
    target = _synced(env)
    (target / "image.bin").unlink()  # purged data file, manifest still there
    logs: list[str] = []
    res = cli.cache_sync.ensure_cache(IN10_VAL_REMOTE, target, log=logs.append)
    assert res.ok and (target / "image.bin").exists()
    assert [n for _, _, n in env.downloads] == [[MANIFEST], ["image.bin"]]  # only what was purged
    msg = next(m for m in logs if "from S3" in m)
    assert "partly missing" in msg and "1 files" in msg and "egress" in msg and "no master copy" in msg


def test_ensure_cache_prefers_master(env, tmp_path_factory):
    master = _make_source(tmp_path_factory.mktemp("lab"), env)
    target = _synced(env)
    (target / "image.bin").unlink()
    (target / "label.npy").unlink()
    env.s3fake.listed.clear()
    logs: list[str] = []
    res = cli.cache_sync.ensure_cache(IN10_VAL_REMOTE, target, master=master, log=logs.append)
    assert res.ok and (target / "image.bin").read_bytes() == (master / "image.bin").read_bytes()
    assert env.s3fake.listed == [] and env.downloads == []  # nothing from S3
    assert any("from the master copy" in m and "2 files" in m for m in logs)


def test_ensure_cache_falls_back_to_s3_when_master_incomplete(env, tmp_path_factory):
    master = _make_source(tmp_path_factory.mktemp("lab"), env)
    (master / "image.bin").unlink()  # master itself damaged
    target = env.root / IN10_VAL
    logs: list[str] = []
    res = cli.cache_sync.ensure_cache(IN10_VAL_REMOTE, target, master=master, log=logs.append)
    assert res.ok and env.downloads  # came from S3
    assert any("no intact master copy" in m for m in logs)


def test_ensure_cache_master_same_as_target_uses_s3(env):
    target = env.root / IN10_VAL
    res = cli.cache_sync.ensure_cache(IN10_VAL_REMOTE, target, master=target, log=lambda m: None)
    assert res.ok and env.downloads


def test_get_master_dir(monkeypatch, tmp_path):
    from visionlab.datasets.runtime_platform import MASTER_DIR_ENV_VAR, Platform, get_master_dir

    monkeypatch.setenv(MASTER_DIR_ENV_VAR, str(tmp_path))
    assert get_master_dir() == str(tmp_path)
    monkeypatch.setenv(MASTER_DIR_ENV_VAR, "")
    assert get_master_dir() is None  # explicitly disabled
    monkeypatch.setenv(MASTER_DIR_ENV_VAR, str(tmp_path / "nope"))
    assert get_master_dir() is None  # not mounted here
    monkeypatch.delenv(MASTER_DIR_ENV_VAR)
    assert get_master_dir(Platform.CPU_WORKSTATION) is None


def test_load_repairs_purged_image_cache_from_master(env, monkeypatch, tmp_path_factory):
    from visionlab.datasets import registry
    from visionlab.datasets.runtime_platform import MASTER_DIR_ENV_VAR

    master = _make_source(tmp_path_factory.mktemp("lab"), env)
    monkeypatch.setenv(MASTER_DIR_ENV_VAR, str(master.parent))
    target = _synced(env)
    (target / "image.bin").unlink()
    seen = {}

    class FakeDataset:
        def __init__(self, local_dir, **kw):
            seen["dir"] = local_dir

    monkeypatch.setattr("slipstream.SlipstreamDataset", FakeDataset)
    monkeypatch.setattr(registry, "cache_identity", lambda p: "sha256:x")
    registry.load("imagenet10", split="val", fmt="jpeg")
    assert seen["dir"] == str(target) and (target / "image.bin").exists()
    assert env.downloads == []  # repaired from the master, not S3


def test_resolve_store_repairs_partial_copy_from_master(env, monkeypatch, tmp_path_factory):
    from visionlab.datasets import video_dataset as V
    from visionlab.datasets.runtime_platform import MASTER_DIR_ENV_VAR

    master = _make_source(tmp_path_factory.mktemp("lab"), env)
    monkeypatch.setenv(MASTER_DIR_ENV_VAR, str(master.parent))
    target = _synced(env)
    (target / "label.npy").unlink()
    assert V.resolve_store(IN10_VAL_REMOTE, "no-such-tree", env.root) == target
    assert (target / "label.npy").exists() and env.downloads == []
    # intact: returned as is; absent with download=False: None
    assert V.resolve_store(IN10_VAL_REMOTE, "no-such-tree", env.root) == target
    monkeypatch.setenv(MASTER_DIR_ENV_VAR, "")
    assert V.resolve_store("s3://visionlab-datasets/x/other-store/", "no-such-tree", env.root, download=False) is None


def test_ensure_cache_restores_unlisted_index_from_master(env, tmp_path_factory):
    """`<field>_index.npy` isn't in the manifest; with a master copy its loss is still caught."""
    master = _make_source(tmp_path_factory.mktemp("lab"), env)
    (master / "label_index.npy").write_bytes(b"i" * 64)
    target = _synced(env)
    assert cli.cache_sync.cache_intact(target) and not (target / "label_index.npy").exists()
    res = cli.cache_sync.ensure_cache(IN10_VAL_REMOTE, target, master=master, log=lambda m: None)
    assert res.ok and (target / "label_index.npy").read_bytes() == b"i" * 64


# --------------------------------------------------------------------------- #
# check (pre-flight, 0.21.1)
# --------------------------------------------------------------------------- #


def _age(path: Path, days: float) -> None:
    import os
    import time

    t = time.time() - days * 86400
    for p in path.iterdir():
        os.utime(p, (t, t))


def test_check_complete_reports_age_and_days_left(env, capsys):
    target = _synced(env)
    _age(target, 30)
    rc = cli.main(["--no-color", "check", "in10", "val", "jpeg", "--purge-days", "90"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "✓ imagenet10 val jpeg  complete  age 30 d, 60 d to purge" in out
    assert "purged 90 days after last write" in out


def test_check_missing_and_incomplete_exit_1_with_refill_hint(env, capsys, monkeypatch, tmp_path_factory):
    from visionlab.datasets.runtime_platform import MASTER_DIR_ENV_VAR

    master = _make_source(tmp_path_factory.mktemp("lab"), env)
    monkeypatch.setenv(MASTER_DIR_ENV_VAR, str(master.parent))
    target = _synced(env)
    (target / "image.bin").unlink()
    rc = cli.main(["--no-color", "check", "in10", "train,val", "jpeg"])
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "✗ imagenet10 train jpeg  NOT PRESENT" in out
    assert "✗ imagenet10 val jpeg  INCOMPLETE" in out and "image.bin" in out
    assert f"visionlab-datasets sync imagenet10 val jpeg --dest {env.root} --source {master.parent}" in out
    assert env.downloads == []  # check never fetches


def test_check_expiring_exit_2(env, capsys):
    target = _synced(env)
    _age(target, 88)
    assert cli.main(["--no-color", "check", "in10", "val", "jpeg", "--purge-days", "90", "--min-days-left", "3"]) == 2
    assert "reach the purge age within 3 days" in capsys.readouterr().out
    assert cli.main(["check", "in10", "val", "jpeg", "--purge-days", "90", "--min-days-left", "1"]) == 0


def test_check_master_catches_unlisted_file_and_json(env, capsys, monkeypatch, tmp_path_factory):
    from visionlab.datasets.runtime_platform import MASTER_DIR_ENV_VAR

    master = _make_source(tmp_path_factory.mktemp("lab"), env)
    (master / "label_index.npy").write_bytes(b"i" * 8)
    monkeypatch.setenv(MASTER_DIR_ENV_VAR, str(master.parent))
    _synced(env)
    capsys.readouterr()  # drop the sync's own output
    assert cli.main(["check", "in10", "val", "jpeg", "--json"]) == 1
    rep = json.loads(capsys.readouterr().out)
    (c,) = rep["checks"]
    assert rep["ok"] is False and c["status"] == "incomplete" and c["master"] == str(master)
    assert c["missing"] == ["label_index.npy (in the master, not here)"]


def test_purge_days_for():
    from visionlab.datasets.runtime_platform import purge_days_for

    assert purge_days_for("/n/netscratch/alvarez_lab/Lab/datasets/slipstream") == 90
    assert purge_days_for("/n/lab_storage/alvarez_lab/Lab/datasets/slipstream") is None


def test_store_remotes_unpartitioned_needs_no_split_table(monkeypatch):
    from visionlab.datasets import get_config
    from visionlab.datasets import video_dataset as V

    monkeypatch.setattr(V, "resolve_file", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no split table")))
    r = V.store_remotes(get_config("spatialvid-hq"), split="train", res="456x256", rate_hz=15)
    assert r[0].endswith("spatialvid-hq-h265-456x256-15fps")


# --------------------------------------------------------------------------- #
# sync: video stores (0.22.0)
# --------------------------------------------------------------------------- #

PT = "s3://visionlab-datasets/slipstream-cache/procthor-walks-objects/procthor-walks-objects-h264-160x120-"


def _pt_split_tables(root: Path) -> None:
    import pandas as pd

    d = root / "procthor-walks-objects" / "splits"
    d.mkdir(parents=True)
    rows = [(f"{part}/w{i}", s) for part, s in (("train", "train"), ("val", "val"), ("test", "test")) for i in range(2)]
    pd.DataFrame(rows, columns=["clip_id", "split"]).to_parquet(d / "v1.parquet")
    rtq = [("train/w0", "train"), ("train/w1", "val"), ("val/w0", "val_unseen"), ("test/w0", "test")]
    pd.DataFrame(rtq, columns=["clip_id", "split"]).to_parquet(d / "rtq-r160.parquet")


def test_sync_video_picks_the_stores_load_uses(env, capsys):
    _pt_split_tables(env.root)
    rc = cli.main(["sync", "procthor-walks-objects", "train,val,test", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert sorted(env.s3fake.listed) == [PT + s + "/" for s in ("test", "train", "val")]
    assert env.downloads == []


def test_sync_video_splits_sharing_a_store_collapse(env, capsys):
    _pt_split_tables(env.root)
    assert cli.main(["sync", "procthor_walks_objects", "train,val", "--split-version", "rtq-r160", "--dry-run"]) == 0
    assert env.s3fake.listed == [PT + "train/"]


def test_sync_video_all_needs_no_split_table(env, capsys):
    assert cli.main(["sync", "procthor-walks-objects", "all", "h264", "--dry-run"]) == 0
    assert sorted(env.s3fake.listed) == [PT + s + "/" for s in ("test", "train", "val")]


def test_sync_video_unpartitioned_store_with_res_fps(env, capsys):
    assert cli.main(["sync", "spatialvid-hq", "train", "--res", "456x256", "--fps", "15", "--dry-run"]) == 0
    (remote,) = env.s3fake.listed
    assert remote.endswith("spatialvid-hq-h265-456x256-15fps/")


def test_sync_video_from_master_and_check_hint(env, capsys, monkeypatch, tmp_path_factory):
    from visionlab.datasets.runtime_platform import MASTER_DIR_ENV_VAR

    _pt_split_tables(env.root)
    master = tmp_path_factory.mktemp("lab") / "master"
    src = master / "procthor-walks-objects-h264-160x120-val"
    src.mkdir(parents=True)
    for n, b in env.s3fake.remote(PT + "val/").items():
        (src / n).write_bytes(b)
    monkeypatch.setenv(MASTER_DIR_ENV_VAR, str(master))
    assert cli.main(["--no-color", "check", "procthor-walks-objects", "val"]) == 1
    hint = f"visionlab-datasets sync procthor-walks-objects val h264 --dest {env.root} --source {master}"
    assert hint in capsys.readouterr().out
    assert cli.main(hint.split()[1:]) == 0
    assert env.downloads == [] and cli.cache_sync.cache_intact(env.root / src.name)
    assert cli.main(["check", "procthor-walks-objects", "val"]) == 0


def test_sync_image_rejects_video_flags(env):
    with pytest.raises(SystemExit, match="video datasets"):
        cli.main(["sync", "in10", "val", "jpeg", "--res", "256"])

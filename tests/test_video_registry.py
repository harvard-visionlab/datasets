"""Offline tests for the video side of the registry: store ranking, clip selection, window sampling, pose interpolation."""
import numpy as np
import pandas as pd
import pytest

from visionlab.datasets.registry import get_config
from visionlab.datasets.video import camera_center, camera_centers, ego_motion, interpolate_poses, interpolate_poses_batched, relative_motion
from visionlab.datasets.video_dataset import VideoDataset, WindowSampler, _npy_rows, rank_stores, select_clips, store_part

STORES = get_config("spatialvid-hq").stores


def test_config_is_video():
    cfg = get_config("spatialvid-hq")
    assert cfg.is_video and not get_config("imagenet1k").is_video
    assert "v3" in cfg.splits and "person_carried_v0" in cfg.subsets
    assert cfg.metadata["default_subset"] in cfg.subsets          # load() filters to the population unless subset="all"


@pytest.mark.parametrize("rate,expected_fps", [(15, [15, 30, None]), (10, [30, None]), (5, [15, 30, None]), (30, [30, None]), (7.5, [15, 30, None]), (60, [None])])
def test_rank_stores_by_rate(rate, expected_fps):
    keys = rank_stores(STORES, "h265", "456x256", rate, None)
    assert [k[2] for k in keys] == expected_fps


def test_rank_stores_explicit_fps_and_errors():
    assert rank_stores(STORES, "h265", "640x360", 15, 30) == [("h265", "640x360", 30)]
    assert [k[2] for k in rank_stores(STORES, "h265", "456x256", None, None)] == [None, 30, 15]
    with pytest.raises(KeyError):
        rank_stores(STORES, "h265", "999x999", 15, None)
    with pytest.raises(KeyError):
        rank_stores(STORES, "h265", "456x256", 15, 24)
    with pytest.raises(ValueError):
        rank_stores({("h265", "456x256", 30): "s3://x/a"}, "h265", "456x256", 7, None)


def _tables():
    records = pd.DataFrame({"record_idx": np.arange(8), "clip_id": [f"c{i}" for i in range(8)], "duration_s": [3.0, 9.0, 12.0, 8.5, 15.0, 2.0, 10.0, 11.0], "fps": [30.0] * 8})
    split = pd.DataFrame({"clip_id": [f"c{i}" for i in range(7)], "split": ["train", "train", "val", "test", "train", "train", "val"],
                          "channel_id": ["A", "A", "B", "C", "A", "A", "B"], "carrier": ["walk", "rig", "walk", "walk", "walk", "walk", "walk"]})
    subset = pd.DataFrame({"clip_id": ["c0", "c1", "c2", "c3", "c4", "c6", "c7"], "record_idx": [99] * 7, "fps": [60.0] * 7, "duration_s": [-1.0] * 7,
                           "carrier": ["walk", "rig", "walk", "walk", "walk", "walk", "walk"]})
    return records, split, subset


def test_select_clips_split_subset_where():
    records, split, subset = _tables()
    train = select_clips(records, split, "train", subset, None, None, 0)
    assert train["clip_id"].tolist() == ["c0", "c1", "c4"]            # c5 not in subset
    assert train["record_idx"].tolist() == [0, 1, 4]                  # store record_idx wins over the subset's column
    assert train["fps"].tolist() == [30.0] * 3 and train["duration_s"].tolist() == [3.0, 9.0, 15.0]   # store fps / duration win, no _x/_y suffixes
    assert not [c for c in train.columns if c.endswith(("_x", "_y"))]
    allc = select_clips(records, split, "all", subset, None, None, 0)
    assert allc.loc[allc.clip_id == "c7", "split"].item() == "excluded"   # not in the split table
    walk = select_clips(records, split, "train", subset, "carrier == 'walk'", None, 0)
    assert walk["clip_id"].tolist() == ["c0", "c4"]
    assert select_clips(records, split, "test", None, None, None, 0)["clip_id"].tolist() == ["c3"]


def test_select_clips_channel_cap():
    records, split, subset = _tables()
    df = select_clips(records, split, "all", None, None, 0.3, 0)     # 7 clips in the split table -> cap 2 per channel
    assert df.groupby("channel_id").size().max() <= 2
    df2 = select_clips(records, split, "all", None, None, 0.3, 0)
    assert df["clip_id"].tolist() == df2["clip_id"].tolist()          # seeded
    with pytest.raises(ValueError):
        select_clips(records, None, "all", None, None, 0.3, 0)


def test_window_sampler_seeded_and_filters_short_clips():
    records, split, subset = _tables()
    ds = VideoDataset("x", ("h265", "456x256", None), None, None, records, "all", None, 15)
    ws = ds.window_sampler(window_s=8.0, anchors_per_clip=2, seed=1)
    assert set(ws.recs.tolist()) == {1, 2, 3, 4, 6, 7}                 # 3 s, 2 s clips dropped; 8.5 s kept (8 + 3/30 < 8.5)
    r1, t1 = ws.sample(0); r2, t2 = ws.sample(0); r3, t3 = ws.sample(1)
    assert len(r1) == 12 and np.array_equal(t1, t2) and not np.array_equal(t1, t3)
    assert (t1 >= 0).all() and (t1 + 8.0 <= np.repeat(ws.max_t0 + 8.0, 2) + 1e-6).all()


def _eval_ds(fps=None):
    records, _, _ = _tables()
    if fps is not None:
        records = records.assign(fps=fps)
    return VideoDataset("x", ("h265", "456x256", 15), None, None, records, "all", None, 15)


def test_window_sampler_T_uses_decoder_window_length():
    ds = _eval_ds()
    ws = ds.window_sampler(T=61)
    assert ws.window_s == pytest.approx(61 / 15)                       # T / rate, not (T - 1) / rate
    assert ds.window_sampler(T=61, rate_hz=30).window_s == pytest.approx(61 / 30)
    with pytest.raises(ValueError):
        ds.window_sampler()
    with pytest.raises(ValueError):
        ds.window_sampler(4.0, T=61)


class _Meta:                                                            # torchcodec VideoStreamMetadata stand-in
    def __init__(self, dur, fps):
        self.begin_stream_seconds, self.end_stream_seconds, self.duration_seconds, self.average_fps = 0.0, dur, dur, fps


@pytest.mark.parametrize("fps", [15.0, 14.985015, 23.976024, 16.666667, 30.0])
def test_windows_fit_slipstream_decoder(fps):
    """Every t0 the sampler (at its extreme) or eval_windows can produce is accepted by DecodeVideoWindow."""
    dec = pytest.importorskip("slipstream.decoders")
    stage = dec.DecodeVideoWindow(T=61, rate_hz=15, t0_key="t0", device="cpu")
    ds = _eval_ds(fps)
    ws = ds.window_sampler(T=61)
    recs, t0 = ds.eval_windows(T=61)
    dur = dict(zip(ds.indices, ds.clips.duration_s))
    for r, m in zip(ws.recs, ws.max_t0):                                # latest start the sampler can draw
        stage._times(_Meta(dur[r], fps), float(np.float32(m)), None)
    for r, t in zip(recs, t0):
        stage._times(_Meta(dur[r], fps), float(t), None)


def test_eval_windows_fixed_and_subset_invariant():
    ds = _eval_ds()
    recs, t0 = ds.eval_windows(T=61)
    assert set(recs.tolist()) == {1, 2, 3, 4, 6, 7}                     # 3 s and 2 s clips are shorter than 61/15 + margin
    r2, t2 = ds.eval_windows(T=61)
    assert np.array_equal(recs, r2) and np.array_equal(t0, t2)
    sub = VideoDataset("x", ds.store_key, None, None, ds.clips.iloc[[4, 2]], "all", None, 15)   # another subset / order
    rs, ts = sub.eval_windows(T=61)
    assert dict(zip(rs, ts)) == {r: t for r, t in zip(recs, t0) if r in (2, 4)}
    frames = t0.astype(np.float64) * 30.0 - 0.5
    assert np.allclose(frames, np.round(frames), atol=1e-3)            # mid-point of a stored frame
    mx = ds._max_t0(61 / 15, 3)[recs]
    assert (t0 >= 0).all() and (t0 <= mx + 1e-6).all()
    _, tv = ds.eval_windows(T=61, version="v1")
    assert not np.array_equal(t0, tv)
    # pinned: the v0 windows must never change (they are what val/test scores are compared on)
    assert t0.tolist() == pytest.approx(PINNED_EVAL_T0, abs=1e-6)


PINNED_EVAL_T0 = [1.85, 1.4166666, 0.25, 7.9166665, 5.75, 0.5833333]


def test_interpolate_poses_in_seconds():
    t_annot = np.array([0.0, 0.2, 0.4])
    poses = np.array([[0, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0, 1], [2, 0, 0, 0, 0, 0, 1]], np.float32)
    out = interpolate_poses(poses, t_annot, np.array([0.1, 0.3, 0.9]))
    assert np.allclose(out[:, 0], [0.5, 1.5, 2.0])                      # linear, clamped after the last annotation
    assert np.allclose(np.linalg.norm(out[:, 3:], axis=1), 1)


def _random_poses(rng, shape):
    q = rng.normal(size=shape + (4,)); q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return np.concatenate([rng.normal(size=shape + (3,)), q], axis=-1).astype(np.float32)


def test_ego_motion_matches_pairwise_reference():
    rng = np.random.default_rng(0)
    p = _random_poses(rng, (2, 5))                                       # [B=2, T=5, 7]
    d = ego_motion(p)
    assert d.shape == (2, 4, 6) and d.dtype == np.float32
    for b in range(2):
        for t in range(4):
            assert np.allclose(d[b, t], relative_motion(p[b, t], p[b, t + 1]), atol=1e-5)
    assert np.allclose(camera_centers(p)[1, 3], camera_center(p[1, 3]), atol=1e-6)
    assert np.allclose(ego_motion(np.repeat(p[:, :1], 3, axis=1)), 0)   # no motion → zero deltas (incl. the angle≈0 branch)


def test_ego_motion_forward_walk_is_positive_dz():
    # camera moving along its own +z (forward) with identity rotation: world->camera t = -c
    c = np.stack([np.zeros(6), np.zeros(6), np.arange(6) * 0.1], axis=1)
    p = np.concatenate([-c, np.tile([0, 0, 0, 1], (6, 1))], axis=1).astype(np.float32)
    d = ego_motion(p)
    assert np.allclose(d[:, 2], 0.1, atol=1e-6) and np.allclose(d[:, [0, 1, 3, 4, 5]], 0, atol=1e-6)


def test_poses_at_batched(monkeypatch):
    records, *_ = _tables()
    ds = VideoDataset("x", ("h265", "456x256", None), None, None, records, "all", None, 15)
    def annot_batch(recs):
        recs = np.asarray(recs, np.float64)
        P = np.zeros((len(recs), 2, 7)); P[:, 0, 0] = recs; P[:, 1, 0] = recs + 1; P[:, :, 6] = 1
        return P, np.tile([0.0, 1.0], (len(recs), 1)), np.full(len(recs), 2)
    monkeypatch.setattr(ds, "_annot_batch", annot_batch)
    out = ds.poses_at(np.array([3, 5]), np.array([[0.0, 0.5], [0.25, 1.0]]))
    assert out.shape == (2, 2, 7) and np.allclose(out[:, :, 0], [[3.0, 3.5], [5.25, 6.0]])


def test_interpolate_poses_batched_matches_per_record():
    rng = np.random.default_rng(0)
    B, T = 6, 40
    n = np.array([1, 2, 5, 17, 33, 90]); N = n.max()
    P = np.zeros((B, N, 7)); Ta = np.full((B, N), np.inf); t = np.empty((B, T))
    for b in range(B):
        Ta[b, : n[b]] = np.sort(rng.random(n[b])) * 10 if n[b] > 1 else [2.0]
        q = rng.normal(size=(n[b], 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
        P[b, : n[b]] = np.concatenate([rng.normal(size=(n[b], 3)), q], axis=1)
        t[b] = np.linspace(-1, 11, T)                                     # runs past both ends -> clamped
    out = interpolate_poses_batched(P, Ta, n, t)
    for b in range(B):
        ref = interpolate_poses(P[b, : n[b]], Ta[b, : n[b]], t[b])
        assert np.allclose(out[b], ref, atol=1e-6), b


def test_npy_rows_vectorised_and_fallback():
    import io
    arrs = [np.arange(k * 7, dtype="<f4").reshape(k, 7) for k in (1, 63, 90)]
    def pack(blobs):
        sizes = np.array([len(b) for b in blobs]); data = np.zeros((len(blobs), sizes.max()), np.uint8)
        for i, b in enumerate(blobs):
            data[i, : len(b)] = b
        return data, sizes
    def blob(a, version=None):
        buf = io.BytesIO(); np.lib.format.write_array(buf, a, version=version); return np.frombuffer(buf.getvalue(), np.uint8)
    data, sizes = pack([blob(a) for a in arrs])                            # uniform v1.0 headers -> strided view
    vals, n = _npy_rows(data, sizes, np.dtype("<f4"), 7)
    assert list(n) == [1, 63, 90] and all(np.array_equal(vals[i, : n[i]], arrs[i]) for i in range(3))
    data, sizes = pack([blob(arrs[0]), blob(arrs[1], version=(2, 0)), blob(arrs[2])])   # a v2.0 header -> np.load fallback
    vals, n = _npy_rows(data, sizes, np.dtype("<f4"), 7)
    assert list(n) == [1, 63, 90] and all(np.array_equal(vals[i, : n[i]], arrs[i]) for i in range(3))


@pytest.mark.parametrize("name", ["procthor-walks-objects", "procthor-walks-empty"])
def test_procthor_walks_configs(name):
    cfg = get_config(name)
    assert cfg.is_video and set(cfg.splits) == {"v1", "rtq-r160"} and not cfg.subsets
    assert rank_stores(cfg.stores, "h264", "160x120", None, None) == [("h264", "160x120", None)]
    assert set(cfg.stores[("h264", "160x120", None)]) == {"train", "val", "test"}
    m = cfg.metadata
    assert m["default_split_version"] in cfg.splits and m["default_subset"] is None
    assert m["num_train"] + m["num_val"] + m["num_test"] == m["num_records"] == 24_000
    assert m["window"]["starts"][-1] + m["window"]["len"] <= m["num_frames"]
    assert len(m["stats"]["rgb"]["mean"]) == 3


@pytest.mark.parametrize("name", ["procthor-goalwalks-objects", "procthor-goalwalks-empty"])
def test_procthor_goalwalks_configs(name):
    """Drop-in for procthor-walks: same stores/splits/window layout; 32 unplannable walks dropped."""
    cfg = get_config(name); walks = get_config(name.replace("goalwalks", "walks"))
    assert cfg.is_video and set(cfg.splits) == {"v1", "rtq-r160"} and not cfg.subsets
    assert set(cfg.stores) == {("h264", "160x120", None)} and set(cfg.stores[("h264", "160x120", None)]) == {"train", "val", "test"}
    m = cfg.metadata
    assert m["num_train"] + m["num_val"] + m["num_test"] == m["num_records"] == 24_000 - 32
    for k in ("num_frames", "window", "fps_convention", "default_split_version"):
        assert m[k] == walks.metadata[k]
    for part in ("rgb", "egomotion"):
        assert len(m["stats"][part]["mean"]) == len(m["stats"][part]["std"]) == 3


def test_procthor_goalwalks2_config():
    """procthor-goalwalks layout + pitches: 4-DoF ego stats whose first 3 columns are the 3-DoF ones; 211 dropped."""
    cfg = get_config("procthor-goalwalks2-objects"); gw = get_config("procthor-goalwalks-objects")
    assert cfg.is_video and set(cfg.splits) == {"v1", "rtq-r160"} and not cfg.subsets
    assert set(cfg.stores) == {("h264", "160x120", None)} and set(cfg.stores[("h264", "160x120", None)]) == {"train", "val", "test"}
    m = cfg.metadata
    assert m["num_train"] + m["num_val"] + m["num_test"] == m["num_records"] == 24_000 - 211
    for k in ("num_frames", "window", "fps_convention", "default_split_version"):
        assert m[k] == gw.metadata[k]
    assert m["capture_hz"] == 15
    s = m["stats"]
    assert len(s["rgb"]["mean"]) == len(s["rgb"]["std"]) == 3
    assert len(s["egomotion_4dof"]["mean"]) == len(s["egomotion_4dof"]["std"]) == 4
    assert tuple(s["egomotion"]["mean"]) == tuple(s["egomotion_4dof"]["mean"][:3])
    assert tuple(s["egomotion"]["std"]) == tuple(s["egomotion_4dof"]["std"][:3])


def test_procthor_goalwalks2_gaze_config():
    """goalwalks2 layout; camera = eye; head ego stats = goalwalks2's ego stats; fixations side file listed."""
    cfg = get_config("procthor-goalwalks2-gaze-objects"); gw2 = get_config("procthor-goalwalks2-objects")
    assert cfg.is_video and set(cfg.splits) == set(gw2.splits) and not cfg.subsets
    assert set(cfg.stores) == {("h264", "160x120", None)} and set(cfg.stores[("h264", "160x120", None)]) == {"train", "val", "test"}
    m = cfg.metadata
    for k in ("num_records", "num_train", "num_val", "num_test", "num_frames", "window", "fps_convention",
              "capture_hz", "default_split_version"):
        assert m[k] == gw2.metadata[k]
    s = m["stats"]
    assert tuple(s["egomotion"]["mean"]) == tuple(s["egomotion_4dof"]["mean"][:3])
    assert tuple(s["egomotion"]["std"]) == tuple(s["egomotion_4dof"]["std"][:3])
    assert s["egomotion_head_4dof"] == gw2.metadata["stats"]["egomotion_4dof"]     # same head poses as goalwalks2
    assert len(s["egomotion_body"]["mean"]) == len(s["egomotion_body"]["std"]) == 3
    f = m["files"]["fixations"]
    assert f["url"].endswith(f"{cfg.name}/index/fixations.parquet") and f["bytes"] > 0 and len(f["sha256"]) == 64


def test_procthor_goalwalks_gaze_config():
    """goalwalks layout + goalwalks2-gaze schema; head = body = goalwalks' ego (dpitch 0)."""
    cfg = get_config("procthor-goalwalks-gaze-objects"); gw = get_config("procthor-goalwalks-objects")
    g2 = get_config("procthor-goalwalks2-gaze-objects")
    assert cfg.is_video and set(cfg.splits) == set(gw.splits) and not cfg.subsets
    m = cfg.metadata
    for k in ("num_records", "num_train", "num_val", "num_test", "num_frames", "window", "fps_convention", "default_split_version"):
        assert m[k] == gw.metadata[k]
    assert set(m["stats"]) == set(g2.metadata["stats"]) and m["eye_in_head_limits_deg"] == g2.metadata["eye_in_head_limits_deg"]
    s = m["stats"]
    assert tuple(s["egomotion"]["mean"]) == tuple(s["egomotion_4dof"]["mean"][:3])
    assert s["egomotion_head_4dof"]["mean"][3] == s["egomotion_head_4dof"]["std"][3] == 0.0
    assert s["egomotion_body"]["mean"] == pytest.approx(gw.metadata["stats"]["egomotion"]["mean"], abs=1e-9)
    assert s["egomotion_body"]["std"] == pytest.approx(gw.metadata["stats"]["egomotion"]["std"], abs=1e-9)
    assert m["capture_hz"] == pytest.approx(11.304, abs=1e-3)
    assert m["files"]["fixations"]["url"].endswith(f"{cfg.name}/index/fixations.parquet")


def test_procthor_goalwalks_gaze_jit7_config():
    """Pairs walk for walk with goalwalks-gaze-objects: same layout, time base, head and body stats."""
    cfg = get_config("procthor-goalwalks-gaze-jit7"); go = get_config("procthor-goalwalks-gaze-objects")
    assert cfg.is_video and set(cfg.splits) == set(go.splits) and not cfg.subsets and set(cfg.stores) == set(go.stores)
    m = cfg.metadata
    for k in ("num_records", "num_train", "num_val", "num_test", "num_frames", "window", "fps_convention", "frame_ms",
              "capture_hz", "default_split_version", "eye_in_head_limits_deg", "base_dataset", "poses"):
        assert m[k] == go.metadata[k]
    s = m["stats"]
    assert set(s) == set(go.metadata["stats"]) and tuple(s["egomotion"]["mean"]) == tuple(s["egomotion_4dof"]["mean"][:3])
    assert s["egomotion_head_4dof"] == go.metadata["stats"]["egomotion_head_4dof"]
    assert s["egomotion_body"] == go.metadata["stats"]["egomotion_body"]
    assert m["gaze_policy"] == "jit_a7" and m["paired_dataset"] == go.name
    fx = m["files"]["fixations"]
    assert fx["url"].endswith(f"{cfg.name}/index/fixations.parquet") and fx["bytes"] > 0 and len(fx["sha256"]) == 64


def test_procthor_goalwalks_gaze_coord7_config():
    """Pairs walk for walk with goalwalks-gaze-objects: same layout, time base, head and body stats."""
    cfg = get_config("procthor-goalwalks-gaze-coord7"); go = get_config("procthor-goalwalks-gaze-objects")
    assert cfg.is_video and set(cfg.splits) == set(go.splits) and not cfg.subsets and set(cfg.stores) == set(go.stores)
    m = cfg.metadata
    for k in ("num_records", "num_train", "num_val", "num_test", "num_frames", "window", "fps_convention", "frame_ms",
              "capture_hz", "default_split_version", "eye_in_head_limits_deg", "base_dataset", "poses"):
        assert m[k] == go.metadata[k]
    s = m["stats"]
    assert set(s) == set(go.metadata["stats"]) and tuple(s["egomotion"]["mean"]) == tuple(s["egomotion_4dof"]["mean"][:3])
    assert s["egomotion_head_4dof"] == go.metadata["stats"]["egomotion_head_4dof"]
    assert s["egomotion_body"] == go.metadata["stats"]["egomotion_body"]
    assert m["gaze_policy"] == "coord_a7" and m["paired_dataset"] == go.name
    fx = m["files"]["fixations"]
    assert fx["url"].endswith(f"{cfg.name}/index/fixations.parquet") and fx["bytes"] > 0 and len(fx["sha256"]) == 64


def test_procthor_goalwalks2_gaze_nav_config():
    """Pairs walk for walk with goalwalks2-gaze-objects: same layout, head and body stats; nav_rf extras listed."""
    cfg = get_config("procthor-goalwalks2-gaze-nav"); g2 = get_config("procthor-goalwalks2-gaze-objects")
    assert cfg.is_video and set(cfg.splits) == set(g2.splits) and not cfg.subsets and set(cfg.stores) == set(g2.stores)
    m = cfg.metadata
    for k in ("num_records", "num_train", "num_val", "num_test", "num_frames", "window", "fps_convention", "capture_hz",
              "default_split_version", "eye_in_head_limits_deg", "base_dataset"):
        assert m[k] == g2.metadata[k]
    s = m["stats"]
    assert set(s) == set(g2.metadata["stats"])
    assert s["egomotion_head_4dof"] == g2.metadata["stats"]["egomotion_head_4dof"]
    assert s["egomotion_body"] == g2.metadata["stats"]["egomotion_body"]
    assert tuple(s["egomotion"]["mean"]) == tuple(s["egomotion_4dof"]["mean"][:3])
    assert m["gaze_policy"] == "nav_rf" and len(m["seg_classes"]) == 5 and m["target_kinds"][0] == "ahead"
    f = m["files"]["fixations"]
    assert f["url"].endswith(f"{cfg.name}/index/fixations.parquet") and f["bytes"] > 0 and len(f["sha256"]) == 64

def test_store_part_picks_folder_store():
    parts = {"train": "s3://b/x-train", "val": "s3://b/x-val", "test": "s3://b/x-test"}
    split = pd.DataFrame({"clip_id": ["train/h0/s0", "train/h1/s0", "val/h2/s0", "test/h3/s0", "val/h4/s0"],
                          "split": ["train", "val", "val_unseen", "test", "unused"]})
    assert store_part("s3://b/whole", split, "anything") == "s3://b/whole"
    assert store_part(parts, split, "train") == "s3://b/x-train"
    assert store_part(parts, split, "val") == "s3://b/x-train"          # rtq-r160 style: val walks live in the train folder
    assert store_part(parts, split, "val_unseen") == "s3://b/x-val"
    with pytest.raises(ValueError):
        store_part(parts, split, "all")
    mixed = split.assign(split=["train", "train", "train", "test", "unused"])
    with pytest.raises(ValueError):
        store_part(parts, mixed, "train")                                 # spans two parts


def test_spatialvid_ego_stats_per_subset():
    from visionlab.datasets import get_config

    m = get_config("spatialvid-hq").metadata
    ego = m["stats"]["egomotion_subsets"]
    assert set(ego) == {"person_carried_v0", "person_walking_v0"} <= set(get_config("spatialvid-hq").subsets)
    assert m["stats"]["egomotion"] is ego[m["default_subset"]]
    for e in ego.values():
        assert e["rate_hz"] == 15 and len(e["mean"]) == len(e["std"]) == 6
        assert e["mean"][2] > 0 and all(s > 0 for s in e["std"])        # walking forward: +dz on average


def test_spatialvid_methods_entry():
    """model-rearing `mr methods` reads metadata["methods"] = {"text", "refs"} and str.formats text with the metadata."""
    meta = get_config("spatialvid-hq").metadata
    m = meta["methods"]
    assert m["text"].format(**meta) == m["text"]                       # no template fields / stray braces
    assert all({"cite", "full"} <= set(r) for r in m["refs"]) and len(m["refs"]) == 2


def test_procthor_lossless_store_registered_for_val_unseen_only():
    from visionlab.datasets.video_dataset import _covered_splits
    for name in ("procthor-walks-objects", "procthor-walks-empty"):
        st = get_config(name).stores
        assert rank_stores(st, "lossless", "160x120", None, None) == [("lossless", "160x120", None)]
        assert set(st[("lossless", "160x120", None)]) == {"val"}
    # rtq-r160: val_unseen = first 400 val-folder walks; val = train-folder walks -> no lossless part
    split = pd.DataFrame({"clip_id": ["val/h0/s0", "val/h0/s1", "val/h1/s0", "train/h9/s0"],
                          "split": ["val_unseen", "val_unseen", "unused", "val"]})
    lossless = {"val": "s3://x/procthor-walks-objects-lossless-160x120-val_unseen"}
    assert store_part(lossless, split, "val_unseen").endswith("val_unseen")
    with pytest.raises(ValueError, match="spans store parts"):
        store_part(lossless, split, "val")
    records = pd.DataFrame({"clip_id": ["val/h0/s0", "val/h0/s1"]})            # the partial store's walks
    assert _covered_splits(records, split) == ["val_unseen"]


@pytest.mark.parametrize("name", ["procthor-routes-objects", "procthor-routes-empty"])
def test_procthor_routes_configs(name):
    from visionlab.datasets._configs.procthor_routes import ROUTES
    cfg = get_config(name)
    assert cfg.is_video and set(cfg.splits) == {"v1"}
    assert set(cfg.subsets) == {f"{r}_{t}" for r in ROUTES for t in (61, 121)} and len(cfg.subsets) == 14
    assert rank_stores(cfg.stores, "lossless", "160x120", None, None) == [("lossless", "160x120", None)]
    assert set(cfg.stores[("lossless", "160x120", None)]) == {"val"}
    m = cfg.metadata
    assert m["default_fmt"] == "lossless" and m["default_subset"] is None
    walks = get_config(name.replace("routes", "walks")).metadata["stats"]
    assert m["stats"]["rgb"] == walks["rgb"]                                # normalised as in procthor-walks training


def test_procthor_routes_records_give_one_eval_window_from_frame_0():
    """A route record holds T+4 frames at 30 fps: eval_windows(T) serves exactly one window, starting at frame 0;
    a 61-window record is too short for T=121."""
    n = np.array([65, 125, 65, 125])
    clips = pd.DataFrame({"record_idx": range(4), "clip_id": [f"val/house_00000/x_{i}" for i in range(4)],
                          "fps": 30.0, "num_frames": n, "duration_s": n / 30})
    ds = VideoDataset("x", ("lossless", "160x120", None), None, None, clips, "val", None, None)
    for T, want in ((61, [0, 2]), (121, [1, 3])):
        recs, t0 = ds.eval_windows(T=T, rate_hz=30)
        if T == 61:                                                         # 125-frame records also fit T=61: use a subset
            recs, t0 = recs[np.isin(recs, want)], t0[np.isin(recs, want)]
        assert recs.tolist() == want and np.allclose(t0, 0.5 / 30)

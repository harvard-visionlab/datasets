"""procthor-goalwalks2-gaze-objects (--variant goalwalks2, default; gaze.py render2), procthor-goalwalks2-gaze-nav
(--variant goalwalks2-nav; render2, nav_rf) and procthor-goalwalks-gaze-objects (--variant goalwalks; gaze.py render) stores, policy objects_in: the walks of the base dataset (procthor-goalwalks2-objects
/ procthor-goalwalks-objects: same records, order, clip_ids, splits) seen through a moving EYE. The record schema keeps
goalwalks2's fields with the camera's meaning (video = eye camera; headings / pitches = camera = eye), so goalwalks2
loaders work unchanged, and adds head, body and eye-in-head fields. datasets env (slipstream, av, torchcodec).

    python -m datasets.prep.procthor_routes.goalwalks2_gaze_build [--variant goalwalks] index --render <R> --work <W>
    python -m datasets.prep.procthor_routes.goalwalks2_gaze_build encode --work <W> --folder train --store-root <ST>
    python -m datasets.prep.procthor_routes.goalwalks2_gaze_build verify --work <W> --folder train --store-root <ST>
    python -m datasets.prep.procthor_routes.goalwalks2_gaze_build publish --work <W> --folder train --store-root <ST>

index: every procthor-goalwalks2-objects record (lab_storage records.parquet, store order) must have its render
<R>/<folder>/house_XXXXX/seed_S_objects_in.npz. Writes <W>/<dataset>/index/walks.parquet (goalwalks2's walk columns +
gaze columns), index/fixations.parquet (one row per fixation), splits/ (copied from procthor-goalwalks2-objects), and
<W>/stats_train.json: rgb; egomotion_4dof = CAMERA (dx, dy, dtheta, dpitch; procthor-walks convention from positions,
headings, pitches), egomotion = its first 3 columns; egomotion_head_4dof (head_headings, head_pitches); egomotion_body
(body_headings), over all train frame pairs.
Fields: video (eye frames; procthor_walks.common.encode_walk), positions float32[1000,2], headings / pitches float32[1000]
(camera = eye; habitat heading, pitch rad + = down), head_headings / head_pitches / head_rolls / body_headings
float32[1000], eye_in_head float32[1000,2] = (wrap(headings - head_headings), pitches - head_pitches) rad (+ yaw = eye
left of head, + pitch = down), saccade bool[1000], fixation_idx int16[1000], fps, num_frames, duration_s.
verify: mp4 metadata of every record, every float/bool/int field of EVERY record equals the render (float32), PSNR of
random 61-frame windows; checks that positions / head fields equal the base dataset's records.
goalwalks2-nav variant (procthor-goalwalks2-gaze-nav): the same walks under policy nav_rf (gaze.py: navigation targets
with floor release), plus per-frame seg_share float16[1000,5] (SEG_CLASSES shares of the eye frame) and target_kind
int8[1000] (index into NAV_KINDS); walks.parquet adds per-walk seg_share means.
goalwalks variant: the goalwalks camera has no separate head, so head_headings = body_headings = goalwalks' headings
(the planned body heading), head_pitches = head_rolls = 0; one frame = gaze.DT_MS = 88.5 ms (0.115 m at 1.3 m/s).
goalwalks-jit7 / goalwalks-coord7 variants (procthor-goalwalks-gaze-jit7 / -coord7): the goalwalks variant under policy
jit_a7 (head-locked out-and-back jumps, ~7 deg) / coord_a7 (coordinated eye-head-body gaze, ~7 deg target-to-target).
goalwalks-hw8v2nl / goalwalks-hw8v2nl-head variants (procthor-goalwalks-gaze-hw8v2nl / procthor-goalwalks-gaze-hw8v2nl-head):
the procthor-goalwalks-objects walk keys (same clip_ids, order, folders, splits) under policy hw8v2nLc (gaze.py render
--head-frames: hw8 novelty-biased route from the plan's start, re-timed body path + Nymeria head from hw8.motion, eye under
the hw8 eye policy). ONE render pass stores both camera views per walk; the eye store's video / headings / pitches are the
eye camera, the head store's are the head camera; every other field (positions, head_*, body_headings, eye_in_head,
saccade, fixation_idx) is identical in both. Body path and head are hw8's own, so positions / head fields are NOT the base
dataset's (verify checks clip_ids / order against the base and, for the head store, all non-camera fields against the
eye store). head_rolls = 0 (hw8 head has no roll).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..procthor_walks.common import ENCODE, FPS, H, N_STEPS, W, encode_walk, software_versions
from .goalwalks2_build import FOLDERS
from .goalwalks2_build import store_name as gw2_store
from .goalwalks_build import LAB_BASE, LEN_WINDOW, S3_BASE, _psnr, ego
from .goalwalks_build import store_name as gw_store

POLICY = "objects_in"
SEG_CLASSES = ("floor", "wall", "door", "furniture", "other")                        # = gaze.SEG_CLASSES
NAV_KINDS = ("ahead", "object", "path", "travel", "doorway", "obstacle", "junction")  # target_kind codes
YAW_LIM, PITCH_LIM = 40.0, (-20.0, 50.0)
VARIANTS = {   # dataset, base dataset, base store name, frames per second of simulated time, base fields to match exactly
    "goalwalks2": dict(dataset="procthor-goalwalks2-gaze-objects", base="procthor-goalwalks2-objects", base_store=gw2_store,
                       hz=15.0, same=(("positions", "positions"), ("head_headings", "headings"), ("head_pitches", "pitches")),
                       source="procthor_routes.gaze render2 (objects_in) on procthor-goalwalks2 plans"),
    "goalwalks2-nav": dict(dataset="procthor-goalwalks2-gaze-nav", base="procthor-goalwalks2-objects", base_store=gw2_store,
                           hz=15.0, same=(("positions", "positions"), ("head_headings", "headings"), ("head_pitches", "pitches")),
                           source="procthor_routes.gaze render2 (nav_rf) on procthor-goalwalks2 plans",
                           policy="nav_rf", extra=True),
    "goalwalks": dict(dataset="procthor-goalwalks-gaze-objects", base="procthor-goalwalks-objects",
                      base_store=lambda f: gw_store("objects", f), hz=1000.0 / (0.115 / 1.3 * 1000),
                      same=(("positions", "positions"), ("head_headings", "headings")),
                      source="procthor_routes.gaze render (objects_in) on procthor-goalwalks plans"),
    "goalwalks-jit7": dict(dataset="procthor-goalwalks-gaze-jit7", base="procthor-goalwalks-objects",
                           base_store=lambda f: gw_store("objects", f), hz=1000.0 / (0.115 / 1.3 * 1000),
                           same=(("positions", "positions"), ("head_headings", "headings")),
                           source="procthor_routes.gaze render (jit_a7) on procthor-goalwalks plans", policy="jit_a7"),
    "goalwalks-coord7": dict(dataset="procthor-goalwalks-gaze-coord7", base="procthor-goalwalks-objects",
                             base_store=lambda f: gw_store("objects", f), hz=1000.0 / (0.115 / 1.3 * 1000),
                             same=(("positions", "positions"), ("head_headings", "headings")),
                             source="procthor_routes.gaze render (coord_a7) on procthor-goalwalks plans", policy="coord_a7"),
    "goalwalks-hw8v2nl": dict(dataset="procthor-goalwalks-gaze-hw8v2nl", base="procthor-goalwalks-objects",
                             base_store=lambda f: gw_store("objects", f), hz=1000.0 / (0.115 / 1.3 * 1000), same=(),
                             source="procthor_routes.gaze render --head-frames (hw8v2nLc) on procthor-goalwalks plans; eye camera",
                             policy="hw8v2nLc", hw8=True, camera="eye", yaw_lim=46.5),
    "goalwalks-hw8v2nl-head": dict(dataset="procthor-goalwalks-gaze-hw8v2nl-head", base="procthor-goalwalks-objects",
                                  base_store=lambda f: gw_store("objects", f), hz=1000.0 / (0.115 / 1.3 * 1000), same=(),
                                  source="procthor_routes.gaze render --head-frames (hw8v2nLc) on procthor-goalwalks plans; head camera",
                                  policy="hw8v2nLc", hw8=True, camera="head", pair="goalwalks-hw8v2nl", yaw_lim=46.5),
}
VARIANT = "goalwalks2"; V = VARIANTS[VARIANT]; DATASET = V["dataset"]; CAPTURE_HZ = V["hz"]


def use(variant: str) -> None:
    global V, VARIANT, DATASET, CAPTURE_HZ, POLICY, FIELD_TYPES, ARRAYS
    VARIANT = variant; V = VARIANTS[variant]; DATASET = V["dataset"]; CAPTURE_HZ = V["hz"]; POLICY = V.get("policy", "objects_in")
    FIELD_TYPES = dict(BASE_FIELD_TYPES)
    if V.get("extra"):
        FIELD_TYPES.update(seg_share=f"float16[{N_STEPS},{len(SEG_CLASSES)}]", target_kind=f"int8[{N_STEPS}]")
    ARRAYS = [k for k, v in FIELD_TYPES.items() if "[" in v]


def store_name(folder: str) -> str:
    return f"{DATASET}-h264-160x120-{folder}"


def cam_key() -> str:
    """npz array holding this store's video: 'eye' (eye camera) or 'head' (hw8 --head-frames head camera)."""
    return V.get("camera", "eye")


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def fields_of(z) -> dict[str, np.ndarray]:
    """Record arrays (float32 etc.) from a render2 npz (goalwalks2) or a render npz (goalwalks: no travel_u / cam_h)."""
    from .thor import to_habitat
    if V.get("hw8"):                                                      # hw8 render: re-timed path, hw8 head, no roll
        cam_h = np.array([to_habitat(x, zz, q)[2] for (x, zz), q in zip(z["pos_u"], z["yaw_deg"])]).astype(np.float32)
        head_h = z["head_h"].astype(np.float32); body = z["body_h"]
        hp = np.radians(z["head_pitch_deg"]).astype(np.float32); roll = np.zeros(N_STEPS, np.float32)
    elif "cam_h" in z:
        body = np.array([to_habitat(x, zz, math.degrees(q))[2] for (x, zz), q in zip(z["pos_u"], z["travel_u"])])
        cam_h = z["cam_h"].astype(np.float32); head_h = z["head_h"].astype(np.float32)
        hp = z["pitch"].astype(np.float32); roll = z["roll"].astype(np.float32)
    else:                                                                  # goalwalks: head = body = planned heading
        cam_h = np.array([to_habitat(x, zz, q)[2] for (x, zz), q in zip(z["pos_u"], z["yaw_deg"])]).astype(np.float32)
        head_h = z["head_h"].astype(np.float32); body = head_h
        hp = roll = np.zeros(N_STEPS, np.float32)
    pitch = np.radians(z["pitch_deg"]).astype(np.float32)
    eih = np.stack([wrap(cam_h.astype(np.float64) - head_h), pitch.astype(np.float64) - hp], -1).astype(np.float32)
    out = {"positions": z["pos_h"].astype(np.float32), "headings": cam_h, "pitches": pitch, "head_headings": head_h,
           "head_pitches": hp, "head_rolls": roll, "body_headings": np.asarray(body).astype(np.float32),
           "eye_in_head": eih, "saccade": z["saccade"].astype(bool), "fixation_idx": z["fix_idx"].astype(np.int16)}
    if cam_key() == "head":                                               # head store: the camera is the head
        out["headings"], out["pitches"] = head_h, hp
    if V.get("extra"):
        tk = z["target_kind"].astype(str); code = {k: i for i, k in enumerate(NAV_KINDS)}
        bad = set(tk) - set(code)
        if bad:
            raise ValueError(f"unknown target kinds {bad}")
        out["seg_share"] = z["seg_share"].astype(np.float16)
        out["target_kind"] = np.array([code[k] for k in tk], np.int8)
    return out


def _scan(args) -> dict:
    clip_id, path, folder, hz, variant = args
    use(variant)
    z = np.load(path); rgb = z[cam_key()]
    if rgb.shape != (N_STEPS, H, W, 3):
        raise ValueError(f"{path}: {rgb.shape}")
    f = fields_of(z); x = rgb.reshape(-1, 3).astype(np.float64) / 255.0
    d = lambda k: f[k].astype(np.float64)
    e_cam = np.column_stack([ego(d("positions"), d("headings")), np.diff(d("pitches"))])
    e_head = np.column_stack([ego(d("positions"), d("head_headings")), np.diff(d("head_pitches"))])
    e_body = ego(d("positions"), d("body_headings"))
    eih = np.degrees(d("eye_in_head")); amp = z["amp_deg"][1:]; causes = z["causes"]
    fix_frames = np.diff(np.r_[z["fix_t"], N_STEPS])
    over = int((np.abs(eih[:, 0]) > V.get("yaw_lim", YAW_LIM) + 1e-3).sum() + ((eih[:, 1] < PITCH_LIM[0] - 1e-3) | (eih[:, 1] > PITCH_LIM[1] + 1e-3)).sum())
    row = dict(clip_id=clip_id, src_path=str(path), policy=POLICY, fixations=len(z["fix_t"]),
               fix_ms_mean=float(fix_frames.mean() * 1000 / hz), saccade_frames=int(z["saccade"].sum()),
               amp_deg_median=float(np.median(amp)) if len(amp) else 0.0, share_limit_forced=float(np.mean(causes[1:] == "limit")) if len(amp) else 0.0,
               eye_in_head_max_abs_yaw_deg=float(np.abs(eih[:, 0]).max()), eye_in_head_pitch_min_deg=float(eih[:, 1].min()),
               eye_in_head_pitch_max_deg=float(eih[:, 1].max()), frames_over_limit=over, mean_brightness=float(x.mean()))
    if V.get("hw8"):                                                      # hw8_gates.render_checks: per-walk maxima, zero violations
        from .gaze import POLICIES
        from .hw8_gates import render_checks
        gc = render_checks(z, POLICIES[POLICY], rgb, cam_key())
        row.update({f"gate_{k}": v for k, v in gc.items()}); row["gate_failed"] = int(gc["violations"] != "")
    if V.get("extra"):
        row.update({f"seg_{c}_mean": float(m) for c, m in zip(SEG_CLASSES, f["seg_share"].astype(np.float64).mean(0))})
    fx = pd.DataFrame(dict(clip_id=clip_id, fixation_idx=np.arange(len(z["fix_t"]), dtype=np.int16), frame=z["fix_t"].astype(np.int16),
                           kind=z["kinds"].astype(str), target_id=z["ids"].astype(str), cause=causes.astype(str),
                           amp_deg=z["amp_deg"].astype(np.float32), nearest_candidate_deg=z["a_near"].astype(np.float32),
                           target_x_u=z["targets"][:, 0].astype(np.float32), target_y_u=z["targets"][:, 1].astype(np.float32),
                           target_z_u=z["targets"][:, 2].astype(np.float32)))
    tr = folder == "train"
    return dict(row=row, fx=fx, rgb=(len(x), x.sum(0), (x ** 2).sum(0)) if tr else None,
                e=[(len(e), e.sum(0), (e ** 2).sum(0)) for e in (e_cam, e_head, e_body)] if tr else None)


def cmd_index(a) -> int:
    rec = pd.concat([pd.read_parquet(LAB_BASE / V["base_store"](f) / "records.parquet") for f in FOLDERS]).reset_index(drop=True)
    paths = [a.render / r.folder / r.house / f"seed_{r.seed}_{POLICY}.npz" for r in rec.itertuples()]
    miss = [str(p) for p in paths if not p.exists()]
    if miss:
        sys.exit(f"{len(miss)} walks not rendered, e.g. {miss[:3]}")
    jobs = [(c, p, f, CAPTURE_HZ, VARIANT) for c, p, f in zip(rec["clip_id"], paths, rec["folder"])]
    print(f"scanning {len(jobs)} walks, {a.workers} workers", flush=True)
    rows, fxs = [], []; n, s1, s2 = 0, np.zeros(3), np.zeros(3); acc = [[0, 0.0, 0.0] for _ in range(3)]
    with ProcessPoolExecutor(a.workers) as ex:
        for k, res in enumerate(ex.map(_scan, jobs, chunksize=8)):
            rows.append(res["row"]); fxs.append(res["fx"])
            if res["rgb"] is not None:
                c, s, ss = res["rgb"]; n += c; s1 += s; s2 += ss
                for q, (m, es, ess) in zip(acc, res["e"]):
                    q[0] += m; q[1] = q[1] + es; q[2] = q[2] + ess
            if k % 2000 == 0:
                print(f"  {k}/{len(jobs)} walks", flush=True)
    g = pd.DataFrame(rows)
    keep = rec.drop(columns=["record_idx", "walk_idx", "src_path", "mean_brightness"], errors="ignore")
    df = keep.merge(g, on="clip_id", how="left", validate="one_to_one")
    assert df["clip_id"].tolist() == rec["clip_id"].tolist()
    df.insert(0, "record_idx", range(len(df)))
    out = a.work / DATASET; (out / "index").mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "index" / "walks.parquet", index=False)
    pd.concat(fxs, ignore_index=True).to_parquet(out / "index" / "fixations.parquet", index=False)
    if (out / "splits").exists():
        shutil.rmtree(out / "splits")
    shutil.copytree(LAB_BASE / V["base"] / "splits", out / "splits")
    mean = s1 / n

    def ms(q):
        m = q[1] / q[0]; return {"mean": m.tolist(), "std": np.sqrt(q[2] / q[0] - m ** 2).tolist(), "steps": int(q[0])}
    cam, head, body = (ms(q) for q in acc)
    st = {"rgb": {"mean": mean.tolist(), "std": np.sqrt(s2 / n - mean ** 2).tolist(), "pixels": int(n)},
          "egomotion": {"mean": cam["mean"][:3], "std": cam["std"][:3], "steps": cam["steps"]}, "egomotion_4dof": cam,
          "egomotion_head_4dof": head, "egomotion_body": body, "counts": df["folder"].value_counts().to_dict(),
          "frames_over_limit": int(df["frames_over_limit"].sum()),
          "eye_in_head_max_abs_yaw_deg": float(df["eye_in_head_max_abs_yaw_deg"].max()),
          **({"gate_failed_walks": int(df["gate_failed"].sum()),
              "gate_max": {c[5:]: float(df[c].max()) for c in df if c.startswith("gate_") and c not in ("gate_violations", "gate_failed")}}
             if V.get("hw8") else {}),
          "gaze": {k: float(df[k].median()) for k in ("fix_ms_mean", "amp_deg_median", "share_limit_forced", "fixations")}}
    (a.work / "stats_train.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1), flush=True)
    bad = st["frames_over_limit"] + st.get("gate_failed_walks", 0)            # hw8: hw8_gates.render_checks, zero violations
    if bad:
        if V.get("hw8"):
            g_ = df[df["gate_failed"] == 1]
            vc = pd.Series([v for x in g_["gate_violations"] for v in x.split(",")]).value_counts().to_dict()
            print(f"gate violations: {vc}; e.g. {g_['src_path'].head(5).tolist()}", flush=True)
        (out / "index" / "walks.parquet").replace(out / "index" / "walks.FAILED.parquet")   # encode cannot start from it
        print(f"INDEX FAILED: {st['frames_over_limit']} frames over the eye limits, {st.get('gate_failed_walks', 0)} walks "
              f"failing the hw8 gates", flush=True)
    return 0 if bad == 0 else 1


BASE_FIELD_TYPES = {"video": "bytes", "positions": f"float32[{N_STEPS},2]", "headings": f"float32[{N_STEPS}]",
               "pitches": f"float32[{N_STEPS}]", "head_headings": f"float32[{N_STEPS}]", "head_pitches": f"float32[{N_STEPS}]",
               "head_rolls": f"float32[{N_STEPS}]", "body_headings": f"float32[{N_STEPS}]",
               "eye_in_head": f"float32[{N_STEPS},2]", "saccade": f"bool[{N_STEPS}]", "fixation_idx": f"int16[{N_STEPS}]",
               "fps": "float", "num_frames": "int", "duration_s": "float"}
FIELD_TYPES = dict(BASE_FIELD_TYPES)
ARRAYS = [k for k, v in FIELD_TYPES.items() if "[" in v]


class Source:
    def __init__(self, paths: list[str], out: Path):
        self.paths, self.out, self.variant = paths, out, VARIANT   # workers may be spawned: re-apply the variant there

    @property
    def cache_path(self) -> Path:
        return self.out

    @property
    def field_types(self) -> dict[str, str]:
        return dict(FIELD_TYPES)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        if VARIANT != self.variant:
            use(self.variant)
        z = np.load(self.paths[i]); fr = z[cam_key()]
        if fr.shape != (N_STEPS, H, W, 3):
            raise ValueError(f"{self.paths[i]}: {fr.shape}")
        return {"video": encode_walk(fr), **fields_of(z), "fps": float(FPS), "num_frames": N_STEPS, "duration_s": N_STEPS / FPS}


def _records(a, folder) -> pd.DataFrame:
    w = pd.read_parquet(a.work / DATASET / "index" / "walks.parquet")
    w = w[w["folder"] == folder].rename(columns={"record_idx": "walk_idx"}).reset_index(drop=True)
    w.insert(0, "record_idx", range(len(w)))
    return w


def cmd_encode(a) -> int:
    from slipstream.cache import OptimizedCache
    rec = _records(a, a.folder); store = a.store_root / store_name(a.folder)
    if store.exists() and any(store.iterdir()):
        sys.exit(f"{store} exists and is not empty; remove it to rebuild")
    print(f"{store.name}: encoding {len(rec):,} walks, {a.workers} workers, {ENCODE}", flush=True)
    t = time.perf_counter()
    cache = OptimizedCache.build(Source(rec["src_path"].tolist(), store), output_dir=store, verbose=True, num_workers=a.workers)
    if len(cache) != len(rec):
        sys.exit(f"store has {len(cache)} records, expected {len(rec)}")
    rec.to_parquet(store / "records.parquet", index=False)
    fx = pd.read_parquet(a.work / DATASET / "index" / "fixations.parquet")
    fx[fx["clip_id"].isin(set(rec["clip_id"]))].to_parquet(store / "fixations.parquet", index=False)
    vbytes = sum(p.stat().st_size for p in store.glob("video*") if p.is_file())
    sm = dict(dataset=DATASET, store=store.name, folder=a.folder, num_records=len(rec), cell="objects", policy=POLICY,
              source=V["source"], encode=ENCODE, **({"seg_classes": SEG_CLASSES, "target_kinds": NAV_KINDS} if V.get("extra") else {}),
              capture_hz=CAPTURE_HZ, fields=FIELD_TYPES, software=software_versions(), video_bytes=vbytes,
              encode_seconds=round(time.perf_counter() - t), built=time.strftime("%Y-%m-%dT%H:%M:%S"))
    (store / "store_manifest.json").write_text(json.dumps(sm, indent=1))
    print(f"BUILT {store.name}: {len(rec):,} records, video {vbytes / 1e9:.2f} GB", flush=True)
    return 0


def cmd_verify(a) -> int:
    import torch
    torch.set_num_threads(1)
    from slipstream.cache import OptimizedCache
    from torchcodec.decoders import VideoDecoder
    store = a.store_root / store_name(a.folder)
    cache = OptimizedCache.load(store, verbose=False); rec = pd.read_parquet(store / "records.parquet")
    base = LAB_BASE / V["base_store"](a.folder); gw = OptimizedCache.load(base, verbose=False)
    fails = [] if len(cache) == len(rec) == len(gw) else [f"store {len(cache)}, records {len(rec)}, base {len(gw)}"]
    if rec["clip_id"].tolist() != pd.read_parquet(base / "records.parquet")["clip_id"].tolist():
        fails.append(f"clip_ids / order differ from {V['base']}")

    def read(c, k, i):
        out = c.fields[k].load_batch(np.array([i], dtype=np.int64), parallel=False)
        return {q: np.array(v, copy=True) for q, v in out.items()}

    def blob(i):
        o = read(cache, "video", i)
        return bytes(o["data"][0][: int(o["sizes"][0])])

    def one(i):
        m = VideoDecoder(blob(i), seek_mode="exact").metadata
        if (m.num_frames, m.width, m.height) != (N_STEPS, W, H) or abs((m.average_fps or 0) - FPS) > 1e-3:
            return f"record {i}: {m.num_frames} frames {m.width}x{m.height} fps {m.average_fps}"
        f = fields_of(np.load(rec["src_path"][i]))
        for k in ARRAYS:                                                      # every array field, positions included
            if read(cache, k, i)["data"][0].tobytes() != f[k].tobytes():
                return f"record {i}: {k} differs from the render"
        for k, k2 in V["same"]:
            if read(cache, k, i)["data"][0].tobytes() != read(gw, k2, i)["data"][0].tobytes():
                return f"record {i}: {k} differs from {V['base']} {k2}"
        return None

    if V.get("pair"):                                                     # head store: same walks as the eye store
        pv = VARIANTS[V["pair"]]; ps_ = a.store_root / f"{pv['dataset']}-h264-160x120-{a.folder}"
        eye = OptimizedCache.load(ps_, verbose=False)
        if pd.read_parquet(ps_ / "records.parquet")["clip_id"].tolist() != rec["clip_id"].tolist():
            fails.append(f"clip_ids / order differ from {ps_.name}")
        cam_fields = {"video", "headings", "pitches"}
        for i in range(len(rec)):
            bad = [k for k in ARRAYS if k not in cam_fields and read(cache, k, i)["data"][0].tobytes() != read(eye, k, i)["data"][0].tobytes()]
            if bad:
                fails.append(f"record {i}: {bad} differ from {ps_.name}"); break
    with ThreadPoolExecutor(a.threads) as ex:
        fails += [r for r in ex.map(one, range(len(rec))) if r][:10]
    rng = np.random.default_rng(0); pick = rng.choice(len(rec), min(a.windows, len(rec)), replace=False)
    starts = rng.integers(0, 16, len(pick)) * 60

    def win(args):
        i, s0 = args
        got = VideoDecoder(blob(i), seek_mode="exact").get_frames_in_range(int(s0), int(s0) + LEN_WINDOW).data.permute(0, 2, 3, 1).numpy()
        return _psnr(got, np.load(rec["src_path"][i])[cam_key()][s0:s0 + LEN_WINDOW])

    with ThreadPoolExecutor(a.threads) as ex:
        ps = np.array(list(ex.map(win, zip(pick, starts))))
    if ps.mean() < 40 or ps.min() < 33:
        fails.append(f"PSNR mean {ps.mean():.2f} min {ps.min():.2f}")
    v = dict(ok=not fails, records=len(rec), fields_checked=len(rec), windows=len(ps), psnr_mean=float(ps.mean()),
             psnr_min=float(ps.min()), failures=fails, verified=time.strftime("%Y-%m-%dT%H:%M:%S"))
    sm = json.loads((store / "store_manifest.json").read_text()); sm["verify"] = v
    (store / "store_manifest.json").write_text(json.dumps(sm, indent=1))
    print("VERIFY " + ("OK " if v["ok"] else "FAILED ") + json.dumps(v), flush=True)
    return 0 if v["ok"] else 1


def cmd_publish(a) -> int:
    from . import goalwalks2_build as G
    G.DATASET = DATASET; G.store_name = store_name                     # same steps, this dataset's names
    return G.cmd_publish(a)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="goalwalks2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index"); i.add_argument("--render", type=Path, required=True); i.add_argument("--work", type=Path, required=True)
    i.add_argument("--workers", type=int, default=16)
    for name in ("encode", "verify", "publish"):
        p = sub.add_parser(name); p.add_argument("--work", type=Path, required=True)
        p.add_argument("--folder", choices=FOLDERS, required=True); p.add_argument("--store-root", type=Path, required=True)
        p.add_argument("--workers", type=int, default=16); p.add_argument("--threads", type=int, default=16)
        p.add_argument("--windows", type=int, default=256); p.add_argument("--s5cmd", default="s5cmd"); p.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv); use(a.variant)
    return {"index": cmd_index, "encode": cmd_encode, "verify": cmd_verify, "publish": cmd_publish}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

"""procthor-goalwalks2-objects stores from the goalwalks2 render (goalwalks2.py): procthor-walks / procthor-goalwalks
layout (h264 160x120 per folder, record schema, splits v1 + rtq-r160, 61-frame windows at the nominal 30 fps) plus a
per-frame `pitches` field. datasets env (slipstream, av, torchcodec) + scipy.

    python -m datasets.prep.procthor_routes.goalwalks2_build index  --plan <P> --render <RW> --reach <goalwalks_plan> --houses-root <src> --work <W> [--workers 16]
    python -m datasets.prep.procthor_routes.goalwalks2_build encode --work <W> --folder train --store-root <ST> [--workers 16]
    python -m datasets.prep.procthor_routes.goalwalks2_build verify --work <W> --folder train --store-root <ST> [--windows 256]
    python -m datasets.prep.procthor_routes.goalwalks2_build publish --work <W> --folder train --store-root <ST>

index: one pass over every rendered walk (parallel): <W>/<dataset>/index/walks.parquet (store order: folder, house,
seed; clip_id `<folder>/house_XXXXX/seed_SSSS`), splits/v1.parquet (folder), splits/rtq-r160.parquet (procthor-walks'
table, same clip_ids, minus walks absent here; listed in splits/dropped.json), and <W>/stats_train.json: RGB mean/std,
egomotion (dx, dy, dtheta; procthor-walks convention) and egomotion_4dof (+ dpitch_t = pitch_{t+1} - pitch_t, rad,
+ = further down) over all train frame pairs. House facts are copied from the procthor-goalwalks-objects records
(same houses); walk columns add goalwalks2's coverage / retrace (diversity()), median speed, goals and pitch range.
encode: video (procthor_walks.common.encode_walk: h264 yuv444p crf 10, GOP 60, container 30 fps = fps_convention; the
walks were simulated at 15 Hz, metadata capture_hz), positions float32[1000,2], headings float32[1000] (habitat
convention), pitches float32[1000] (rad, + = down), fps, num_frames, duration_s; records.parquet; store_manifest.json.
verify: as goalwalks_build (mp4 metadata of every record, PSNR of random 61-frame windows, positions / headings /
pitches of EVERY record equal the render, float32).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..procthor_walks.common import ENCODE, FPS, H, N_STEPS, W, encode_walk, software_versions
from .build import door_stats
from .goalwalks_build import LAB_BASE, LEN_WINDOW, S3_BASE, WALKS_RTQ, _psnr, ego

DATASET = "procthor-goalwalks2-objects"
FOLDERS = ("train", "val", "test")
CAPTURE_HZ = 15.0
HOUSE_COLS = ("source", "house_idx", "camera_height_m", "hfov_deg", "vfov_deg", "time_of_day", "skybox", "n_rooms",
              "room_types", "n_objects", "n_windows", "n_doors", "wall_materials", "floor_materials", "n_reachable",
              "walkable_m2", "ai2thor")


def store_name(folder: str) -> str:
    return f"{DATASET}-h264-160x120-{folder}"


def _scan(args) -> list[dict]:
    """One house: per-walk columns + RGB sums + ego rows (train only) from the render npz and plan."""
    folder, hi, seeds, render, plan, reach, polys = args
    from . import plan as P
    from .goalwalks2 import diversity
    h = P.House(np.load(reach / folder / f"house_{hi:05d}" / "reach.npy"))
    pz = np.load(plan / folder / f"house_{hi:05d}" / "plan.npz"); out = []
    for s in seeds:
        f = render / folder / f"house_{hi:05d}_seed_{s}.npz"; z = np.load(f); j = [int(x) for x in pz["seeds"]].index(s)
        rgb = z["rgb"]
        if rgb.shape != (N_STEPS, H, W, 3):
            raise ValueError(f"{f}: {rgb.shape}")
        x = rgb.reshape(-1, 3).astype(np.float64) / 255.0
        pos, head, pitch = (z[k].astype(np.float32).astype(np.float64) for k in ("pos_h", "head_h", "pitch"))
        e3 = ego(pos, head); e4 = np.column_stack([e3, np.diff(pitch)])
        d = diversity(h, pz["pos_u"][j], pz["psi_u"][j]); gf = z["goal_frames"]
        out.append(dict(
            clip_id=f"{folder}/house_{hi:05d}/seed_{s}", folder=folder, house=f"house_{hi:05d}", seed=int(s), src_path=str(f),
            motion="goal_directed_head", n_steps=N_STEPS, capture_hz=CAPTURE_HZ,
            path_m=float(np.linalg.norm(np.diff(z["pos_u"], axis=0), axis=1).sum()),
            speed_med_mps=float(np.median(np.linalg.norm(np.diff(z["pos_u"], axis=0), axis=1)) * CAPTURE_HZ),
            goals=int((gf >= 0).sum()), coverage=d["coverage"], retrace=d["retrace"],
            stalls=int((np.linalg.norm(np.diff(z["pos_u"], axis=0), axis=1) < 1e-6).sum()),
            pitch_min_rad=float(pitch.min()), pitch_max_rad=float(pitch.max()),
            door_crossings=door_stats(z["pos_u"], N_STEPS, polys)["door_crossings"],
            mean_brightness=float(x.mean()),
            _rgb=(len(x), x.sum(0), (x ** 2).sum(0)), _e4=e4 if folder == "train" else None))
    return out


def cmd_index(a) -> int:
    walks_rec = pd.concat([pd.read_parquet(LAB_BASE / f"procthor-goalwalks-objects-h264-160x120-{f}" / "records.parquet")
                           for f in FOLDERS])
    facts = walks_rec.drop_duplicates(["folder", "house"]).set_index(["folder", "house"])[list(HOUSE_COLS)]
    jobs = []
    for folder in FOLDERS:
        houses = json.load(gzip.open(a.houses_root / f"{folder}.json.gz", "rt"))
        for pj in sorted((a.plan / folder).glob("house_*/plan.json")):
            pm = json.loads(pj.read_text()); seeds = [w["seed"] for w in pm["walks"] if w["ok"]]
            if not seeds:
                continue
            hi = pm["house_idx"]
            miss = [s for s in seeds if not (a.render / folder / f"house_{hi:05d}_seed_{s}.npz").exists()]
            if miss:
                sys.exit(f"{folder} house {hi}: seeds {miss} planned but not rendered")
            polys = [np.array([[p["x"], p["z"]] for p in r["floorPolygon"]], float) for r in houses[hi]["rooms"]]
            jobs.append((folder, hi, seeds, a.render, a.plan, a.reach, polys))
    print(f"scanning {len(jobs)} houses, {a.workers} workers", flush=True)
    rows = []; n, s1, s2 = 0, np.zeros(3), np.zeros(3); e_n, e_s, e_ss = 0, np.zeros(4), np.zeros(4)
    with ProcessPoolExecutor(a.workers) as ex:
        for k, res in enumerate(ex.map(_scan, jobs, chunksize=4)):
            for r in res:
                c, s, ss = r.pop("_rgb"); e4 = r.pop("_e4")
                if r["folder"] == "train":
                    n += c; s1 += s; s2 += ss; e_n += len(e4); e_s += e4.sum(0); e_ss += (e4 ** 2).sum(0)
                rows.append(r)
            if k % 500 == 0:
                print(f"  {k}/{len(jobs)} houses", flush=True)
    df = pd.DataFrame(rows).sort_values(["folder", "house", "seed"], key=lambda c: c.map(FOLDERS.index) if c.name == "folder" else c)
    df = df.reset_index(drop=True)
    f = facts.reindex(pd.MultiIndex.from_frame(df[["folder", "house"]])).reset_index(drop=True)
    print(f"house facts missing for {int(f['house_idx'].isna().sum())} walks (houses absent from procthor-goalwalks)", flush=True)
    df = pd.concat([df, f], axis=1); df.insert(0, "record_idx", range(len(df)))
    out = a.work / DATASET; (out / "index").mkdir(parents=True, exist_ok=True); (out / "splits").mkdir(exist_ok=True)
    df.to_parquet(out / "index" / "walks.parquet", index=False)
    df[["clip_id"]].assign(split=df["folder"]).to_parquet(out / "splits" / "v1.parquet", index=False)
    rtq = pd.read_parquet(WALKS_RTQ)
    extra = set(df["clip_id"]) - set(rtq["clip_id"]); missing = sorted(set(rtq["clip_id"]) - set(df["clip_id"]))
    if extra:
        sys.exit(f"{len(extra)} clip_ids not in procthor-walks rtq-r160")
    rtq.set_index("clip_id").loc[df["clip_id"]].reset_index().to_parquet(out / "splits" / "rtq-r160.parquet", index=False)
    dropped = rtq[rtq["clip_id"].isin(missing)]
    (out / "splits" / "dropped.json").write_text(json.dumps(dropped.to_dict("records"), indent=1))
    mean = s1 / n; em = e_s / e_n
    st = {"rgb": {"mean": mean.tolist(), "std": np.sqrt(s2 / n - mean ** 2).tolist(), "pixels": int(n)},
          "egomotion": {"mean": em[:3].tolist(), "std": np.sqrt(e_ss / e_n - em ** 2)[:3].tolist(), "steps": int(e_n)},
          "egomotion_4dof": {"mean": em.tolist(), "std": np.sqrt(e_ss / e_n - em ** 2).tolist(), "steps": int(e_n)},
          "counts": df["folder"].value_counts().to_dict(), "dropped_walks": len(missing),
          "dropped_by_folder": dropped["clip_id"].str.split("/").str[0].value_counts().to_dict(),
          "diversity": {fo: {"coverage_mean": float(g["coverage"].mean()), "retrace_mean": float(g["retrace"].mean()),
                             "retrace_median": float(g["retrace"].median())} for fo, g in df.groupby("folder")}}
    (a.work / "stats_train.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1), flush=True)
    return 0


class Source:
    def __init__(self, paths: list[str], out: Path):
        self.paths, self.out = paths, out

    @property
    def cache_path(self) -> Path:
        return self.out

    @property
    def field_types(self) -> dict[str, str]:
        return {"video": "bytes", "positions": f"float32[{N_STEPS},2]", "headings": f"float32[{N_STEPS}]",
                "pitches": f"float32[{N_STEPS}]", "fps": "float", "num_frames": "int", "duration_s": "float"}

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        z = np.load(self.paths[i]); fr = z["rgb"]
        if fr.shape != (N_STEPS, H, W, 3):
            raise ValueError(f"{self.paths[i]}: {fr.shape}")
        return {"video": encode_walk(fr), "positions": z["pos_h"].astype(np.float32), "headings": z["head_h"].astype(np.float32),
                "pitches": z["pitch"].astype(np.float32), "fps": float(FPS), "num_frames": N_STEPS, "duration_s": N_STEPS / FPS}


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
    vbytes = sum(p.stat().st_size for p in store.glob("video*") if p.is_file())
    sm = dict(dataset=DATASET, store=store.name, folder=a.folder, num_records=len(rec), cell="objects",
              source="procthor_routes.goalwalks2 render", encode=ENCODE, capture_hz=CAPTURE_HZ,
              fields=Source([], store).field_types, software=software_versions(), video_bytes=vbytes,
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
    fails = [] if len(cache) == len(rec) else [f"store {len(cache)} records, records.parquet {len(rec)}"]
    if rec["clip_id"].tolist() != _records(a, a.folder)["clip_id"].tolist():
        fails.append("records.parquet order differs from the index")
    ff = {k: cache.fields[k] for k in ("video", "positions", "headings", "pitches")}

    def read(f, i):
        out = f.load_batch(np.array([i], dtype=np.int64), parallel=False)
        return {k: np.array(v, copy=True) for k, v in out.items()}

    def blob(i):
        o = read(ff["video"], i)
        return bytes(o["data"][0][: int(o["sizes"][0])])

    def one(i):
        m = VideoDecoder(blob(i), seek_mode="exact").metadata
        if (m.num_frames, m.width, m.height) != (N_STEPS, W, H) or abs((m.average_fps or 0) - FPS) > 1e-3:
            return f"record {i}: {m.num_frames} frames {m.width}x{m.height} fps {m.average_fps}"
        z = np.load(rec["src_path"][i])
        for fld, key in (("positions", "pos_h"), ("headings", "head_h"), ("pitches", "pitch")):
            if read(ff[fld], i)["data"][0].tobytes() != z[key].astype(np.float32).tobytes():
                return f"record {i}: {fld} differ"
        return None

    with ThreadPoolExecutor(a.threads) as ex:
        fails += [r for r in ex.map(one, range(len(rec))) if r][:10]
    rng = np.random.default_rng(0); pick = rng.choice(len(rec), min(a.windows, len(rec)), replace=False)
    starts = rng.integers(0, 16, len(pick)) * 60

    def win(args):
        i, s0 = args
        got = VideoDecoder(blob(i), seek_mode="exact").get_frames_in_range(int(s0), int(s0) + LEN_WINDOW).data.permute(0, 2, 3, 1).numpy()
        return _psnr(got, np.load(rec["src_path"][i])["rgb"][s0:s0 + LEN_WINDOW])

    with ThreadPoolExecutor(a.threads) as ex:
        ps = np.array(list(ex.map(win, zip(pick, starts))))
    if ps.mean() < 40 or ps.min() < 33:
        fails.append(f"PSNR mean {ps.mean():.2f} min {ps.min():.2f}")
    v = dict(ok=not fails, records=len(rec), poses_checked=len(rec), windows=len(ps), psnr_mean=float(ps.mean()),
             psnr_min=float(ps.min()), failures=fails, verified=time.strftime("%Y-%m-%dT%H:%M:%S"))
    sm = json.loads((store / "store_manifest.json").read_text()); sm["verify"] = v
    (store / "store_manifest.json").write_text(json.dumps(sm, indent=1))
    print("VERIFY " + ("OK " if v["ok"] else "FAILED ") + json.dumps(v), flush=True)
    return 0 if v["ok"] else 1


def cmd_publish(a) -> int:
    import subprocess
    store = a.store_root / store_name(a.folder); splits = a.work / DATASET / "splits"
    sm = json.loads((store / "store_manifest.json").read_text())
    if not (store / "manifest.json").exists() or not sm.get("verify", {}).get("ok"):
        sys.exit(f"{store}: not a finished, verified store")

    def run(cmd):
        print("+", " ".join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True)
    s3 = f"{S3_BASE}/{DATASET}"
    run(["rsync", "-a", "--chmod=Dg+rwxs,Fg+rw", f"{store}/", f"{LAB_BASE / store.name}/"])
    run(["mkdir", "-p", str(LAB_BASE / DATASET / "splits")])
    run(["rsync", "-a", "--chmod=Dg+rwxs,Fg+rw", f"{splits}/", f"{LAB_BASE / DATASET / 'splits'}/"])
    run([a.s5cmd, "sync", "--concurrency", "8", f"{store}/", f"{s3}/{store.name}/"])
    run([a.s5cmd, "sync", f"{splits}/", f"{s3}/splits/"])
    url = f"https://visionlab-datasets.s3.amazonaws.com/slipstream-cache/{DATASET}/{store.name}/manifest.json"
    if not a.dry_run:
        code = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", url], capture_output=True, text=True).stdout
        print(f"anonymous GET {url} -> HTTP {code} ({'private, OK' if code in ('403', '301') else 'CHECK ACLS'})", flush=True)
        if code not in ("403", "301"):
            return 1
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index")
    for k in ("plan", "render", "reach", "houses-root", "work"):
        i.add_argument(f"--{k}", type=Path, required=True)
    i.add_argument("--workers", type=int, default=16)
    for name in ("encode", "verify", "publish"):
        p = sub.add_parser(name); p.add_argument("--work", type=Path, required=True)
        p.add_argument("--folder", choices=FOLDERS, required=True); p.add_argument("--store-root", type=Path, required=True)
        p.add_argument("--workers", type=int, default=16); p.add_argument("--threads", type=int, default=16)
        p.add_argument("--windows", type=int, default=256); p.add_argument("--s5cmd", default="s5cmd"); p.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    return {"index": cmd_index, "encode": cmd_encode, "verify": cmd_verify, "publish": cmd_publish}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

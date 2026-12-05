"""spin_v3: furnished-room spins that separate object LAYOUT from object LOOK (tjepa-redux; George approved 2026-12-05).

Same renderer, camera, room, lighting and 181-yaw spin as spin_v2 rooms (ai2thor 5.0.0 CloudRendering, camera 1.454 m
at the room centre, yaw 45 -> 225 deg in 1 deg steps; Rupert Tawiah-Quashie's square room), on a fixed subset of 20 of
spin_v1's 162 wall materials (evenly spaced, so paint / texture walls keep their share):

  rearranged  arrangement A's furniture (same assets, original materials) in 8 layouts: layout 0 = A itself, 1-7 sampled
              collision-free (footprints >= 0.1 m apart, inside the room, >= 0.7 m from the camera, inside the spin's
              view; large pieces against a wall). Layout changes, look doesn't.
  reskinned   arrangement A's positions fixed, furniture re-skinned with RandomizeMaterials: variant 0 = original
              materials (ResetMaterials), 1-5 = draws whose object pixels differ from every earlier variant of that
              wall. Walls / floor / ceiling are untouched. Look changes, layout doesn't. RandomizeMaterials is not seedable
              and a new wall needs a new scene, so a variant is a fresh draw per wall: variant k is not the same skin on
              two walls. Per (wall, variant, object): mask-mean Lab over the spin.

Arrangement A here swaps spin_v2's shelf (Shelving_Unit_324_1, which RandomizeMaterials leaves unchanged) for
Shelving_Unit_313_1. The Painting is never changed by RandomizeMaterials: it stays fixed and is flagged, as is any other
object whose colour never changes across the variants.

Both sizes (160x120, 224x168) are rendered in one session: each wall / layout / variant is spun at 160x120, then at
224x168 (ChangeResolution, no reset, no re-randomising), so the two files pair frame by frame.

    python -m procthor_routes.spin_v3 preview --out <dir>
    python -m procthor_routes.spin_v3 render --part {rearranged,reskinned} --out <dir>
    python -m procthor_routes.spin_v3 merge --out <dir>
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from .spin_v2 import (ARR, R, ROOM, SIZES, SPIN_YAWS, VFOV, _sq, assets, first_asset, footprint, lab, obj, sheet,
                      walls_palette, write_part)

N_WALLS, N_LAYOUTS, N_VARIANTS = 20, 8, 6
SHELF = "Shelving_Unit_313_1"
CAM = (ROOM / 2, ROOM / 2)
GAP, CAM_CLEAR, MARGIN = 0.10, 0.70, 0.02
WALL_CATS = ("Dresser", "Bed", "ShelvingUnit", "Fridge")             # always against a wall
VIEW = (10.0, 260.0)                                                  # object-centre bearings the spin sees (hFOV 90)
MIN_MOVE = 1.0                                                        # mean object displacement vs every earlier layout, m
PROBE_YAWS = (60, 100, 140, 180, 220)
RGB_MIN, AB_MIN, TRIES = 12.0, 8.0, 15                                # spin_v2's distinctness rule, on the mean over objects
UNCHANGED_DE = 5.0                                                    # an object is "unchanged" if no variant moves it > this


def arrangement_a(A: dict) -> list[dict]:
    spec = [(c, SHELF if c == "ShelvingUnit" else a, x, z, f) for c, a, x, z, f in ARR["A"]]
    out = []
    for k, (cat, aid, x, z, f) in enumerate(spec):
        aid = aid or first_asset(cat, A)
        o = obj(cat, aid, x, z, f, A, y=1.6 if cat == "Painting" else None, k=k)
        if cat != "Painting":
            snap(o, A)
        out.append(o)
    return out


def snap(o, A):
    x0, x1, z0, z1 = footprint(o, A)
    o["position"]["x"] += max(MARGIN - x0, 0) - max(x1 - (ROOM - MARGIN), 0)
    o["position"]["z"] += max(MARGIN - z0, 0) - max(z1 - (ROOM - MARGIN), 0)


def bearing(x, z):
    return math.degrees(math.atan2(x - CAM[0], z - CAM[1])) % 360


def clashes(objs, A, gap=GAP):
    fl = [(o["id"], footprint(o, A)) for o in objs if not o["id"].startswith("Painting")]
    return [(a, b) for i, (a, p) in enumerate(fl) for b, q in fl[i + 1:]
            if p[0] - gap < q[1] and q[0] - gap < p[1] and p[2] - gap < q[3] and q[2] - gap < p[3]]


def cam_dist(fp):
    dx = max(fp[0] - CAM[0], 0, CAM[0] - fp[1]); dz = max(fp[2] - CAM[1], 0, CAM[1] - fp[3])
    return math.hypot(dx, dz)


def sample_layout(base: list[dict], A: dict, rng) -> list[dict] | None:
    """Place A's pieces one by one (largest first); None if a piece finds no spot in 400 tries."""
    placed = []
    order = sorted(base, key=lambda o: -A[o["assetId"]]["boundingBox"]["x"] * A[o["assetId"]]["boundingBox"]["z"])
    for o0 in order:
        cat = o0["id"].split("|")[0]; o = copy.deepcopy(o0); bb = A[o["assetId"]]["boundingBox"]; ok = False
        for _ in range(400):
            if cat == "Painting":                                    # on the x = 6 or z = 0 wall (both face the spin)
                w = rng.integers(2); t = rng.uniform(0.8, ROOM - 0.8)
                x, z, f = (ROOM - 0.02, t, 270) if w == 0 else (t, 0.02, 0)
                o["position"].update(x=float(x), z=float(z)); o["rotation"]["y"] = float(f)
                tall = [p for p in placed if A[p["assetId"]]["boundingBox"]["y"] > 1.2]
                ok = all(abs((p["position"]["z"] if w == 0 else p["position"]["x"]) - t) > 0.9 or
                         (footprint(p, A)[1] < ROOM - 0.8 if w == 0 else footprint(p, A)[2] > 0.8) for p in tall)
            else:
                if cat in WALL_CATS or rng.random() < 0.4:            # against a wall, front facing into the room
                    w = int(rng.integers(4)); t = rng.uniform(0.4, ROOM - 0.4); d = bb["z"] / 2 + MARGIN
                    x, z, f = [(t, d, 0), (ROOM - d, t, 270), (t, ROOM - d, 180), (d, t, 90)][w]
                else:
                    x, z, f = rng.uniform(0.5, ROOM - 0.5), rng.uniform(0.5, ROOM - 0.5), rng.uniform(0, 360)
                o["position"].update(x=float(x), z=float(z)); o["rotation"]["y"] = float(f % 360); snap(o, A)
                fp = footprint(o, A); b = bearing(o["position"]["x"], o["position"]["z"])
                ok = (cam_dist(fp) >= CAM_CLEAR and VIEW[0] <= b <= VIEW[1] and not clashes(placed + [o], A))
            if ok:
                break
        if not ok:
            return None
        placed.append(o)
    return sorted(placed, key=lambda o: o["id"])


def displacement(a, b):
    pa = {o["id"]: (o["position"]["x"], o["position"]["z"]) for o in a}
    return float(np.mean([math.dist(pa[o["id"]], (o["position"]["x"], o["position"]["z"])) for o in b]))


def layouts(A: dict, seed: int = 3) -> list[dict]:
    base = arrangement_a(A); out = [base]; rng = np.random.default_rng(seed); tries = 0
    if clashes(base, A, gap=0.0):
        print(f"arrangement A (v3): footprints overlap {clashes(base, A, gap=0.0)}", flush=True)
    while len(out) < N_LAYOUTS:
        tries += 1
        L = sample_layout(base, A, rng)
        if L is not None and min(displacement(p, L) for p in out) >= MIN_MOVE:
            out.append(L)
        if tries > 5000:
            raise RuntimeError("layout sampler: no luck")
    return out


def wall_subset(walls) -> list[int]:
    return [int(i) for i in np.linspace(0, len(walls) - 1, N_WALLS).round()]


def poses(objs) -> list[dict]:
    return [dict(id=o["id"], asset=o["assetId"], x=round(o["position"]["x"], 4), y=round(o["position"]["y"], 4),
                 z=round(o["position"]["z"], 4), yaw=round(o["rotation"]["y"], 2)) for o in objs]


def obj_masks(seg, c2id, ids):
    """id -> bool mask (object and its children, e.g. ...___0 parts)."""
    out = {}
    for col, oid in c2id.items():
        base = next((i for i in ids if oid == i or str(oid).startswith(i + "_")), None)
        if base is not None:
            m = np.all(seg == np.array(col[:3]), -1)
            out[base] = out.get(base, False) | m
    return out


def spin(r, ids, yaws=SPIN_YAWS):
    """One spin at the current size: frames, and per-object pixel sums / counts (for mask-mean colour)."""
    fr, s, n = [], {i: np.zeros(3) for i in ids}, {i: 0 for i in ids}
    for yaw in yaws:
        im, seg, c2id = r.shot(CAM[0], CAM[1], float(yaw)); fr.append(im)
        for i, m in obj_masks(seg, c2id, ids).items():
            if m.any():
                s[i] += im[m].astype(float).sum(0); n[i] += int(m.sum())
    return fr, s, n


def mean_lab(s, n, ids):
    return np.array([lab(s[i] / n[i]) if n[i] else [np.nan] * 3 for i in ids])


# ------------------------------------------------------------------------------------------------------------- render
def render_rearranged(r, sq, A, out, wall_idx, lays, yaws=SPIN_YAWS, tag=""):
    walls, mats, floor, ceil = walls_palette(sq)
    fr = {s: [] for s in SIZES}; meta = {s: {k: [] for k in ("wall_idx", "wall", "wall_kind", "layout", "yaw")} for s in SIZES}
    for wi in wall_idx:
        for li, L in enumerate(lays):
            h = sq.make_square_house(ROOM, mats[wi], floor, ceil); h["objects"] = copy.deepcopy(L); r.reset(h)
            for suf, wh in SIZES.items():
                r.res(*wh); f, _, _ = spin(r, [], yaws); fr[suf] += f
                for y in yaws:
                    for k, v in (("wall_idx", wi), ("wall", walls[wi]["name"]), ("layout", li), ("yaw", int(y)),
                                 ("wall_kind", "paint" if walls[wi]["name"] == "PureWhite" else "texture")):
                        meta[suf][k].append(v)
            r.res(*SIZES[""])
        print(f"rearranged: wall {wi} done", flush=True)
    for suf in SIZES:
        write_part(out / f"rearranged{tag}{suf}.h5", fr[suf], meta[suf],
                   attrs={"layouts": [poses(L) for L in lays], "walls": wall_idx})


def render_reskinned(r, sq, A, out, wall_idx, yaws=SPIN_YAWS, n_var=N_VARIANTS, tag=""):
    walls, mats, floor, ceil = walls_palette(sq); objs = arrangement_a(A); ids = [o["id"] for o in objs]
    fr = {s: [] for s in SIZES}; meta = {s: {k: [] for k in ("wall_idx", "wall", "wall_kind", "variant", "yaw")} for s in SIZES}
    labs = {s: np.full((len(wall_idx), n_var, len(ids), 3), np.nan) for s in SIZES}
    att = np.zeros((len(wall_idx), n_var), int); distinct = np.zeros((len(wall_idx), n_var), bool)
    for wn, wi in enumerate(wall_idx):
        h = sq.make_square_house(ROOM, mats[wi], floor, ceil); h["objects"] = copy.deepcopy(objs); r.reset(h); prev = []
        for vi in range(n_var):
            r.res(*SIZES[""])
            for a in range(1, (1 if vi == 0 else TRIES) + 1):         # draw, probe on 5 yaws, keep if distinct
                r.step(action="ResetMaterials" if vi == 0 else "RandomizeMaterials")
                _, s, n = spin(r, ids, PROBE_YAWS); rgb = np.array([s[i] / n[i] if n[i] else [np.nan] * 3 for i in ids])
                L = np.array([lab(c) if np.isfinite(c).all() else [np.nan] * 3 for c in rgb])
                ok = all(np.nanmean(np.linalg.norm(rgb - p, axis=1)) > RGB_MIN and
                         np.nanmean(np.linalg.norm(L[:, 1:] - pl[:, 1:], axis=1)) > AB_MIN for p, pl in prev)
                if ok or vi == 0:
                    break
            prev.append((rgb, L)); att[wn, vi] = a; distinct[wn, vi] = bool(ok or vi == 0)
            for suf, wh in SIZES.items():                              # the same draw at both sizes
                r.res(*wh); f, s, n = spin(r, ids, yaws); fr[suf] += f; labs[suf][wn, vi] = mean_lab(s, n, ids)
                for y in yaws:
                    for k, v in (("wall_idx", wi), ("wall", walls[wi]["name"]), ("variant", vi), ("yaw", int(y)),
                                 ("wall_kind", "paint" if walls[wi]["name"] == "PureWhite" else "texture")):
                        meta[suf][k].append(v)
            r.res(*SIZES[""])
        print(f"reskinned: wall {wi} done, attempts {att[wn].tolist()}", flush=True)
    d = np.linalg.norm(labs[""] - labs[""][:, :1], axis=-1)                  # dE vs variant 0, [wall, variant, object]
    unchanged = [i for k, i in enumerate(ids) if not np.nanmax(d[:, 1:, k]) > UNCHANGED_DE]
    for suf in SIZES:
        meta[suf]["object_lab"] = labs[suf]
        write_part(out / f"reskinned{tag}{suf}.h5", fr[suf], dict(meta[suf], variant_attempts=att, variant_distinct=distinct),
                   attrs={"objects": poses(objs), "object_ids": ids, "walls": wall_idx, "unchanged_objects": unchanged,
                          "object_lab": "[wall, variant, object, Lab]: mask-mean colour over the whole spin at this size",
                          "distinct": f"mean over objects: rgb L2 > {RGB_MIN} and Lab a*b* > {AB_MIN} vs every earlier variant "
                                      "of the same wall (5 probe yaws, 160x120)"})
    print(f"UNCHANGED {unchanged}", flush=True)
    return unchanged


def cmd_render(a) -> int:
    sq = _sq(); A = assets(); out = Path(a.out) / "parts"; out.mkdir(parents=True, exist_ok=True); r = R(sq.make_square_house())
    walls = walls_palette(sq)[0]; wi = wall_subset(walls)
    if a.part == "rearranged":
        render_rearranged(r, sq, A, out, wi, layouts(A))
    else:
        render_reskinned(r, sq, A, out, wi)
    print(f"PART_DONE {a.part}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------------------ preview
def plan_image(lays, A, px=60):
    """Top-down footprints per layout (one tile each; camera = black dot, spin's view = light wedge)."""
    cols = np.array([[228, 26, 28], [55, 126, 184], [77, 175, 74], [152, 78, 163], [255, 127, 0], [166, 86, 40],
                     [247, 129, 191], [100, 100, 100]], np.uint8)
    S = int(ROOM * px); tiles = []
    for L in lays:
        t = np.full((S, S, 3), 255, np.uint8); yy, xx = np.mgrid[0:S, 0:S]
        b = np.degrees(np.arctan2(xx / px - CAM[0], (S - yy) / px - CAM[1])) % 360
        t[(b >= 45) & (b <= 225)] = (235, 235, 235)
        for k, o in enumerate(L):
            x0, x1, z0, z1 = footprint(o, A)
            if o["id"].startswith("Painting"):
                x0, x1, z0, z1 = (x0 - 0.05, x1 + 0.05, z0 - 0.05, z1 + 0.05)
            t[max(S - int(z1 * px), 0):S - int(z0 * px), max(int(x0 * px), 0):int(x1 * px)] = cols[k % len(cols)]
        c = int(CAM[0] * px); t[S - c - 3:S - c + 3, c - 3:c + 3] = 0; t[:, :2] = t[:, -2:] = t[:2] = t[-2:] = 0
        tiles.append(t)
    return tiles


def cmd_preview(a) -> int:
    import imageio.v2 as iio
    sq = _sq(); A = assets(); out = Path(a.out); (out / "parts").mkdir(parents=True, exist_ok=True)
    r = R(sq.make_square_house()); walls = walls_palette(sq)[0]; wi = wall_subset(walls); lays = layouts(A)
    yaws = (45, 90, 135, 180, 225)
    meta = {"walls": [(i, walls[i]["name"]) for i in wi], "layouts": [poses(L) for L in lays],
            "layout_min_displacement_m": [round(min(displacement(p, L) for p in lays[:k]), 2) for k, L in enumerate(lays) if k]}
    iio.imwrite(out / "layouts_plan.png", sheet([plan_image(lays, A)], scale=1))
    pick = [wi[0], wi[7], wi[13]]                                   # a few walls for the sheets
    render_rearranged(r, sq, A, out / "parts", pick[:2], lays, yaws=yaws, tag="_preview")
    meta["unchanged_objects"] = render_reskinned(r, sq, A, out / "parts", pick, yaws=yaws, tag="_preview")
    import h5py
    for name, key, n in (("rearranged", "layout", N_LAYOUTS), ("reskinned", "variant", N_VARIANTS)):
        for suf in SIZES:
            with h5py.File(out / "parts" / f"{name}_preview{suf}.h5", "r") as f:
                fr = f["frames"][:]; rows = [list(fr[k:k + len(yaws)]) for k in range(0, len(fr), len(yaws))]
                iio.imwrite(out / f"{name}_sheet{suf}.png", sheet(rows, scale=2 if suf == "" else 1))
                if name == "reskinned":
                    meta[f"reskinned_object_lab{suf}"] = np.round(f["object_lab"][:], 1).tolist()
                    meta["reskinned_attempts"] = f["variant_attempts"][:].tolist()
                    meta["reskinned_distinct"] = f["variant_distinct"][:].tolist()
                    meta["object_ids"] = json.loads(f.attrs["object_ids"])
    meta["sheets"] = {"rearranged": f"rows = walls {pick[:2]} x layouts 0-7; cols = yaw 45/90/135/180/225",
                      "reskinned": f"rows = walls {pick} x variants 0-5 (0 = original); cols = yaw 45/90/135/180/225",
                      "layouts_plan": "top-down, x right, z up; grey wedge = what the spin faces; colours = objects in id order"}
    (out / "preview.json").write_text(json.dumps(meta, indent=1, default=str)); print("PREVIEW_DONE", flush=True)
    return 0


# -------------------------------------------------------------------------------------------------------------- merge
def cmd_merge(a) -> int:
    import h5py
    base = Path(a.out); parts = base / "parts"; fin = base / "final"; fin.mkdir(parents=True, exist_ok=True)
    for suf, (Wd, Hd) in SIZES.items():
        dst = fin / f"spin_v3{suf}.h5"; tmp = Path(str(dst) + ".tmp")
        with h5py.File(tmp, "w") as f:
            f.attrs["protocol"] = ("spin_v3 (datasets prep/procthor_routes/spin_v3.py): ai2thor 5.0.0 CloudRendering, third-party "
                                   f"camera 1.454 m at the room centre, vFOV {VFOV:.2f} (hFOV 90), {Wd}x{Hd}, yaw 45..225 deg in 1 deg "
                                   "steps; Rupert Tawiah-Quashie's 6 m square room / lighting (spin_v1); 20 of spin_v1's 162 walls")
            for name in ("rearranged", "reskinned"):
                with h5py.File(parts / f"{name}{suf}.h5", "r") as s:
                    g = f.create_group(name)
                    for k in s:
                        s.copy(k, g)
                    for k, v in s.attrs.items():
                        g.attrs[k] = v
        tmp.rename(dst); h = hashlib.sha256()
        with open(dst, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        (fin / f"spin_v3{suf}.h5.sha256").write_text(f"{h.hexdigest()}  {dst.name}\n")
        print(f"MERGED {dst} {dst.stat().st_size} bytes sha256 {h.hexdigest()}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preview").add_argument("--out", required=True)
    p = sub.add_parser("render"); p.add_argument("--out", required=True); p.add_argument("--part", required=True, choices=("rearranged", "reskinned"))
    sub.add_parser("merge").add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"preview": cmd_preview, "render": cmd_render, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

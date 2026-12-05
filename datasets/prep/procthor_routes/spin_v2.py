"""spin_v2 objects: ProcTHOR test stimuli for geometry vs texture (tjepa-redux; George approved previews 2026-12-05).

Three sets, rendered by the training renderer (ai2thor 5.0.0 CloudRendering, third-party camera 1.454 m, vFOV 73.74 =
hFOV 90, 160x120) in Rupert Tawiah-Quashie's synthetic square room (prj_habitat procthor_square_room.make_square_house:
spin_v1's lighting, floor and ceiling):

  rooms   Design 1: spin_v1's 162 wall materials x {empty, arrangement A, arrangement B}; the camera spins at the
          room centre, yaw 45 -> 225 deg in 1 deg steps (spin_v1). The arrangement is identical in every room; only
          the wall material differs. Objects are the most-fixated goalwalks2-gaze categories, mostly 2-5 m away.
  objects Design 2: one large object (Dresser, Chair, Bed, Sofa, Fridge, ArmChair, Desk, ShelvingUnit) in a neutral
          grey 10 m room; 4 views (camera orbit 0/30/60/90 deg from the object's front) x 4 material variants
          (0 = original via ResetMaterials, 1-3 = RandomizeMaterials draws; a draw whose object pixels are too close to
          an earlier variant's is redrawn). Distance per object (1.5-3 m) so the object spans a similar share of the
          image height; recorded.
  flat    Flat control: same-size-as-possible paintings swapped on a wall (asset swap; ai2thor 5.0.0 ignores
          per-object material overrides and RandomizeMaterials does not touch paintings), and a door on the wall
          under RandomizeMaterials (kept only if that changes it). Mask IoU vs variant 0 recorded.

RandomizeMaterials is not seedable and does not report what it applied: a variant is an index plus its object-mask
mean RGB. Preview (contact sheets + metadata json): render env (cd datasets/prep):

    python -m procthor_routes.spin_v2 preview --out <dir>
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

SPIN = Path("/n/holylabs/alvarez_lab/Users/rtawiahquashie/Projects/embodied_ai/prj_habitat/scripts/analysis/spin")
PALETTE = SPIN.parents[2] / "outputs/analysis/spin/wall_palette_162.json"
ASSETS = Path("/n/holylabs/alvarez_lab/Users/rtawiahquashie/envs/procthor/lib/python3.10/site-packages/procthor/databases/asset-database.json")
W, H = 160, 120
CAM_H = 1.454
VFOV = math.degrees(2 * math.atan(math.tan(math.radians(45)) * H / W))      # 73.74
ROOM = 6.0                                                                    # Design 1 room side (spin_v1)
D2_CATS = ("Dresser", "Chair", "Bed", "Sofa", "Fridge", "ArmChair", "Desk", "ShelvingUnit")
VIEWS = (0, 30, 60, 90)
FLAT_PAINTINGS = ("Wall_Decor_Painting_3V", "Wall_Decor_Painting_6", "Wall_Decor_Photo_3", "Wall_Decor_Painting_3")

# Design 1 arrangements: (category, assetId, x, z, facing). Facing = yaw (deg) the object's front points to (asset
# front = local +z); "wall" items are pushed against that wall. Camera at (3, 3); the spin sees everything except the
# -x/+z quadrant. Distances from the camera in comments.
ARR = {
    "A": [("Dresser", "Dresser_413_1", 5.75, 4.3, 270),        # x=6 wall, 3.0 m
          ("Bed", "Bed_13", 3.6, 1.1, 0),                     # headboard on z=0 wall, 2.0 m
          ("ShelvingUnit", "Shelving_Unit_324_1", 5.55, 0.35, 315),   # corner, 3.7 m
          ("ArmChair", "Armchair_230_1", 4.6, 2.9, 240),       # 1.6 m
          ("Chair", "RoboTHOR_office_chair_volmar", 1.9, 2.2, 45),   # 1.4 m
          ("Fridge", "Fridge_19", 5.6, 1.6, 270),              # x=6 wall, 2.9 m
          ("Painting", "Wall_Decor_Painting_1V", 5.98, 4.3, 270),     # above the dresser
          ("HousePlant", None, 1.0, 0.5, 45)],                # 3.2 m
    "B": [("Sofa", "Sofa_221_1", 5.5, 3.2, 270),               # x=6 wall, 2.5 m
          ("DiningTable", None, 2.3, 1.1, 0),                 # 2.0 m
          ("Chair", None, 1.3, 2.4, 45),                      # 1.8 m
          ("Desk", "Desk_323_1", 4.6, 0.4, 0),                # z=0 wall, 3.1 m
          ("TVStand", None, 5.6, 5.2, 225),                   # corner-ish, 3.4 m
          ("GarbageCan", None, 4.2, 1.9, 0),                  # 1.6 m
          ("Painting", "Wall_Decor_Photo_2", 3.0, 0.02, 0),   # z=0 wall, 3.0 m
          ("ArmChair", None, 0.6, 0.6, 45)],                  # 3.4 m
}


def _sq():
    sys.path.insert(0, str(SPIN))
    import procthor_square_room as sq
    return sq


def assets() -> dict:
    a = json.loads(ASSETS.read_text())
    return {x["assetId"]: dict(x, category=k) for k, v in a.items() for x in v}


def first_asset(cat: str, A: dict) -> str:
    return sorted(k for k, v in A.items() if v["category"] == cat)[0]


def obj(cat, asset_id, x, z, facing, A, y=None, k=0):
    bb = A[asset_id]["boundingBox"]
    return {"id": f"{cat}|1|{k}", "assetId": asset_id, "kinematic": True, "layer": "Procedural3",
            "position": {"x": float(x), "y": float(bb["y"] / 2 if y is None else y), "z": float(z)},
            "rotation": {"x": 0, "y": float(facing % 360), "z": 0}}


def footprint(o, A):
    bb = A[o["assetId"]]["boundingBox"]; r = math.radians(o["rotation"]["y"])
    hx = abs(math.cos(r)) * bb["x"] / 2 + abs(math.sin(r)) * bb["z"] / 2
    hz = abs(math.sin(r)) * bb["x"] / 2 + abs(math.cos(r)) * bb["z"] / 2
    return o["position"]["x"] - hx, o["position"]["x"] + hx, o["position"]["z"] - hz, o["position"]["z"] + hz


def arrangement(name: str, A: dict) -> list[dict]:
    out = []
    for k, (cat, aid, x, z, f) in enumerate(ARR[name]):
        aid = aid or first_asset(cat, A)
        y = 1.6 if cat == "Painting" else None
        o = obj(cat, aid, x, z, f, A, y=y, k=k)
        if cat != "Painting":                                    # keep inside the room (snap against walls)
            x0, x1, z0, z1 = footprint(o, A)
            o["position"]["x"] += max(0.02 - x0, 0) - max(x1 - (ROOM - 0.02), 0)
            o["position"]["z"] += max(0.02 - z0, 0) - max(z1 - (ROOM - 0.02), 0)
        out.append(o)
    fl = [footprint(o, A) for o in out if not o["id"].startswith("Painting")]
    clash = [(i, j) for i in range(len(fl)) for j in range(i + 1, len(fl))
             if fl[i][0] < fl[j][1] and fl[j][0] < fl[i][1] and fl[i][2] < fl[j][3] and fl[j][2] < fl[i][3]]
    if clash:
        print(f"arrangement {name}: footprints overlap {clash}", flush=True)
    return out


class R:
    """One controller; shots with a third-party camera."""

    def __init__(self, house):
        from ai2thor.controller import Controller
        from ai2thor.platform import CloudRendering
        self.c = Controller(scene=house, platform=CloudRendering, width=W, height=H, gridSize=0.25, snapToGrid=False,
                            renderImage=False, renderInstanceSegmentation=True, makeAgentsVisible=False)
        self.cam = None

    def reset(self, house):
        self.c.reset(scene=house); self.c.step(action="PausePhysicsAutoSim"); self.cam = None; self.wh = None
        self.res(*getattr(self, "want", (W, H)))                    # size after reset is not trusted: set it again

    def res(self, w, h):
        """Render size of later shots (scene and materials kept: ChangeResolution, no reset)."""
        self.want = (w, h)
        if getattr(self, "wh", None) != (w, h):
            self.step(action="ChangeResolution", x=int(w), y=int(h)); self.wh = (w, h)

    def step(self, **a):
        ev = self.c.step(**a)
        if not ev.metadata["lastActionSuccess"]:
            raise RuntimeError(f"{a['action']}: {ev.metadata.get('errorMessage', '')[:300]}")
        return ev

    def shot(self, x, z, yaw, pitch=0.0, y=CAM_H):
        pos, rot = dict(x=float(x), y=float(y), z=float(z)), dict(x=float(pitch), y=float(yaw), z=0.0)
        if self.cam is None:
            ev = self.c.step(action="AddThirdPartyCamera", position=pos, rotation=rot, fieldOfView=VFOV)
            self.cam = len(ev.third_party_camera_frames) - 1
        else:
            ev = self.c.step(action="UpdateThirdPartyCamera", thirdPartyCameraId=self.cam, position=pos, rotation=rot)
        want = getattr(self, "want", (W, H))
        if ev.third_party_camera_frames[self.cam].shape[:2] != (want[1], want[0]):          # camera kept its old size
            ev = self.c.step(action="AddThirdPartyCamera", position=pos, rotation=rot, fieldOfView=VFOV)
            self.cam = len(ev.third_party_camera_frames) - 1
            if ev.third_party_camera_frames[self.cam].shape[:2] != (want[1], want[0]):
                raise RuntimeError(f"frame {ev.third_party_camera_frames[self.cam].shape} != {want}")
        return (ev.third_party_camera_frames[self.cam][..., :3].copy(),
                ev.third_party_instance_segmentation_frames[self.cam][..., :3].copy(), ev.color_to_object_id)


def mask(seg, c2id, oid):
    m = np.zeros(seg.shape[:2], bool)
    for col, i in c2id.items():
        if i == oid:
            m |= np.all(seg == np.array(col[:3]), -1)
    return m


def look(cam_xz, target):
    dx, dz = target[0] - cam_xz[0], target[2] - cam_xz[1]; dy = target[1] - CAM_H
    return math.degrees(math.atan2(dx, dz)), -math.degrees(math.atan2(dy, math.hypot(dx, dz)))   # yaw, pitch (+ = down)


def sheet(rows, scale=2, gap=4):
    H, W = rows[0][0].shape[:2]
    nc = max(len(r) for r in rows); out = np.full((len(rows) * (H * scale + gap), nc * (W * scale + gap), 3), 255, np.uint8)
    for i, r in enumerate(rows):
        for j, im in enumerate(r):
            y, x = i * (H * scale + gap), j * (W * scale + gap)
            out[y:y + H * scale, x:x + W * scale] = np.repeat(np.repeat(im, scale, 0), scale, 1)
    return out


def preview_rooms(r, sq, A, out):
    pal = json.loads(PALETTE.read_text()); walls = pal["walls"]; meta = {"rooms": []}
    pick = [i for i, w in enumerate(walls) if w["name"] != "PureWhite"][::40][:3] + [i for i, w in enumerate(walls) if w["name"] == "PureWhite"][::14][:3]
    floor = sq.material(pal["floor"]["name"]); ceil = sq.material(pal["ceiling"]["name"], tuple(pal["ceiling"]["color"][k] for k in "rgb"))
    rows = []
    for arr in ("empty", "A", "B"):
        objs = [] if arr == "empty" else arrangement(arr, A)
        for i in pick:
            w = walls[i]; wm = sq.material(w["name"], tuple(w["color"][k] for k in "rgb") if w.get("color") else None)
            h = sq.make_square_house(ROOM, wm, floor, ceil); h["objects"] = copy.deepcopy(objs); r.reset(h)
            row = [r.shot(ROOM / 2, ROOM / 2, yaw)[0] for yaw in (45, 90, 135, 180, 225)]
            rows.append(row); meta["rooms"].append(dict(arrangement=arr, wall_idx=i, wall=w["name"]))
        meta[f"objects_{arr}"] = objs
    import imageio.v2 as iio
    iio.imwrite(out / "rooms_sheet.png", sheet(rows)); meta["cols"] = "yaw 45, 90, 135, 180, 225"
    return meta


def preview_objects(r, sq, A, out, target_frac=0.35):
    S = 10.0; grey = sq.material("PureWhite", (0.55, 0.55, 0.55))
    base = sq.make_square_house(S, grey, sq.material("PureWhite", (0.45, 0.45, 0.45)), sq.material("PureWhite"))
    rows, meta = [], []
    for cat in D2_CATS:
        for aid in sorted(k for k, v in A.items() if v["category"] == cat):   # first asset RandomizeMaterials changes
            o = obj(cat, aid, S / 2, S / 2, 0, A); h = copy.deepcopy(base); h["objects"] = [o]; r.reset(h)
            yaw, pitch = look((S / 2, S / 2 + 2.25), (S / 2, A[aid]["boundingBox"]["y"] / 2, S / 2))
            im0, seg, c2id = r.shot(S / 2, S / 2 + 2.25, yaw, pitch); m = mask(seg, c2id, o["id"]); mus = []
            for _ in range(3):
                r.step(action="RandomizeMaterials"); im = r.shot(S / 2, S / 2 + 2.25, yaw, pitch)[0]
                mus.append(np.abs(im[m].astype(float).mean(0) - im0[m].astype(float).mean(0)).max() if m.any() else 0)
            if max(mus) > 12:
                break
            print(f"{cat}: {aid} not changed by RandomizeMaterials, next asset", flush=True)
        o = obj(cat, aid, S / 2, S / 2, 0, A); h = copy.deepcopy(base); h["objects"] = [o]
        r.reset(h); bb = A[aid]["boundingBox"]; ctr = (S / 2, bb["y"] / 2, S / 2)

        def views(d):
            ims = []
            for v in VIEWS:
                cx, cz = S / 2 + d * math.sin(math.radians(v)), S / 2 + d * math.cos(math.radians(v))
                yaw, pitch = look((cx, cz), ctr); ims.append(r.shot(cx, cz, yaw, pitch))
            return ims
        _, seg, c2id = views(2.25)[0]; m = mask(seg, c2id, o["id"])
        rows_px = np.where(m.any(1))[0]; frac = (np.ptp(rows_px) + 1) / H if len(rows_px) else 0.0
        d = float(np.clip(2.25 * frac / target_frac, 1.5, 3.0)) if frac else 2.25
        rec = dict(category=cat, asset=aid, distance_m=round(d, 3), height_frac_at_2_25m=round(float(frac), 3), variants=[])
        means, row = [], []
        for vi in range(4):
            for attempt in range(10):
                r.step(action="ResetMaterials" if vi == 0 else "RandomizeMaterials")
                ims = views(d); m0 = mask(ims[0][1], ims[0][2], o["id"])
                mu = ims[0][0][m0].mean(0) if m0.any() else np.zeros(3)
                if vi == 0 or min(np.linalg.norm(mu - q) for q in means) > 12:
                    break
            masks = [mask(s, c, o["id"]) for _, s, c in ims]
            rec["variants"].append(dict(variant=vi, attempts=attempt + 1, mask_mean_rgb=[round(float(x), 1) for x in mu],
                                        mask_px=[int(x.sum()) for x in masks]))
            means.append(mu); row += [im for im, _, _ in ims]
        rows.append(row); meta.append(rec); print(json.dumps(rec), flush=True)
    import imageio.v2 as iio
    iio.imwrite(out / "objects_sheet.png", sheet(rows))
    return {"objects": meta, "cols": "material variant 0..3 x view 0/30/60/90 deg (4 columns per variant)"}


def preview_flat(r, sq, A, out):
    S = 6.0; wm = sq.material("PureWhite", (0.6, 0.6, 0.6)); rows, meta = [], {"paintings": [], "door": {}}
    base = sq.make_square_house(S, wm, sq.material("DarkWoodFloors"), sq.material("PureWhite"))
    views = (0, 20, 40, 60)                                                     # 90 would be edge-on
    m_ref = []
    for aid in FLAT_PAINTINGS:
        o = obj("Painting", aid, S - 0.02, S / 2, 270, A, y=1.6); h = copy.deepcopy(base); h["objects"] = [o]; r.reset(h)
        row, ious = [], []
        for k, v in enumerate(views):
            cx, cz = S - 0.02 - 1.75 * math.cos(math.radians(v)), S / 2 + 1.75 * math.sin(math.radians(v))
            yaw, pitch = look((cx, cz), (S - 0.02, 1.6, S / 2)); im, seg, c2id = r.shot(cx, cz, yaw, pitch); m = mask(seg, c2id, o["id"])
            if aid == FLAT_PAINTINGS[0]:
                m_ref.append(m)
            ious.append(round(float((m & m_ref[k]).sum() / max((m | m_ref[k]).sum(), 1)), 3)); row.append(im)
        rows.append(row); meta["paintings"].append(dict(asset=aid, size=A[aid]["boundingBox"], mask_iou_vs_first=ious))
    # door on the x = S wall, seen from inside, under RandomizeMaterials
    wid = f"wall|1|{S:.2f}|{S:.2f}|{S:.2f}|{0:.2f}"; eid = f"wall|exterior|{S:.2f}|{S:.2f}|{S:.2f}|{0:.2f}"
    dA = A["Doorway_6"]["boundingBox"]; along = S / 2
    door = {"id": "door|1|1", "room0": "room|1", "room1": "room|1", "wall0": wid, "wall1": eid, "assetId": "Doorway_6",
            "openable": True, "openness": 0,
            "holePolygon": [{"x": along - dA["x"] / 2, "y": 0, "z": 0}, {"x": along + dA["x"] / 2, "y": dA["y"], "z": 0}],
            "assetPosition": {"x": along, "y": dA["y"] / 2, "z": 0}}
    h = copy.deepcopy(base); h["doors"] = [door]
    try:
        r.reset(h); row, ims = [], []
        for vi in range(4):
            r.step(action="ResetMaterials" if vi == 0 else "RandomizeMaterials")
            yaw, pitch = look((S - 2.0, S / 2), (S, 1.05, S / 2)); im, seg, c2id = r.shot(S - 2.0, S / 2, yaw, pitch)
            m = mask(seg, c2id, "door|1|1"); ims.append((im, m)); row.append(im)
        m0 = ims[0][1]
        meta["door"] = dict(asset="Doorway_6", mask_px=int(m0.sum()),
                            change_in_door=[round(float(np.abs(a.astype(int) - ims[0][0].astype(int)).mean(-1)[m0].mean()), 2) if m0.any() else None for a, _ in ims],
                            change_outside=[round(float(np.abs(a.astype(int) - ims[0][0].astype(int)).mean(-1)[~m0].mean()), 2) for a, _ in ims])
        rows.append(row)
    except Exception as e:
        meta["door"] = {"error": repr(e)[:400]}
    import imageio.v2 as iio
    iio.imwrite(out / "flat_sheet.png", sheet(rows)); meta["cols"] = "views 0/20/40/60 deg (paintings); door: variant 0..3"
    return meta


# ----------------------------------------------------------------------------------------------- full render (v2)
ARRS = ("empty", "A", "B")
SPIN_YAWS = np.arange(45, 226)                                   # 181 yaws, 1 deg (spin_v1)
N_ASSETS = 5
SMALL = ("Chair", "Dresser")                                     # may come to 1.2 m
RGB_MIN, AB_MIN, TRIES = 12.0, 8.0, 25
SIZES = {"": (160, 120), "_168x224": (224, 168)}                 # part / file suffix -> (W, H); same 4:3, same FOV


def lab(rgb):
    """CIE Lab (D65) of an sRGB colour given 0-255."""
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]) @ c
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def walls_palette(sq):
    pal = json.loads(PALETTE.read_text())
    floor = sq.material(pal["floor"]["name"]); ceil = sq.material(pal["ceiling"]["name"], tuple(pal["ceiling"]["color"][k] for k in "rgb"))
    mats = [sq.material(w["name"], tuple(w["color"][k] for k in "rgb") if w.get("color") else None) for w in pal["walls"]]
    return pal["walls"], mats, floor, ceil


def write_part(path, frames, meta: dict, masks=None, attrs=None):
    import h5py
    tmp = Path(str(path) + ".tmp")
    with h5py.File(tmp, "w") as f:
        fr = np.asarray(frames, np.uint8); h, w = fr.shape[1:3]
        f.create_dataset("frames", data=fr, compression="gzip", compression_opts=4, chunks=(1, h, w, 3))
        if masks is not None:
            f.create_dataset("masks", data=np.asarray(masks, bool), compression="gzip", compression_opts=4, chunks=(1, h, w))
        for k, v in meta.items():
            v = np.asarray(v)
            f.create_dataset(k, data=v.astype("S128") if v.dtype.kind in "UO" else v)
        for k, v in (attrs or {}).items():
            f.attrs[k] = v if isinstance(v, (str, int, float)) else json.dumps(v, default=str)
    tmp.rename(path)


def render_rooms(r, sq, A, arr, out, suf=""):
    walls, mats, floor, ceil = walls_palette(sq); objs = [] if arr == "empty" else arrangement(arr, A)
    fr, meta = [], {k: [] for k in ("wall_idx", "wall", "wall_kind", "yaw")}
    for i, (w, wm) in enumerate(zip(walls, mats)):
        h = sq.make_square_house(ROOM, wm, floor, ceil); h["objects"] = copy.deepcopy(objs); r.reset(h)
        for yaw in SPIN_YAWS:
            fr.append(r.shot(ROOM / 2, ROOM / 2, float(yaw))[0])
            meta["wall_idx"].append(i); meta["wall"].append(w["name"]); meta["yaw"].append(int(yaw))
            meta["wall_kind"].append("paint" if w["name"] == "PureWhite" else "texture")
        if i % 20 == 0:
            print(f"rooms {arr}: wall {i + 1}/{len(walls)}", flush=True)
    write_part(out / f"rooms_{arr}{suf}.h5", fr, meta, attrs={"arrangement": arr, "objects": objs})


def render_objects(r, sq, A, out, target_frac=0.35):
    S = 10.0; grey = sq.material("PureWhite", (0.55, 0.55, 0.55))
    base = sq.make_square_house(S, grey, sq.material("PureWhite", (0.45, 0.45, 0.45)), sq.material("PureWhite"))
    keys = ("category", "asset", "variant", "view_deg", "distance_m", "cam_pitch_deg", "mask_mean_rgb", "mask_mean_lab", "mask_px",
            "mask_equal_v0", "variant_attempts", "variant_distinct")
    fr = {s: [] for s in SIZES}; mk = {s: [] for s in SIZES}; meta = {s: {k: [] for k in keys} for s in SIZES}; log = []

    def place(aid):
        o = obj(A[aid]["category"], aid, S / 2, S / 2, 0, A); h = copy.deepcopy(base); h["objects"] = [o]; r.reset(h)
        return o

    def turn(o, deg):
        r.step(action="TeleportObject", objectId=o["id"], position=o["position"], rotation=dict(x=0, y=float(deg), z=0), forceAction=True)

    def cam(aid, d):
        return look((S / 2, S / 2 + d), (S / 2, A[aid]["boundingBox"]["y"] / 2, S / 2))

    for cat in D2_CATS:
        chosen = []
        for aid in sorted(k for k, v in A.items() if v["category"] == cat):
            if len(chosen) == N_ASSETS:
                break
            o = place(aid); yaw, pitch = cam(aid, 2.25); im0, seg, c2id = r.shot(S / 2, S / 2 + 2.25, yaw, pitch)
            m = mask(seg, c2id, o["id"]); rows_px = np.where(m.any(1))[0]; cols_px = np.where(m.any(0))[0]
            if not len(rows_px) or (np.ptp(rows_px) + 1) / H < 0.05:
                log.append(f"{cat} {aid}: too small / not visible"); continue
            solid = m.sum() / ((np.ptp(rows_px) + 1) * (np.ptp(cols_px) + 1))
            if cat == "ShelvingUnit" and solid < 0.55:
                log.append(f"{cat} {aid}: open frame (solidity {solid:.2f})"); continue
            ch = []
            for _ in range(3):
                r.step(action="RandomizeMaterials"); im = r.shot(S / 2, S / 2 + 2.25, yaw, pitch)[0]
                ch.append(float(np.abs(im[m].astype(float).mean(0) - im0[m].astype(float).mean(0)).max()))
            if max(ch) <= RGB_MIN:
                log.append(f"{cat} {aid}: RandomizeMaterials leaves it unchanged"); continue
            chosen.append((aid, (np.ptp(rows_px) + 1) / H))
        if not chosen:
            log.append(f"{cat}: no usable asset, category dropped"); print(log[-1], flush=True); continue
        for aid, frac in chosen:
            d = float(np.clip(2.25 * frac / target_frac, 1.2 if cat in SMALL else 1.5, 3.0))
            o = place(aid); yaw, pitch = cam(aid, d); prev, ref_masks = [], {s: {} for s in SIZES}
            for vi in range(4):
                r.res(*SIZES[""])
                for att in range(1, (1 if vi == 0 else TRIES) + 1):
                    r.step(action="ResetMaterials" if vi == 0 else "RandomizeMaterials"); turn(o, 0)
                    im, seg, c2id = r.shot(S / 2, S / 2 + d, yaw, pitch); m = mask(seg, c2id, o["id"])
                    mu = im[m].astype(float).mean(0); L = lab(mu)
                    ok = all(np.linalg.norm(mu - p) > RGB_MIN and np.linalg.norm(L[1:] - pl[1:]) > AB_MIN for p, pl in prev)
                    if ok or vi == 0:
                        break
                prev.append((mu, L))
                for suf, wh in SIZES.items():                     # the same draw at every size (no re-randomising)
                    r.res(*wh)
                    for v in VIEWS:
                        turn(o, v); im, seg, c2id = r.shot(S / 2, S / 2 + d, yaw, pitch); m = mask(seg, c2id, o["id"])
                        if vi == 0:
                            ref_masks[suf][v] = m
                        mu_v = im[m].astype(float).mean(0) if m.any() else np.zeros(3)
                        fr[suf].append(im); mk[suf].append(m)
                        for k, val in (("category", cat), ("asset", aid), ("variant", vi), ("view_deg", v), ("distance_m", d),
                                       ("cam_pitch_deg", pitch), ("mask_mean_rgb", mu_v), ("mask_mean_lab", lab(mu_v)),
                                       ("mask_px", int(m.sum())), ("mask_equal_v0", bool((m == ref_masks[suf][v]).all())),
                                       ("variant_attempts", att), ("variant_distinct", bool(ok or vi == 0))):
                            meta[suf][k].append(val)
            r.res(*SIZES[""]); print(f"objects {cat} {aid}: d={d:.2f} m", flush=True)
    for suf in SIZES:
        write_part(out / f"objects{suf}.h5", fr[suf], meta[suf], masks=mk[suf],
                   attrs={"selection_log": log, "views": "object yaw in place, camera fixed", "sizes": "every variant rendered at "
                          "160x120 and 224x168 in the same session (ChangeResolution, no re-randomising): files pair image by image",
                          "distinct": f"rgb L2 > {RGB_MIN} and Lab a*b* > {AB_MIN} vs every earlier variant (view 0, 160x120)"})


def render_flat(r, sq, A, out):
    S = 6.0; wm = sq.material("PureWhite", (0.6, 0.6, 0.6))
    base = sq.make_square_house(S, wm, sq.material("DarkWoodFloors"), sq.material("PureWhite"))
    keys = ("kind", "asset", "variant", "view_deg", "mask_iou_v0", "mask_mean_rgb", "mask_mean_lab")
    fr = {s: [] for s in SIZES}; mk = {s: [] for s in SIZES}; meta = {s: {k: [] for k in keys} for s in SIZES}
    ref = {s: {} for s in SIZES}

    def rec(suf, im, m, ref_m, kind, aid, vi, v):
        mu = im[m].astype(float).mean(0); fr[suf].append(im); mk[suf].append(m)
        for k, val in (("kind", kind), ("asset", aid), ("variant", vi), ("view_deg", v),
                       ("mask_iou_v0", float((m & ref_m).sum() / max((m | ref_m).sum(), 1))), ("mask_mean_rgb", mu), ("mask_mean_lab", lab(mu))):
            meta[suf][k].append(val)
    for vi, aid in enumerate(FLAT_PAINTINGS):
        o = obj("Painting", aid, S - 0.02, S / 2, 270, A, y=1.6); h = copy.deepcopy(base); h["objects"] = [o]; r.reset(h)
        for suf, wh in SIZES.items():
            r.res(*wh)
            for v in (0, 20, 40, 60):
                cx, cz = S - 0.02 - 1.75 * math.cos(math.radians(v)), S / 2 + 1.75 * math.sin(math.radians(v))
                yaw, pitch = look((cx, cz), (S - 0.02, 1.6, S / 2)); im, seg, c2id = r.shot(cx, cz, yaw, pitch); m = mask(seg, c2id, o["id"])
                ref[suf].setdefault(v, m); rec(suf, im, m, ref[suf][v], "painting", aid, vi, v)
        r.res(*SIZES[""])
    wid = f"wall|1|{S:.2f}|{S:.2f}|{S:.2f}|{0:.2f}"; eid = f"wall|exterior|{S:.2f}|{S:.2f}|{S:.2f}|{0:.2f}"
    dA = A["Doorway_6"]["boundingBox"]; along = S / 2
    door = {"id": "door|1|1", "room0": "room|1", "room1": "room|1", "wall0": wid, "wall1": eid, "assetId": "Doorway_6",
            "openable": True, "openness": 0,
            "holePolygon": [{"x": along - dA["x"] / 2, "y": 0, "z": 0}, {"x": along + dA["x"] / 2, "y": dA["y"], "z": 0}],
            "assetPosition": {"x": along, "y": dA["y"] / 2, "z": 0}}
    h = copy.deepcopy(base); h["doors"] = [door]; r.reset(h); m0 = {}
    for vi in range(4):
        r.res(*SIZES[""]); r.step(action="ResetMaterials" if vi == 0 else "RandomizeMaterials")
        for suf, wh in SIZES.items():                             # the same draw at every size
            r.res(*wh)
            yaw, pitch = look((S - 2.0, S / 2), (S, 1.05, S / 2)); im, seg, c2id = r.shot(S - 2.0, S / 2, yaw, pitch)
            m = mask(seg, c2id, "door|1|1"); m0.setdefault(suf, m); rec(suf, im, m, m0[suf], "door", "Doorway_6", vi, 0)
    r.res(*SIZES[""])
    for suf in SIZES:
        write_part(out / f"flat{suf}.h5", fr[suf], meta[suf], masks=mk[suf],
                   attrs={"paintings": "asset swap, frames within 2 cm; camera orbit 0/20/40/60 deg at 1.75 m",
                          "door": "Doorway_6 under RandomizeMaterials, camera 2 m inside; each draw rendered at 160x120 and 224x168"})


def cmd_render(a) -> int:
    sq = _sq(); A = assets(); out = Path(a.out) / "parts"; out.mkdir(parents=True, exist_ok=True); r = R(sq.make_square_house())
    suf = next(k for k, v in SIZES.items() if f"{v[0]}x{v[1]}" == a.res)
    for part in a.parts.split(","):
        if part.startswith("rooms_"):
            r.res(*SIZES[suf]); render_rooms(r, sq, A, part[6:], out, suf); r.res(*SIZES[""])
        elif part == "objects":
            render_objects(r, sq, A, out)
        elif part == "flat":
            render_flat(r, sq, A, out)
        print(f"PART_DONE {part}", flush=True)
    return 0


def cmd_merge(a) -> int:
    """parts/*.h5 -> final/spin_v2.h5 (groups rooms / objects / flat) + preview sheets + sha256."""
    import hashlib

    import h5py
    import imageio.v2 as iio
    base = Path(a.out); parts = base / "parts"; fin = base / "final"; fin.mkdir(parents=True, exist_ok=True)
    suf = a.suffix; Wd, Hd = SIZES[suf]; dst = fin / f"spin_v2{suf}.h5"; tmp = fin / f"spin_v2{suf}.h5.tmp"
    with h5py.File(tmp, "w") as f:
        f.attrs["protocol"] = ("spin_v2 (datasets prep/procthor_routes/spin_v2.py): ai2thor 5.0.0 CloudRendering, third-party camera "
                               f"1.454 m, vFOV {VFOV:.2f} (hFOV 90), {Wd}x{Hd}, Rupert Tawiah-Quashie's square room / lighting (spin_v1)")
        g = f.create_group("rooms"); srcs = [h5py.File(parts / f"rooms_{x}{suf}.h5", "r") for x in ARRS]
        n = sum(len(s["frames"]) for s in srcs)
        fr = g.create_dataset("frames", (n, Hd, Wd, 3), np.uint8, compression="gzip", compression_opts=4, chunks=(1, Hd, Wd, 3))
        cols = {k: [] for k in ("wall_idx", "wall", "wall_kind", "yaw")}; arr = []; i = 0
        for x, s in zip(ARRS, srcs):
            k = len(s["frames"])
            for j in range(0, k, 4096):
                fr[i + j:i + min(j + 4096, k)] = s["frames"][j:j + 4096]
            for c in cols:
                cols[c].append(s[c][:])
            arr += [x] * k; i += k; g.attrs[f"objects_{x}"] = s.attrs["objects"]
        for c, v in cols.items():
            g.create_dataset(c, data=np.concatenate(v))
        g.create_dataset("arrangement", data=np.array(arr, "S8")); g.attrs["yaws"] = "45..225 deg, 1 deg steps (181 per room)"
        for s in srcs:
            s.close()
        for name in ("objects", "flat"):
            with h5py.File(parts / f"{name}{suf}.h5", "r") as s:
                g = f.create_group(name)
                for k in s:
                    s.copy(k, g)
                for k, v in s.attrs.items():
                    g.attrs[k] = v
    tmp.rename(dst)
    with h5py.File(dst, "r") as f:                                      # preview sheets from the final file
        R_ = f["rooms"]; wi = R_["wall_idx"][:]; ya = R_["yaw"][:]; ar = R_["arrangement"][:].astype(str); kind = R_["wall_kind"][:].astype(str)
        tex = sorted(set(wi[kind == "texture"]))[::40][:3]; pai = sorted(set(wi[kind == "paint"]))[::14][:3]
        rows = [[R_["frames"][int(np.where((ar == x) & (wi == w) & (ya == y))[0][0])] for y in (45, 90, 135, 180, 225)]
                for x in ARRS for w in tex + pai]
        iio.imwrite(fin / f"rooms_sheet{suf}.png", sheet(rows))
        O = f["objects"]; asset = O["asset"][:].astype(str); rows = []
        for aid in dict.fromkeys(asset):
            idx = np.where(asset == aid)[0]; rows.append([O["frames"][int(i)] for i in idx])
        iio.imwrite(fin / f"objects_sheet{suf}.png", sheet(rows, scale=1))
        F = f["flat"]; rows = [[F["frames"][i] for i in range(k, k + 4)] for k in range(0, len(F["frames"]), 4)]
        iio.imwrite(fin / f"flat_sheet{suf}.png", sheet(rows))
    h = hashlib.sha256()
    with open(dst, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    (fin / f"spin_v2{suf}.h5.sha256").write_text(f"{h.hexdigest()}  {dst.name}\n")
    print(f"MERGED {dst} {dst.stat().st_size} bytes sha256 {h.hexdigest()}", flush=True)
    return 0


def cmd_preview(a) -> int:
    sq = _sq(); A = assets(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    r = R(sq.make_square_house()); meta = {}
    for name, fn in (("flat", preview_flat), ("objects", preview_objects), ("rooms", preview_rooms)):
        if a.only and name not in a.only.split(","):
            continue
        meta[name] = fn(r, sq, A, out); (out / "preview.json").write_text(json.dumps(meta, indent=1, default=str))
        print(f"{name} preview done", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preview"); p.add_argument("--out", required=True); p.add_argument("--only", default="")
    p = sub.add_parser("render"); p.add_argument("--out", required=True)
    p.add_argument("--parts", required=True, help="rooms_empty,rooms_A,rooms_B,objects,flat (objects / flat: both sizes)")
    p.add_argument("--res", default="160x120", help="rooms size: 160x120 or 224x168")
    p = sub.add_parser("merge"); p.add_argument("--out", required=True); p.add_argument("--suffix", default="", choices=list(SIZES))
    a = ap.parse_args(argv)
    return {"preview": cmd_preview, "render": cmd_render, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

"""hw8 data-quality gates (Fable review 2026-12-20, after the hw8v2nL head / eye snap defects). Zero violations allowed.

People's limits come from the Nymeria library (hw8.build_library), measured where the quantity is well defined (both
frames |head pitch| < 40 deg; yaw is ill-defined when looking steeply down):
  head yaw step <= 60.8 deg/frame (max; p99.99 45.3 = hw8.YAW_STEP_MAX), head pitch step <= 32.9 deg/frame (max),
  travel-direction step while moving <= 60.1 deg/frame (max), speed <= 3.78 m/s (max; > 2 m/s only in 4 recordings,
  sustained smooth runs, kept as human).

pose  (CPU, every walk, before a render): hw8_poses with the render's rng streams -> pose_checks per walk.
render (300-walk gate after a sample render, and the builder index on every walk): render_checks per walk npz.

    python -m datasets.prep.procthor_routes.hw8_gates pose --policy hw8v2nLc --split train --houses 0-9999 --out <pq>
    python -m datasets.prep.procthor_routes.hw8_gates render --policy hw8v2nLc --glob '<render>/**/seed_*_hw8v2nLc.npz' --out <pq>
    python -m datasets.prep.procthor_routes.hw8_gates flow --glob '<render>/**/seed_*_hw8v2nLc.npz' --n 20     (render env: cv2)
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

DT = 0.115 / 1.3                    # s per frame
PEOPLE = dict(head_yaw_step=60.8, head_pitch_step=32.9, travel_step_moving=60.1, speed=3.78)
FP_MOVED_MAX = 0.01                 # m: hw8.motion's final footprint() (samples between sway_scale's checks: mm)
REACH_TOL = 0.18                    # m: half the 0.25 m reachable-grid diagonal (a point farther from every node is off the grid)
DEPTH_MIN = 0.1                     # m: nearest surface; closer = camera inside / through geometry (head radius ~0.1 m)
NEAR_CLIP = 0.01                    # m: the AI2-THOR camera's near plane (Ld s300: 7-11 frames per camera at exactly 0.0100)
# George 2026-12-20 (depth option b): frames < DEPTH_MIN are gated as a share of all frames, at or below the goalwalks
# plan routes' own level (jit7 depth probe: 144 of 150000 frames), and no frame may reach the near plane (the camera
# cuts into geometry there and sees through it).
DEPTH_SHARE_MAX = 144 / 150000
SAC_RUN_MAX = 17                    # frames: a 180 deg shift at the 225 deg/s cap (min-jerk) takes 17 frames (reported only)
# George 2026-12-20: gaze-shift runs gated at people's limit. shift_run = longest run of frame pairs with 3-D gaze rotation
# > SHIFT_VEL, defined as for people (tjepa scorecard SHIFT_VEL): only pairs whose frames have |gaze pitch| < 40 deg, the
# run flanked on both sides by such non-shift pairs. Nymeria (411 recordings, gaze_ok, |pitch| < 40, not long_still;
# 225536 runs): max 15 frames (p99.9 7; turnarounds, a head step >= 20 deg/frame: p99.9 12.3, max 15).
SHIFT_VEL = 60.0                    # deg/s
SHIFT_RUN_MAX = 15                  # frames: people's clean maximum
EIH_PIN = 46.4                      # deg: at the eye limit


def wrap(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def runs(m):
    m = np.asarray(m, bool); d = np.diff(np.r_[0, m.astype(int), 0]); s = np.nonzero(d == 1)[0]; return s, np.nonzero(d == -1)[0] - s


def longest(m):
    _, ln = runs(m); return int(ln.max()) if len(ln) else 0


def sway_rate(pol):
    """Upper bound of the gait sway's lateral speed (m/s) at people's max speed (hw8.gait_sway: phase-locked sway + side-steps)."""
    from .hw8 import GAIT
    g = dict(GAIT, **(pol.get("motion_kw", {}).get("gait") or {}))
    return g["amp"] * 2 * math.pi / g["stride"] * PEOPLE["speed"] + (1.875 * g["side_m"] / g["side_s"] if g["side_per_min"] > 0 else 0.0)


def _viol(out, lims):
    return [k for k, (v, lim) in lims.items() if not (v <= lim)]


def pose_checks(m, pol, reach=None) -> dict:
    """m: hw8.motion dict (pos_u, head_yaw_deg, head_pitch_deg, travel_deg, state). Per-walk maxima + violations."""
    pos, hy, hp, tr = (np.asarray(m[k], float) for k in ("pos_u", "head_yaw_deg", "head_pitch_deg", "travel_deg"))
    finite = all(np.isfinite(x).all() for x in (pos, hy, hp, tr))
    step = np.hypot(*np.diff(pos, axis=0).T); moving = step > 0.2 * DT        # per frame pair, walking faster than 0.2 m/s
    out = dict(nonfinite=int(not finite), head_yaw_step=float(np.abs(wrap(np.diff(hy))).max()),
               head_pitch_step=float(np.abs(np.diff(hp)).max()), pos_step=float(step.max()), speed_max=float(step.max() / DT),
               travel_step_moving=float(np.abs(wrap(np.diff(tr)))[moving].max()) if moving.any() else 0.0,
               still_run_s=longest(step < 1e-4) * DT)
    if reach is not None:
        R = np.asarray(reach, float)[:, :2]                                    # nearest node per frame (numpy; no scipy needed)
        dist = lambda P: float(max(np.sqrt(((R[None] - c[:, None]) ** 2).sum(-1)).min(1).max() for c in np.array_split(P, max(1, len(P) // 200))))
        out["reach_dist"] = dist(pos); out["reach_dist_mid"] = dist(0.5 * (pos[1:] + pos[:-1]))   # midpoints: no hop over a gap
    d2 = np.hypot(*np.diff(pos, 2, axis=0).T); mv2 = moving[1:] & moving[:-1]                      # reported: kinks / jumps (m)
    out["pos_d2"] = float(d2[mv2].max()) if mv2.any() else 0.0                                       # while moving (not starts / stops)
    if "fp_moved" in m:
        out["fp_moved"] = float(m["fp_moved"])                                 # reported: hw8.motion's last footprint() (m)
    lims = dict(nonfinite=(out["nonfinite"], 0), head_yaw_step=(out["head_yaw_step"], PEOPLE["head_yaw_step"]),
                head_pitch_step=(out["head_pitch_step"], PEOPLE["head_pitch_step"]),
                pos_step=(out["pos_step"], (PEOPLE["speed"] + sway_rate(pol)) * DT),
                travel_step_moving=(out["travel_step_moving"], PEOPLE["travel_step_moving"]))
    if reach is not None:
        lims["reach_dist"] = (out["reach_dist"], REACH_TOL); lims["reach_dist_mid"] = (out["reach_dist_mid"], REACH_TOL)
    if "fp_moved" in out:                                                      # the jump-prone safety net must not act
        lims["fp_moved"] = (out["fp_moved"], FP_MOVED_MAX)
    out["violations"] = ",".join(_viol(out, lims))
    out["still_run_over_pause_cap"] = int(out["still_run_s"] > 5.0)            # reported (route may end early), not a gate
    return out


def _dirs(y, p):
    y, p = np.radians(y), np.radians(p); return np.stack([np.cos(p) * np.sin(y), -np.sin(p), np.cos(p) * np.cos(y)], -1)


def rot3d(y, p):
    v = _dirs(y, p); return np.degrees(np.arccos(np.clip((v[1:] * v[:-1]).sum(-1), -1, 1)))


def shift_run(y, p):
    """Longest clean gaze-shift run (frame pairs), as measured on people (SHIFT_RUN_MAX)."""
    sp = rot3d(y, p) / DT; v = np.abs(np.asarray(p, float)) < 40; ok = v[1:] & v[:-1] & np.isfinite(sp); fast = ok & (sp > SHIFT_VEL)
    s, ln = runs(fast); e = s + ln
    keep = [l for a, b, l in zip(s, e, ln) if a > 0 and b < len(fast) and ok[a - 1] and ok[b]]
    return int(max(keep)) if keep else 0


def render_checks(z, pol, rgb=None, view="eye") -> dict:
    """z: a render npz (gaze.run_hw8 arrays). rgb: the stored camera's frames (view "eye" / "head") for the duplicate-frame
    check (optional): identical consecutive frames while that camera moved."""
    from .thor import CAM_H
    ey, ep, hy, hp = (np.asarray(z[k], float) for k in ("yaw_deg", "pitch_deg", "head_yaw_deg", "head_pitch_deg"))
    pos = np.asarray(z["pos_u"], float); sac = np.asarray(z["saccade"], bool); fi = np.asarray(z["fix_idx"], int)
    tg = np.asarray(z["targets"], float); eih = wrap(ey - hy); eihp = ep - hp
    cam = np.c_[pos[:, 0], np.full(len(pos), CAM_H), pos[:, 1]]
    T = tg[fi[1:]]                                                              # the target fixated at t+1, seen from t and t+1
    b0 = np.degrees(np.arctan2(T[:, 0] - cam[:-1, 0], T[:, 2] - cam[:-1, 2])); b1 = np.degrees(np.arctan2(T[:, 0] - cam[1:, 0], T[:, 2] - cam[1:, 2]))
    vf = pol.get("shift_dps", 0.0) * DT; dh = np.abs(wrap(np.diff(hy)))
    excess = np.abs(wrap(np.diff(eih))) - (vf + dh + np.abs(wrap(b1 - b0)) + 1.0)
    arrs = [z[k] for k in ("yaw_deg", "pitch_deg", "head_yaw_deg", "head_pitch_deg", "pos_u", "eye_in_head_deg")]
    out = dict(nonfinite=int(not all(np.isfinite(np.asarray(a, float)).all() for a in arrs)),
               head_yaw_step=float(dh.max()), head_pitch_step=float(np.abs(np.diff(hp)).max()),
               eye_rot3d=float(rot3d(ey, ep).max()), head_rot3d=float(rot3d(hy, hp).max()),
               eye_step_excess=float(max(0.0, excess.max())), eye_snaps=int((excess > 0).sum()),
               sac_run=longest(sac), shift_run=shift_run(ey, ep), pin_run=longest(np.abs(eih) >= EIH_PIN), eih_yaw_abs=float(np.abs(eih).max()),
               eih_pitch_min=float(eihp.min()), eih_pitch_max=float(eihp.max()), eih0=float(abs(eih[0]) + abs(eihp[0])))
    for k in ("eye_depth_min", "head_depth_min"):
        if k in z:
            d = np.asarray(z[k], float); c = k.split("_")[0]
            out[k] = float(d.min()); out[f"{c}_depth_lt"] = int((d < DEPTH_MIN).sum()); out[f"{c}_depth_clip"] = int((d <= NEAR_CLIP + 1e-4).sum())
            out[f"{c}_frames"] = len(d)
    if pol.get("transit_eih"):                                                 # exact: eye-in-head step within one shift <= vf
        mid = sac[1:] & sac[:-1] & (fi[1:] == fi[:-1]); st = np.hypot(wrap(np.diff(eih)), np.diff(eihp))
        out["shift_step_excess"] = float(max(0.0, (st[mid] - vf).max())) if mid.any() else 0.0
    if rgb is not None:
        f = np.asarray(rgb); same = (f[1:] == f[:-1]).reshape(len(f) - 1, -1).all(1)
        cy, cp = (ey, ep) if view == "eye" else (hy, hp)
        moved = (np.hypot(*np.diff(pos, axis=0).T) > 1e-3) | (rot3d(cy, cp) > 0.1)
        out["dup_frames"] = int((same & moved).sum()); out["flat_frames"] = int((f.reshape(len(f), -1).max(1) - f.reshape(len(f), -1).min(1) < 8).sum())
    lim = pol.get("eih_lim", 40.0)
    lims = dict(nonfinite=(out["nonfinite"], 0), head_yaw_step=(out["head_yaw_step"], PEOPLE["head_yaw_step"]),
                head_pitch_step=(out["head_pitch_step"], PEOPLE["head_pitch_step"]), eye_snaps=(out["eye_snaps"], 0),
                shift_run=(out["shift_run"], SHIFT_RUN_MAX), eih_yaw_abs=(out["eih_yaw_abs"], lim + 1e-3),
                eih_pitch_min=(-out["eih_pitch_min"], 20.0 + 1e-3), eih_pitch_max=(out["eih_pitch_max"], 50.0 + 1e-3), eih0=(out["eih0"], 1e-3))
    for k in ("eye_depth_clip", "head_depth_clip"):
        if k in out:
            lims[k] = (out[k], 0)
    for k in ("dup_frames", "flat_frames"):
        if k in out:
            lims[k] = (out[k], 0)
    if "shift_step_excess" in out:
        lims["shift_step_excess"] = (out["shift_step_excess"], 0.01)
    out["violations"] = ",".join(_viol(out, lims))
    return out


def flow_check(frames, yaw, pitch, lo=3.0, hi=30.0):
    """Image vs pose agreement (render / pose desync): per frame pair, the camera rotation estimated from the images
    (tracked corners -> essential matrix -> recoverPose; 90 deg HFOV pinhole) against the pose's 3-D rotation, on pairs
    whose pose rotation is in [lo, hi] deg. Returns median |image - pose| (deg), and the image-vs-pose correlation at
    pose lags -1 / 0 / +1 (a desync shows as a peak away from lag 0). Needs cv2 (render env)."""
    import cv2
    Hh, Ww = frames.shape[1:3]; f = (Ww / 2) / math.tan(math.radians(45)); K = np.array([[f, 0, Ww / 2], [0, f, Hh / 2], [0, 0, 1.0]])
    pr = rot3d(yaw, pitch); est = np.full(len(pr), np.nan)
    for t in np.nonzero((pr >= lo) & (pr <= hi))[0]:
        g0 = cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY); g1 = cv2.cvtColor(frames[t + 1], cv2.COLOR_RGB2GRAY)
        p0 = cv2.goodFeaturesToTrack(g0, 200, 0.01, 4)
        if p0 is None or len(p0) < 12:
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(15, 15), maxLevel=3)
        ok = st.ravel() == 1
        if ok.sum() < 12:
            continue
        E, m = cv2.findEssentialMat(p0[ok], p1[ok], K, method=cv2.RANSAC, threshold=1.0)
        if E is None or E.shape != (3, 3):
            continue
        _, R, _, _ = cv2.recoverPose(E, p0[ok], p1[ok], K, mask=m)
        est[t] = math.degrees(math.acos(float(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    v = np.isfinite(est)
    corr = {}
    for lag in (-1, 0, 1):
        a = est[max(0, -lag):len(est) - max(0, lag)]; b = pr[max(0, lag):len(pr) - max(0, -lag)]; w = np.isfinite(a)
        corr[lag] = float(np.corrcoef(a[w], b[w])[0, 1]) if w.sum() > 5 else float("nan")
    return dict(pairs=int(v.sum()), med_abs_err=float(np.median(np.abs(est[v] - pr[v]))) if v.any() else float("nan"),
                corr_lag_m1=corr[-1], corr_lag0=corr[0], corr_lag_p1=corr[1])


# ---------------------------------------------------------------- CLI -------------------------------------------------
def _pose_house(args):
    import os
    from . import gaze, hw8, thor
    hi, split, pname, plan, houses_root, lib = args
    G = _pose_house.__dict__
    if "L" not in G:
        G["L"] = hw8.load_library(lib); G["houses"] = thor.load_split(houses_root, split)
    pd_ = Path(plan) / split / f"house_{hi:05d}"
    if not (pd_ / "plan.npz").exists():
        return []
    z = np.load(pd_ / "plan.npz"); reach = np.load(pd_ / "reach.npy"); rows = []
    for j, seed in enumerate(int(s) for s in z["seeds"]):
        gf = z["goal_frames"][j]; gf = gf[gf >= 0]
        m, _, _ = gaze.hw8_poses(G["houses"][hi], z["pos_u"][j], gf, split, hi, seed, pname, G["L"], None, pd_)
        rows.append(dict(split=split, house=hi, seed=seed, **pose_checks(m, gaze.POLICIES[pname], reach)))
    return rows


def _render_one(args):
    f, pname = args
    from . import gaze
    z = np.load(f, allow_pickle=True)
    return dict(path=f, **render_checks(z, gaze.POLICIES[pname]))


def main(argv=None) -> int:
    import glob
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pose"); p.add_argument("--policy", required=True); p.add_argument("--split", required=True)
    p.add_argument("--houses", required=True); p.add_argument("--plan", type=Path, required=True); p.add_argument("--houses-root", type=Path, required=True)
    p.add_argument("--lib", type=Path, required=True); p.add_argument("--out", type=Path, required=True); p.add_argument("--workers", type=int, default=8)
    r = sub.add_parser("render"); r.add_argument("--policy", required=True); r.add_argument("--glob", required=True)
    r.add_argument("--out", type=Path, required=True); r.add_argument("--workers", type=int, default=8)
    fl = sub.add_parser("flow"); fl.add_argument("--glob", required=True); fl.add_argument("--n", type=int, default=20)
    a = ap.parse_args(argv)
    if a.cmd == "flow":                                                        # render env (cv2, no pandas)
        fs = sorted(f for f in glob.glob(a.glob, recursive=True) if ".tmp" not in f)[:a.n]; bad = 0
        for f in fs:
            z = np.load(f, allow_pickle=True)
            for view, (y, p) in (("eye", ("yaw_deg", "pitch_deg")), ("head", ("head_yaw_deg", "head_pitch_deg"))):
                if view in z:
                    r_ = flow_check(z[view], np.asarray(z[y], float), np.asarray(z[p], float))
                    worse = not (r_["corr_lag0"] >= max(r_["corr_lag_m1"], r_["corr_lag_p1"]) and r_["med_abs_err"] <= 2.0)
                    bad += worse; print(f"{'BAD ' if worse else ''}{Path(f).parent.name}/{Path(f).name} {view} {r_}", flush=True)
        print(f"GATE flow {'PASS' if not bad else 'FAIL'}: {bad} walk-views with lag != 0 or median error > 2 deg", flush=True)
        return 0 if not bad else 1
    import pandas as pd
    with ProcessPoolExecutor(a.workers) as ex:
        if a.cmd == "pose":
            lo, hi = (int(x) for x in a.houses.split("-"))
            jobs = [(h, a.split, a.policy, str(a.plan), str(a.houses_root), str(a.lib)) for h in range(lo, hi + 1)]
            df = pd.DataFrame([row for rows in ex.map(_pose_house, jobs, chunksize=4) for row in rows])
        else:
            fs = sorted(f for f in glob.glob(a.glob, recursive=True) if ".tmp" not in f)
            df = pd.DataFrame(list(ex.map(_render_one, [(f, a.policy) for f in fs], chunksize=8)))
    a.out.parent.mkdir(parents=True, exist_ok=True); df.to_parquet(a.out, index=False)
    num = df.select_dtypes("number").drop(columns=[c for c in ("house", "seed") if c in df], errors="ignore")
    print(f"{a.cmd}: {len(df)} walks; per-walk max of each quantity (max over walks / p99):")
    for c in num:
        print(f"  {c:20s} {num[c].max():10.3f}  {num[c].quantile(0.99):10.3f}")
    bad = df[df["violations"] != ""]
    vc = pd.Series([v for s in bad["violations"] for v in s.split(",")]).value_counts().to_dict() if len(bad) else {}
    ok = bad.empty
    for c in ("eye", "head"):                                                  # depth: share of all frames (DEPTH_SHARE_MAX)
        if f"{c}_depth_lt" in df:
            sh = df[f"{c}_depth_lt"].sum() / df[f"{c}_frames"].sum(); ok &= bool(sh <= DEPTH_SHARE_MAX)
            print(f"GATE {a.cmd} {c} depth share < {DEPTH_MIN} m: {sh:.5f} (max {DEPTH_SHARE_MAX:.5f}) {'PASS' if sh <= DEPTH_SHARE_MAX else 'FAIL'}", flush=True)
    print(f"GATE {a.cmd} {'PASS' if ok else 'FAIL'}: {len(bad)} walks with violations {vc}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

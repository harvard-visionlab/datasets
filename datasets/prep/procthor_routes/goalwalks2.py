"""procthor-goalwalks2: goal-directed walks whose camera moves like a head-mounted walking camera (SpatialVID-like). 15 Hz, 1.3 m/s.

Same houses, reachable grids (goalwalks plan reach.npy), goal logic, renderer and camera as procthor-goalwalks; only the
motion differs (tjepa-redux / George 2026-11-30). Targets (per frame at 15 Hz, 60-frame windows): camera turn median
0.15-0.25 deg, p99 <= 1.5 deg; turn-rate autocorrelation ~.97 / .7 / .4 at lags 1 / 20 / 40; total turn per window
median ~10 deg, p90 ~35-40; camera facing vs travel direction median 15-20 deg, 35-45 % > 20 deg, backward <= 5 %;
step-length CV within a window .1-.2.

Motion model (one pose per frame, DT = 1/15 s):
  route  chained geodesic legs (furnished reachable grid, clearance-weighted) to goals 3-25 m away in open floor
         (clearance >= 0.75 m when possible), preferring far goals whose path leaves within 60 deg of the heading; a goal
         behind (> 100 deg) is reached through the widest turnaround arc that fits (radius 1.5 -> 0.3 m), never a hairpin
  vary   route diversity: goals are weighted down by a decaying per-node memory of where recent legs went
         (inhibition of return, IOR_*), and 70 % of legs >= 3 m pass a held waypoint in open floor beside the shortest
         path (VIA_*), so repeated legs through a room take different lines. diversity() reports coverage and retrace
  path   resampled at 5 cm and relaxed as an elastic band (points and their chords stay on the floor, on >= 0.35 m
         clearance where they started there), then lightly Gaussian-smoothed where it stays on the floor
  speed  OU around V0 = 1.3 m/s (CV SPEED_CV), eased down where the path curvature would exceed W_BODY per frame,
         never below V_MIN = 1.0 m/s, acceleration-limited both ways (ACC)
  facing travel direction smoothed in time (zero-phase Gaussian, FACE_SD frames): turns ramp up over ~1.5 s and start
         before the corner
  head   + yaw offset from a slow critically damped noise process (SD HEAD_SD, time scale HEAD_T), soft limit HEAD_LIM;
         camera yaw = facing + offset. Pitch and roll: the same process, small (PITCH_SD, ROLL_SD), around PITCH0

CPU only (reads <goalwalks_plan>/<split>/house_XXXXX/reach.npy):
    python -m procthor_routes.goalwalks2 plan --plan-in <goalwalks_plan> --split train --houses 0-9 --out <dir>
    python -m procthor_routes.goalwalks2 stats --out <dir> --split train
Render (A100): python -m procthor_routes.goalwalks2 render --houses-root <src> --split train --out <plan dir> \
        --out-render <dir> --walks 25:1000,37:1000
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from . import plan as P
from . import thor

FPS = 15.0
N_FRAMES = 1000
V0 = 1.3 / FPS                 # cruising pace, m/frame (1.3 m/s)
SPEED_CV, TAU_V = 0.08, 3.0 * FPS
V_MIN = 1.0 / FPS              # slowest pace in the tightest turns (1.0 m/s): walkers slow only a little (George 2026-11-30)
ACC = 0.3 / FPS / FPS          # speed change limit, m/frame per frame (0.3 m/s^2): eases in and out of turns
W_BODY = math.radians(4.0)     # turn rate above which the walker slows (toward V_MIN), rad/frame
DS = 0.05                      # path resolution, m
KSMOOTH = 0.6                  # curvature smoothing along the path (Gaussian sd, m)
RELAX_IT, RELAX_A = 800, 0.45  # elastic band iterations and step
HEAD_SD, HEAD_T, HEAD_LIM = math.radians(15.0), 10.0 * FPS, math.radians(40.0)
FACE_SD = 28.0                 # facing smoothing in time, frames (Gaussian sd): turns spread over ~3-4 s
LEAD_D, LEAD_K = 1.5, 0.3      # head leads turns: offset += LEAD_K x (path heading LEAD_D m ahead - heading now)
PITCH0, PITCH_SD, ROLL_SD, PR_T = math.radians(2.0), math.radians(1.5), math.radians(0.6), 6.0 * FPS
GOAL_LO, GOAL_HI = 3.0, 25.0
IOR_K, IOR_DECAY, IOR_R = 6.0, 0.93, 0.75   # inhibition of return: weight, per-leg memory decay, visit radius (m)
VIA_P, VIA_R = 0.7, 1.5        # share of legs (>= 3 m) given a waypoint beside the shortest path; search radius (m)
CLEAR_MIN = 0.35               # elastic band keeps points on floor with at least this clearance when possible
SPLIT_CODE = {"train": 0, "val": 1, "test": 2}
SEEDS = (1000, 1001)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def resample(poly, ds=DS):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    keep = np.r_[True, np.diff(s) > 1e-9]; poly, s = poly[keep], s[keep]
    t = np.linspace(0, s[-1], max(2, int(round(s[-1] / ds)) + 1))
    return np.column_stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])])


def relax(h: P.House, poly, fixed, iters=RELAX_IT, alpha=RELAX_A):
    """Elastic band: pull interior points toward their neighbours' mean while they, and the chords to their neighbours,
    stay on the floor (and on good floor where they started there). Resampled every 100 iterations (chords are valid)."""
    poly = poly.copy(); fixed = fixed.copy()
    good = lambda q: h.valid(q) & (h.clear[h.tree.query(q)[1]] >= CLEAR_MIN)
    chord = lambda a, b: h.valid(0.75 * a + 0.25 * b) & h.valid(0.5 * (a + b)) & h.valid(0.25 * a + 0.75 * b)
    base = good(poly)
    for it in range(iters):
        m = 0.5 * (poly[:-2] + poly[2:]); new = poly[1:-1] + alpha * (m - poly[1:-1])
        ok = np.where(base[1:-1], good(new), h.valid(new)) & ~fixed[1:-1]
        ok &= chord(new, poly[:-2]) & chord(new, poly[2:])
        poly[1:-1][ok] = new[ok]
        if it % 100 == 99:
            s_old = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
            rs = resample(poly)
            if h.valid(rs).all():
                s_new = np.arange(len(rs)) * (s_old[-1] / max(len(rs) - 1, 1))
                fixed = np.interp(s_new, s_old, fixed.astype(float)) > 0.5; poly = rs; base = good(poly)
    return poly


def nudge(h, pts):
    """In place: move each off-floor point the least distance toward its nearest node that puts it on the floor
    (corners clipped by interpolation, a few cm). Returns how many were moved."""
    bad = np.nonzero(~h.valid(pts))[0]
    for i in bad:
        q = h.reach[h.node(pts[i])]
        for f in np.linspace(0.05, 1.0, 20):
            if h.valid(pts[i] + f * (q - pts[i]))[0]:
                pts[i] = pts[i] + f * (q - pts[i]); break
    return len(bad)


def heading_curv(poly):
    """Tangent heading (Unity yaw, rad) and smoothed signed curvature (1/m) along an evenly spaced polyline."""
    from scipy.ndimage import gaussian_filter1d
    d = np.gradient(poly, axis=0); th = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
    from scipy.ndimage import maximum_filter1d
    k = np.abs(gaussian_filter1d(np.gradient(th) / DS, 0.1 / DS, mode="nearest"))
    return th, maximum_filter1d(k, int(KSMOOTH / DS) | 1, mode="nearest")


def leave_dir(h, i0, g, dist=1.0):
    """Direction (Unity yaw) in which the geodesic path i0 -> g leaves i0 (bearing of its point ~dist along)."""
    seg = h.path(i0, g)
    if seg is None or len(seg) < 2:
        return None
    k = min(len(seg) - 1, max(1, int(round(dist / P.GRID))))
    return math.atan2(*(seg[k] - seg[0]))


def goal_from(h, i0, rng, psi, last, visits=None):
    """A goal GOAL_LO-GOAL_HI m away whose path leaves roughly ahead (weights 1 / .2 / .02 for < 60 / < 110 / more deg),
    favouring long legs (x d) and, with `visits` (per-node recent-visit memory), paths through places not walked lately
    (x exp(-IOR_K x mean visits along the path beyond its first metre): inhibition of return)."""
    d = h.geo[i0]; c = np.where((d >= GOAL_LO) & (d <= GOAL_HI))[0]
    for cm in (0.75, 0.6, 0.45):                               # goals in open floor, not in corners
        if (h.clear[c] >= cm).sum() >= 3:
            c = c[h.clear[c] >= cm]; break
    if last is not None and len(c):
        keep = h.geo[last, c] > d[c] * 0.6
        c = c[keep] if keep.any() else c
    if not len(c):
        c = np.where((d >= 1.0) & np.isfinite(d))[0]
        if not len(c):
            return None
    if len(c) > 60:
        c = rng.choice(c, 60, replace=False)
    ang = np.array([abs(wrap(leave_dir(h, i0, g) - psi)) for g in c])
    w = np.where(ang < math.radians(60), 1.0, np.where(ang < math.radians(110), 0.2, 0.02)) * d[c]
    if visits is not None:
        nov = np.array([visits[h.tree.query(h.path(i0, g)[4:])[1]].mean() if len(h.path(i0, g)) > 4 else visits[g] for g in c])
        w = w * np.exp(-IOR_K * nov)
    return int(c[rng.choice(len(c), p=w / w.sum())])


def turnaround(h, p, psi, want):
    """Widest arc (radius 1.5 .. 0.4 m, either side) from pose (p, psi) that turns toward heading `want` and stays on
    good floor. Returns arc points (DS spacing, excluding p) and the end heading, or (None, psi)."""
    d = wrap(want - psi)
    for r, cmin in [(r, 0.25) for r in (1.5, 1.2, 1.0, 0.8, 0.6, 0.5, 0.4)] + [(r, 0.0) for r in (0.6, 0.45, 0.3)]:
        for sgn in (np.sign(d) or 1.0, -(np.sign(d) or 1.0)):
            total = abs(d) - math.radians(30) if sgn == np.sign(d) else 2 * math.pi - abs(d) - math.radians(30)
            if total <= 0:
                return np.zeros((0, 2)), psi
            n = max(2, int(total * r / DS)); a = psi + sgn * np.linspace(0, total, n + 1)[1:]
            c = p + r * np.array([math.cos(psi), -math.sin(psi)]) * sgn       # centre to the right (sgn > 0) / left
            pts = c + r * np.column_stack([-np.cos(a) * sgn, np.sin(a) * sgn])
            if h.valid(pts).all() and (h.clear[h.tree.query(pts)[1]] >= cmin).all():
                return pts, float(a[-1])
    return None, psi


class Osc:
    """Critically damped second-order process driven by noise, stationary SD `sd`, time scale T frames."""

    def __init__(self, rng, sd, T):
        self.rng, self.w0, self.x, self.v = rng, 1.0 / T, 0.0, 0.0
        self.q = math.sqrt(4 * self.w0 ** 3) * sd
        self.x = sd * rng.standard_normal()

    def step(self):
        self.v += -self.w0 ** 2 * self.x - 2 * self.w0 * self.v + self.q * self.rng.standard_normal(); self.x += self.v
        return self.x


def plan_walk(h: P.House, rng, n_frames=N_FRAMES):
    good = np.where(h.clear >= 0.5)[0]
    good = good if len(good) else np.arange(len(h.reach))
    cur = int(rng.choice(good)); last = None; p = h.reach[cur].astype(float)
    visits = np.zeros(len(h.reach))
    g0 = goal_from(h, cur, rng, 0.0, None)
    if g0 is None:
        return None, {"fail": "no_goal"}
    psi = leave_dir(h, cur, g0)
    pts, fixed, goals_s, arcs = [p[None]], [np.array([True])], [], 0
    need = n_frames * V0 * 1.3 + 5.0; L = 0.0; g = g0
    while L < need:                                       # route = chained geodesic legs to goals ahead
        if g is None:
            g = goal_from(h, cur, rng, psi, last, visits)
            if g is None:
                return None, {"fail": "no_goal"}
        want = leave_dir(h, cur, g)
        if abs(wrap(want - psi)) > math.radians(100):      # goal behind: loop round on the widest arc that fits
            arc, psi_e = turnaround(h, p, psi, want)
            if arc is not None and len(arc):
                fa = np.zeros(len(arc), bool); fa[len(arc) // 5: len(arc) - len(arc) // 5] = True    # arc middle fixed
                pts.append(arc); fixed.append(fa); arcs += 1
                L += len(arc) * DS; p = arc[-1]; psi = psi_e; cur = h.node(p)
        seg = h.path(cur, g)
        if seg is None:
            return None, {"fail": "no_path"}
        via = None
        if len(seg) >= 12 and rng.random() < VIA_P:        # a waypoint beside the shortest path: legs through a room vary
            mid = seg[len(seg) // 2]; c = np.array(h.tree.query_ball_point(mid, VIA_R), int)
            if len(c):
                from scipy.spatial import cKDTree
                off = cKDTree(seg).query(h.reach[c])[0]; detour = h.geo[cur, c] + h.geo[c, g]
                c = c[(h.clear[c] >= 0.6) & (off >= 0.5) & (detour <= 1.4 * h.geo[cur, g])]
                if len(c):
                    wv = np.exp(-IOR_K * visits[c]); via = int(c[rng.choice(len(c), p=wv / wv.sum())])
                    seg = np.vstack([h.path(cur, via), h.path(via, g)[1:]])
        fwd = np.array([math.sin(psi), math.cos(psi)]); k = 1               # join at the first path node that is
        for kk in range(1, min(len(seg), 8)):                                 # ahead and in straight sight
            q = seg[kk]; ln = p + np.linspace(0, 1, 12)[:, None] * (q - p)
            if (q - p) @ fwd >= 0.3 * np.linalg.norm(q - p) and h.valid(ln).all():
                k = kk; break
        seg = resample(np.vstack([p, seg[k:]]))[1:]
        if not len(seg):
            g = None; continue
        fs = np.zeros(len(seg), bool)
        if via is not None:                                # hold the waypoint so the band cannot pull the leg back
            iv = int(np.argmin(np.linalg.norm(seg - h.reach[via], axis=1))); fs[max(0, iv - 2): iv + 3] = True
        pts.append(seg); fixed.append(fs); L += len(seg) * DS; goals_s.append(L)
        visits *= IOR_DECAY                                # remember where this leg went
        seen = np.unique(np.concatenate([np.array(x, int) for x in h.tree.query_ball_point(seg[::4], IOR_R)]))
        visits[seen] += 1.0
        psi = math.atan2(*(seg[-1] - seg[-2])) if len(seg) > 1 else psi; p = seg[-1]; last, cur, g = cur, g, None
    poly = np.vstack(pts); fx = np.concatenate(fixed)
    from scipy.ndimage import gaussian_filter1d
    poly = relax(h, poly, fx)
    keep = np.r_[True, np.linalg.norm(np.diff(poly, axis=0), axis=1) > 1e-6]; poly = resample(poly[keep])
    for sd in (0.2, 0.12):                                 # light smoothing of the band's polyline, per point on floor
        sm = gaussian_filter1d(poly, sd / DS, axis=0, mode="nearest"); ok = h.valid(sm)
        if ok.all():
            poly = sm; break
    n_snap = nudge(h, poly)
    if not h.valid(poly).all():
        return None, {"fail": "invalid_path", "bad": int((~h.valid(poly)).sum())}
    relax_used, smooth_used = RELAX_IT, n_snap
    th, kap = heading_curv(poly); s = np.arange(len(poly)) * DS
    if not h.valid(poly).all():
        return None, {"fail": "invalid_path", "bad": int((~h.valid(poly)).sum())}
    # speed profile: OU pace, capped by curvature, acceleration-limited both ways
    n = len(poly); ou = np.zeros(n); x = 0.0; a = math.exp(-DS / (V0 * TAU_V))
    for i in range(n):
        x = a * x + math.sqrt(1 - a * a) * SPEED_CV * rng.standard_normal(); ou[i] = x
    vmax = np.clip(np.minimum(V0 * (1 + ou), W_BODY / np.maximum(np.abs(kap), 1e-6)), V_MIN, None)
    v = vmax.copy()
    for i in range(1, n):                                  # v^2 = v0^2 + 2 a s, per path step DS
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * ACC * DS))
    for i in range(n - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * ACC * DS))
    # time-parameterise: one frame per step of v(s)
    S = [0.0]
    while len(S) < n_frames and S[-1] < s[-1] - 1.0:
        S.append(S[-1] + float(np.interp(S[-1], s, v)))
    if len(S) < n_frames:
        return None, {"fail": "short"}
    S = np.array(S)
    pos = np.column_stack([np.interp(S, s, poly[:, 0]), np.interp(S, s, poly[:, 1])])
    psi_u = np.interp(S, s, th)
    from scipy.ndimage import gaussian_filter1d
    face = gaussian_filter1d(psi_u, FACE_SD, mode="nearest")      # facing = travel direction smoothed in time (zero
    head = Osc(rng, HEAD_SD, HEAD_T); off = np.zeros(n_frames)    # phase: turns start before the corner, as walkers do)
    for t in range(n_frames):
        off[t] = head.step()
    off = (face - psi_u) + HEAD_LIM * np.tanh(off / HEAD_LIM)
    po, ro = Osc(rng, PITCH_SD, PR_T), Osc(rng, ROLL_SD, PR_T)
    pitch = PITCH0 + np.array([po.step() for _ in range(n_frames)]); roll = np.array([ro.step() for _ in range(n_frames)])
    gf = [int(np.searchsorted(S, g)) for g in goals_s if g <= S[-1]]
    n_snap += nudge(h, pos)
    if not h.valid(pos).all():
        return None, {"fail": "frames_off_floor"}
    w = {"pos_u": pos, "psi_u": wrap(psi_u), "yaw_u": wrap(psi_u + off), "pitch": pitch, "roll": roll, "goal_frames": gf}
    return w, {"goals": len(gf), "arcs": arcs, "snapped": smooth_used, "path_m": round(float(S[-1]), 1), "frames_valid": bool(h.valid(pos).all())}


def stats(walks, win=60):
    """tjepa-redux n07 step03-style motion statistics over non-overlapping windows (camera yaw)."""
    dy, tot, off, cv, ac = [], [], [], [], {1: [], 20: [], 40: []}
    for w in walks:
        yaw = np.unwrap(w["yaw_u"]); r = np.diff(yaw)
        step = np.diff(w["pos_u"], axis=0); L = np.linalg.norm(step, axis=1)
        trav = np.arctan2(step[:, 0], step[:, 1]); o = np.abs(wrap(trav - w["yaw_u"][1:]))
        for a in range(0, len(r) - win + 1, win):
            rr = r[a:a + win - 1]; dy.append(np.abs(rr)); tot.append(np.abs(rr).sum())
            mv = L[a:a + win - 1] > 1e-4; off.append(o[a:a + win - 1][mv])
            cv.append(L[a:a + win - 1].std() / max(L[a:a + win - 1].mean(), 1e-9))
            for lag in ac:
                if len(rr) > lag + 2:
                    ac[lag].append((rr[:-lag] - rr.mean(), rr[lag:] - rr.mean()))
    dy = np.degrees(np.concatenate(dy)); off = np.degrees(np.concatenate(off)); tot = np.degrees(np.array(tot))
    acr = {}
    for lag, pairs in ac.items():
        x = np.concatenate([p[0] for p in pairs]); y = np.concatenate([p[1] for p in pairs])
        acr[lag] = float((x * y).mean() / np.sqrt((x * x).mean() * (y * y).mean()))
    return {"turn_med_deg": float(np.median(dy)), "turn_p99_deg": float(np.percentile(dy, 99)),
            "ac1": acr[1], "ac20": acr[20], "ac40": acr[40],
            "win_turn_med_deg": float(np.median(tot)), "win_turn_p90_deg": float(np.percentile(tot, 90)),
            "off_med_deg": float(np.median(off)), "off_gt20": float((off > 20).mean()), "off_gt90": float((off > 90).mean()),
            "step_cv_med": float(np.median(cv)), "windows": len(tot)}


def diversity(h: P.House, pos, heading, gap=150, r=0.5, ang=math.radians(30)):
    """Route diversity of one walk: coverage = share of reachable nodes within r of the path; retrace = share of frames
    within r of an earlier frame (> gap frames before) whose heading differs by < ang (same place, same direction)."""
    from scipy.spatial import cKDTree
    cov = float(len(set(np.concatenate([np.array(x, int) for x in h.tree.query_ball_point(pos, r)]))) / len(h.reach))
    t = cKDTree(pos); hits = 0
    for i, nb in enumerate(t.query_ball_point(pos, r)):
        nb = np.array(nb); nb = nb[nb < i - gap]
        if len(nb) and (np.abs(wrap(heading[nb] - heading[i])) < ang).any():
            hits += 1
    return {"coverage": round(cov, 3), "retrace": round(hits / len(pos), 3)}


def cmd_plan(a) -> int:
    global VIA_P
    from .goalwalks import parse_houses
    if a.via_p is not None:
        VIA_P = a.via_p                                    # 0 = v3b: legs run goal to goal, inhibition of return kept
    ids = parse_houses(a.houses); out = a.out / a.split
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/")); ids = ids[k::n]
    for hi in ids:
        hd = out / f"house_{hi:05d}"
        if (hd / "plan.json").exists():
            continue
        src = a.plan_in / a.split / f"house_{hi:05d}" / "reach.npy"
        if not src.exists():
            continue
        t = time.time(); h = P.House(np.load(src)); walks, meta = [], {"house_idx": hi, "split": a.split, "walks": []}
        for seed in SEEDS:
            for tries in range(20):
                w, st = plan_walk(h, np.random.default_rng([SPLIT_CODE[a.split], hi, seed, tries, 2]))
                if w is not None:
                    break
            meta["walks"].append({"seed": seed, "ok": w is not None, "tries": tries + 1, **st})
            if w is not None:
                walks.append(w)
        hd.mkdir(parents=True, exist_ok=True)
        if walks:
            hb = np.array([[thor.to_habitat(x, z, math.degrees(q)) for (x, z), q in zip(w["pos_u"], w["yaw_u"])] for w in walks])
            np.savez_compressed(hd / "plan.npz", pos_u=np.stack([w["pos_u"] for w in walks]), psi_u=np.stack([w["psi_u"] for w in walks]),
                                yaw_u=np.stack([w["yaw_u"] for w in walks]), pitch=np.stack([w["pitch"] for w in walks]),
                                roll=np.stack([w["roll"] for w in walks]), pos_h=hb[..., :2], head_h=hb[..., 2],
                                seeds=np.array([r["seed"] for r in meta["walks"] if r["ok"]]),
                                goal_frames=np.array([np.pad(np.array(w["goal_frames"], int), (0, 400 - len(w["goal_frames"])), constant_values=-1) for w in walks]))
        meta["plan_s"] = round(time.time() - t, 1)
        (hd / "plan.json").write_text(json.dumps(meta, indent=1, default=float))
        print(f"house {hi}: " + " ".join(f"s{r['seed']}:{'ok' if r['ok'] else 'FAIL'}/{r['tries']}" for r in meta["walks"]) +
              f" {meta['plan_s']}s", flush=True)
    return 0


def cmd_stats(a) -> int:
    walks = []
    for f in sorted((a.out / a.split).glob("house_*/plan.npz")):
        z = np.load(f)
        walks += [{"pos_u": z["pos_u"][j], "yaw_u": z["yaw_u"][j]} for j in range(len(z["seeds"]))]
    print(json.dumps({"walks": len(walks), **{k: round(v, 3) for k, v in stats(walks).items()}}, indent=1))
    return 0


def ego4(pos_h, yaw_h, pitch):
    """Agreed ego (tjepa-redux): (dx_ego, dy_ego, dtheta_yaw, dpitch) between frames, m, m, rad, rad; translation in the
    PREVIOUS frame's camera-yaw axes (dx > 0 = right, forward = -dy), dtheta > 0 = left turn, dpitch > 0 = further down."""
    step = pos_h[1:] - pos_h[:-1]; c, s_ = np.cos(yaw_h[:-1]), np.sin(yaw_h[:-1])
    return np.stack([step[:, 0] * c - step[:, 1] * s_, step[:, 0] * s_ + step[:, 1] * c,
                     (np.diff(yaw_h) + np.pi) % (2 * np.pi) - np.pi, np.diff(pitch)], -1)


def cmd_render(a) -> int:
    """Render listed walks (house:seed) of a plan dir: furnished house, camera at (yaw, pitch, roll) per frame."""
    houses = thor.load_split(a.houses_root, a.split); c = None; od = a.out_render / a.split; od.mkdir(parents=True, exist_ok=True)
    for item in a.walks.split(","):
        hi, seed = (int(x) for x in item.split(":"))
        if (od / f"house_{hi:05d}_seed_{seed}.npz").exists():      # restart-safe
            continue
        z = np.load(a.out / a.split / f"house_{hi:05d}" / "plan.npz"); j = [int(x) for x in z["seeds"]].index(seed)
        house = houses[hi]; t = time.time()
        if c is None:
            c = thor.controller(house)
        else:
            thor.reset(c, house)
        thor.assert_agent_invisible(c, hi, "objects"); cam = thor.Camera(c)
        pos, yaw, pitch, roll = z["pos_u"][j], z["yaw_u"][j], z["pitch"][j], z["roll"][j]
        rgb = np.stack([cam.shot(x, zz, math.degrees(q), pitch_deg=math.degrees(pp), roll_deg=math.degrees(rr))
                        for (x, zz), q, pp, rr in zip(pos, yaw, pitch, roll)])
        hb = np.array([thor.to_habitat(x, zz, math.degrees(q)) for (x, zz), q in zip(pos, yaw)])
        bb = np.array([thor.to_habitat(x, zz, math.degrees(q)) for (x, zz), q in zip(pos, z["psi_u"][j])])
        np.savez_compressed(od / f"house_{hi:05d}_seed_{seed}.tmp.npz", rgb=rgb, pos_u=pos, travel_u=z["psi_u"][j], yaw_u=yaw,
                            pitch=pitch, roll=roll, pos_h=hb[:, :2], head_h=hb[:, 2], ego=ego4(hb[:, :2], hb[:, 2], pitch),
                            ego_body=ego4(bb[:, :2], bb[:, 2], np.zeros(len(pos)))[:, :3], goal_frames=z["goal_frames"][j], fps=FPS)
        (od / f"house_{hi:05d}_seed_{seed}.tmp.npz").rename(od / f"house_{hi:05d}_seed_{seed}.npz")
        print(f"house {hi} seed {seed}: {len(rgb)} frames {time.time() - t:.0f}s", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan"); p.add_argument("--plan-in", type=Path, required=True); p.add_argument("--split", required=True)
    p.add_argument("--houses", required=True); p.add_argument("--out", type=Path, required=True); p.add_argument("--shard", default="")
    p.add_argument("--via-p", type=float, default=None, help=f"waypoint share of legs (default {VIA_P})")
    s = sub.add_parser("stats"); s.add_argument("--out", type=Path, required=True); s.add_argument("--split", required=True)
    r = sub.add_parser("render"); r.add_argument("--houses-root", type=Path, required=True); r.add_argument("--split", required=True)
    r.add_argument("--out", type=Path, required=True, help="plan dir"); r.add_argument("--out-render", type=Path, required=True)
    r.add_argument("--walks", required=True, help="house:seed,...")
    a = ap.parse_args(argv)
    return {"plan": cmd_plan, "stats": cmd_stats, "render": cmd_render}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())

"""hw8: human-like locomotion and head motion for the gaze walks (pose only, numpy; no renderer).

Approved by George 2026-12-15 (hw8 proposal). The goalwalks route (plan pos_u, 0.115 m per frame) is kept as the PATH,
but the walker now moves along it at human speed with stop-and-go and human head motion; the frame count (1000 x 88.5 ms)
is fixed, so a walk covers about half its route. Two variants share the eye rule in gaze.py:

  hw8r  replay ("motion matching", head via complementary(): human world head rotation + slow pull to travel + offset): every SEG frames (2 s) pick the Nymeria window (walking scenarios, navigation
        stretches = walking + pauses < 10 s, no long stills) whose upcoming turn profile (route turn 0.75 / 1.5 / 3 m
        ahead), start state (speed, head offset, head pitch) and stop demand (goal arrival -> a pause starting at the same
        distance) match the walk; play its speed along the path, head yaw relative to travel and head pitch, with a
        0.5 s min-jerk cross-fade from the current values.
  hw8s  state machine fitted to the same data: cruise speed and pause durations drawn from Nymeria, stops at goals (and
        some room entries, plus rare spontaneous stops), slow-down in sharp turns, gait yaw sway, head movements toward
        scene targets (objects in the room, the next doorway, the next goal) as min-jerk turns with holds and returns,
        and the walk-onset reorientation (head turns to the departure direction in the last ~0.8 s of a pause).

Travel direction (both humans and walks): travel_ref = chord over +-5 frames where it spans >= 0.25 m, interpolated in
angle across stops. Head yaw = travel_ref + offset. Yaw = atan2(dx, dz) of pos_u (Unity, + = right turn); pitch + = down.
Library: build_library(nymeria_poses dir) -> npz (Nymeria, CC BY-NC 4.0; data not in git, passed as a path).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

DT = 0.115 / 1.3                    # s per frame (88.5 ms)
SEG = 23                            # replay segment, frames (~2 s)
FADE = 6                            # cross-fade, frames (~0.5 s)
H_AHEAD = 45                        # library look-ahead for turn features, frames (~4 s)
TURN_D = (0.75, 1.5, 3.0)           # turn-profile distances, m
STILL = 0.2                         # m/s: below = stopped (shared metric code)
PAUSE_CAP_S = 5.0
HP_CAP = (-10.0, 25.0)              # head pitch range (deg, + = down): Nymeria people look at their hands (p90 45 deg down
                                    # in pauses); our walker has none and should not stare at the floor (George, round 4)                   # library windows with longer pauses are never chosen (no long pauses: George)
NAV_STATES = ("moving", "slow", "pause")
CAM_H = 1.454                       # eye height of the walks (thor.CAM_H), m


def wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def mj(x):
    x = np.clip(x, 0.0, 1.0); return x ** 3 * (10 - 15 * x + 6 * x ** 2)


def travel_ref(pos, k=5, min_span=0.25):
    """Travel direction per frame (deg): chord over +-k frames where it spans >= min_span m, else interpolated (shortest
    way) between the last direction before and the first after a stop; held at the ends."""
    n = len(pos); i = np.arange(n); d = pos[np.clip(i + k, 0, n - 1)] - pos[np.clip(i - k, 0, n - 1)]
    ok = np.hypot(d[:, 0], d[:, 1]) >= min_span
    if not ok.any():
        return np.zeros(n)
    idx = np.nonzero(ok)[0]; u = np.unwrap(np.arctan2(d[idx, 0], d[idx, 1]))
    return wrap(np.degrees(np.interp(i, idx, u)))


def runs(m):
    m = np.asarray(m, bool); d = np.diff(np.r_[0, m.astype(int), 0]); s = np.nonzero(d == 1)[0]; e = np.nonzero(d == -1)[0]
    return s, e - s


# ---------------------------------------------------------------- library (Nymeria) ----------------------------------
def build_library(poses_dir, out, min_len=3 * SEG + H_AHEAD):
    """Concatenate the navigation stretches of every Nymeria recording (nym_export.py npz, 88.5 ms frames)."""
    cols = {k: [] for k in ("spd", "off", "hp", "paused", "stretch", "rec")}; recs, locs = [], []; sid = 0
    for f in sorted(Path(poses_dir).glob("*.npz")):
        z = np.load(f, allow_pickle=True); st = z["state"].astype(str)
        hy, hp, sp = z["head_yaw_deg"].astype(float), z["head_pitch_deg"].astype(float), z["speed"].astype(float)
        nav = np.isin(st, NAV_STATES) & np.isfinite(sp) & np.isfinite(hy) & np.isfinite(hp)
        ref = travel_ref(z["pos_u"].astype(float))
        s0, ln = runs(nav); ri = len(recs)
        for s, l in zip(s0, ln):
            if l < min_len:
                continue
            sl = slice(s, s + l); v = np.where(sp[sl] < STILL, 0.0, sp[sl])
            cols["spd"].append(v); cols["off"].append(wrap(hy[sl] - ref[sl])); cols["hp"].append(hp[sl])
            cols["paused"].append(v == 0.0); cols["stretch"].append(np.full(l, sid)); cols["rec"].append(np.full(l, ri)); sid += 1
            refs = ref[sl]; cols.setdefault("ref", []).append(refs)
        recs.append(f.stem); locs.append(str(z["location"]))
    L = {k: np.concatenate(v) for k, v in cols.items()}
    L = dict(spd=L["spd"].astype(np.float32), off=L["off"].astype(np.float32), hp=L["hp"].astype(np.float32),
             ref=L["ref"].astype(np.float32), paused=L["paused"], stretch=L["stretch"].astype(np.int32), rec=L["rec"].astype(np.int32))
    L.update(features(L)); L["recs"] = np.array(recs); L["locs"] = np.array(locs)
    np.savez_compressed(out, **L)
    return L


def features(L):
    """Per library frame i: valid start, distance in the next SEG frames, ref turn at TURN_D m ahead, distance to the
    first pause onset within the window (inf: none), longest pause touching the window (s), stats for hw8s."""
    n = len(L["spd"]); C = np.r_[0.0, np.cumsum(L["spd"][:-1] * DT)]; i = np.arange(n); st = L["stretch"]
    end = np.minimum(i + H_AHEAD, n - 1); valid = (end < n) & (st[end] == st) & (i + H_AHEAD < n)
    feat = {"valid": valid, "dseg": (C[np.minimum(i + SEG, n - 1)] - C).astype(np.float32)}
    for d in TURN_D:
        j = np.minimum(np.searchsorted(C, C + d - 1e-9), end)
        feat[f"turn{d}"] = wrap(L["ref"][j] - L["ref"]).astype(np.float32)
    p = L["paused"]; onset = p & ~np.r_[False, p[:-1]]
    nxt = np.full(n, n); on_idx = np.nonzero(onset)[0]; k = np.searchsorted(on_idx, i)
    nxt[k < len(on_idx)] = on_idx[k[k < len(on_idx)]]
    feat["pdist"] = np.where(nxt < i + SEG, C[np.minimum(nxt, n - 1)] - C, np.inf).astype(np.float32)
    s0, ln = runs(p); plen = np.zeros(n, np.float32)
    for s, l in zip(s0, ln):
        plen[s:s + l] = l * DT
    # longest pause in [i, i + SEG + FADE): rolling max over a forward window
    W = SEG + FADE; pm = np.lib.stride_tricks.sliding_window_view(np.r_[plen, np.zeros(W)], W)[:n].max(1)
    feat["pmax"] = pm.astype(np.float32); feat["valid"] = valid & (pm <= PAUSE_CAP_S)
    # hw8s fits: cruise speeds (moving bouts' median speed), pause durations (pauses between walking, <= cap)
    mv = L["spd"] > 0.5; ms, ml = runs(mv); cr = [float(np.median(L["spd"][s:s + l])) for s, l in zip(ms, ml) if l * DT >= 1.0]
    feat["cruise"] = np.array(cr, np.float32); feat["pause_s"] = (ln * DT)[(ln * DT >= 0.3) & (ln * DT <= PAUSE_CAP_S)].astype(np.float32)
    feat["hp_moving"] = np.array(np.percentile(L["hp"][mv], [10, 50, 90]), np.float32)
    feat["hp_paused"] = np.array(np.percentile(L["hp"][p], [10, 50, 90]), np.float32)
    return feat


def load_library(path):
    z = np.load(path); return {k: z[k] for k in z.files}


# people's head yaw speed where yaw is well defined (Nymeria library, both frames |head pitch| < 40 deg, 2.47 M frame pairs):
# p99.99 of |yaw step| = 45.3 deg/frame (p99.999 52.6, max 60.8). Looking steeply down (|pitch| >= 60) the head's yaw is
# ill-defined and the tracks hold 1-frame yaw jumps to 179 deg (> 60 deg/frame 0.29 % of those frames vs 0.0001 %); replay
# copies the per-frame yaw step, so such windows gave hw8v2nL non-human head snaps (0.03 % of frames, 9 % of walks).
YAW_STEP_MAX = 45.3
YAW_STEP_PEOPLE_MAX = 60.8          # the largest of those steps: no walker head may turn faster (index / 300-walk gate)


def yaw_steps_over(yaw_deg, lim=YAW_STEP_PEOPLE_MAX):
    """Frames whose yaw step (deg/frame) exceeds people's well-defined maximum."""
    return int((np.abs(wrap(np.diff(np.asarray(yaw_deg, float)))) > lim).sum())


def library_snaps(lib, yaw_max=YAW_STEP_MAX):
    """Selectable replay windows (valid starts) holding a yaw step > yaw_max; 0 for a library passed through
    clean_library (gate (a): checked before every hw8 render that uses lib_yaw_max)."""
    hw = lib["ref"].astype(float) + lib["off"].astype(float); st = lib["stretch"]
    bad = np.r_[False, (st[1:] == st[:-1]) & (np.abs(wrap(np.diff(hw))) > yaw_max)]
    cs = np.r_[0, np.cumsum(bad)]; i = np.arange(len(hw)); e = np.minimum(i + SEG + FADE, len(hw))
    return int((lib["valid"] & ((cs[e] - cs[i]) > 0)).sum())


def clean_library(lib, yaw_max=YAW_STEP_MAX):
    """The library with every replay window (start .. start + SEG + FADE) that holds a head yaw step > yaw_max deg/frame
    marked invalid (George 2026-12-20: fix the head snaps before release). Cached on the library dict."""
    key = ("_clean", yaw_max)
    if key not in lib:
        hw = lib["ref"].astype(float) + lib["off"].astype(float); st = lib["stretch"]
        bad = np.r_[False, (st[1:] == st[:-1]) & (np.abs(wrap(np.diff(hw))) > yaw_max)]
        cs = np.r_[0, np.cumsum(bad)]; i = np.arange(len(hw)); e = np.minimum(i + SEG + FADE, len(hw))
        lib[key] = dict(lib, valid=lib["valid"] & ((cs[e] - cs[i]) == 0))
        if library_snaps(lib[key], yaw_max):
            raise RuntimeError("clean_library: selectable windows still hold yaw steps above the limit")
    return lib[key]


# ---------------------------------------------------------------- route geometry -------------------------------------
class Route:
    """The plan path as a function of arc length s (m). smooth: Gaussian sigma (m) along the arc, so grid-path corners
    are cut as people do (a 90 deg corner by ~0.1 m at 0.3 m); goal arc lengths keep their order (map with .s_of)."""

    def __init__(self, pos, smooth=0.3, step=0.05):
        P = np.asarray(pos, float); s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; self.s_plan = s
        if smooth and s[-1] > 0:
            u = np.arange(0.0, s[-1] + 1e-9, step); Q = np.stack([np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])], -1); self.pos0 = Q
            k = int(3 * smooth / step); g = np.exp(-0.5 * (np.arange(-k, k + 1) * step / smooth) ** 2); g /= g.sum()
            Q = np.stack([np.convolve(np.pad(Q[:, i], k, mode="edge"), g, "valid") for i in range(2)], -1)
            sq = np.r_[0.0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]; self._map = (u, sq); P, s = Q, sq
        else:
            self._map = (s, s); self.pos0 = P
        self.pos, self.s = P, s; self.end = float(self.s[-1])

    def on_footprint(self, Q):
        """Replace the dense points by Q (same samples) and re-measure arc length (plan arc -> arc map kept per sample)."""
        Q = np.asarray(Q, float); sq = np.r_[0.0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
        self._map = (self._map[0], sq) if len(self._map[0]) == len(Q) else (sq, sq); self.pos, self.s = Q, sq; self.end = float(sq[-1])

    def s_of(self, s_plan):
        """Arc length on this (smoothed) route of the plan arc length s_plan."""
        return np.interp(s_plan, *self._map)

    def at(self, s):
        s = np.clip(s, 0.0, self.end); return np.stack([np.interp(s, self.s, self.pos[:, 0]), np.interp(s, self.s, self.pos[:, 1])], -1)

    def tangent(self, s, d=0.4):
        """Forward-looking direction at s (deg): towards the point d m further."""
        s = np.asarray(s, float); a = self.at(np.minimum(s, self.end - d)); b = self.at(np.minimum(s, self.end - d) + d)
        return np.degrees(np.arctan2(b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]))

    def turns(self, s):
        return np.array([wrap(self.tangent(s + d) - self.tangent(s)) for d in TURN_D])


# ---------------------------------------------------------------- hw8r: replay -----------------------------------------
W_COST = dict(spd=0.25, off=25.0, hp=10.0, turn=30.0, pause_d=0.4, miss=4.0, spont=2.0, temp=0.3, step=2, pause_s=0.3, pause_miss=8.0)


def pause_left(lib):
    """Per library frame: seconds of pause left in its pause run (0 when moving)."""
    if "_pleft" not in lib:
        p = lib["paused"]; r = np.zeros(len(p), np.float32); s0, ln = runs(p)
        for a, l in zip(s0, ln):
            r[a:a + l] = (l - np.arange(l)) * DT
        lib["_pleft"] = r
    return lib["_pleft"]


def replay(route, stops, N, lib, rng, w=W_COST, pauses=False, pause_q=None, repeat_dh=True):
    """Speed along the route, head offset (deg, re travel) and head pitch per frame from matched Nymeria windows.
    stops: arc lengths where the walk should pause (goal arrivals). Returns s [N], off [N], hp [N], src [N] (library idx).
    pauses (George 2026-12-16, rule 3): each pause gets a duration drawn from the Nymeria pause durations (as hw8s); while
    it lasts, windows that are paused with about the remaining time left are chosen (a segment is cut where the window's
    pause and the drawn pause disagree), so pause lengths follow people instead of the 2 s segment grid.
    pause_q (George 2026-12-17: match people's pause median as the scorer measures it): pause durations drawn from these
    quantiles (people's chord-measured pauses, evenly spaced probabilities) instead of the library's instantaneous ones.
    repeat_dh=False (George 2026-12-20, loop fix): a library frame already replayed in the last SEG frames adds no head
    rotation (dh 0). In a pause the window is re-picked every 2 frames when its pause and the drawn one disagree, and the
    same window can win again and again (src i0, i0+1, i0, i0+1, ...); its per-frame rotation was added each time, so a
    window caught mid-turn spun the head (hw8v2nLe s300 house_00617: +1170 deg in one pause)."""
    cand = np.nonzero(lib["valid"])[0][::w["step"]]
    if pauses:
        PL = pause_left(lib); Fpl = PL[cand]; Fp = lib["paused"][cand]
    prem, was_p = 0.0, False
    F = {k: lib[k][cand] for k in ("spd", "off", "hp", "dseg", "pdist") + tuple(f"turn{d}" for d in TURN_D)}
    s = np.zeros(N); off = np.zeros(N); hp = np.zeros(N); src = np.zeros(N, np.int64); dh = np.zeros(N)
    hw = lib["ref"].astype(float) + lib["off"].astype(float)
    pos_s, cur = 0.0, None; t = 0; stops = np.sort(np.asarray(stops, float))
    while t < N:
        tr = route.turns(pos_s); c = sum(np.abs(wrap(F[f"turn{d}"] - tr[j])) for j, d in enumerate(TURN_D)) / w["turn"]
        if cur is not None:
            c = c + np.abs(F["spd"] - cur[0]) / w["spd"] + np.abs(wrap(F["off"] - cur[1])) / w["off"] + np.abs(F["hp"] - cur[2]) / w["hp"]
        else:
            c = c + F["spd"] / w["spd"]                                          # start from standing
        ahead = stops[stops > pos_s + 0.05]; gd = ahead[0] - pos_s if len(ahead) else np.inf
        want = gd <= F["dseg"] + 0.3
        with np.errstate(invalid="ignore"):
            hit = np.nan_to_num(np.abs(F["pdist"] - gd) / w["pause_d"], nan=np.inf)
        c = c + np.where(want, np.minimum(hit, w["miss"]), np.where(np.isfinite(F["pdist"]), w["spont"], 0.0))
        if route.end - pos_s < 0.2:                                              # route done: stand
            c = c + F["spd"] / w["spd"]
        elif pauses and was_p:                                                   # in a pause: keep the drawn duration
            c = c + np.where(Fp, np.minimum(np.abs(Fpl - prem) / w["pause_s"], w["pause_miss"]), 0.0 if prem <= DT else w["pause_miss"])
        p = np.exp(-(c - c.min()) / w["temp"]); i0 = cand[rng.choice(len(cand), p=p / p.sum())]
        L = min(SEG, N - t); seg = slice(i0, i0 + L)
        sp, of, hq = lib["spd"][seg].astype(float), lib["off"][seg].astype(float), lib["hp"][seg].astype(float)
        if cur is not None:                                                      # cross-fade from the current values
            f = 1.0 - mj((np.arange(L) + 1) / FADE)
            sp = sp + (cur[0] - sp[0]) * f; of = of + wrap(cur[1] - of[0]) * f; hq = hq + (cur[2] - hq[0]) * f
        for k in range(L):
            if pauses and route.end - pos_s >= 0.2:
                ip = sp[k] < STILL
                if ip and not was_p:                                             # pause onset: draw its duration
                    prem = float(np.interp(rng.random(), np.linspace(0, 1, len(pause_q)), pause_q)) if pause_q else float(rng.choice(lib["pause_s"]))
                if k >= 2 and was_p and ip == (prem <= 0.0):                     # window and drawn pause disagree: re-pick
                    L = k; sp, of, hq = sp[:L], of[:L], hq[:L]; break
            pos_s = min(pos_s + max(sp[k], 0.0) * DT, route.end); s[t + k] = pos_s; off[t + k] = of[k]; hp[t + k] = hq[k]; src[t + k] = i0 + k
            j = i0 + k; dh[t + k] = wrap(hw[j] - hw[j - 1]) if j > 0 and lib["stretch"][j - 1] == lib["stretch"][j] else 0.0
            if not repeat_dh and (src[max(0, t + k - SEG):t + k] == j).any():  # a replayed frame again: no rotation
                dh[t + k] = 0.0
            if pauses:
                was_p = sp[k] < STILL; prem = prem - DT if was_p else 0.0
        cur = (sp[-1], of[-1], hq[-1]); t += L
    return s, wrap(off), hp, src, dh


def complementary(ref, off, dh, tau=0.7, tgt_wn=None, recenter=None, rng=None, walking=None):
    """Head yaw: the human's own head rotation per frame (dh, world) plus a slow pull (time constant tau s) towards the
    walk's travel + the human offset, so head kinematics stay human while the head stays anchored to this route.
    recenter (George 2026-12-16, rule 5) = dict(thresh deg, gain, dur0 s, dur_k deg/s): instead of the continuous pull,
    when the head is more than thresh off the target a discrete min-jerk head turn removes gain x the error (duration
    dur0 + A / dur_k, as hw8s head moves); no drift in between.
    recenter hold_q (George 2026-12-17, return to path; tjepa-redux: people's head-on-path excursions reverse within ~0.7 s,
    ours persist): once the head is more than hold_band deg off the travel direction, it turns back to it (same
    min-jerk move, removing hold_gain x the head-on-path angle) after a duration drawn from hold_q (people's head-on-path
    excursion durations, s, evenly spaced quantiles), on walking frames only (walking [n] bool); rng draws the durations.
    hold_ref "target": the clock and the return use the drift from the pull target (travel + human offset) instead.
    pull_tau (s): with recenter, also a continuous decay of the drift from the target (time constant pull_tau; the
    return as the second half of the excursion, no new head-move onset; tjepa-redux 2026-12-17).
    unwrapped (George 2026-12-20): the recentre, return and pull errors are measured on the unwrapped head and target
    (no wrap to +-180), so a replayed turn the route does not make is unwound. Wrapped, a person's turnaround replayed
    where the route turns little left the head > 180 deg past the target and the shortest way on was to complete the
    circle (hw8v2nLe s300: 121 of 146 turns > 250 deg, people 0.5 % of turns vs Le 1.2 %)."""
    n = len(ref); hy = np.zeros(n); hy[0] = ref[0] + off[0]; k = 1.0 - math.exp(-DT / tau)
    tg = np.degrees(np.unwrap(np.radians(np.asarray(ref, float) + off)))
    tg = inertia(tg, tgt_wn) if tgt_wn else tg                                 # smooth pull target (route kinks, cross-fades)
    if recenter:
        rc = dict(dict(thresh=25.0, gain=0.9, dur0=0.25, dur_k=120.0, hold_q=None, hold_band=5.0, hold_gain=1.0, hold_ref="path", pull_tau=None,
                       unwrapped=False), **recenter)
        wr = (lambda x: x) if rc["unwrapped"] else wrap
        # unwrapped: the path heading on the target's branch (within 180 of tg), so return-to-path and recentre never ask
        # for headings a full turn apart when the human offset winds past +-180 (review M1: they then fought forever)
        rf = tg - wrap(tg - np.asarray(ref, float)) if rc["unwrapped"] else ref
        inc = np.zeros(n + 1); busy = 0; hq = rc["hold_q"]; x0 = None; rng = rng if rng is not None else np.random.default_rng(0)
        draw = lambda: float(np.interp(rng.random(), np.linspace(0, 1, len(hq)), hq)) / DT
        for t in range(1, n):
            h = hy[t - 1] + dh[t]; A = None
            if rc["pull_tau"]:                                                  # + continuous decay towards the target
                h = h + float(wr(tg[t] - h - inc[t])) * (1.0 - math.exp(-DT / rc["pull_tau"]))
            e = float(wr(tg[t] - h))
            if hq:                                                             # head-on-path excursion clock
                ep = float(wr(rf[t] - h - inc[t])) if rc["hold_ref"] == "path" else float(wr(tg[t] - h - inc[t]))
                if abs(ep) <= rc["hold_band"] or (walking is not None and not walking[t]):
                    x0 = None
                elif x0 is None:
                    x0, D = t, draw()
            if t >= busy and abs(e) > rc["thresh"]:
                A = rc["gain"] * e
            elif hq and t >= busy and x0 is not None and t - x0 >= D:
                A = rc["hold_gain"] * ep; x0 = None
            if A is not None:
                d = max(2, int(round((rc["dur0"] + abs(A) / rc["dur_k"]) / DT)))
                r = mj(np.arange(d + 1) / d); m = min(d, n - t); inc[t:t + m] += np.diff(A * r)[:m]; busy = t + d
            hy[t] = h + inc[t]
        return wrap(hy)
    for t in range(1, n):
        h = hy[t - 1] + dh[t]; hy[t] = h + wrap(tg[t] - h) * k
    return wrap(hy)


def inertia(y, wn, zeta=1.0, sub=4):
    """Head inertia (George 2026-12-16: head turns looked jerky): critically damped second-order follower of the planned
    head angle y (deg, unwrapped), natural frequency wn rad/s (lag ~2 / wn s, acceleration bounded by the plant); zeta < 1
    underdamped (quicker starts, slight overshoot)."""
    x, v, out, h = float(y[0]), 0.0, np.empty(len(y)), DT / sub
    for t, u in enumerate(y):
        for _ in range(sub):
            v += (wn * wn * (u - x) - 2.0 * zeta * wn * v) * h; x += v * h
        out[t] = x
    return out


# ---------------------------------------------------------------- hw8s: state machine ---------------------------------
SM = dict(acc=0.8, dec=0.9, p_door=0.25, door_pause=0.5, spont_per_m=0.02, turn_slow=0.5, rate_move=26.0, rate_pause=30.0,
          amp_p50=20.0, amp_sig=0.6, hold_move=0.7, hold_pause=1.4, sway=3.0, sway_hz=0.9, onset_s=0.8,
          max_move=80.0, max_pause=120.0, pitch_gain=0.5, pitch_sd=8.0, p_sweep=0.7, sweep_amp=(40.0, 90.0), sweep_dps=(35.0, 60.0),
          onset_dps=90.0, dur0=0.25, dur_k=120.0, p_return=0.7, back_max=0.3, cv_sd=0.0, cv_tau=2.0, p_fast=0.0, fast_k=3.0)


def sm_speed(route, stops, doors, N, lib, rng, p=SM):
    """Stop-and-go speed: cruise per bout from Nymeria, decel to each stop, pause durations from Nymeria."""
    st = [(float(x), "goal") for x in stops] + [(float(x), "door") for x in doors if rng.random() < p["p_door"]]
    L, x = route.end, 1.0 / max(p["spont_per_m"], 1e-9)
    while x < L:
        st.append((x, "spont")); x += rng.exponential(1.0 / p["spont_per_m"])
    st = sorted((a, k) for a, k in st if 0.3 < a < L - 0.1)
    s = np.zeros(N); v = 0.0; pos = 0.0; t = 0; cvx = 0.0; vc = float(rng.choice(lib["cruise"])); pause_left = 0; paused = np.zeros(N, bool)
    while t < N:
        if pause_left > 0:
            s[t] = pos; paused[t] = True; pause_left -= 1; t += 1
            if pause_left == 0:
                vc = float(rng.choice(lib["cruise"]))
            continue
        nxt = next(((a, k) for a, k in st if a > pos + 1e-6), (L, "end"))
        th = abs(float(wrap(route.tangent(pos + 1.0) - route.tangent(pos))))
        if p["cv_sd"] > 0:                                                     # within-bout cruise variation (OU, log speed)
            cvx = cvx * math.exp(-DT / p["cv_tau"]) + p["cv_sd"] * math.sqrt(1 - math.exp(-2 * DT / p["cv_tau"])) * rng.standard_normal()
        vt = min(vc * math.exp(cvx) * (1.0 - p["turn_slow"] * min(1.0, th / 90.0)), math.sqrt(2 * p["dec"] * max(nxt[0] - pos, 0.0)))
        v = min(v + p["acc"] * DT, vt) if vt > v else max(vt, v - 2 * p["dec"] * DT)
        if nxt[0] - pos <= max(v * DT, 0.02) or v < 0.05 and nxt[0] - pos < 0.1:   # arrived
            pos = nxt[0]; v = 0.0; s[t] = pos
            d = float(rng.choice(lib["pause_s"])) * (p["door_pause"] if nxt[1] == "door" else 1.0)
            pause_left = N if nxt[1] == "end" else max(1, int(round(d / DT)))
            st = [(a, k) for a, k in st if a > pos + 1e-6]; t += 1; continue
        pos = min(pos + v * DT, L); s[t] = pos; t += 1
    return s, paused


def sm_head(route, s, paused, targets, lib, rng, p=SM, events=()):
    """Head yaw (deg, world) and pitch for the state machine. targets(t, pos, ref) -> list of (world_yaw, weight, elev).
    events: frames (room entries, pause starts) where a slow look-around sweep may start (p_sweep): sweep_amp deg to one
    side at sweep_dps, a hold, and back (George 2026-12-15: more continuous head turns, as in the Nymeria videos)."""
    N = len(s); pos = route.at(s); ref = travel_ref(pos)
    # base: travel; in a pause hold the arrival direction, then turn to the departure direction in the last onset_s
    base = ref.copy(); ps, pl = runs(paused); m = int(round(p["onset_s"] / DT))
    for a, l in zip(ps, pl):
        arr = ref[max(a - 6, 0)]; dep = ref[min(a + l + 6, N - 1)]; e = a + l
        mm = max(m, int(round(abs(float(wrap(dep - arr))) / p["onset_dps"] / DT)))   # people: ~70-90 deg/s (onset profiles)
        base[a:e] = arr; k0 = max(a, e - mm); r = mj((np.arange(k0, e + 1) - k0 + 1) / (e + 1 - k0))
        base[k0:e + 1] = arr + wrap(dep - arr) * r[: len(base[k0:e + 1])]
    hm, hpz = float(lib["hp_moving"][1]), float(lib["hp_paused"][1])
    off = np.zeros(N); poff = np.zeros(N); pcur = 0.0; t = 0; cur = 0.0; tt = np.arange(N) * DT; ph = rng.uniform(0, 2 * math.pi)
    ev = sorted(int(e) for e in events if rng.random() < p["p_sweep"])
    while t < N:
        rate = (p["rate_pause"] if paused[t] else p["rate_move"]) / 60.0
        gap = max(1, int(round(rng.exponential(1.0 / rate) / DT))); e = next((x for x in ev if t < x <= t + gap), None)
        if e is not None:                                                      # look-around sweep
            off[t:e] = cur; poff[t:e] = pcur; t = e; ev = [x for x in ev if x > e]
            side = rng.choice([-1, 1]); A = rng.uniform(*p["sweep_amp"]); v = rng.uniform(*p["sweep_dps"])
            for a, b in ((cur, side * A), (side * A, side * A), (side * A, 0.0)):
                dur = max(2, int(round((abs(b - a) / v if a != b else rng.uniform(0.4, 1.0)) / DT)))
                r = mj((np.arange(dur) + 1) / dur); L = min(dur, N - t); off[t:t + L] = (a + (b - a) * r)[:L]; poff[t:t + L] = pcur; t += L
            cur = 0.0
            continue
        off[t:t + gap] = cur; poff[t:t + gap] = pcur; t += gap
        if t >= N:
            break
        lim = p["max_pause"] if paused[t] else p["max_move"]
        cands = [(wrap(y - base[t]), wt, el) for y, wt, el in targets(t, pos[t], base[t]) if abs(wrap(y - base[t])) <= lim]
        hb = hpz if paused[t] else hm
        if cands and rng.random() < 0.8:
            o = np.array([c[0] for c in cands]); wt = np.array([c[1] for c in cands]) * np.exp(-np.abs(wrap(o - cur)) / 40.0)
            ci = rng.choice(len(o), p=wt / wt.sum()); goal = float(o[ci]); pgoal = p["pitch_gain"] * (cands[ci][2] - hb)
        else:
            goal = float(np.clip(cur + rng.choice([-1, 1]) * rng.lognormal(math.log(p["amp_p50"]), p["amp_sig"]), -lim, lim))
            pgoal = float(rng.normal(0.0, p["pitch_sd"]))
        A = abs(goal - cur); dk = p["fast_k"] if p["p_fast"] > 0 and rng.random() < p["p_fast"] else 1.0   # rule 4: fast shifts
        dur = max(2, int(round((p["dur0"] + A / p["dur_k"]) / dk / DT)))
        r = mj((np.arange(dur) + 1) / dur); seg = cur + (goal - cur) * r; L = min(dur, N - t); off[t:t + L] = seg[:L]
        poff[t:t + L] = (pcur + (pgoal - pcur) * r)[:L]; t += L
        hold = max(1, int(round(rng.gamma(2.0, (p["hold_pause"] if t < N and paused[min(t, N - 1)] else p["hold_move"]) / 2.0) / DT)))
        L = min(hold, N - t); off[t:t + L] = goal; poff[t:t + L] = pgoal; t += L
        if t < N and rng.random() < p["p_return"]:                             # return towards travel
            back = goal * rng.uniform(0.0, p["back_max"]); dur = max(2, int(round((p["dur0"] + abs(goal - back) / p["dur_k"]) / DT)))
            r = mj((np.arange(dur) + 1) / dur); L = min(dur, N - t); off[t:t + L] = (goal + (back - goal) * r)[:L]
            poff[t:t + L] = (pgoal * (1 - r))[:L]; t += L; cur = back; pcur = 0.0
        else:
            cur = goal; pcur = pgoal
    v = np.r_[0.0, np.hypot(*np.diff(pos, axis=0).T) / DT]
    sway = p["sway"] * np.clip(v / 1.0, 0, 1.2) * np.sin(2 * math.pi * p["sway_hz"] * tt + ph)
    if p.get("base_wn"):                                                       # smooth the travel component (route kinks)
        base = inertia(np.degrees(np.unwrap(np.radians(base))), p["base_wn"])
    hy = wrap(base + off + sway)
    tgt = np.where(paused, hpz, hm) + poff; hp = np.zeros(N); hp[0] = tgt[0]; k = 1.0 - math.exp(-DT / 0.4)
    for t in range(1, N):
        hp[t] = hp[t - 1] + (tgt[t] - hp[t - 1]) * k
    return hy, hp


# ---------------------------------------------------------------- novelty route ------------------------------------------
def novel_route(reach, node_rooms, start, rng, length=200.0, lo=2.0, hi=8.0, nov=2.0):
    """Goal-to-goal route on the house's reachable grid (plan.House: clearance-weighted shortest paths, Chaikin-smoothed)
    with a novelty bias (George 2026-12-15: walkers stuck in one room): legs lo-hi m geodesic, never straight back, goal
    weight (1 + visits of its room)^-nov, a room's visits counted on each arrival. Returns route points [M, 2] and the
    goal point indices (the stops)."""
    from . import plan as P
    h = P.House(np.asarray(reach, float)); cur = h.node(start); last = None; visits = {}; pts = [h.reach[cur][None]]; goals = []; L = 0.0
    visits[int(node_rooms[cur])] = 1
    while L < length:
        d = h.geo[cur]; c = np.nonzero((d >= lo) & (d <= hi))[0]
        if last is not None and len(c):
            keep = h.geo[last, c] > d[c] * 0.5; c = c[keep] if keep.any() else c
        if not len(c):
            c = np.nonzero(np.isfinite(d) & (d >= 1.0))[0]
            if not len(c):
                break
        w = (1.0 + np.array([visits.get(int(node_rooms[i]), 0) for i in c], float)) ** -nov; g = int(c[rng.choice(len(c), p=w / w.sum())])
        sp = P.smooth(h.path(cur, g)); pts.append(sp[1:]); L += float(np.hypot(*np.diff(sp, axis=0).T).sum())
        goals.append(sum(len(x) for x in pts) - 1); r = int(node_rooms[g]); visits[r] = visits.get(r, 0) + 1; last, cur = cur, g
    return np.concatenate(pts), np.array(goals, int)


# ---------------------------------------------------------------- one walk ---------------------------------------------
SPEED = 1.5                         # walking speed x Nymeria (George 2026-12-15: "a tad slow, 1.5x"); pauses unchanged


def scaled(lib, k):
    """The library with speeds (and the distances derived from them) x k."""
    if k == 1.0:
        return lib
    key = ("_scaled", k)
    if key not in lib:
        lib[key] = dict(lib, spd=lib["spd"] * k, cruise=lib["cruise"] * k, dseg=lib["dseg"] * k, pdist=lib["pdist"] * k)
    return lib[key]


GAIT = dict(amp=0.02, stride=1.3, v_full=1.0, side_per_min=0.0, side_m=0.12, side_s=0.6, side_hold=(0.5, 2.0))


def gait_sway(pos, ref, s, rng, g):
    """Rule 1 (George 2026-12-16): head/camera lateral sway, phase-locked to distance walked (one cycle per stride, as
    the head shifts over the stance foot), amp m at full speed (scaled by speed), plus rare side-steps (side_per_min while
    moving: a min-jerk lateral shift of side_m over side_s, held side_hold s, and back). The route heading and travel_ref
    are not changed (computed from the unswayed path). Returns the lateral offset per frame (m, + = right of travel)."""
    g = dict(GAIT, **g); N = len(s); v = np.r_[0.0, np.diff(s) / DT]
    v = np.convolve(np.pad(v, 3, mode="edge"), np.ones(7) / 7, "valid")
    lat = g["amp"] * np.clip(v / g["v_full"], 0, 1) * np.sin(2 * math.pi * s / g["stride"] + rng.uniform(0, 2 * math.pi))
    if g["side_per_min"] > 0:
        t = int(rng.exponential(60.0 / g["side_per_min"]) / DT)
        while t < N:
            if v[t] > STILL:
                d = max(2, int(round(g["side_s"] / DT))); hd = int(round(rng.uniform(*g["side_hold"]) / DT)); A = rng.choice([-1, 1]) * g["side_m"]
                prof = np.r_[mj((np.arange(d) + 1) / d), np.ones(hd), 1 - mj((np.arange(d) + 1) / d)] * A
                m = min(len(prof), N - t); lat[t:t + m] += prof[:m]; t += len(prof)
            t += max(1, int(rng.exponential(60.0 / g["side_per_min"]) / DT))
    r = np.radians(ref); return lat, np.stack([np.cos(r), -np.sin(r)], -1)    # right of yaw atan2(dx, dz): (cos, -sin)


def _edges(reach, grid=0.25):
    """Segments [E, 2, 2] between 4-neighbour reachable nodes (an isolated node: a zero-length segment)."""
    R = np.asarray(reach, float)[:, :2]; o = R.min(0); key = {tuple(k): i for i, k in enumerate(np.round((R - o) / grid).astype(int))}
    E = []; deg = np.zeros(len(R), int)
    for (ix, iz), i in key.items():
        for dx, dz in ((1, 0), (0, 1)):
            j = key.get((ix + dx, iz + dz))
            if j is not None:
                E.append((R[i], R[j])); deg[i] += 1; deg[j] += 1
    E += [(R[i], R[i]) for i in np.nonzero(deg == 0)[0]]
    return np.array(E, float).reshape(-1, 2, 2)


def footprint(pos, reach, tol):
    """Positions moved onto the reachable footprint: points within tol of a grid edge between two 4-neighbour reachable
    nodes (tubes; with tol = half the grid step a cell with 4 reachable corners is covered and every point is within
    half the cell diagonal, 0.177 m, of a node; flat along walls, unlike a union of node discs, whose scalloped edge a
    step's chord leaves). A point outside goes to the nearest point of the union (the nearest tube's)."""
    pos = np.asarray(pos, float); E = _edges(reach); A, B = E[:, 0], E[:, 1]; AB = B - A; L2 = np.maximum((AB ** 2).sum(-1), 1e-12)
    out = pos.copy()
    for c in np.array_split(np.arange(len(pos)), max(1, len(pos) // 100)):
        P = pos[c, None]; u = np.clip(((P - A[None]) * AB[None]).sum(-1) / L2[None], 0, 1); Q = A[None] + u[..., None] * AB[None]
        d2 = ((P - Q) ** 2).sum(-1); i = d2.argmin(1); q = Q[np.arange(len(c)), i]; d = np.sqrt(d2[np.arange(len(c)), i])
        k = np.where(d > tol, tol / np.maximum(d, 1e-12), 1.0); out[c] = q + (pos[c] - q) * k[:, None]
    return out


def footprint_dist(pos, reach):
    """Distance of each position to the nearest grid edge (footprint())."""
    pos = np.asarray(pos, float); E = _edges(reach); A, B = E[:, 0], E[:, 1]; AB = B - A; L2 = np.maximum((AB ** 2).sum(-1), 1e-12); d = np.empty(len(pos))
    for c in np.array_split(np.arange(len(pos)), max(1, len(pos) // 100)):
        P = pos[c, None]; u = np.clip(((P - A[None]) * AB[None]).sum(-1) / L2[None], 0, 1); d[c] = np.sqrt(((P - A[None] - u[..., None] * AB[None]) ** 2).sum(-1).min(1))
    return d


FP_MARGIN = 0.0125                  # m: the route and sway aim this far inside reach_tol; sway_scale checks shares in 0.1
                                    # steps and its smoothed share falls between them (Le s300 pose: the final
                                    # footprint() moved frames up to 1.03 cm without it), so the jump-prone safety net idles


def route_footprint(R, reach, tol, k=6):
    """The corner-cut route kept on the footprint without jumps: each dense sample moves from the uncut plan path
    (R.pos0, on the grid) towards its corner-cut point (R.pos) by the largest share that stays on the footprint, smoothed
    along the route (sway_scale, +-k samples); a last footprint() catches what the plan path itself leaves. Returns the
    dense points (same arc parameter R.s)."""
    D = R.pos - R.pos0; return footprint(R.pos0 + D * sway_scale(R.pos0, D, reach, tol, k=k)[:, None], reach, tol)


def sway_scale(pos, off, reach, tol, k=4, n=11):
    """Per frame, the largest share a in [0, 1] of the sway offset off [N, 2] that keeps the segment pos -> pos + a off on
    the footprint (pos is on it), then a running minimum over +-k frames averaged over +-k frames (never above the frame's
    own share, and continuous): the sway shrinks smoothly near walls instead of being clipped."""
    pos, off = np.asarray(pos, float), np.asarray(off, float); A = np.linspace(0.0, 1.0, n)
    d = footprint_dist((pos[:, None] + A[None, :, None] * off[:, None]).reshape(-1, 2), reach)
    ok = (d <= tol + 1e-9).reshape(len(pos), n); first_bad = np.where(ok.all(1), n, np.argmin(ok, 1)); a = A[np.maximum(first_bad - 1, 0)]
    a = np.where(first_bad == 0, 0.0, a); N = len(a)
    mn = np.array([a[max(0, t - k):t + k + 1].min() for t in range(N)])
    return np.array([mn[max(0, t - k):t + k + 1].mean() for t in range(N)])


def motion(variant, plan_pos, goal_frames, N, lib, rng, plan_rooms=None, objects=None, obj_rooms=None, speed=SPEED, head_wn=None, head_zeta=1.0, part_wn=None, sm=None, tau=0.7,
           route_smooth=0.3, pauses=False, recenter=None, gait=None, w_cost=None, pause_q=None, reach=None, reach_tol=None, repeat_dh=True):
    """Re-timed body path and head for one walk. variant 'replay' | 'sm'. plan_pos [M, 2] (x_u, z_u); goal_frames
    (plan frame indices, >= 0); plan_rooms [M] room per plan frame; objects [k, 3] (x_u, z_u, y) with obj_rooms [k].
    Returns dict pos_u [N, 2], travel_deg [N], head_yaw_deg [N], head_pitch_deg [N], state [N] (moving / pause /
    pre_walk / start), goal_frames [len(goal_frames)] (first frame at or past each goal, N if not reached), s [N].
    Rule options (George 2026-12-16, off by default): route_smooth (m, corner cutting; rule 2), pauses (replay pause
    durations; rule 3), recenter (replay discrete re-centering; rule 5), gait (dict, head/camera sway; rule 1); hw8s fast
    head shifts via sm p_fast / fast_k (rule 4). w_cost: replay window-cost overrides (W_COST keys, e.g. spont: the
    penalty on spontaneous pauses; 0 lets them occur at the library rate). pause_q: replay pause-duration quantiles.
    reach_tol (m, with reach [K, 2+]): keep the camera within reach_tol of a grid edge between reachable nodes (George
    2026-12-20, depth option b: the corner cutting and sway may not leave the footprint the agent can stand on; see
    footprint(), route_footprint(), sway_scale()); the returned fp_moved is how far the final safety footprint() moved.
    repeat_dh: see replay()."""
    R = Route(plan_pos, smooth=route_smooth)
    if reach_tol is not None:                                                  # the route on the footprint (its own arc
        R.on_footprint(route_footprint(R, reach, reach_tol - FP_MARGIN))       # length: speeds stay the walker's)
    gf = np.asarray(goal_frames, int); stops = R.s_of(R.s_plan[gf]); lib = scaled(lib, speed)
    if variant == "replay":
        s, off, hp, src, dh = replay(R, stops, N, lib, rng, w=dict(W_COST, **(w_cost or {})), pauses=pauses, pause_q=pause_q,
                                  repeat_dh=repeat_dh); pos = R.at(s); ref = travel_ref(pos)
        paused = np.r_[True, np.diff(s) < STILL * DT]
        hy = complementary(ref, off, dh, tau=tau, tgt_wn=part_wn, recenter=recenter, rng=rng if recenter and recenter.get("hold_q") else None, walking=~paused)
    else:
        doors = R.s_of(R.s_plan[1:][np.diff(plan_rooms) != 0]) if plan_rooms is not None else np.zeros(0)
        s, paused = sm_speed(R, stops, doors, N, lib, rng, p=dict(SM, **(sm or {}))); pos = R.at(s); ref = travel_ref(pos); src = np.full(N, -1)
        sp_ = np.interp(s, R._map[1], R._map[0])                                # back to plan arc length
        rooms = None if plan_rooms is None else np.asarray(plan_rooms)[np.clip(np.searchsorted(R.s_plan, sp_), 0, len(R.s_plan) - 1)]

        def targets(t, p_, b):
            out = []
            if objects is not None and len(objects):
                d = objects[:, :2] - p_; dist = np.hypot(d[:, 0], d[:, 1]); m = (dist > 1.0) & (dist < 6.0)
                if rooms is not None and obj_rooms is not None:
                    m &= obj_rooms == rooms[t]
                out += [(float(np.degrees(math.atan2(a, b_))), 1.0, float(np.degrees(math.atan2(CAM_H - y, r))))
                        for (a, b_), y, r in zip(d[m], objects[m, 2], dist[m])]
            for x, h in ((stops[stops > s[t]], 0.0), (doors[doors > s[t]] if len(doors) else doors, 1.0)):   # goal floor point, doorway
                if len(x) and x[0] - s[t] < 6.0:
                    q = R.at(x[0]) - p_
                    if np.hypot(*q) > 0.5:
                        out.append((float(np.degrees(math.atan2(q[0], q[1]))), 2.0, float(np.degrees(math.atan2(CAM_H - h, np.hypot(*q))))))
            return out
        ps_, _ = runs(paused); entries = np.nonzero(np.diff(rooms) != 0)[0] + 1 if rooms is not None else []
        hy, hp = sm_head(R, s, paused, targets, lib, rng, p=dict(SM, base_wn=part_wn, **(sm or {})), events=list(ps_) + list(entries))
    if head_wn:                                                                # head inertia (second-order)
        hy = wrap(inertia(np.degrees(np.unwrap(np.radians(hy))), head_wn, head_zeta))
        hp = inertia(np.asarray(hp, float), head_wn, head_zeta)
    hp = np.clip(hp, *HP_CAP); state = np.where(paused, "pause", "moving").astype("<U8")
    mv = ~paused; ms, ml = runs(mv)
    for a in ms:
        state[max(0, a - 11):a][paused[max(0, a - 11):a]] = "pre_walk"
    gfn = np.array([int(np.argmax(s >= x - 1e-6)) if (s >= x - 1e-6).any() else N for x in stops], int)
    if gait is not None:                                                       # rule 1: sway the head/camera position only
        lat, nrm = gait_sway(pos, ref, s, rng, gait); off = lat[:, None] * nrm
        if reach_tol is not None:
            off = off * sway_scale(pos, off, reach, reach_tol - FP_MARGIN)[:, None]
        pos = pos + off
    fp = 0.0
    if reach_tol is not None:                                                  # safety net; fp: how far it moved (m)
        p2 = footprint(pos, reach, reach_tol); fp = float(np.hypot(*(p2 - pos).T).max()); pos = p2
    return dict(fp_moved=fp, pos_u=pos, travel_deg=ref, head_yaw_deg=hy, head_pitch_deg=hp, state=state, goal_frames=gfn, s=s, src=src)

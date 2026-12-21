"""hw8 pose-only motion: synthetic library, both variants run, stay on the route, keep frame count, pause at goals."""
import numpy as np

from datasets.prep.procthor_routes import hw8


def _lib(rng, n=6000):
    t = np.arange(n) * hw8.DT; walk = (np.sin(t / 1.5) > -0.6)
    spd = np.where(walk, 1.0 + 0.1 * rng.standard_normal(n), 0.0).clip(0)
    ref = np.cumsum(rng.normal(0, 1.0, n)); L = dict(spd=spd.astype(np.float32), off=(10 * np.sin(t)).astype(np.float32),
                                                     hp=np.full(n, 12.0, np.float32), ref=ref.astype(np.float32), paused=spd == 0,
                                                     stretch=np.zeros(n, np.int32), rec=np.zeros(n, np.int32))
    L.update(hw8.features(L)); return L


def _route():
    a = np.linspace(0, 115, 1000); return np.stack([a * 0 + np.where(a < 50, 0, a - 50), np.minimum(a, 50)], -1)


def test_travel_ref_interpolates_stops():
    pos = np.r_[np.stack([np.zeros(30), np.arange(30) * 0.1], -1), np.tile([[0, 2.9]], (20, 1)),
                np.stack([np.arange(1, 31) * 0.1, np.full(30, 2.9)], -1)]
    r = hw8.travel_ref(pos)
    assert abs(r[5]) < 1 and abs(r[-5] - 90) < 1 and 0 < r[40] < 90


def test_motion_both_variants():
    rng = np.random.default_rng(0); L = _lib(rng); pos = _route(); gf = np.array([200, 430, 700])
    objs = np.array([[1.0, 10.0, 0.5], [-2.0, 30.0, 1.0]]); rooms = np.zeros(1000, int)
    for v in ("replay", "sm"):
        m = hw8.motion(v, pos, gf, 1000, L, np.random.default_rng(1), rooms, objs, np.zeros(2, int))
        assert m["pos_u"].shape == (1000, 2) and np.all(np.diff(m["s"]) >= -1e-9)
        assert m["s"][-1] < 115 and m["s"][-1] > 20                       # about half the route at human speed
        assert np.isfinite(m["head_yaw_deg"]).all() and np.abs(np.diff(hw8.wrap(m["head_yaw_deg"]))).max() < 45
        assert (m["state"] == "pause").mean() > 0.02
        g = m["goal_frames"][0]
        if g < 1000:                                                      # the first goal: a stop near arrival
            assert (m["state"][g:g + 25] != "moving").any(), v


def test_eye_rule_runs_with_given_head():
    """gaze.run_walk with a fake renderer (blank segmentation, 5 m depth): hw8 eye stays within its limits."""
    from datasets.prep.procthor_routes import gaze, thor
    rng = np.random.default_rng(0); L = _lib(rng); pos = _route(); gf = np.array([200, 430, 700])
    m = hw8.motion("replay", pos, gf, 300, L, np.random.default_rng(1))

    def shot(t, y, p):
        return np.zeros((thor.H, thor.W, 3), np.uint8), np.zeros((thor.H, thor.W, 4), np.uint8), np.full((thor.H, thor.W), 5.0, np.float32), {}
    arr, rec = gaze.run_walk(shot, m["pos_u"], np.radians(m["travel_deg"]), pos[gf], m["goal_frames"], np.zeros(300, int), "hw8r",
                             np.random.default_rng(2), head_yaw_deg=m["head_yaw_deg"], head_pitch_deg=m["head_pitch_deg"], state=m["state"])
    assert rec["fixations"] > 20 and np.abs(arr["eye_in_head_deg"][:, 0]).max() <= gaze.POLICIES["hw8r"]["yaw_lim"] + 1e-6
    assert np.allclose(arr["head_yaw_deg"], m["head_yaw_deg"])


def test_novel_route_spreads_over_rooms():
    """Three 3x3 m rooms joined by 1 m doors: the novelty route visits every room early and stops at its goals."""
    import pytest
    pytest.importorskip("scipy")                          # plan.House (render env); not in the datasets env
    g = np.arange(0, 3.01, 0.25); room = [(x, z) for x in g for z in g]
    reach = np.array(room + [(x + 3.5, z) for x, z in room] + [(x + 7.0, z) for x, z in room]
                     + [(x, z) for x in (3.25,) for z in (1.25, 1.5, 1.75)] + [(x, z) for x in (6.75,) for z in (1.25, 1.5, 1.75)])
    rooms = np.floor(reach[:, 0] / 3.5).astype(int)
    pts, goals = hw8.novel_route(reach, rooms, reach[0], np.random.default_rng(0), length=40.0)
    assert len(goals) >= 5 and goals.max() < len(pts)
    first = [int(rooms[np.argmin(np.hypot(*(reach - pts[k]).T))]) for k in goals[:4]]
    assert len(set(first) | {0}) == 3


def test_clean_library_drops_windows_with_yaw_snaps():
    """A 1-frame head yaw jump above people's well-defined range invalidates every replay window that holds it."""
    L = _lib(np.random.default_rng(0)); L["ref"] = np.zeros_like(L["ref"]); L["off"] = np.zeros_like(L["off"])
    L["valid"] = np.ones(len(L["spd"]), bool); L["off"][3000:] = 100.0          # +100 deg in one frame at 3000
    C = hw8.clean_library(L)
    w = hw8.SEG + hw8.FADE
    assert not C["valid"][3000 - w + 1:3001].any()
    assert C["valid"][:3000 - w + 1].all() and C["valid"][3001:].all()
    assert hw8.clean_library(L) is C and L["valid"].all()                    # cached; the source library is unchanged


def test_snap_gates():
    """Gate (a): a cleaned library has no selectable window over the limit; the step counter flags non-human head turns."""
    L = _lib(np.random.default_rng(1)); L["ref"] = np.zeros_like(L["ref"]); L["off"] = np.zeros_like(L["off"])
    L["valid"] = np.ones(len(L["spd"]), bool); L["off"][2000:] = 100.0
    assert hw8.library_snaps(L) > 0 and hw8.library_snaps(hw8.clean_library(L)) == 0
    assert hw8.yaw_steps_over([0, 10, 80, 85]) == 1 and hw8.yaw_steps_over([170, -170, 179]) == 0   # wraps at +-180


def test_v2nlc_eye_steps_bounded():
    """hw8v2nLc (fake renderer, sharp-turn walk): no 1-frame eye turn beyond one capped shift step plus the head's turn,
    and the eye stays within its +-46.5 deg range."""
    from datasets.prep.procthor_routes import gaze, thor
    rng = np.random.default_rng(3); L = _lib(rng); a = np.linspace(0, 6 * np.pi, 1000)
    pos = np.stack([3 * np.sin(a) + a * 0.3, 3 * np.cos(a)], -1); gf = np.array([150, 400, 650, 900])
    m = hw8.motion("replay", pos, gf, 400, L, np.random.default_rng(4))

    def shot(t, y, p):
        return np.zeros((thor.H, thor.W, 3), np.uint8), np.zeros((thor.H, thor.W, 4), np.uint8), np.full((thor.H, thor.W), 5.0, np.float32), {}
    arr, rec = gaze.run_walk(shot, m["pos_u"], np.radians(m["travel_deg"]), pos[gf], m["goal_frames"], np.zeros(400, int), "hw8v2nLc",
                             np.random.default_rng(5), head_yaw_deg=m["head_yaw_deg"], head_pitch_deg=m["head_pitch_deg"], state=m["state"])
    w = lambda x: (x + 180.0) % 360.0 - 180.0
    eih = arr["eye_in_head_deg"][:, 0]; vf = gaze.POLICIES["hw8v2nLc"]["shift_dps"] * gaze.DT_MS / 1000.0
    assert np.abs(eih).max() <= 46.5 + 1e-6
    assert (np.abs(np.diff(eih)) <= vf + np.abs(w(np.diff(arr["head_yaw_deg"]))) + 1.0).all()


def _seam_walk(pol, seed, off=170.0, n=300):
    """Four 150 deg head turns at 30 deg/frame that cross the +-180 seam; fake renderer (no targets, 3 m depth)."""
    from datasets.prep.procthor_routes import gaze, thor
    w = lambda x: (x + 180.0) % 360.0 - 180.0
    dh = np.zeros(n)
    for t0 in (40, 100, 160, 220):
        dh[t0:t0 + 5] = 30.0
    hyu = np.cumsum(dh) + off; r = np.radians(hyu); pos = np.cumsum(0.1 * np.stack([np.sin(r), np.cos(r)], -1), 0)

    def shot(t, y, p):
        return np.zeros((thor.H, thor.W, 3), np.uint8), np.zeros((thor.H, thor.W, 4), np.uint8), np.full((thor.H, thor.W), 3.0, np.float32), {}
    arr, _ = gaze.run_walk(shot, pos, r, np.zeros((0, 2)), np.zeros(0, int), np.zeros(n, int), pol, np.random.default_rng(50 + seed),
                           head_yaw_deg=w(hyu), head_pitch_deg=np.full(n, 10.0), state=np.full(n, "moving"))
    return arr


def test_v2nlc_eye_not_pinned_across_seam():
    """Fable review finding 1+2: with the head turning across +-180, hw8v2nL / early v2nLc pinned the eye at the limit for
    60+ frames (8/10 seeds); v2nLc (continuous clamp, transit abort) releases it within a few frames."""
    for seed in (5, 7, 8, 9):
        eih = _seam_walk("hw8v2nLc", seed)["eye_in_head_deg"][:, 0]
        s, l = hw8.runs(np.abs(eih) >= 46.4)
        assert (l.max() if len(l) else 0) <= 8, (seed, l.max())
        assert np.abs(eih).max() <= 46.5 + 1e-6


def test_v2nld_eih_shift_lands_on_target():
    """transit_eih (v2nLd2/4): a multi-frame shift is planned in the head; where it lands the gaze is on its target (unless
    the target is beyond the eye range there), the eye never leaves its range mid-flight, and per-frame eye-in-head steps
    stay within one peak-speed step."""
    from datasets.prep.procthor_routes import gaze
    w = lambda x: (x + 180.0) % 360.0 - 180.0
    for pol in ("hw8v2nLd2", "hw8v2nLd4"):
        vf = gaze.POLICIES[pol]["shift_dps"] * gaze.DT_MS / 1000.0
        for seed in (5, 7):
            a = _seam_walk(pol, seed); eih = a["eye_in_head_deg"][:, 0]
            assert np.abs(eih).max() <= 46.5 + 1e-6
            sac = a["saccade"].astype(bool); fi = a["fix_idx"]
            ends = np.where(sac[:-1] & ~sac[1:])[0]                      # last shift frame before a fixation frame
            on = 0
            for t in ends:
                P = a["targets"][fi[t]]; cam = np.r_[a["pos_u"][t, 0], 1.5, a["pos_u"][t, 1]]
                ty = np.degrees(np.arctan2(P[0] - cam[0], P[2] - cam[2]))
                if abs(w(ty - a["head_yaw_deg"][t])) < 46.0:
                    on += abs(w(a["yaw_deg"][t] - ty)) < 0.5
                    assert abs(w(a["yaw_deg"][t] - ty)) < 0.5, (pol, seed, t)
            assert on > 3
            mid = sac[1:] & sac[:-1] & (fi[1:] == fi[:-1])                 # frames inside one shift
            assert (np.abs(np.diff(eih))[mid] <= vf + 1e-6).all()



def test_lead_goal_ahead_of_head_in_sustained_turn():
    """limit_land (v2nLd4): in a 300 deg head turn at 20 deg/frame the quick-phase goal is ahead of the head where it lands."""
    from datasets.prep.procthor_routes import gaze
    w = lambda x: (x + 180.0) % 360.0 - 180.0
    hy = w(np.r_[np.zeros(10), np.arange(1, 16) * 20.0, np.full(35, 300.0)])
    g = gaze.Gaze.__new__(gaze.Gaze); g.pol = gaze.POLICIES["hw8v2nLd4"]; g.hyaw = hy; g.dt = gaze.DT_MS
    lim = 0.8 * g.pol["yaw_lim"]; vf = g.pol["shift_dps"] * gaze.DT_MS / 1000.0
    for t in (10, 12, 14, 18):
        goal = g._lead_goal(t, hy[t] - 40.0, 1)                               # eye 40 deg behind the head
        c = t + int(np.ceil(1.875 * (40.0 + lim) / vf)) - 1                   # where it lands (eye-in-head timing)
        assert abs(w(goal - hy[c]) - lim) < 1e-6 and w(hy[c] - hy[t]) * w(goal - hy[t]) >= 0, (t, goal)


def test_footprint_projection():
    """hw8v2nLe (depth option b): points farther than tol from every grid edge (4-neighbour reachable nodes) go to the
    nearest point of the tubes; points inside are unchanged; with tol 0.125 every result is within 0.177 m of a node."""
    from datasets.prep.procthor_routes import gaze
    g = np.arange(0, 2.01, 0.25); reach = np.array([(x, z) for x in g for z in g])
    pos = np.array([[0.6, 0.6], [1.0, 1.0], [-0.5, 1.0], [2.3, 2.3], [1.13, -0.3]])
    out = hw8.footprint(pos, reach, 0.125)
    d = np.sqrt(((out[:, None] - reach[None]) ** 2).sum(-1)).min(1)
    assert (d <= 0.25 * np.sqrt(2) / 2 + 1e-9).all() and np.allclose(out[:2], pos[:2])
    assert np.allclose(out[2], [-0.125, 1.0]) and np.allclose(out[3], [2.0 + 0.125 / np.sqrt(2)] * 2) and np.allclose(out[4], [1.13, -0.125])
    assert np.allclose(hw8.footprint_dist(out, reach)[2:], 0.125)
    assert gaze.POLICIES["hw8v2nLe"]["motion_kw"]["reach_tol"] == 0.125 and gaze.POLICIES["hw8v2nLe"]["refix_land"]


def test_motion_footprint_continuous():
    """Le motion round a wall end (a hairpin past two convex obstacle corners; the 0.66 m corner cut alone leaves the
    grid by ~0.27 m): every frame and frame midpoint within 0.177 m of a node, steps as without the footprint (+1 cm),
    and the final safety projection moves nothing."""
    from datasets.prep.procthor_routes import gaze
    from datasets.prep.procthor_routes import hw8_gates as G
    g = np.arange(0, 6.01, 0.25); reach = np.array([(x, z) for x in g for z in g if not (2.0 <= x <= 4.0 and 1.0 <= z <= 6.0)])
    plan = np.array([[1.75, 5.75], [1.75, 0.75], [4.25, 0.75], [4.25, 5.75]])
    u = np.r_[0, np.cumsum(np.hypot(*np.diff(plan, axis=0).T))]; t = np.arange(0, u[-1], 0.1)
    plan = np.stack([np.interp(t, u, plan[:, 0]), np.interp(t, u, plan[:, 1])], -1); gf = np.array([len(plan) - 1])
    L = _lib(np.random.default_rng(0)); P = gaze.POLICIES["hw8v2nLe"]; kw = dict(P["motion_kw"]); tol = kw.pop("reach_tol")
    for seed in range(3):
        a = hw8.motion("replay", plan, gf, 400, L, np.random.default_rng(seed), **kw)
        b = hw8.motion("replay", plan, gf, 400, L, np.random.default_rng(seed), reach=reach, reach_tol=tol, **kw)
        ca, cb = G.pose_checks(a, P, reach), G.pose_checks(b, P, reach)
        assert ca["reach_dist"] > 0.25 and cb["reach_dist"] <= 0.177 and cb["reach_dist_mid"] <= 0.177 and b["fp_moved"] < 1e-3
        assert cb["pos_step"] <= ca["pos_step"] + 0.01 and cb["violations"] == ""


def test_replay_repeated_frames_add_no_rotation():
    """Loop fix (hw8v2nLf): in pauses replay re-picks 2-frame windows and can replay the same library frames again; with
    repeat_dh=False a frame replayed again within a segment adds no head rotation (a library that turns 20 deg/frame
    while paused spun the head before)."""
    rng = np.random.default_rng(0); L = _lib(rng); L["ref"] = np.where(L["paused"], 20.0, 0.0).cumsum().astype(np.float32)
    L.update(hw8.features(L)); R = hw8.Route(_route()); stops = R.s_of(R.s_plan[np.array([200, 430, 700])])
    rep = 0
    for seed in range(4):
        a = hw8.replay(R, stops, 600, L, np.random.default_rng(seed), pauses=True, pause_q=[0.3, 0.6])
        b = hw8.replay(R, stops, 600, L, np.random.default_rng(seed), pauses=True, pause_q=[0.3, 0.6], repeat_dh=False)
        src = b[3]; again = np.array([(src[max(0, t - hw8.SEG):t] == src[t]).any() for t in range(len(src))])
        assert np.array_equal(a[3], src) and np.array_equal(a[0], b[0])           # same windows and speeds
        assert np.all(b[4][again] == 0) and np.array_equal(a[4][~again], b[4][~again])
        rep += int((again & (np.abs(a[4]) > 1)).sum())
        for j in np.unique(src):                                                 # each library frame rotates the head at
            tj = np.flatnonzero((src == j) & (b[4] != 0))                        # most once per segment length
            assert np.all(np.diff(tj) > hw8.SEG)
    assert rep > 0                                                               # loops occurred and used to rotate


def test_recentre_unwinds_replayed_turn():
    """hw8v2nLf recentre on the unwrapped error: a replayed 300 deg turn the route does not make is unwound (net ~0);
    the wrapped error (Le) completes the circle instead (net ~360)."""
    from datasets.prep.procthor_routes import gaze
    rc = gaze.POLICIES["hw8v2nLe"]["motion_kw"]["recenter"]; assert "unwrapped" not in rc
    assert gaze.POLICIES["hw8v2nLf"]["motion_kw"]["recenter"]["unwrapped"] and not gaze.POLICIES["hw8v2nLf"]["motion_kw"]["repeat_dh"]
    n = 200; ref = np.zeros(n); off = np.zeros(n); dh = np.zeros(n); dh[20:35] = 20.0           # a person's 300 deg turn
    walking = np.ones(n, bool); net = {}
    for u in (False, True):
        hy = hw8.complementary(ref, off, dh, recenter=dict(rc, unwrapped=u), rng=np.random.default_rng(0), walking=walking)
        net[u] = np.cumsum(hw8.wrap(np.diff(hy)))
    assert abs(net[False][-1] - 360) < 20 and abs(net[True][-1]) < 20
    assert net[True].max() <= 300 + 1e-6                                          # never past the replayed turn


def test_recentre_settles_when_offset_winds():
    """Review M1: the human offset winds a full turn (0 -> 190, then the short way on to 360 = 0); the unwrapped
    return-to-path and recentre must still agree (the head comes to rest), as the wrapped Le does."""
    from datasets.prep.procthor_routes import gaze
    n = 400; u = np.r_[np.zeros(20), np.linspace(0, 190, 40), np.linspace(190, 360, 40), np.full(n - 100, 360.0)]
    off = hw8.wrap(u); ref = np.zeros(n); dh = np.zeros(n); walking = np.ones(n, bool)
    for pn in ("hw8v2nLe", "hw8v2nLf"):
        rc = gaze.POLICIES[pn]["motion_kw"]["recenter"]
        hy = hw8.complementary(ref, off, dh, recenter=rc, rng=np.random.default_rng(0), walking=walking)
        assert np.abs(hw8.wrap(np.diff(hy[200:]))).sum() < 5, pn                # at rest after the offset settled


def test_motion_passes_lf_flags(monkeypatch):
    """hw8v2nLf's repeat_dh and recenter.unwrapped reach replay() and complementary() through motion()."""
    from datasets.prep.procthor_routes import gaze
    seen = {}
    rp, cp = hw8.replay, hw8.complementary
    monkeypatch.setattr(hw8, "replay", lambda *a, **k: (seen.__setitem__("repeat_dh", k.get("repeat_dh")), rp(*a, **k))[1])
    monkeypatch.setattr(hw8, "complementary", lambda *a, **k: (seen.__setitem__("unwrapped", k["recenter"].get("unwrapped")), cp(*a, **k))[1])
    kw = dict(gaze.POLICIES["hw8v2nLf"]["motion_kw"]); kw.pop("reach_tol")
    hw8.motion("replay", _route(), np.array([200, 430, 700]), 300, _lib(np.random.default_rng(0)), np.random.default_rng(1), **kw)
    assert seen == dict(repeat_dh=False, unwrapped=True)

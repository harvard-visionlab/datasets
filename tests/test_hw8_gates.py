"""hw8_gates: clean synthetic walks pass; planted defects (head snap, eye snap, long saccade, pin, teleport, NaN,
inside-geometry depth, duplicate frames) are caught."""
import numpy as np

from datasets.prep.procthor_routes import gaze, hw8_gates as G

POL = gaze.POLICIES["hw8v2nLc"]


def _walk(n=200):
    t = np.arange(n); hy = 20 * np.sin(t / 30.0); ey = hy + 10 * np.sin(t / 7.0)
    pos = np.c_[0.1 * t, np.zeros(n)]
    return dict(yaw_deg=ey, pitch_deg=np.full(n, 12.0), head_yaw_deg=hy, head_pitch_deg=np.full(n, 10.0), pos_u=pos,
                eye_in_head_deg=np.c_[ey - hy, np.full(n, 2.0)], saccade=(t % 10) < 3, fix_idx=t // 10,
                targets=np.c_[0.1 * np.arange(n // 10 + 1) * 10 + 3.0, np.full(n // 10 + 1, 1.0), np.full(n // 10 + 1, 2.0)],
                eye_depth_min=np.full(n, 1.0, np.float32), head_depth_min=np.full(n, 1.0, np.float32))


def _fix0(z):
    z["yaw_deg"][0] = z["head_yaw_deg"][0]; z["pitch_deg"][0] = z["head_pitch_deg"][0]; return z


def test_clean_walk_passes():
    z = _fix0(_walk()); assert G.render_checks(z, POL)["violations"] == ""


def test_planted_render_defects_are_caught():
    cases = {"head_yaw_step": lambda z: z["head_yaw_deg"].__setitem__(slice(100, None), z["head_yaw_deg"][100:] + 90),
             "eye_snaps": lambda z: z["yaw_deg"].__setitem__(100, z["yaw_deg"][100] + 80),
             "shift_run": lambda z: z["yaw_deg"].__setitem__(slice(50, None), z["yaw_deg"][50:] + 8.0 * np.minimum(np.arange(1, len(z["yaw_deg"]) - 49), 16)),
             "nonfinite": lambda z: z["pitch_deg"].__setitem__(5, np.nan),
             "eye_depth_clip": lambda z: z["eye_depth_min"].__setitem__(7, 0.01),
             "eih_yaw_abs": lambda z: z["yaw_deg"].__setitem__(slice(60, 64), z["head_yaw_deg"][60:64] + 50)}
    for k, plant in cases.items():
        z = _fix0(_walk()); plant(z)
        assert k in G.render_checks(z, POL)["violations"].split(","), k


def test_duplicate_frames_caught():
    z = _fix0(_walk()); rgb = np.random.default_rng(0).integers(0, 255, (200, 4, 4, 3), np.uint8)
    assert G.render_checks(z, POL, rgb)["violations"] == ""
    rgb[51] = rgb[50]; assert "dup_frames" in G.render_checks(z, POL, rgb)["violations"]


def test_pose_checks():
    n = 300; t = np.arange(n); m = dict(pos_u=np.c_[0.1 * t, np.zeros(n)], head_yaw_deg=10 * np.sin(t / 20.0), head_pitch_deg=np.full(n, 10.0),
                                         travel_deg=np.zeros(n))
    g = np.arange(0, 31, 0.25); reach = np.c_[g, np.zeros(len(g))]
    assert G.pose_checks(m, POL, reach)["violations"] == ""
    m2 = dict(m, pos_u=m["pos_u"].copy()); m2["pos_u"][150:] += 2.0; v = G.pose_checks(m2, POL, reach)["violations"]
    assert "pos_step" in v and "reach_dist" in v
    m3 = dict(m, head_pitch_deg=m["head_pitch_deg"].copy()); m3["head_pitch_deg"][100] = 60.0
    assert "head_pitch_step" in G.pose_checks(m3, POL)["violations"]


def test_shift_step_gate_v2nld():
    """transit_eih policies: an eye-in-head step above one peak-speed step inside a shift is caught (exact invariant)."""
    P = gaze.POLICIES["hw8v2nLd"]; vf = P["shift_dps"] * gaze.DT_MS / 1000.0
    z = _fix0(_walk()); assert "shift_step_excess" not in G.render_checks(z, P)["violations"]
    z["yaw_deg"][101] = z["yaw_deg"][100] + (z["head_yaw_deg"][101] - z["head_yaw_deg"][100]) + vf + 3.0   # frames 100-102: one shift
    assert "shift_step_excess" in G.render_checks(z, P)["violations"].split(",")


def test_depth_share_not_per_walk():
    """George 2026-12-20: a frame < 0.1 m (above the near plane) is counted for the share gate, not a walk violation."""
    z = _fix0(_walk()); z["eye_depth_min"][7] = 0.05; out = G.render_checks(z, POL)
    assert out["violations"] == "" and out["eye_depth_lt"] == 1 and out["eye_depth_clip"] == 0 and out["eye_frames"] == len(z["eye_depth_min"])


def test_shift_run_people_definition():
    """shift_run: frame pairs > 60 deg/s; 15 pairs pass (people's max), 16 fail; a run touching |pitch| >= 40 is not clean."""
    n = 100; y = np.zeros(n); p = np.zeros(n)
    y[20:] += 8.0 * np.minimum(np.arange(1, n - 19), 15); assert G.shift_run(y, p) == 15
    y2 = np.zeros(n); y2[20:] += 8.0 * np.minimum(np.arange(1, n - 19), 16); assert G.shift_run(y2, p) == 16
    p2 = p.copy(); p2[19] = 45.0; assert G.shift_run(y2, p2) == 0

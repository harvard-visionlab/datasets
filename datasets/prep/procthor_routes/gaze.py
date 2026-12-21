"""Targeted eye movements ("gaze") on the procthor-goalwalks walks: preview and keepable render (not released yet).

The body follows the planned path (position, heading) unchanged. The camera is the EYE: it alternates fixations and
saccades. During a fixation the gaze holds a fixed 3D world point (perfect stabilisation, as in Matthis et al. 2022:
the direction is recomputed every frame as the body moves). A saccade jumps to a new target chosen from what is
visible in the current eye frame (instance segmentation + depth of the last rendered frame), with a minimum-jerk
profile of duration D = 21 + 2.2 A ms (A = amplitude, deg); at ~88 ms per frame most saccades complete between frames.

Time base: the walks have no time axis. One frame = DT_MS = 0.115 m / 1.3 m/s = 88 ms (normal walking pace).

Policies (what picks the next target):
  objects   any visible object, door or window (not walls / floor / ceiling), weight sqrt(pixels) * exp(-A / A0)
  walker    task mix: path ahead (floor point 1.5-4 m ahead on the planned path) P_PATH, the next doorway on the path
            or the current goal P_GOAL, else an object as in `objects`
  saliency  spectral-residual saliency peak of the current frame (Hou & Zhang 2007), inhibition of return, no semantics
Common: fixation duration ~ Gamma(k=4) with mean FIX_MS; inhibition of return over the last 3 targets; amplitude >= 2
deg; a fixation also ends early when its target leaves the limits (|gaze - heading| > YAW_LIM, pitch outside PITCH_LIM)
or comes within 0.6 m.

Preview (render env, A100; cd datasets/prep):
    python -m procthor_routes.gaze --houses-root <src> --plan <goalwalks_plan> --split val --houses 3,16,44 \
        --frames 240 --out <dir>
Per house and policy: <out>/house_XXXXX_<policy>.npz (head = steady frames, eye = gaze frames, poses, targets) and
summary.json (fixation durations, amplitudes, target hit rate = fixations whose target is at the image centre).

Render (keepable; furnished houses only; full 1000-frame walks of the goalwalks plan, every plannable seed):
    python -m procthor_routes.gaze render --houses-root <src> --plan <goalwalks_plan> --split train --houses 0-99 \
        --policies objects_in,walker_in --out <dir> [--shard k/n]
Per house: <out>/<split>/house_XXXXX/seed_SSSS_<policy>.npz (eye uint8 [1000,120,160,3]; pos_u/psi_u = body as in the
plan; pos_h/head_h = the stored procthor-walks convention; yaw_deg/pitch_deg = camera; saccade, fix_idx per frame; per
fixation fix_t, amp_deg, targets [x, y, z] m, kinds, ids) and render.json (per-walk summary), written last (resumable).
Random draws are seeded per (split, house, seed, policy name), so a walk renders identically in any job or subset.
An empty-house render would replay these camera poses exactly (same body path, same yaw/pitch per frame).

Goalwalks2 (render2; furnished): the same policies on the procthor-goalwalks2 plan (body, head yaw / pitch / roll,
goals unchanged, 15 Hz); the eye rotates in the head, so limits and look-ahead are head-relative. See cmd_render2.
    python -m procthor_routes.gaze render2 --houses-root <src> --plan <goalwalks2 plan> --split val --walks 3:1000 --out <dir>

nav_rf (chosen 2026-12-05 by George for the 300-walk sample): nav + distance retry for path / travel (every path point
1-4 m / 2.5-10 m ahead is a candidate, first band preferred; off-frame points allowed while the path stays in the room) +
floor release: a floor-level target (y < 0.3 m) closer than 1.5 m horizontally is never chosen and a fixation on one ends
when the walker gets that close (look-ahead ~2 m on flat ground, Matthis et al. 2018), which caps floor-gaze depression at
~44 deg. Head pitch as released. render2 also stores per frame: seg_share [N, 5] (SEG_CLASSES), target_kind [N] (the
current fixation's kind), camera pitch_deg (> 0 = down), head_pitch_deg / head_pitch_offset_deg (offset 0 unless `head`).

Index (CPU; trajectory-only tables for analysis, no RGB):
    python -m procthor_routes.gaze index --out <render dir> --index-out <dir>
<dir>/trajectories_<policy>.npz and trajectories_none.npz (the goalwalks body path, no eye movements), arrays
[walks, ...]: clip_id; ego [999, 4]; ego_body [999, 3]; pos_h [1000, 2]; head_h, eye_h, pitch_rad [1000]; saccade,
fix_idx [1000]. <dir>/fixations/<clip>_<policy>.npz per walk; <dir>/index.csv one row per (walk, policy).
Ego (agreed with tjepa-redux 2026-11-29): (dx_ego, dy_ego, dtheta_yaw, dpitch) between frames t and t+1, in m, m, rad,
rad. Translation is the step rotated into the PREVIOUS frame's camera-yaw axes (procthor-walks convention: dx > 0 =
right, forward = -dy); dtheta_yaw > 0 = left turn of the camera; dpitch > 0 = looking further down. Roll is always 0 and
camera height fixed (1.454 m). ego_body = (dx, dy, dtheta) of the body heading, i.e. the goalwalks ego; for 'none' ego
= ego_body with dpitch = 0. Frames are steps of 88.5 ms (the store's fps = 30 is nominal).
"""
from __future__ import annotations

import argparse
import json
import math
import time
import zlib
from pathlib import Path

import numpy as np

from . import thor

DT_MS = 0.115 / 1.3 * 1000          # 88.5 ms per frame at 1.3 m/s
YAW_LIM, PITCH_LIM = 40.0, (-20.0, 50.0)
A0 = 12.0                           # amplitude prior scale (deg): favours nearby targets
STRUCT = ("wall", "floor", "ceiling", "room", "sky")    # instance-id prefixes that are never targets
F = (thor.W / 2) / math.tan(math.radians(45))          # focal length, px (90 deg HFOV)

DIRS = ((0.0, 0.25), (180.0, 0.25), (90.0, 0.20), (270.0, 0.15), (None, 0.15))   # saccade direction mixture (our weights)

POLICIES = {
    "objects": dict(fix_ms=300, p_path=0.0, p_goal=0.0),
    "walker": dict(fix_ms=300, p_path=0.35, p_goal=0.25),
    "objects_in": dict(fix_ms=300, p_path=0.0, p_goal=0.0, erode=2),       # objects / walker, interior pixel only
    "walker_in": dict(fix_ms=300, p_path=0.35, p_goal=0.25, erode=2),
    "walker_slow": dict(fix_ms=900, p_path=0.35, p_goal=0.25),
    "saliency": dict(fix_ms=300, saliency=True),
    "objects_small": dict(fix_ms=300, p_path=0.0, p_goal=0.0, a_max=10.0, a0=4.0, ior=0),   # short saccades, any object point
    # random saccades: amplitude lognormal with mean 4 deg (Matthis et al. 2022: "4 deg, which is the average saccade
    # magnitude"), sigma_log 0.8; direction = mixture of von Mises (kappa 6) around the cardinals plus uniform (horizontal
    # and vertical favoured over oblique: Tatler & Vincent 2008; upward fast eye movements while walking: 't Hart &
    # Einhauser 2012). Weights are our choice; the landing point is back-projected so the fixation is world-stabilised.
    # recentre: with probability eccentricity / YAW_LIM the direction points back to (heading, pitch 0) instead (our choice)
    "random": dict(fix_ms=300, random=True, amp_mean=4.0, amp_sig=0.8, a_min=0.5, a_max=15.0, recentre=True,
                   dirs=((0.0, 0.25), (180.0, 0.25), (90.0, 0.20), (270.0, 0.15), (None, 0.15))),
    "walker_small": dict(fix_ms=300, p_path=0.35, p_goal=0.25, a_max=10.0, a0=4.0, ior=0),
    # mid: each saccade draws a wanted amplitude A* ~ lognormal(median 17.5 deg, sigma_log 0.35; IQR ~14-22 deg); each
    # object offers its mask pixel closest to A* (weight sqrt(area) x exp(-|A - A*| / 3 deg)); with no object in reach the
    # eye jumps A* to any visible surface point (direction as in random, recentring) instead of returning to straight ahead
    "objects_mid": dict(fix_ms=300, p_path=0.0, p_goal=0.0, a_target=17.5, a_sig=0.35, recentre=True, dirs=DIRS),
    "walker_mid": dict(fix_ms=300, p_path=0.35, p_goal=0.25, a_target=17.5, a_sig=0.35, recentre=True, dirs=DIRS),
    "random_mid": dict(fix_ms=300, random=True, amp_median=17.5, amp_sig=0.35, a_min=2.0, recentre=True, dirs=DIRS),
    # nav (2026-12-05, tjepa-redux / George: views that carry room layout; mix from the locomotion-gaze literature, see
    # the policy note). Each saccade draws a target TYPE from `mix`; a type with no eligible target passes to the next draw
    # (without replacement), and "ahead" only when none has one. Types:
    #   path      floor point on the planned path path_d m ahead (~1.5 s look-ahead; Matthis et al. 2018)
    #   travel    path point travel_d m ahead at 1.0 m, else the surface straight along the walking direction ("travel
    #             fixation": Patla & Vickers 2003; Hollands et al. 2002)
    #   doorway   the next room change on the path within 6 m (opening centre, 1.0 m), else a door the path passes; weight
    #             x turn_boost while a room change is within turn_d m (gaze goes to the goal before a turn: Hollands et al.
    #             2002, Grasso et al. 1998)
    #   obstacle  the point of a visible object (not flat wall items) nearest the path ahead, if within obs_lat m of it
    #             (Patla & Vickers 1997)
    #   junction  a wall-floor boundary pixel within jct_lat m of the path ahead, else any within jct_d m (walls: Hessels
    #             et al. 2020)
    #   object    objects_in without flat wall items (NOFIX)
    # nav: amplitude prior as objects_in (weight x exp(-A / 12 deg), A >= 2 deg): what is looked at changes, not saccade
    # size. nav_small: human walking amplitudes (wanted A* ~ lognormal, median 5 deg; Dowiasch et al. 2015 median 4 deg,
    # Matthis et al. 2022 mean 4 deg): weight x exp(-|A - A*| / 3 deg); nothing eligible -> jump A* to any surface ("scene")
    "nav": dict(fix_ms=300, erode=2, nav=True,
                mix=(("path", 0.25), ("travel", 0.25), ("doorway", 0.15), ("obstacle", 0.15), ("junction", 0.10), ("object", 0.10)),
                path_d=(1.5, 3.0), travel_d=(4.0, 8.0), turn_d=2.5, turn_boost=4.0, obs_lat=1.0, obs_ahead=(0.5, 6.0),
                jct_lat=1.5, jct_d=6.0),
    "nav_small": dict(fix_ms=300, erode=2, nav=True,
                      mix=(("path", 0.25), ("travel", 0.25), ("doorway", 0.15), ("obstacle", 0.15), ("junction", 0.10), ("object", 0.10)),
                      path_d=(1.5, 3.0), travel_d=(4.0, 8.0), turn_d=2.5, turn_boost=4.0, obs_lat=1.0, obs_ahead=(0.5, 6.0),
                      jct_lat=1.5, jct_d=6.0, a_target=5.0, a_sig=0.6, a_min=1.0, recentre=True, dirs=DIRS),
}
# nav2 (2026-12-05, George via tjepa-redux): nav + (a) path / travel retry other distances along the path before passing
# to another type (retry=True: every path point path_d2 / travel_d2 m ahead is a candidate, weight x 1 inside the first
# band, x band_w outside; a point outside the current frame counts when the path up to it stays in the walker's room,
# checked on landing: hit rates per kind) and (c) head pitch that carries part of downward gaze shifts (HEAD, see
# Gaze.plan_head). Saccade sizes as nav / objects_in.
# Head pitch (deg, > 0 = down) for a target d deg below the planned head pitch: 0 for d <= dead; gain1 * (d - dead) up to
# knee; plus gain2 * (d - knee) beyond it; at most max. Starts lat_ms after the eye, min-jerk over dur0 + dur_k*|dh| ms;
# the eye holds the target meanwhile (VOR gain 1). Sources:
#   gain1 0.2: head share of gaze lowering on flat indoor floor 17% (Thomas et al. 2020 PeerJ 8:e8838, Fig 2); head
#     contributes even to ~10 deg shifts (Franchak et al. 2021 PLoS ONE; Goossens & Van Opstal 1997 Exp Brain Res 114)
#   knee 15, gain2 0.45: eyes rarely go beyond ~15 deg (Sprague et al. 2015 Sci Adv; eye-only range ~30-36 deg, Stahl
#     1999 Exp Brain Res 126 / 2001 136); beyond it the head takes the excess at Stahl's slope 0.77 x Goossens' vertical /
#     horizontal head-gain ratio ~0.6 (Table 3)
#   max 20: walking head pitch rotation does not exceed 20 deg (Pozzo et al. 1990 Exp Brain Res 82)
#   lat_ms 60: head starts 63 +- 36 ms after the eye (Goossens & Van Opstal 1997, Table 2)
#   dur0 550, dur_k 0: head peak velocity ~3.2 x amplitude /s (Reppert et al. 2018 J Neurophysiol 120), i.e. a
#     min-jerk duration ~1.875 / 3.2 = 0.59 s, independent of amplitude
# Upward gaze (targets above the planned head pitch) is carried by the eye; the head returns to the plan.
HEAD = dict(dead=3.0, gain1=0.2, knee=15.0, gain2=0.45, max=20.0, lat_ms=60.0, dur0=550.0, dur_k=0.0)
POLICIES["nav2"] = dict(POLICIES["nav"], retry=True, path_d2=(1.0, 4.0), travel_d2=(2.5, 10.0), band_w=0.3, head=HEAD)
# nav_r (2026-12-05, George): nav + nav2's distance retry only; head pitch as released (nav2's head pitch made the camera
# pitch too steep; head pitch moves to the human-sized-saccade work)
POLICIES["nav_r"] = dict(POLICIES["nav"], retry=True, path_d2=(1.0, 4.0), travel_d2=(2.5, 10.0), band_w=0.3)
# nav_r15: nav_r with the path retry starting at 1.5 m (nav_r's 1.0-1.5 m path points made 40 % of its frames > 45 deg down)
POLICIES["nav_r15"] = dict(POLICIES["nav_r"], path_d2=(1.5, 4.0))
# nav_rf: nav_r + floor release: a floor-level target (y < 0.3 m: path, junction, low objects) closer than floor_release m
# horizontally is not eligible, and a fixation on one ends when the walker comes that close (caps floor-gaze depression
# at ~atan(1.454 / 1.5) = 44 deg; look-ahead ~2 m on flat ground: Matthis et al. 2018)
POLICIES["nav_rf"] = dict(POLICIES["nav_r"], floor_release=1.5)
# amplitude-window objects policies (2026-12-08, tjepa-redux / George: saccade-size dose-response on procthor-goalwalks;
# ONLY the amplitude changes vs objects_in). Each saccade draws A* ~ lognormal(median a_target, a_sig) clipped to
# [a_min, a_max]; every visible object offers its interior pixel (erode 2) closest to A* within [a_min, a_max] (object
# parts: the same object may be fixated again at another point, ior 0), weight sqrt(area) x exp(-|A - A*| / (0.25 A*)).
# Nothing in the window on a timed saccade: keep fixating (retry every frame). Limit-forced saccades (the head turned the
# target out of range): capped variants (obj_aN) stay in the window and, with no object there, step a_max toward
# straight ahead; catch-up variants (obj_aNx) choose as objects_in (exp(-A / 12 deg), no cap), like the combined
# eye-head gaze shifts people make in turns.
for _n, (_m, _lo, _hi) in {"3": (3.0, 1.0, 5.0), "7": (7.0, 2.0, 10.0), "12": (12.0, 3.0, 18.0)}.items():
    POLICIES[f"obj_a{_n}"] = dict(fix_ms=300, p_path=0.0, p_goal=0.0, erode=2, window=True, a_target=_m, a_sig=0.25,
                                  a_min=_lo, a_max=_hi, ior=0)
    POLICIES[f"obj_a{_n}x"] = dict(POLICIES[f"obj_a{_n}"], limit_free=True)
    POLICIES[f"obj_a{_n}p"] = dict(POLICIES[f"obj_a{_n}"], carry=True)
# carried variants (obj_aNp): a limit-forced saccade stays in the window; with no object there the eye stays at its
# limit and is carried by the head (no saccade; logged once as kind "carried") until an object enters the window
# coordinated and jitter policies (2026-12-08, George via tjepa-redux, after the obj_aN preview: no pinned or unsteered
# views). goalwalks bodies are tortuous (heading turns at the 8.6 deg/frame maximum on ~57 % of frames, median 43 deg/s
# net; the path 1-2 m ahead is beyond the +-40 deg eye range about half the time), so turn saccades stay large. head =
# goalwalks heading (= body; goalwalks has no separate head), so these walks pair with 7c / 7h exactly.
# coord_aN: gaze leads the body. Targets: (a) timed (fixation time up, Gamma mean 300 ms): an object part in the
#   amplitude window (as obj_aN) whose direction is within dir_win deg of the travel heading or of the path up_d m
#   ahead; none -> the path ahead ("timer-fallback"); (b) "turn": the path up_d m ahead is > turn_thr deg from the
#   current target; (c) "recentre": |eye-in-head yaw| > rec_at; (d) "limit": the target left the range. (b)-(d) and
#   fallbacks pick a path point 0.8-3 m ahead (travel point at 1 m height, or floor point >= 1.5 m away) that is in
#   range at landing, preferring the furthest along (weight d^2), visible if in frame, else in the walker's room; none ->
#   a point 3 m away in the upcoming direction clamped to +-30 deg of the head ("heading"). Turn / recentre wait >= 2
#   frames into a fixation. Never holds in place; turn parameters are identical at every level (only the window differs).
# jit_aN: no targets, head-locked on the goalwalks heading: hold centre (Gamma shape 4, mean ctr_ms, >= 2 frames), jump
#   out A ~ lognormal(median N, 0.25) in [a_min, a_max] (direction mixture DIRS), hold out (mean out_ms, >= 2 frames),
#   jump back to centre; minimum-jerk saccades 21 + 2.2 A ms.
for _n, (_m, _lo, _hi) in {"3": (3.0, 1.0, 5.0), "7": (7.0, 2.0, 10.0), "12": (12.0, 3.0, 18.0)}.items():
    POLICIES[f"coord_a{_n}"] = dict(fix_ms=300, erode=2, window=True, coord=True, a_target=_m, a_sig=0.25, a_min=_lo,
                                    a_max=_hi, ior=0, dir_win=25.0, up_d=1.3, path_d=(0.8, 3.0), rec_at=30.0,
                                    turn_thr=30.0, min_hold=2, clamp=30.0, floor_release=1.5)
    POLICIES[f"jit_a{_n}"] = dict(jitter=True, fix_ms=300, a_target=_m, a_sig=0.25, a_min=_lo, a_max=_hi, out_ms=300.0,
                                  ctr_ms=600.0, min_hold=2, dirs=DIRS)
# eye-head-body policies (2026-12-11, George via tjepa-redux: naturalistic eye -> head -> body coordination, human walking
# saccade sizes (Bahill et al. 1975) emerging from the rules, no caps). Same 7c walks (positions, pacing); the HEAD is no
# longer goalwalks' heading (which turns 8.6 deg/frame on ~60 % of frames) but is simulated:
#   head: first-order follow (tau_head s) of blend(direction of the path head_d m ahead, the gaze head_lat frames ago; w_gaze; pitch: head_pitch_gain x gaze pitch) -> big
#     reorientations ride on the head, the head follows where the eye went, and leads the body (= travel direction).
#   eye: fixates world points (visible objects, doorways, path points 1-5 m ahead on the floor and at 1 m, sparse visible
#     surface points with relevance w_scene); a timer / urgency saccade with nothing eligible keeps fixating; between
#     saccades gaze holds the point with stabilisation gain vor (1 = perfect world fixation; < 1: gaze partly carried by
#     the head). Saccade hazard: fixation timer Gamma(4, mean fix_ms) + urgency r_urg/s x ((eye-in-head yaw / 20)^2 +
#     (gaze - path direction up_d m ahead / 25)^2); the +-40 deg eye range is the only hard limit (physical). Target
#     weight = relevance x exp(-|dir - path direction antic frames ahead| / kappa) x exp(-amplitude / lam) (amplitude =
#     angle from the current gaze; GPT-6's P(i|g) ~ S_i exp(-theta_i / tau)). Fallback: 3 m along the head ("heading").
# ehb7: head pulled to gaze, partial stabilisation, eye anticipates ~1 s. gpt7: GPT-6's recommendation (head tracks the
# look-ahead point only, perfect world fixation). Parameters from a pose-only sim on 40 walks (build/ehb_sim.py).
EHB = dict(ehb=True, fix_ms=450.0, r_urg=0.3, lam=4.0, kappa=20.0, antic=12, up_d=2.0, head_d=0.5, w_gaze=0.7,
           tau_head=0.3, head_lat=2, head_pitch_gain=0.5, vor=0.7, w_scene=0.1, w_obj=0.5, w_door=2.0, path_d=(1.0, 5.0), floor_release=1.5,
           obs_lat=1.0, obs_ahead=(0.5, 6.0))
# round 4 (George, 2026-12-11: too much floor staring): route targets at eye level 1.5-8 m ahead, floor points rare and
# far (w_floor x (d / floor_d)^2), surface filler without floor. Gaze pitch is an outcome, not a cap.
EHB.update(path_d=(1.5, 8.0), route_h=1.3, w_floor=0.1, floor_d=6.0, scene_no_floor=True)
POLICIES["ehb7"] = EHB
# round 5: ehb7's surface points are drawn from the current view, so a downward gaze keeps finding low points (35% of
# frames > 15 deg down in round 4). Surface and object candidates get an eye-level prior exp(-|elevation - el0| / el_tau).
EHB.update(el_kinds=("scene", "object"), el0=5.0, el_tau=8.0)
POLICIES["gpt7"] = dict(EHB, fix_ms=400.0, r_urg=0.5, lam=3.0, kappa=30.0, antic=6, head_d=1.3, w_gaze=0.0, tau_head=0.2,
                        vor=1.0, w_obj=1.0, w_scene=0.0, head_lat=0, head_pitch_gain=0.0, el_kinds=())
# per-frame segmentation shares of the eye frame (seg_share [N, 5], float16, rows sum to 1): floor (ids floor* / room*),
# wall (wall*), door (door*: doors, doorways, frames), furniture (FURNITURE object types), other (everything else: ceiling,
# windows, wall art, small objects, unlabelled pixels)
# hw8 (approved by George 2026-12-15; see hw8.py): body moves along the goalwalks route at human speed with stop-and-go,
# head from hw8.motion (hw8r = Nymeria replay, hw8s = state machine). Shared eye rule = gpt7 targets with the head given:
# round 1: a target had to lie within pick_lim deg of the head lead frames later (round 2: soft aim, below; pick_lim now
# only scales the urgency term) (eye leads head ~0.35 s; large shifts
# are carried by the head), world fixation (vor 1) until eye-in-head exceeds yaw_lim, urgency (eye-in-future-head /
# pick_lim)^2; in pauses / before walking objects are favoured (x pause_obj, route x pause_route) and lower (el0_pause).
HW8_EYE = dict(POLICIES["gpt7"], head_given=True, yaw_lim=25.0, pick_lim=15.0, lead=4, fix_ms=430.0, el_kinds=("object", "scene"), w_scene=0.15,
               el0_pause=25.0, pause_obj=2.0, pause_route=0.3, e0=15.0, aim_tau=6.0)
# round 2e: 2c/2d made 4.0 / 3.0 saccades/s (humans 1.3-1.8 >= 5 deg), 60 % forced by the eye range while the head turns:
# the eye aims further ahead of the head (lead 6 frames = 0.53 s), larger catch-up steps (e0 20) and gaze partly carried by
# the head (stabilisation gain vor 0.85, ehb7 used 0.7)
HW8_EYE.update(fix_ms=550.0, r_urg=0.25, lead=6, e0=20.0, vor=0.85)
# round 2f: still 3.0 / 2.1 saccades/s >= 5 deg, half forced by the 25 deg eye range; people's eye-in-head p90 is 31 deg
# (Nymeria): eye range 35 deg, weaker recentring urgency
HW8_EYE.update(yaw_lim=35.0, r_urg=0.15)
# round 2 (tjepa-redux n10, 2026-12-15: eye-camera rotation p99 55 / 48 deg/frame, target <= ~30): the eye catches up with
# the head in steps. Aim = gaze + e0 (1 - exp(-E / e0)) towards the future head (E = remaining yaw error; small errors
# almost fully, large ones in several steps while the head turns); targets weighted exp(-|yaw - aim| / aim_tau) x
# exp(-A / lam) (no window); with none, the eye goes to the aim point. No amplitude cap (George 2026-12-11: rules, not caps)
# round 4 (George via tjepa-redux, 2026-12-16: eye and head should be yoked on turns; Nymeria gaze/head gain p50 1.1, gaze
# held on ~20 % of head moves, hw8 round 3 on ~2/3 of 10-60 deg moves): when a head movement starts (head yaw velocity
# >= onset_dps, new or reversed direction) the eye makes a saccade towards where the head movement ends (head yaw at the
# end of the movement, <= 15 frames ahead, within 0.8 x the eye range of the current head), unless the gaze is already
# within onset_min deg of it; that saccade aims at the end point itself (no e0 partial step)
HW8_EYE.update(onset=True, onset_dps=30.0, onset_min=5.0, onset_look=15)
# round 4c (tjepa-redux): large turns as a staircase: while the head is still turning, once it has caught up with the gaze
# (eye-in-head within stair_eih deg of centre, or behind it) the eye saccades again towards the movement's end point
HW8_EYE.update(stair=True, stair_eih=5.0)
# round 4d: 4c made 5.4 / 4.7 saccades/s, a third < 5 deg: the amplitude prior exp(-A / lam) pulled onset saccades back
# near the gaze, so the head caught up at once and the staircase re-fired. Onset / staircase saccades are chosen by
# closeness to the aim only (no amplitude prior); staircase steps are the saturating e0 step towards the end point and
# need >= stair_ms of fixation
HW8_EYE.update(stair_ms=250.0)
# round 4e: 4d's onset saccades had no amplitude prior at all (13 % > 30 deg, camera rotation p99 41 deg): the prior
# applies to the amplitude beyond the intended step, exp(-max(0, A - |aim - gaze|) / lam) (pitch changes, overshoot)
# round 4f (4e: rotation p99 38 deg): the onset saccade is a saturating e0 step towards the end point too (onset_step);
# the staircase covers the rest
HW8_EYE.update(onset_step=True)
# round 5 (George 2026-12-16: head jumps back and forth; people's heads have more inertia): head yaw / pitch pass through
# hw8.inertia, a critically damped second-order follower, wn 8 rad/s (~0.25 s lag): pose-only sweep, 24 walks, head
# reversals/min hw8r 20.4 -> 13.2 (people 12.9), acceleration p99 2050 / 3740 -> 785 / 854 deg/s^2 (people 1560, incl.
# gait bob and tracker noise)
HW8_EYE.update(head_wn=8.0)
# round 5b (tjepa-redux: the whole-head follower made the head camera too predictable, .70-.80): smooth only the
# kink sources: the route pull target (hw8r) / travel base (hw8s), part_wn 3 rad/s; hw8r keeps a light whole-head
# inertia (wn 20); hw8s head moves 1.8x as frequent. Pose-only (24 walks; people: reversals 12.9/min, acc p99 1560,
# head moves 59/min): hw8r 13.5 / 1200 / 55, hw8s 9.6 / 670 / 49
HW8_EYE.update(head_wn=None, part_wn=3.0)
POLICIES["hw8r"] = dict(HW8_EYE, hw8="replay", novel=True, head_wn=20.0)
POLICIES["hw8s"] = dict(HW8_EYE, hw8="sm", novel=True, sm=dict(rate_move=26.0 * 1.8, rate_pause=30.0 * 1.8))
POLICIES["hw8ra"] = dict(POLICIES["hw8r"], onset_step=False, rng_name="hw8r")  # option A (4d onset jump), pending George;
POLICIES["hw8sa"] = dict(POLICIES["hw8s"], onset_step=False, rng_name="hw8s")  # same walks / heads / draws as B
# pose-only search previews (2026-12-16; pending George): 0 = search start (unsmoothed), 1 = best fit, 2 = best fit with
# held-out z <= 1.1x start. Same walks as hw8r / hw8s (rng_name); eye = B.
POLICIES["hw8r0"] = dict(POLICIES["hw8r"], head_wn=None, part_wn=None, rng_name="hw8r")
POLICIES["hw8r1"] = dict(POLICIES["hw8r0"], part_wn=1 / 0.13987536930720945, motion_kw=dict(tau=1.0014933241835309))
POLICIES["hw8r2"] = dict(POLICIES["hw8r0"], head_wn=1 / 0.03294254452313132, part_wn=1 / 0.14838070806387127, motion_kw=dict(tau=1.4884442286553132))
POLICIES["hw8s0"] = dict(POLICIES["hw8s"], head_wn=None, part_wn=None, sm=None, rng_name="hw8s")
POLICIES["hw8s1"] = dict(POLICIES["hw8s0"], head_wn=1 / 0.057750834846605974, part_wn=1 / 0.33440610353946104, sm=dict(
    rate_move=51.162987686376866, rate_pause=33.92175200036992, amp_p50=36.94419799661902, amp_sig=0.7666850099380473, hold_move=0.2,
    hold_pause=1.4624982334153889, dur0=0.18477934104857308, dur_k=174.77361275331089, p_return=0.35957981864070404,
    back_max=0.3257618058512687, sway=4.56759123126906, cv_sd=0.08578225760237686, cv_tau=2.4459567541584604))
# round-6 rule search (rules 1-5, v4 ref, 2026-12-17; pending George): best fit per variant (search timed out, not re-scored)
POLICIES["hw8r6"] = dict(POLICIES["hw8r0"], head_wn=1 / 0.057, part_wn=1 / 0.076, motion_kw=dict(
    route_smooth=0.656, pauses=True, recenter=dict(thresh=33.667, gain=0.4, dur0=0.299, dur_k=145.065),
    gait=dict(amp=0.044, stride=1.584, side_per_min=2.023, side_m=0.067)))
POLICIES["hw8s6"] = dict(POLICIES["hw8s1"], sm=dict(POLICIES["hw8s1"]["sm"], p_fast=0.2, fast_k=3.0), motion_kw=dict(
    route_smooth=0.3, gait=dict(amp=0.02, stride=1.3, side_per_min=0.5, side_m=0.12)))
# eye stage (George 2026-12-17; tjepa-redux): people's large gaze shifts (28.5 % > 30 deg) come with a head turn and take
# several frames at 11.3 Hz. shift_dps: peak gaze speed of a shift (people's combined eye-head shifts ~300 deg/s); a shift
# whose largest per-frame step (min-jerk profile) would exceed it is spread over more frames, so option A's full onset
# jumps (human-like yoking) no longer need B's partial steps. onset_over: the onset saccade lands beyond the head's end
# point by that fraction of the head movement (people's gaze/head gain p50 1.1). Batch on the round-6 replay head:
POLICIES["hw8e1"] = dict(POLICIES["hw8r6"], onset_step=False, shift_dps=300.0)                   # A + multi-frame shifts
POLICIES["hw8e2"] = dict(POLICIES["hw8e1"], onset_over=0.15)                                     # + gaze leads the head
POLICIES["hw8e3"] = dict(POLICIES["hw8r6"], shift_dps=300.0)                                     # B + multi-frame shifts
# floor look-ahead (George 2026-12-17: match people's walking gaze pitch median, 26 deg down = the floor ~3.3 m ahead at
# 1.6 m eye height, 4-5 steps; the near-body tail (p90 61 deg: hands, feet) is not a target, gaze_pitch_p90 left out of the
# fit by decision). Floor points on the path weighted w_floor x exp(-|ln(d / floor_mode)| / floor_sig) (look-ahead
# distance preference, metres) instead of round 4's rare far-only floor (w_floor 0.1 x (d / 6)^2).
POLICIES["hw8f1"] = dict(POLICIES["hw8e2"], w_floor=1.0, floor_mode=3.3, floor_sig=0.5)          # floor as likely as route
POLICIES["hw8f2"] = dict(POLICIES["hw8e2"], w_floor=3.0, floor_mode=3.3, floor_sig=0.5)          # floor preferred
# batch 3 (batch 2: gaze pitch p50 z still -2.3; 15-20 deg shifts +5, likely the staircase's saturating e0 steps):
POLICIES["hw8g1"] = dict(POLICIES["hw8e2"], w_floor=2.0, floor_mode=2.5, floor_sig=0.5)          # nearer floor (~30 deg down)
POLICIES["hw8g2"] = dict(POLICIES["hw8g1"], stair=False)                                         # + no staircase steps
# batch 4 (batch 3: walking gaze pitch p50 11 deg vs people 26: the amplitude prior exp(-A / lam) includes pitch, and
# objects / surfaces are pulled to el0 = 5 deg down, so a gaze resting near the horizon never takes the floor). People's
# walking gaze rests ~15 deg below the head: object / surface elevation prior el0 near people's walking gaze; no lead.
POLICIES["hw8h1"] = dict(POLICIES["hw8e1"], w_floor=1.0, floor_mode=3.3, floor_sig=0.5, el0=20.0)
POLICIES["hw8h2"] = dict(POLICIES["hw8h1"], el0=26.0, w_floor=2.0)
# batch 5 candidate (tjepa-redux): the walking elevation prior relative to the head, drawn per pick from people's
# per-frame eye-in-head pitch on walking frames (Nymeria, chord speed > 0.2 m/s, 1.6 M frames; + = down; p50 15.0, sd 11):
# 5 % quantiles incl. min / max (the whole distribution, no clip)
EIH_PITCH_Q = (-42.6, -2.1, 1.7, 4.2, 6.2, 7.9, 9.4, 10.8, 12.2, 13.6, 15.0, 16.4, 17.9, 19.5, 21.2, 23.0, 25.1, 27.4, 30.3, 34.4, 60.7)
POLICIES["hw8i1"] = dict(POLICIES["hw8h1"], el0=None, el_eih=EIH_PITCH_Q)
POLICIES["hw8i2"] = dict(POLICIES["hw8i1"], w_floor=0.3)                                         # less floor (seen_any)
# batch 6 (batch 4: pitch fixed, z -0.5; left: 15-20 deg shifts +5.5, gain on > 60 deg turns -4.9): the staircase's
# catch-up saccades were saturating e0 steps (<= 20 deg), so big turns became chains of 15-20 deg shifts. stair_full: a
# catch-up saccade goes to the movement's end point like the onset saccade (multi-frame shifts keep the per-frame step)
POLICIES["hw8j1"] = dict(POLICIES["hw8i1"], w_floor=2.0, stair_full=True)
POLICIES["hw8j2"] = dict(POLICIES["hw8j1"], stair_eih=10.0)                                      # catch up a little earlier
# batch 7 (batch 6: fit 1.40-1.42, > 30 deg share fixed; left: 20-25 deg shifts +3-4, gain on > 60 deg turns -3 to -4):
# the onset / catch-up goal was limited to the eye range around the head NOW, so long turns were cut into ~25 deg pieces.
# land_range: the range applies around the head where the gaze lands (the head keeps turning during the shift; arrival
# frame from the min-jerk shift duration at shift_dps)
POLICIES["hw8k1"] = dict(POLICIES["hw8j2"], land_range=True)
POLICIES["hw8k2"] = dict(POLICIES["hw8k1"], w_floor=1.0)                                         # eye-cam predictability watch
# 300-walk rounds (George 2026-12-17). Head: round-7 start = round-6 head + pause durations from people's chord-measured
# pauses <= 5 s (Nymeria; evenly spaced quantiles) x 0.8 (the scorer's chord measure lengthens short holds; median 1.33 s
# matched, z -0.2 on 300 fresh walks). hw8m1 eye: onset saccade lands beyond the head's end point by 0.1 x the head
# movement (people's gaze/head gain p50 1.1; j2 300: gain z -2.3 / -3.3 / -3.1 on 10-30 / 30-60 / 60+ deg head moves)
PAUSE_Q_PEOPLE = (0.09, 0.25, 0.4, 0.5, 0.58, 0.66, 0.74, 0.81, 0.88, 0.96, 1.12, 1.27, 1.43, 1.66, 1.95, 2.22, 2.61, 3.0, 3.54, 4.16, 5.0)
POLICIES["hw8m0"] = dict(POLICIES["hw8j2"], motion_kw=dict(POLICIES["hw8j2"]["motion_kw"], pause_q=[round(0.8 * q, 3) for q in PAUSE_Q_PEOPLE]))
POLICIES["hw8m1"] = dict(POLICIES["hw8m0"], onset_over=0.1)
# hw8m2 (tjepa-redux: j2 300 shift sizes 5-10 deg -4.1, 20-30 deg +5.6 / +7.6, shifts/s -2.1): refixations. While a
# fixation on an object / surface lasts, at rate refix /s the eye moves to another visible point of the same object
# (seg colour), amplitude weighted by people's scorer-measured shift-size distribution (v4 N300 shares; 30+ spread to 90
# deg); the fixation's remaining dwell carries over (splits fixations, no extra dwell on the object)
PEOPLE_SHIFT_AMP = ((0, 5, 0.005), (5, 10, 0.261), (10, 15, 0.177), (15, 20, 0.123), (20, 25, 0.088), (25, 30, 0.063), (30, 90, 0.284))
POLICIES["hw8m2"] = dict(POLICIES["hw8m1"], refix=0.5, refix_amp=PEOPLE_SHIFT_AMP)
# hw8m3 (m1 300: onset_over 0.1 left gain on 30-60 / 60+ deg head moves at .98 / .92 vs people's 1.14 / 1.09): m1 +
# land_range (batch 7's k1: the eye range applies where the gaze lands, so long turns are not cut at 28 deg from the head now)
POLICIES["hw8m3"] = dict(POLICIES["hw8m1"], land_range=True)
# hw8m4 (m2 300: refix 0.5/s raised shifts/s 2.04 -> 2.13, people 2.29; fix_s_p90 z +4.3 -> +2.3): refix rate 1.0/s
POLICIES["hw8m4"] = dict(POLICIES["hw8m2"], refix=1.0)
# head P5 (round 8, pose-only; tjepa-redux: people's head-on-path excursions reverse within ~0.7 s, ours persist): return
# to path. Once the head is > 10 deg off the travel direction while walking, after a duration drawn from people's
# head-on-path excursion durations (Nymeria walking frames, band 10 deg, tjepa-redux job 3363453) x 2 (natural returns
# end most excursions first), a min-jerk turn removes half the angle. 300 fresh walks: fit / held 1.74 / 3.94 -> 1.68 / 2.93
HEAD_EXC_Q = (.088, .177, .177, .265, .354, .442, .442, .531, .619, .708, .708, .796, .92, 1.062, 1.239, 1.504, 1.77, 2.124, 2.566, 3.452, 24.87)
def head_p5(pol):
    mk = dict(pol["motion_kw"]); mk["recenter"] = dict(mk["recenter"], hold_q=[round(2 * q, 3) for q in HEAD_EXC_Q], hold_gain=0.5, hold_band=10.0)
    return dict(pol, motion_kw=mk)
# hw8m5: combination (one batch each, 300 walks, houses 5-164: m3 land_range fit 2.76 -> 2.53, 20-30 deg shift excess
# +5.6 / +8.2 -> +3.9 / +6.8; m2 refix held 2.97 -> 2.67): P5 head + land_range + refix 0.5/s
POLICIES["hw8m5"] = head_p5(dict(POLICIES["hw8m2"], land_range=True))
# hw8m6 (tjepa-redux gain split, job 3393275: people's gaze lands past the head's displacement on head moves, gain when
# shifted p50 1.36 / 1.22 / 1.13 for 10-30 / 30-60 / 60+ deg; ours ~1.0: onset targets short of the aim were free, beyond
# it penalised exp(-excess / lam)): onset / catch-up goal = head movement x people's gain when shifted for its amplitude
# (replaces onset_over); onset targets weighted by |amplitude - aim amplitude| (symmetric)
PEOPLE_ONSET_GAIN = ((0, 30, 1.36), (30, 60, 1.22), (60, 1e9, 1.13))
POLICIES["hw8m6"] = dict(POLICIES["hw8m5"], onset_gain=PEOPLE_ONSET_GAIN, onset_sym=True)
# m7 (m5 300: walking gaze pitch p50 19.4 vs people 26.3, z -5.3): floor look-ahead preferred, one factor on m5
POLICIES["hw8m7"] = dict(POLICIES["hw8m5"], w_floor=3.0)
# m8 (m6 300: gain on 10-30 deg head moves overshot, 1.20 vs people 1.06, z +2.6; > 30 deg shift share +7: the goal used
# people's gain when a shift happened, the scored feature is the median over all head moves): onset goal = head movement x
# people's gain p50 over all head moves per amplitude bin (v4 N300 reference: 1.06 / 1.14 / 1.09), onset_sym kept
PEOPLE_GAIN_ALL = ((0, 30, 1.06), (30, 60, 1.14), (60, 1e9, 1.09))
POLICIES["hw8m8"] = dict(POLICIES["hw8m6"], onset_gain=PEOPLE_GAIN_ALL)
# diagnostic, not a candidate (tjepa-redux 2026-12-18: m5's head turns more per 40 frames than people's because of the x1.5
# walking speed; turning per metre matches): m5 at people's walking speed, to show George what the speed choice costs
POLICIES["hw8m5v1"] = dict(POLICIES["hw8m5"], motion_kw=dict(POLICIES["hw8m5"]["motion_kw"], speed=1.0))
# round n (tjepa-redux 2026-12-18, n10 step 8: the dissociation survives with eye-camera per-frame turn p99 <= ~22 deg; m5 has
# 6 % of frames > 20 deg): those frames are shifts executed at the 300 deg/s peak (26.5 deg/frame at 11.3 Hz): single-frame
# shifts of 20-26 deg (37 %) and 2-frame shifts of 28-46 deg (39 %). The 28 deg onset clip is not the cause. Execution
# only: shifts spread over more frames at a lower peak speed (amplitudes, targets and timing unchanged)
POLICIES["hw8n1"] = dict(POLICIES["hw8m5"], shift_dps=225.0)
# n3 (n1 300: eye-camera p99 20.0, > 20 deg 1.0 %; fit 2.67 vs m5 2.51 from gaze/head gain on > 30 deg head moves -4):
# a smaller slow-down, 22.1 deg/frame (the dissociation bound p99 <= ~22)
POLICIES["hw8n3"] = dict(POLICIES["hw8m5"], shift_dps=250.0)
# n4 (tjepa-redux: n1 moved the block to a shelf just under the peak-speed limit, because every shift took the fewest
# frames allowed; kept sets decay smoothly): shift duration grows with amplitude, frames = ceil(A / shift_mean), minimum-jerk
# profile, so medium shifts peak well under the limit and per-frame sizes spread out. Training choice (people's gaze shifts
# fit in 1-2 frames at 11.3 Hz). shift_mean 11 deg/frame (124 deg/s mean, min-jerk peak <= ~1.9x), shift_dps 250 kept as bound
POLICIES["hw8n4"] = dict(POLICIES["hw8m5"], shift_dps=250.0, shift_mean=11.0)
# v2 (George 2026-12-18): walking speed x1.0; only pause_q re-tuned so measured pause_s_p50 matches people's (slow walking
# counts as paused at x1.0). Pose-only sweep (n=300 search): k 0.4 -> z +3.7, k 0.2 -> z -1.5; k 0.26 interpolates to z ~0.
# v2m = m5's eye, v2n = n1's eye (shift_dps 225)
POLICIES["hw8v2m"] = dict(POLICIES["hw8m5"], motion_kw=dict(POLICIES["hw8m5"]["motion_kw"], speed=1.0,
                                                           pause_q=[round(0.26 * q, 3) for q in PAUSE_Q_PEOPLE]))
POLICIES["hw8v2n"] = dict(POLICIES["hw8v2m"], shift_dps=225.0)
# v2nL (George 2026-12-18): hard oculomotor range. v2n's eye fell up to 180 deg behind fast head turns (capped shifts);
# eih_lim = people's eye-in-head yaw range in Nymeria: p99.9 of |wrap(gaze yaw - head yaw)| over walking frames with valid
# gaze and |gaze pitch| < 40 deg (steeper gaze makes yaw ill-defined: the raw tail to 180 deg is that artefact; the 3-D
# gaze-head angle p99.9 is 50 deg) = 46.5 deg. Beyond it the eye is carried with the head; shift_dps cap unchanged.
POLICIES["hw8v2nL"] = dict(POLICIES["hw8v2n"], eih_lim=46.5)
# v2nLc (George 2026-12-20): v2nL's head had non-human 1-frame yaw snaps (45-118 deg, 0.03 % of frames, 9 % of walks),
# copied from Nymeria frames where yaw is ill-defined (steep head pitch). Replay windows holding a yaw step above people's
# well-defined range (hw8.YAW_STEP_MAX) are never chosen. Same routes and rng streams (rng_name hw8r).
# transit_cont: a multi-frame gaze shift keeps its turning direction (the target's yaw is unwrapped frame to frame);
# v2nL re-wrapped it each frame, so a target near 180 deg flipped the shift mid-way (87-94 deg 1-frame eye snaps at the
# eye limit, 87 frames > 60 deg in the full render).
# transit_abort (Fable review 2026-12-20): a shift ends when its target is passed, or when the eye is pinned at the limit
# and the target is out of reach (ok() fails), instead of re-timing forever; the next frame re-picks (cause limit / passed).
POLICIES["hw8v2nLc"] = dict(POLICIES["hw8v2nL"], lib_yaw_max=45.3, transit_cont=True, transit_abort=True)
# v2nLd candidates (render gate on v2nLc s300, 2026-12-20: 76 of 320 walks held chains of 8-17 targets in 20-41 frames
# with no fixation frame, 95 % while walking, 70 % of the picks cause "limit"). Targets were checked against the eye range
# and the 0.6 m pass radius at the pick frame; during a head turn (10-45 deg/frame) they were out of range or passed by the
# time the gaze landed, and the next frame re-picked. Shifts were also timed in world coordinates, so a shift chasing a
# turning head was clamped at the eye limit and restarted from rest each frame.
# pick_land: a target must be in range and not passed on the first fixation frame after the gaze lands (_land_t + 1),
# not only now (a point within one step of the 0.6 m pass radius was picked and passed the next frame, every frame).
# transit_eih: a shift is an eye-in-head min-jerk movement (peak speed shift_dps) to where the target is when it lands,
# the head's own movement added (the oculomotor speed limit is eye-in-head); it cannot leave the eye range mid-flight.
# limit_land: a limit pick with the eye behind a turning head (>= onset_dps); see Ld4.
POLICIES["hw8v2nLd1"] = dict(POLICIES["hw8v2nLc"], pick_land=True)
POLICIES["hw8v2nLd2"] = dict(POLICIES["hw8v2nLd1"], transit_eih=True)
# Ld3 (worst-house render only, code since replaced) aimed limit picks at the turn's end (_turn_goal, people's onset gain): in sustained turns (> 180 deg within
# onset_look) the wrapped extent flipped sign and the goal fell behind the head (1-frame eye snaps of 55-127 deg).
# limit_land now (Ld4): like a nystagmus quick phase, the eye lands ahead of the head (0.8 yaw_lim, the onset range) at
# the frame where it lands (_lead_goal), so the head turns through the fixation. Ld2/Ld4 also hold a 1-frame
# eye-in-head shift from where the eye stopped (the Ld2 worst-house render predates that).
POLICIES["hw8v2nLd4"] = dict(POLICIES["hw8v2nLd2"], limit_land=True)
# hw8v2nLd = Ld2 (16 worst v2nLc search houses, 32 walks: saccade runs > 17 frames 17 -> 0, max 41 -> 15, no eye snaps,
# eye pinned at the limit <= 4 frames; Ld1 2 walks + 1 snap, Ld4 6 walks).
POLICIES["hw8v2nLd"] = dict(POLICIES["hw8v2nLd2"])
# hw8v2nLe = Ld + (George 2026-12-20, depth option b) the camera stays on the reachable footprint: within 0.177 m
# (half the 0.25 m grid diagonal) of a reachable node, as tubes of 0.125 m around the edges between neighbouring
# reachable nodes (hw8.footprint: every such point is within 0.177 m of a node, and the edge is flat along walls) (Ld s300: 93 / 103 of 320 walks with a frame < 0.1 m from a surface;
# Ld pose gate: 211 of 320 search walks > 0.18 m off the grid, max 0.35 m). The corner-cut route is moved onto the
# footprint without jumps (hw8.route_footprint; the arc length is re-measured, so goal frames and the rng-driven
# replay windows differ from Ld), the gait sway shrinks smoothly
# near its edge (hw8.sway_scale) + refix_land (refixation targets checked after landing, as pick_land).
POLICIES["hw8v2nLe"] = dict(POLICIES["hw8v2nLd"], refix_land=True,
                            motion_kw=dict(POLICIES["hw8v2nLd"]["motion_kw"], reach_tol=0.125))
# hw8v2nLf = Le + (George 2026-12-20) head turns as people's. Le s300 unseen failed shift_run (2 walks, 19 / 17 > 15):
# turns > 250 deg were 1.2 % of Le's turns vs people's 0.50 % (Nymeria). Sources: a replay loop (repeat_dh=False: a
# library frame replayed again within a segment adds no rotation; house_00617 spun +1170 deg in a pause) and recentre
# continuing the circle after a replayed turnaround the route does not make (recenter unwrapped: the error is measured
# without wrapping, so the replayed turn is unwound; 121 of 146 such turns).
POLICIES["hw8v2nLf"] = dict(POLICIES["hw8v2nLe"], motion_kw=dict(
    POLICIES["hw8v2nLe"]["motion_kw"], repeat_dh=False, recenter=dict(POLICIES["hw8v2nLe"]["motion_kw"]["recenter"], unwrapped=True)))
# round 3 (George 2026-12-15): novel=True: the route is hw8.novel_route (novelty-biased goals on the plan's reachable grid,
# from the plan's start point) instead of the goalwalks route; walking speed x hw8.SPEED (1.5)
SEG_CLASSES = ("floor", "wall", "door", "furniture", "other")
FURNITURE = ("bed", "sofa", "armchair", "chair", "diningtable", "coffeetable", "sidetable", "desk", "dresser", "shelvingunit",
             "tvstand", "fridge", "countertop", "cabinet", "drawer", "toilet", "bathtub", "bathtubbasin", "sink", "sinkbasin",
             "ottoman", "stool", "shelf", "dogbed", "safe", "laundryhamper", "showerglass", "showercurtain", "stoveburner",
             "floorlamp")


def seg_shares(seg, c2id):
    """Shares of SEG_CLASSES in one instance-segmentation frame."""
    cols, cnt = np.unique(seg[..., :3].reshape(-1, 3), axis=0, return_counts=True); out = np.zeros(5)
    for col, n in zip(cols, cnt):
        oid = str(c2id.get(tuple(int(v) for v in col), "")).lower()
        k = (0 if oid.startswith(("floor", "room")) else 1 if oid.startswith("wall") else 2 if oid.startswith("door")
             else 3 if oid.split("|")[0] in FURNITURE else 4)
        out[k] += n
    return out / out.sum()


NOFIX = ("painting", "window", "poster", "mirror", "wall_decor")      # flat wall items: never nav targets (doors are)


def basis(yaw, pitch):
    """Unity camera axes for yaw (deg, clockwise from +z) and pitch (deg, > 0 looks down): forward, right, up."""
    y, p = math.radians(yaw), math.radians(pitch)
    f = np.array([math.sin(y) * math.cos(p), -math.sin(p), math.cos(y) * math.cos(p)])
    r = np.array([math.cos(y), 0.0, -math.sin(y)])
    u = np.array([math.sin(y) * math.sin(p), math.cos(p), math.cos(y) * math.sin(p)])
    return f, r, u


def look_at(cam, P):
    v = np.asarray(P, float) - cam
    return math.degrees(math.atan2(v[0], v[2])), math.degrees(math.atan2(-v[1], math.hypot(v[0], v[2])))


def project(cam, yaw, pitch, P):
    """World point -> (row, col) pixel, or None if behind the camera."""
    f, r, u = basis(yaw, pitch); v = np.asarray(P, float) - cam; zc = v @ f
    if zc <= 1e-6:
        return None
    return thor.H / 2 - F * (v @ u) / zc - 0.5, thor.W / 2 + F * (v @ r) / zc - 0.5


def backproject(cam, yaw, pitch, i, j, depth):
    """Pixel (row i, col j) with planar depth (m) -> world point."""
    f, r, u = basis(yaw, pitch)
    x = (j + 0.5 - thor.W / 2) / F; y = (thor.H / 2 - (i + 0.5)) / F
    return cam + depth * (f + x * r + y * u)


def backproject_many(cam, yaw, pitch, ii, jj, depth):
    """backproject for arrays of pixels: [n, 3] world points."""
    f, r, u = basis(yaw, pitch)
    x = (np.asarray(jj) + 0.5 - thor.W / 2) / F; y = (thor.H / 2 - (np.asarray(ii) + 0.5)) / F
    return cam + np.asarray(depth, float)[:, None] * (f + x[:, None] * r + y[:, None] * u)


def interior(mask, depth=2):
    """Mask pixels at least `depth` px (4-neighbour erosion) from the mask edge; the deepest non-empty level if thinner."""
    out = mask
    for _ in range(depth):
        m = out.copy(); m[1:] &= out[:-1]; m[:-1] &= out[1:]; m[:, 1:] &= out[:, :-1]; m[:, :-1] &= out[:, 1:]
        m[0] = m[-1] = False; m[:, 0] = m[:, -1] = False                     # image border counts as an edge
        if not m.any():
            break
        out = m
    return out


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def min_jerk(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def spectral_residual(rgb):
    """Hou & Zhang 2007 saliency on a 160x120 frame, smoothed, in [0, 1]."""
    from scipy.ndimage import gaussian_filter, uniform_filter
    g = rgb.astype(np.float32).mean(-1)
    Fq = np.fft.fft2(g); logA = np.log(np.abs(Fq) + 1e-8); ph = np.angle(Fq)
    sal = np.abs(np.fft.ifft2(np.exp(logA - uniform_filter(logA, 3) + 1j * ph))) ** 2
    sal = gaussian_filter(sal, 3)
    return sal / (sal.max() + 1e-12)


class Gaze:
    """Fixation/saccade state machine for one walk and one policy."""

    def __init__(self, pos_u, psi_u, goals_u, policy, rng, color_to_id):
        self.pos, self.psi, self.goals = pos_u, psi_u, goals_u   # goals: [n, 2] floor points in walk order
        self.pol, self.rng, self.c2id = policy, rng, color_to_id
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pos_u, axis=0), axis=1))]   # metres walked
        self.recent, self.recent_pts = [], []; self.target = None; self.tid = None; self.kind = None
        self.room, self.goal_t = None, None                                     # set by the caller
        self.fix_end = -1.0; self.sacc = None; self.log = []; self.free = False; self.carry = False   # free: limit-forced catch-up (obj_aNx)
        # the eye rotates in the HEAD: limits and the look-ahead fallback are relative to head yaw / pitch (deg). goalwalks:
        # head = body heading, pitch 0; goalwalks2 (gaze2): the planned head yaw / pitch, frames at 15 Hz
        self.hyaw, self.hpitch, self.dt = np.degrees(psi_u), np.zeros(len(psi_u)), DT_MS
        self.hbase = self.hpitch.copy(); self.hplan = (0.0, 1.0, 0.0, 0.0)       # head pitch offset plan (t0, dur, h0, h1)
        self.state = None                                                       # hw8: per-frame locomotion state

    def _fut(self, t):
        """hw8: the head yaw lead frames ahead (where the eye anticipates the head)."""
        return float(self.hyaw[min(t + self.pol.get("lead", 0), len(self.hyaw) - 1)])

    def _still(self, t):
        return self.state is not None and str(self.state[t]) in ("pause", "pre_walk")

    def head_off(self, ms, plan=None):
        """Gaze-driven head pitch offset (deg, > 0 = down) at time ms under plan (t0, dur, h0, h1): min-jerk h0 -> h1."""
        t0, dur, h0, h1 = self.hplan if plan is None else plan
        return h0 + (h1 - h0) * min_jerk(min(1.0, max(0.0, (ms - t0) / dur)))

    def hp_at(self, t, plan=None):
        return self.hbase[t] + self.head_off(t * self.dt, plan)

    def plan_head(self, t, P, t_sacc0):
        """Head pitch plan (t0, dur, h0, h1) for a gaze shift to P starting at t_sacc0 (ms); see HEAD."""
        hd = self.pol.get("head")
        if not hd:
            return self.hplan
        tp = look_at(self.cam(t), P)[1] - self.hbase[t]
        h1 = hd["gain1"] * (min(tp, hd["knee"]) - hd["dead"]) + hd["gain2"] * max(0.0, tp - hd["knee"]) if tp > hd["dead"] else 0.0
        h1 = float(min(h1, hd["max"]))
        t0 = t_sacc0 + hd["lat_ms"]; h0 = self.head_off(t0)
        return (t0, hd["dur0"] + hd["dur_k"] * abs(h1 - h0) + 1e-6, h0, h1)

    def cam(self, t):
        return np.array([self.pos[t, 0], thor.CAM_H, self.pos[t, 1]])

    def ok(self, t, P, plan=None):
        yaw, pitch = look_at(self.cam(t), P)
        hp = self.hpitch[t] if plan is None and self.pol.get("head") is None else self.hp_at(t, plan)
        fr = self.pol.get("floor_release")
        if fr and P[1] < 0.3 and math.hypot(P[0] - self.pos[t, 0], P[2] - self.pos[t, 1]) < fr:
            return False
        return (abs(wrap_deg(yaw - self.hyaw[t])) <= self.pol.get("yaw_lim", YAW_LIM) and PITCH_LIM[0] <= pitch - hp <= PITCH_LIM[1]
                and np.linalg.norm(np.asarray(P) - self.cam(t)) > 0.6)

    def visible(self, P, frame):
        """P projects inside the last frame and is not hidden (depth at its pixel within 5 % + 5 cm)."""
        cam, yaw, pitch, rgb, seg, dep = frame
        ij = project(cam, yaw, pitch, P)
        if ij is None:
            return False
        i, j = int(round(ij[0])), int(round(ij[1]))
        if not (0 <= i < thor.H and 0 <= j < thor.W):
            return False
        f, _, _ = basis(yaw, pitch); zc = (np.asarray(P) - cam) @ f
        return zc <= dep[i, j] * 1.05 + 0.05

    def _objects(self, t, frame):
        cam, yaw, pitch, rgb, seg, dep = frame
        flat = seg[..., :3].reshape(-1, 3); cols, inv, cnt = np.unique(flat, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(thor.H, thor.W); cands = []
        for k, (col, n) in enumerate(zip(cols, cnt)):
            oid = self.c2id.get(tuple(int(v) for v in col))
            if n < 12 or oid is None or oid.lower().startswith(STRUCT) or oid in self.recent[len(self.recent) - (3 if self.free else self.pol.get("ior", 3)):]:
                continue
            ii, jj = np.nonzero(inv == k)
            if self.pol.get("window") and not self.free:                       # interior pixel closest to A* in the window
                ii, jj = np.nonzero(interior(inv == k, self.pol.get("erode", 2)))
                ang = np.degrees(np.arctan(np.hypot(ii + 0.5 - thor.H / 2, jj + 0.5 - thor.W / 2) / F))
                sel = np.nonzero((ang >= self.pol["a_min"]) & (ang <= self.pol["a_max"]))[0]
                if not len(sel):
                    continue
                m = sel[int(np.argmin(np.abs(ang[sel] - self.A_star)))]
                P = backproject(cam, yaw, pitch, ii[m], jj[m], float(dep[ii[m], jj[m]]))
                cands.append((oid, P, math.sqrt(n) * math.exp(-abs(ang[m] - self.A_star) / (0.25 * self.A_star)), "object"))
                continue
            if self.pol.get("a_max") and not self.pol.get("window"):                                          # a random mask pixel 2..a_max deg away
                ang = np.degrees(np.arctan(np.hypot(ii + 0.5 - thor.H / 2, jj + 0.5 - thor.W / 2) / F))
                sel = np.nonzero((ang >= 2.0) & (ang <= self.pol["a_max"]))[0]
                if not len(sel):
                    continue
                wq = np.exp(-ang[sel] / self.pol.get("a0", A0)); m = sel[self.rng.choice(len(sel), p=wq / wq.sum())]
            elif self.pol.get("a_target") and not self.pol.get("window"):      # interior mask pixel closest to A*
                ii, jj = np.nonzero(interior(inv == k, self.pol.get("erode", 2)))
                ang = np.degrees(np.arctan(np.hypot(ii + 0.5 - thor.H / 2, jj + 0.5 - thor.W / 2) / F))
                m = int(np.argmin(np.abs(ang - self.A_star)))
                P = backproject(cam, yaw, pitch, ii[m], jj[m], float(dep[ii[m], jj[m]]))
                cands.append((oid, P, math.sqrt(n) * math.exp(-abs(ang[m] - self.A_star) / 3.0), "object"))
                continue
            else:
                ci, cj = ii.mean(), jj.mean()
                if self.pol.get("erode"):                                      # (window policies' catch-up: objects_in)                                      # interior pixels only
                    ii, jj = np.nonzero(interior(inv == k, self.pol["erode"]))
                m = np.argmin((ii - ci) ** 2 + (jj - cj) ** 2)                 # mask pixel nearest its centroid
            P = backproject(cam, yaw, pitch, ii[m], jj[m], float(dep[ii[m], jj[m]]))
            cands.append((oid, P, math.sqrt(n), "object"))
        return cands

    def _path(self, t, frame):
        d = self.rng.uniform(1.5, 4.0); k = int(np.searchsorted(self.s, self.s[t] + d))
        if k >= len(self.pos):
            return []
        P = np.array([self.pos[k, 0], 0.0, self.pos[k, 1]])
        return [("path", P, 1.0, "path")] if self.visible(P, frame) else []

    def _goal(self, t, frame):
        """The next room change on the path within 6 m (doorway, at 1.0 m height), else the current goal (floor)."""
        ahead = np.nonzero((self.s > self.s[t]) & (self.s < self.s[t] + 6.0))[0]
        for k in ahead:
            if self.room[k] != self.room[t] and self.room[k] >= 0:
                P = np.array([self.pos[k, 0], 1.0, self.pos[k, 1]])
                if self.visible(P, frame):
                    return [("doorway", P, 1.0, "doorway")]
                break
        if len(self.goals):
            g = self.goals[min(int(np.searchsorted(self.goal_t, t, side="right")), len(self.goals) - 1)]
            P = np.array([g[0], 0.0, g[1]])
            if self.visible(P, frame):
                return [("goal", P, 1.0, "goal")]
        return []

    def _ahead_pts(self, t, d0, d1):
        """Planned path points d0..d1 m ahead of frame t, [k, 2] (x, z)."""
        k = np.nonzero((self.s >= self.s[t] + d0) & (self.s <= self.s[t] + d1))[0]
        return self.pos[k]

    def _nav_objects(self, t, frame, near_path):
        """Visible objects other than flat wall items. near_path: the object's pixel nearest the path ahead, kept if
        within obs_lat m of it (obstacles / furniture edges along the route); else the interior pixel nearest the
        centroid (objects_in)."""
        cam, yaw, pitch, rgb, seg, dep = frame
        flat = seg[..., :3].reshape(-1, 3); cols, inv, cnt = np.unique(flat, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(thor.H, thor.W); cands = []; pts = self._ahead_pts(t, *self.pol["obs_ahead"]) if near_path else None
        if near_path and not len(pts):
            return []
        for k, (col, n) in enumerate(zip(cols, cnt)):
            oid = self.c2id.get(tuple(int(v) for v in col))
            if (n < 12 or oid is None or oid.lower().startswith(STRUCT) or oid.lower().startswith(NOFIX)
                    or oid in self.recent[-3:]):
                continue
            ii, jj = np.nonzero(interior(inv == k, self.pol.get("erode", 2)))
            if near_path:
                P = backproject_many(cam, yaw, pitch, ii, jj, dep[ii, jj])
                d = np.min(np.linalg.norm(P[:, None, [0, 2]] - pts[None], axis=-1), 1); m = int(np.argmin(d))
                if d[m] <= self.pol["obs_lat"]:
                    cands.append((oid, P[m], math.sqrt(n), "obstacle"))
            else:
                ci, cj = (inv == k).nonzero(); m = int(np.argmin((ii - ci.mean()) ** 2 + (jj - cj.mean()) ** 2))
                cands.append((oid, backproject(cam, yaw, pitch, ii[m], jj[m], float(dep[ii[m], jj[m]])), math.sqrt(n), "object"))
        return cands

    def _junction(self, t, frame):
        """Wall-floor boundary: floor pixels with a wall pixel directly above (one candidate, near the path if possible)."""
        cam, yaw, pitch, rgb, seg, dep = frame
        cols, inv = np.unique(seg[..., :3].reshape(-1, 3), axis=0, return_inverse=True)
        names = [str(self.c2id.get(tuple(int(v) for v in c), "")).lower() for c in cols]
        isw = np.array([n.startswith("wall") for n in names]); isf = np.array([n.startswith(("floor", "room")) for n in names])
        inv = inv.reshape(thor.H, thor.W); wall, floor = isw[inv], isf[inv]
        jm = np.zeros_like(wall); jm[1:] = floor[1:] & wall[:-1]
        ii, jj = np.nonzero(jm)
        if not len(ii):
            return []
        P = backproject_many(cam, yaw, pitch, ii, jj, dep[ii, jj])
        dist = np.linalg.norm(P - cam, axis=1); keep = dist <= self.pol["jct_d"]
        pts = self._ahead_pts(t, 0.5, self.pol["jct_d"])
        if len(pts):
            lat = np.min(np.linalg.norm(P[:, None, [0, 2]] - pts[None], axis=-1), 1)
            if (keep & (lat <= self.pol["jct_lat"])).any():
                keep &= lat <= self.pol["jct_lat"]
        sel = np.nonzero(keep)[0]
        if not len(sel):
            return []
        cands = []
        for m in self.rng.choice(sel, size=min(8, len(sel)), replace=False):   # a few, the amplitude prior picks
            cands.append(("junction", P[m], 1.0, "junction"))
        return cands

    def _along(self, t, frame, typ):
        """retry: every path point d2 m ahead (0.25 m steps; travel at 1.0 m height, path on the floor). Weight 1 inside
        the type's first band, band_w outside. In the frame: must be visible; outside it: the path up to the point stays in
        the walker's current room (no wall between; checked on landing)."""
        (a0, a1), (b0, b1) = (self.pol["path_d"], self.pol["path_d2"]) if typ == "path" else (self.pol["travel_d"], self.pol["travel_d2"])
        y = 0.0 if typ == "path" else 1.0; cam, yaw, pitch = frame[:3]; out = []
        ks = np.unique(np.searchsorted(self.s, self.s[t] + np.arange(b0, b1 + 1e-6, 0.25)))
        for k in ks[ks < len(self.pos)]:
            P = np.array([self.pos[k, 0], y, self.pos[k, 1]]); ij = project(cam, yaw, pitch, P)
            inside = ij is not None and 0 <= round(ij[0]) < thor.H and 0 <= round(ij[1]) < thor.W
            if inside and not self.visible(P, frame):
                continue
            if not inside and np.any(self.room[t:k + 1] != self.room[t]):
                continue
            d = self.s[k] - self.s[t]
            out.append((typ, P, 1.0 if a0 <= d <= a1 else self.pol["band_w"], typ))
        return out

    def _doorway_nav(self, t, frame):
        """The next room change on the path within 6 m (opening centre, 1.0 m), else a visible door object the path
        passes within 1 m of (its pixel nearest the path)."""
        ahead = np.nonzero((self.s > self.s[t]) & (self.s < self.s[t] + 6.0))[0]
        for k in ahead:
            if self.room[k] != self.room[t] and self.room[k] >= 0:
                P = np.array([self.pos[k, 0], 1.0, self.pos[k, 1]])
                if self.visible(P, frame):
                    return [("doorway", P, 1.0, "doorway")]
                break
        return [(o, P, w, "doorway") for o, P, w, _ in self._nav_objects(t, frame, True) if str(o).lower().startswith("door")]

    def _nav(self, t, frame):
        """Draw a type from `mix`; types without an eligible target pass to the next draw (without replacement)."""
        cam, yaw, pitch = frame[:3]
        types = [k for k, _ in self.pol["mix"]]; w = np.array([q for _, q in self.pol["mix"]], float)
        ahead = np.nonzero((self.s > self.s[t]) & (self.s < self.s[t] + self.pol["turn_d"]))[0]
        if any(self.room[k] != self.room[t] and self.room[k] >= 0 for k in ahead):   # about to change room: look at the door
            w[types.index("doorway")] *= self.pol["turn_boost"]
        while w.sum() > 0:
            k = int(self.rng.choice(len(types), p=w / w.sum())); w[k] = 0.0; typ = types[k]
            if typ in ("path", "travel") and self.pol.get("retry"):
                cands = self._along(t, frame, typ)
            elif typ == "path":
                d0, d1 = self.pol["path_d"]; d = self.rng.uniform(d0, d1); j = int(np.searchsorted(self.s, self.s[t] + d))
                cands = []
                if j < len(self.pos):
                    P = np.array([self.pos[j, 0], 0.0, self.pos[j, 1]])
                    cands = [("path", P, 1.0, "path")] if self.visible(P, frame) else []
            elif typ == "travel":
                d = self.rng.uniform(*self.pol["travel_d"]); j = int(np.searchsorted(self.s, self.s[t] + d)); cands = []
                if j < len(self.pos):
                    P = np.array([self.pos[j, 0], 1.0, self.pos[j, 1]])
                    cands = [("travel", P, 1.0, "travel")] if self.visible(P, frame) else []
                if not cands:                                                   # the surface along the walking direction
                    h = self.psi[t]; ij = project(cam, yaw, pitch, cam + np.array([math.sin(h), 0.0, math.cos(h)]))
                    if ij is not None and 0 <= round(ij[0]) < thor.H and 0 <= round(ij[1]) < thor.W:
                        i_, j_ = int(round(ij[0])), int(round(ij[1]))
                        cands = [("travel", backproject(cam, yaw, pitch, i_, j_, float(frame[5][i_, j_])), 1.0, "travel")]
            elif typ == "obstacle":
                cands = [c for c in self._nav_objects(t, frame, True) if not str(c[0]).lower().startswith("door")]
            elif typ == "doorway":
                cands = self._doorway_nav(t, frame)
            elif typ == "junction":
                cands = self._junction(t, frame)
            else:
                cands = self._nav_objects(t, frame, False)
            ok = []
            for oid, P, wq, kind in cands:
                ty, tp = look_at(cam, P); A = math.hypot(wrap_deg(ty - yaw), tp - pitch)
                t2 = min(t + math.ceil((21 + 2.2 * A) / self.dt), len(self.pos) - 1)
                near = not self.pol.get("a_target") or abs(A - self.A_star) <= max(4.0, 0.75 * self.A_star)
                plan = self.plan_head(t, P, t * self.dt - self.dt / 2) if self.pol.get("head") else None
                if A >= self.pol.get("a_min", 2.0) and near and self.ok(t, P) and self.ok(t2, P, plan):
                    aw = math.exp(-abs(A - self.A_star) / 3.0) if self.pol.get("a_target") else math.exp(-A / A0)
                    ok.append((oid, P, wq * aw, kind, A))
            if ok:
                return ok
        if self.pol.get("a_target"):                                            # nothing eligible: jump A* to any surface
            return [(o, P, 1.0, k, math.hypot(wrap_deg(look_at(cam, P)[0] - yaw), look_at(cam, P)[1] - pitch))
                    for o, P, _, k in self._random(t, frame, A_fix=self.A_star, kind="scene")]
        return []

    def _saliency(self, t, frame):
        cam, yaw, pitch, rgb, seg, dep = frame
        sal = spectral_residual(rgb)
        ii, jj = np.mgrid[:thor.H, :thor.W]
        for P in self.recent_pts[-3:]:                                         # inhibition of return
            ij = project(cam, yaw, pitch, P)
            if ij is not None:
                sal *= 1 - np.exp(-((ii - ij[0]) ** 2 + (jj - ij[1]) ** 2) / (2 * 12.0 ** 2))
        sal *= ((ii - thor.H / 2) ** 2 + (jj - thor.W / 2) ** 2) > (2.0 / 90 * thor.W) ** 2   # >= 2 deg away
        for idx in np.argsort(sal.ravel())[::-1][:200]:
            i, j = divmod(int(idx), thor.W)
            P = backproject(cam, yaw, pitch, i, j, float(dep[i, j]))
            if self.ok(t, P):
                return [("saliency", P, 1.0, "saliency")]
        return []

    def _random(self, t, frame, A_fix=None, kind="random"):
        cam, yaw, pitch, rgb, seg, dep = frame
        pol = self.pol
        mu = math.log(pol["amp_median"]) if "amp_median" in pol else math.log(pol.get("amp_mean", 4.0)) - pol.get("amp_sig", 0.8) ** 2 / 2
        dirs, w = [d for d, _ in pol["dirs"]], np.array([q for _, q in pol["dirs"]])
        for _ in range(50):
            A = A_fix if A_fix is not None else float(self.rng.lognormal(mu, pol["amp_sig"]))
            d = dirs[self.rng.choice(len(dirs), p=w / w.sum())]
            th = math.radians(self.rng.uniform(0, 360) if d is None else d + math.degrees(self.rng.vonmises(0.0, 6.0)))
            ey, ep = wrap_deg(yaw - math.degrees(self.psi[t])), pitch                 # eccentricity re heading, pitch 0
            if pol.get("recentre") and self.rng.random() < min(1.0, math.hypot(ey, ep) / YAW_LIM):
                th = math.atan2(ep, -ey) + self.rng.vonmises(0.0, 6.0)               # back toward the centre
            ny, npch = yaw + A * math.cos(th), pitch - A * math.sin(th)          # th = 90: up (pitch > 0 looks down)
            if abs(wrap_deg(ny - math.degrees(self.psi[t]))) > YAW_LIM or not PITCH_LIM[0] <= npch <= PITCH_LIM[1]:
                continue
            ij = project(cam, yaw, pitch, cam + basis(ny, npch)[0])
            if ij is None:
                continue
            i, j = int(round(ij[0])), int(round(ij[1]))
            if not (0 <= i < thor.H and 0 <= j < thor.W):
                continue
            P = backproject(cam, yaw, pitch, i, j, float(dep[i, j]))
            if self.ok(t, P):
                return [(kind, P, 1.0, kind)]
        return []

    def choose(self, t, frame):
        cam, yaw, pitch = frame[:3]
        pol = self.pol
        if pol.get("a_target"):
            self.A_star = float(self.rng.lognormal(math.log(pol["a_target"]), pol["a_sig"]))
            if pol.get("window"):
                self.A_star = float(np.clip(self.A_star, pol["a_min"], pol["a_max"]))
        if pol.get("nav"):
            ok = self._nav(t, frame); self.a_near = min((c_[4] for c_ in ok), default=None)
            if not ok:
                return None
            w = np.array([c_[2] for c_ in ok])
            return ok[self.rng.choice(len(ok), p=w / w.sum())]
        if pol.get("saliency"):
            cands = self._saliency(t, frame)
        elif pol.get("random"):
            cands = self._random(t, frame)
        else:
            u = self.rng.random(); cands = []
            if u < pol["p_path"]:
                cands = self._path(t, frame)
            elif u < pol["p_path"] + pol["p_goal"]:
                cands = self._goal(t, frame)
            if not cands:
                cands = self._objects(t, frame)
        ok = []; a_lo, a_hi = (2.0, 360.0) if self.free else (pol.get("a_min", 2.0), pol.get("a_max", 360.0))
        for oid, P, w, kind in cands:
            ty, tp = look_at(cam, P); A = math.hypot(wrap_deg(ty - yaw), tp - pitch)
            t2 = min(t + math.ceil((21 + 2.2 * A) / self.dt), len(self.pos) - 1)   # still in range when the saccade lands
            if a_lo <= A <= a_hi and self.ok(t, P) and self.ok(t2, P):
                ok.append((oid, P, w * (1.0 if pol.get("a_target") and not self.free else math.exp(-A / pol.get("a0", A0))), kind, A))
        if not ok and pol.get("a_target") and not pol.get("window"):                                      # nothing in reach: jump A* to any surface
            for oid, P, w, kind in self._random(t, frame, A_fix=self.A_star, kind="scene"):
                ty, tp = look_at(cam, P); ok.append((oid, P, 1.0, kind, math.hypot(wrap_deg(ty - yaw), tp - pitch)))
        self.a_near = min((c_[4] for c_ in ok), default=None)                  # nearest eligible target (diagnostic)
        if not ok:
            return None
        w = np.array([c[2] for c in ok]); c = ok[self.rng.choice(len(ok), p=w / w.sum())]
        return c

    # ---- coord / jitter (see POLICIES) ----
    def _up_yaw(self, t):
        k = min(int(np.searchsorted(self.s, self.s[t] + self.pol["up_d"])), len(self.pos) - 1)
        v = self.pos[k] - self.pos[t]
        return math.degrees(math.atan2(v[0], v[1])) if np.hypot(*v) > 0.3 else self.hyaw[t]

    def _seen_ok(self, t, k, P, frame):
        """In frame: visible (not occluded); out of frame: the path point is in the walker's room."""
        cam, yaw, pitch = frame[:3]; ij = project(cam, yaw, pitch, P)
        if ij is not None and 0 <= round(ij[0]) < thor.H and 0 <= round(ij[1]) < thor.W:
            return self.visible(P, frame)
        return self.room is None or self.room[k] == self.room[t]

    def _pick(self, t, frame, cands):
        """(oid, P, w, kind) -> in range now and at landing; returns (oid, P, w, kind, A) drawn by weight, or None."""
        cam, yaw, pitch = frame[:3]; ok = []
        for oid, P, w, kind in cands:
            ty, tp = look_at(cam, P); A = math.hypot(wrap_deg(ty - yaw), tp - pitch)
            t2 = min(t + math.ceil((21 + 2.2 * A) / self.dt), len(self.pos) - 1)
            if A >= 0.5 and self.ok(t, P) and self.ok(t2, P):
                ok.append((oid, P, w, kind, A))
        if not ok:
            return None
        w = np.array([c[2] for c in ok]); return ok[self.rng.choice(len(ok), p=w / w.sum())]

    def _path_ahead(self, t, frame):
        cands = []; d0, d1 = self.pol["path_d"]
        for d in np.arange(d0, d1 + 1e-6, 0.25):
            k = int(np.searchsorted(self.s, self.s[t] + d))
            if k >= len(self.pos):
                break
            for kind, y in (("travel", 1.0), ("path", 0.0)):
                P = np.array([self.pos[k, 0], y, self.pos[k, 1]])
                if self._seen_ok(t, k, P, frame):
                    cands.append((kind, P, float(d) ** 2, kind))
        c = self._pick(t, frame, cands)
        if c is not None:
            return c
        rel = float(np.clip(wrap_deg(self._up_yaw(t) - self.hyaw[t]), -self.pol["clamp"], self.pol["clamp"]))
        h = math.radians(self.hyaw[t] + rel); P = self.cam(t) + 3.0 * np.array([math.sin(h), 0.0, math.cos(h)])
        cam, yaw, pitch = frame[:3]; ty, tp = look_at(cam, P)
        return ("heading", P, 1.0, "heading", math.hypot(wrap_deg(ty - yaw), tp - pitch))

    def _coord_objects(self, t, frame):
        self.A_star = float(np.clip(self.rng.lognormal(math.log(self.pol["a_target"]), self.pol["a_sig"]), self.pol["a_min"], self.pol["a_max"]))
        cam = frame[0]; up = self._up_yaw(t); dw = self.pol["dir_win"]; cands = []
        for oid, P, w, kind in self._objects(t, frame):
            ty = look_at(cam, P)[0]
            if min(abs(wrap_deg(ty - self.hyaw[t])), abs(wrap_deg(ty - up))) <= dw:
                cands.append((oid, P, w, kind))
        c = self._pick(t, frame, cands)
        return c if c is not None and c[4] <= self.pol["a_max"] + 1e-6 else None

    def _start(self, t, now, frame, c, cause):
        oid, P, _, kind, A = c
        if frame is not None:
            prev = (frame[1], frame[2])
            frm = (wrap_deg(prev[0] - self.hyaw[t - 1]), prev[1] - self.hpitch[t - 1]) if t else (0.0, 0.0)
            self.sacc = dict(t0=now - self.dt / 2, dur=21 + 2.2 * A, frm=frm)
        self.target, self.tid, self.kind = P, oid, kind; self.recent = (self.recent + [oid])[-3:]; self.recent_pts.append(P)
        t_end = self.sacc["t0"] + self.sacc["dur"] if self.sacc else now
        self.fix_start = t_end; self.fix_end = t_end + self.rng.gamma(4.0, self.pol["fix_ms"] / 4.0)
        self.log.append(dict(t=t, id=oid, kind=kind, amp_deg=round(A, 2), P=[round(float(x), 3) for x in P], cause=cause, a_near=None))

    def _aim(self, t, now):
        cam = self.cam(t); ty, tp = look_at(cam, self.target); plim = (self.hpitch[t] + PITCH_LIM[0], self.hpitch[t] + PITCH_LIM[1])
        if self.sacc is not None:
            s_ = min_jerk(min(1.0, (now - self.sacc["t0"]) / self.sacc["dur"]))
            fy, fp = self.sacc["frm"]; ry, rp = wrap_deg(ty - self.hyaw[t]), tp - self.hpitch[t]
            return self.hyaw[t] + fy + s_ * (ry - fy), float(np.clip(self.hpitch[t] + fp + s_ * (rp - fp), *plim)), True
        return ty, float(np.clip(tp, *plim)), False

    def direction_coord(self, t, frame):
        now = t * self.dt; cam = self.cam(t)
        if self.sacc is not None and now >= self.sacc["t0"] + self.sacc["dur"]:
            self.sacc = None
        if frame is None:                                                      # start: 3 m ahead along the heading
            h = math.radians(self.hyaw[t]); P = cam + 3.0 * np.array([math.sin(h), 0.0, math.cos(h)])
            self._start(t, now, None, ("heading", P, 1.0, "heading", 0.0), "start")
            return self._aim(t, now)
        lost = not self.ok(t, self.target); cause = None
        if lost:
            cause = "limit"
        elif self.sacc is None:
            held = now - self.fix_start >= self.pol["min_hold"] * self.dt
            eih = wrap_deg(look_at(cam, self.target)[0] - self.hyaw[t])
            if held and abs(eih) > self.pol["rec_at"]:
                cause = "recentre"
            elif held and abs(wrap_deg(look_at(cam, self.target)[0] - self._up_yaw(t))) > self.pol["turn_thr"]:
                cause = "turn"
            elif now >= self.fix_end:
                cause = "timer"
        if cause is not None:
            c = self._coord_objects(t, frame) if cause == "timer" else None
            if c is None:
                c = self._path_ahead(t, frame)
                if cause == "timer":
                    cause = "timer-fallback"
            self._start(t, now, frame, c, cause)
        return self._aim(t, now)

    # ---- eye-head-body (ehb7 / gpt7; see POLICIES) ----
    def _ahead_yaw(self, t, d):
        k = min(int(np.searchsorted(self.s, self.s[t] + d)), len(self.pos) - 1); v = self.pos[k] - self.pos[t]
        return math.degrees(math.atan2(v[0], v[1])) if np.hypot(*v) > 0.3 * d else None

    def _ehb_cands(self, t, frame):
        pol = self.pol; cands = []; cam, yaw, pitch = frame[:3]
        d0, d1 = pol["path_d"]; fd = pol.get("floor_d")
        for d in np.arange(d0, d1 + 1e-6, 0.5):
            k = int(np.searchsorted(self.s, self.s[t] + d))
            if k >= len(self.pos):
                break
            # route points at eye level (travel, height route_h); floor points (path) weighted w_floor x (d / floor_d)^2,
            # so floor fixations are rare and mostly far ahead (flat indoor floors: no foothold search)
            for kind, y, w in (("travel", pol.get("route_h", 1.0), 1.0),
                               ("path", 0.0, 1.0 if fd is None else pol["w_floor"] * (
                                   math.exp(-abs(math.log(d / pol["floor_mode"])) / pol["floor_sig"]) if pol.get("floor_mode")
                                   else min(1.0, (d / fd) ** 2)))):
                P = np.array([self.pos[k, 0], y, self.pos[k, 1]])
                if w > 0 and self._seen_ok(t, k, P, frame):
                    cands.append((kind, P, w, kind))
        cands += [(o, P, pol["w_door"], "doorway") for o, P, _, _ in self._doorway_nav(t, frame)]
        cands += [(o, P, pol["w_obj"] * min(1.0, math.sqrt(w) / 10.0), "object") for o, P, w, _ in self._nav_objects(t, frame, False)
                  if not str(o).lower().startswith("door")]
        if pol.get("w_scene"):                                                 # sparse visible surface points (not ceiling)
            seg, dep = frame[4], frame[5]; ii = self.rng.integers(0, thor.H, 64); jj = self.rng.integers(0, thor.W, 64)
            for i, j in zip(ii, jj):
                name = str(self.c2id.get(tuple(int(v) for v in seg[i, j, :3]), "")).lower()
                if not name.startswith(("ceiling",) + (("floor", "room") if pol.get("scene_no_floor") else ())):
                    cands.append(("scene", backproject(cam, yaw, pitch, i, j, float(dep[i, j])), pol["w_scene"], "scene"))
        return cands

    def _ehb_pick(self, t, frame, gy, gp, goal=None, step=False):
        pol = self.pol; cam = self.cam(t); n = len(self.pos)
        hg = pol.get("head_given"); still = self._still(t)
        up = self._fut(t) if hg else self._ahead_yaw(min(t + pol["antic"], n - 1), pol["up_d"])
        up = self.hyaw[t] if up is None else up; best = []; el0 = pol.get("el0_pause", pol.get("el0")) if still else pol.get("el0")
        if pol.get("el_eih") and not still:                                    # walking: rest below the head by a draw from people
            q = pol["el_eih"]; el0 = self.hpitch[t] + float(np.interp(self.rng.random(), np.linspace(0, 1, len(q)), q))
        if hg:                   # aim: a saturating step from the gaze towards the future head (within the eye range now)
            lim = 0.8 * pol["yaw_lim"]; up = self.hyaw[t] + float(np.clip(wrap_deg(up - self.hyaw[t]), -lim, lim))
            E = wrap_deg(up - gy); aim = gy + math.copysign(pol["e0"] * (1.0 - math.exp(-abs(E) / pol["e0"])), E)
            if goal is not None:                                               # head-movement onset: aim at its end point
                E = wrap_deg(goal - gy); up = goal
                aim = gy + math.copysign(pol["e0"] * (1.0 - math.exp(-abs(E) / pol["e0"])), E) if step else goal
        for oid, P, rel, kind in self._ehb_cands(t, frame):
            ty, tp = look_at(cam, P)
            if still:
                rel *= pol.get("pause_obj", 1.0) if kind == "object" else pol.get("pause_route", 1.0) if kind in ("travel", "path") else 1.0
            A = math.degrees(math.acos(max(-1.0, min(1.0,
                math.cos(math.radians(tp)) * math.cos(math.radians(gp)) * math.cos(math.radians(wrap_deg(ty - gy)))
                + math.sin(math.radians(tp)) * math.sin(math.radians(gp))))))
            if A < 0.5 or not self.ok(t, P):
                continue
            if pol.get("pick_land") and not self.ok(min(self._land_t(t, P, gy, gp) + 1, n - 1), P):   # fixatable after landing
                continue
            if kind in pol.get("el_kinds", ()):                                # eye-level prior: elevation near el0 deg down
                rel *= math.exp(-abs(tp - el0) / pol["el_tau"])
            d = abs(wrap_deg(ty - aim)) / pol["aim_tau"] if hg else abs(wrap_deg(ty - up)) / pol["kappa"]
            Ax = A if goal is None else max(0.0, A - abs(wrap_deg(aim - gy)))   # onset: only the excess over the step
            if goal is not None and pol.get("onset_sym"):                     # short of the aim costs as much as beyond it
                Ax = abs(A - abs(wrap_deg(aim - gy)))
            best.append((oid, P, rel * math.exp(-d) * math.exp(-Ax / pol["lam"]), kind, A))
        if best:
            w = np.array([c[2] for c in best]); return best[self.rng.choice(len(best), p=w / w.sum())]
        h = math.radians(up if hg else self.hyaw[t]); q = math.radians(self.hpitch[t]) if hg else 0.0
        P = cam + 3.0 * np.array([math.sin(h) * math.cos(q), -math.sin(q), math.cos(h) * math.cos(q)]); ty, tp = look_at(cam, P)
        A = math.hypot(wrap_deg(ty - gy), tp - gp); e0 = pol.get("e0") if goal is None or step else None
        if e0 and A > 0.5:                                                     # cover part of the error: e0 (1 - exp(-E / e0))
            am = e0 * (1.0 - math.exp(-A / e0)); f = am / A; ty, tp = gy + f * wrap_deg(ty - gy), gp + f * (tp - gp); h, q = math.radians(ty), math.radians(tp)
            P = cam + 3.0 * np.array([math.sin(h) * math.cos(q), -math.sin(q), math.cos(h) * math.cos(q)]); A = am
        return ("heading", P, 1.0, "heading", A)

    def _refix(self, t, frame, gy, gp):
        """Refixation: another visible point of the fixated object / surface (its segmentation colour in the last eye frame),
        amplitude weighted by people's saccade-amplitude density (refix_amp: (lo, hi, share) bins) / A (uniform pixel
        samples: the number at amplitude A grows ~ A). None if none."""
        pol = self.pol; camf, yawf, pitchf = frame[:3]; seg, dep = frame[4], frame[5]
        ij = project(camf, yawf, pitchf, self.target)
        if ij is None:
            return None
        i0, j0 = int(round(ij[0])), int(round(ij[1]))
        if not (0 <= i0 < thor.H and 0 <= j0 < thor.W):
            return None
        ii, jj = np.nonzero(np.all(seg[..., :3] == seg[i0, j0, :3], axis=-1))
        if len(ii) < 2:
            return None
        k = self.rng.choice(len(ii), min(len(ii), 96), replace=False); ii, jj = ii[k], jj[k]
        Ps = backproject_many(camf, yawf, pitchf, ii, jj, dep[ii, jj]); cam = self.cam(t); w = []
        for P in Ps:
            ty, tp = look_at(cam, P); A = math.hypot(wrap_deg(ty - gy), tp - gp)
            dens = next((sh / (hi - lo) for lo, hi, sh in pol["refix_amp"] if lo <= A < hi), 0.0)
            ok = A >= 0.5 and dens > 0 and self.ok(t, P)
            if ok and pol.get("refix_land"):                                   # as pick_land: fixatable after landing
                ok = self.ok(min(self._land_t(t, P, gy, gp) + 1, len(self.pos) - 1), P)
            w.append(dens / A if ok else 0.0)                                  # / A: pixels at amplitude A grow ~ A
        w = np.array(w)
        if w.sum() <= 0:
            return None
        c = self.rng.choice(len(w), p=w / w.sum()); ty, tp = look_at(cam, Ps[c])
        return self.tid, Ps[c], self.kind, math.hypot(wrap_deg(ty - gy), tp - gp)

    def _land_t(self, t, P, gy, gp):
        """Frame where a shift from gaze (gy, gp) at t to P lands: its eye-in-head amplitude at the peak-speed limit
        (min-jerk peak 1.875 x mean speed), the head moving meanwhile."""
        vf = self.pol.get("shift_dps", 0.0) * self.dt / 1000.0; n = len(self.pos)
        if vf <= 0:
            return t
        e0y, e0p = wrap_deg(gy - self.hyaw[t]), gp - self.hpitch[t]; d = 1; tl = t
        for _ in range(4):
            tl = min(t + d - 1, n - 1); ly, lp = look_at(self.cam(tl), P)
            d_ = max(1, int(math.ceil(1.875 * math.hypot(wrap_deg(ly - self.hyaw[tl]) - e0y, lp - self.hpitch[tl] - e0p) / vf)))
            if d_ <= d:
                break
            d = d_
        return min(t + d - 1, n - 1)

    def _turn_goal(self, t, y, sd):
        """Gaze goal for a head movement in direction sd under way at t: its end point (people's onset gain), within the
        eye range around the head where the gaze lands (land_range)."""
        pol = self.pol; hy, n = self.hyaw, len(self.hyaw); dt_s = self.dt / 1000.0; k = t
        while k + 1 < n and k - t < pol["onset_look"] and wrap_deg(hy[k + 1] - hy[k]) * sd / dt_s >= 0.5 * pol["onset_dps"]:
            k += 1
        lim = 0.8 * pol["yaw_lim"]; dH = wrap_deg(hy[k] - hy[t])
        og = next((g for lo, hi, g in pol["onset_gain"] if lo <= abs(dH) < hi), 1.0) if pol.get("onset_gain") else None
        dH = dH * (og if og is not None else 1.0 + pol.get("onset_over", 0.0))
        goal = hy[t] + float(np.clip(dH, -lim, lim))
        if pol.get("land_range") and pol.get("shift_dps"):                     # eye range where the gaze lands, not now
            vf = pol["shift_dps"] * dt_s; c = t
            for _ in range(3):                                                 # arrival frame <-> amplitude (converges fast)
                g = hy[c] + float(np.clip(wrap_deg(hy[t] + dH - hy[c]), -lim, lim))
                c = min(t + int(math.ceil(1.875 * abs(wrap_deg(g - y)) / vf)), n - 1)
            goal = hy[c] + float(np.clip(wrap_deg(hy[t] + dH - hy[c]), -lim, lim))
        return goal

    def _lead_goal(self, t, y, sd):
        """limit_land: a quick phase during a turn in direction sd lands ahead of the head (0.8 yaw_lim, the onset range)
        at the frame where it lands."""
        pol = self.pol; hy, n = self.hyaw, len(self.hyaw); lim = 0.8 * pol["yaw_lim"]
        vf = pol["shift_dps"] * self.dt / 1000.0; A = abs(sd * lim - wrap_deg(y - hy[t]))   # eye-in-head amplitude
        c = min(t + max(1, int(math.ceil(1.875 * A / vf))) - 1, n - 1)        # landing frame (transit_eih timing)
        return hy[c] + sd * lim

    def direction_ehb(self, t, frame):
        pol = self.pol; cam = self.cam(t); dt_s = self.dt / 1000.0
        # head: first-order follow of blend(path direction head_d ahead, gaze)
        hd = None if pol.get("head_given") else self._ahead_yaw(t, pol["head_d"])
        if pol.get("head_given"):                                              # hw8: head yaw / pitch given (hw8.motion)
            pass
        elif t == 0:
            self.hyaw[0] = hd if hd is not None else self.hyaw[0]
        else:
            goal = hd if hd is not None else self.hyaw[t - 1]
            li = max(0, len(self.gy_hist) - 1 - pol.get("head_lat", 0)); gl = self.gy_hist[li]
            goal = goal + pol["w_gaze"] * wrap_deg(gl - goal); kh = 1.0 - math.exp(-dt_s / pol["tau_head"])
            self.hyaw[t] = self.hyaw[t - 1] + wrap_deg(goal - self.hyaw[t - 1]) * kh
            if pol.get("head_pitch_gain"):                                     # head pitch follows part of the gaze pitch
                self.hpitch[t] = self.hpitch[t - 1] + (pol["head_pitch_gain"] * self.gp_hist[li] - self.hpitch[t - 1]) * kh
        if frame is None:                                                      # start: the path 3 m ahead (travel height)
            k = min(int(np.searchsorted(self.s, self.s[t] + 3.0)), len(self.pos) - 1)
            P = np.array([self.pos[k, 0], 1.0, self.pos[k, 1]])
            if pol.get("head_given"):                                          # hw8: 3 m along the head
                h, q = math.radians(self.hyaw[t]), math.radians(self.hpitch[t])
                P = cam + 3.0 * np.array([math.sin(h) * math.cos(q), -math.sin(q), math.cos(h) * math.cos(q)])
            y, p = look_at(cam, P)
            self.target, self.tid, self.kind = P, "start", "travel"; self.fix_t0 = t
            self.anchor = (y, p, y, p, self.hyaw[t]); self.fdur = self.rng.gamma(4.0, pol["fix_ms"] / 4.0)
            self.log.append(dict(t=t, id="start", kind="travel", amp_deg=0.0, P=[round(float(x), 3) for x in P], cause="start", a_near=None))
            self.gy_prev = y; self.gy_hist = [y]; self.gp_hist = [p]; self.turn_dir, self.onset_pending, self.onset_goal, self.onset_step = 0, False, None, False
            return y, p, False
        if getattr(self, "transit", None) is not None and pol.get("transit_abort") and (
                np.linalg.norm(self.target - cam) < 0.6 or (pol.get("floor_release") and self.target[1] < 0.3
                                                            and math.hypot(self.target[0] - cam[0], self.target[2] - cam[2]) < pol["floor_release"])):
            ly, lp = look_at(cam, self.target)                                   # target passed mid-shift: stop here, re-pick
            self.transit = None; self.anchor = (self.gy_hist[-1], self.gp_hist[-1], ly, lp, self.hyaw[t - 1])
        if getattr(self, "transit", None) is not None:                          # multi-frame gaze shift in progress
            tr = self.transit; tr["k"] += 1; ly, lp = look_at(cam, self.target); f = min_jerk(min(1.0, tr["k"] / tr["d"]))
            if tr.get("eih"):                                                  # transit_eih: eye-in-head min-jerk, head added
                y = self.hyaw[t] + tr["e0y"] + f * (tr["ely"] - tr["e0y"]); p = self.hpitch[t] + tr["e0p"] + f * (tr["elp"] - tr["e0p"])
            else:
                if "dy" in tr:                                                 # transit_cont: the shift keeps its direction
                    tr["dy"] += wrap_deg(ly - tr["y0"] - tr["dy"]); y = tr["y0"] + f * tr["dy"]
                else:
                    y = tr["y0"] + f * wrap_deg(ly - tr["y0"])
                p = tr["p0"] + f * (lp - tr["p0"])
            if tr["k"] >= tr["d"]:
                self.transit = None; self.fix_t0 = t
                self.anchor = (y, p, ly, lp, self.hyaw[t]) if tr.get("eih") else (ly, lp, ly, lp, self.hyaw[t])
            self.gy_prev = y; return y, float(np.clip(p, self.hpitch[t] + PITCH_LIM[0], self.hpitch[t] + PITCH_LIM[1])), True
        # gaze holds the target with stabilisation gain vor; the rest is carried by the head
        ly, lp = look_at(cam, self.target); fy, fp, fyl, fpl, fh = self.anchor; v = pol["vor"]
        y = fy + v * wrap_deg(ly - fyl) + (1.0 - v) * wrap_deg(self.hyaw[t] - fh); p = fp + v * (lp - fpl)
        eih = wrap_deg(y - self.hyaw[t]); age = (t - self.fix_t0) * self.dt
        up = self._ahead_yaw(t, pol["up_d"]); dev = abs(wrap_deg(y - up)) if up is not None else 0.0
        fr = pol.get("floor_release"); P0 = self.target
        lost = abs(eih) > pol.get("yaw_lim", YAW_LIM) or not (PITCH_LIM[0] <= p - self.hpitch[t] <= PITCH_LIM[1])
        passed = np.linalg.norm(P0 - cam) < 0.6 or (fr and P0[1] < 0.3 and math.hypot(P0[0] - cam[0], P0[2] - cam[2]) < fr)
        ue, ud = (eih / 20.0) ** 2, (dev / 25.0) ** 2; cause = None
        if pol.get("head_given"):
            ue, ud = (wrap_deg(y - self._fut(t)) / pol["pick_lim"]) ** 2, 0.0
        if pol.get("onset"):                                                  # head-movement onset: new or reversed direction
            hy, n = self.hyaw, len(self.hyaw); hv = wrap_deg(hy[t] - hy[t - 1]) / dt_s
            sd = int(np.sign(hv)) if abs(hv) >= pol["onset_dps"] else 0
            catch = (pol.get("stair") and sd and sd == self.turn_dir and not self.onset_pending
                     and wrap_deg(y - hy[t]) * sd <= pol["stair_eih"] and age >= pol.get("stair_ms", 0.0))
            if sd and (sd != self.turn_dir or catch):                          # where this head movement ends
                self.onset_goal = self._turn_goal(t, y, sd)
                self.onset_pending = True; self.onset_step = bool(catch and not pol.get("stair_full")) or bool(pol.get("onset_step"))
            self.turn_dir = sd
            if self.onset_pending and (not sd or wrap_deg(self.onset_goal - y) * sd < pol["onset_min"]):
                self.onset_pending = False                                     # head stopped, or gaze already there
        if lost:
            cause = "limit"
        elif passed:
            cause = "passed"
        elif pol.get("onset") and self.onset_pending:
            cause = "onset"
        elif age >= self.fdur:
            cause = "timer"
        elif self.rng.random() < 1.0 - math.exp(-dt_s * pol["r_urg"] * (ue + ud)):
            cause = "turn" if ud >= ue else "recentre"
        rf = None                                                              # refixation on the same object / surface
        if cause is None and pol.get("refix") and self.kind in ("object", "scene") and self.rng.random() < 1.0 - math.exp(-dt_s * pol["refix"]):
            rf = self._refix(t, frame, y, p); cause = "refix" if rf is not None else None
        if cause is None:
            self.gy_prev = y; return y, float(np.clip(p, self.hpitch[t] + PITCH_LIM[0], self.hpitch[t] + PITCH_LIM[1])), False
        if rf is not None:
            oid, P, kind, A = rf; left = max(0.0, self.fdur - age)
        else:
            goal, step = (self.onset_goal, self.onset_step) if cause == "onset" else (None, False)
            if cause == "limit" and pol.get("limit_land"):                     # out of range while the head turns: shift
                hv = wrap_deg(self.hyaw[t] - self.hyaw[t - 1]) / dt_s           # towards where the turn ends, like an onset
                if abs(hv) >= pol["onset_dps"] and wrap_deg(y - self.hyaw[t]) * hv < 0:   # (eye left behind the head)
                    goal = self._lead_goal(t, y, int(np.sign(hv)))
            oid, P, _, kind, A = self._ehb_pick(t, frame, y, p, goal=goal, step=step)
        if pol.get("onset"):
            self.onset_pending = False
        if kind == "heading" and cause not in ("limit", "passed", "onset"):   # nothing eligible: keep fixating
            self.fdur = age + self.rng.gamma(4.0, pol["fix_ms"] / 4.0)
            self.gy_prev = y; return y, float(np.clip(p, self.hpitch[t] + PITCH_LIM[0], self.hpitch[t] + PITCH_LIM[1])), False
        y0, p0 = y, p; y, p = look_at(cam, P); self.target, self.tid, self.kind = P, oid, kind; self.fix_t0 = t
        self.anchor = (y, p, y, p, self.hyaw[t]); self.fdur = left if rf is not None else self.rng.gamma(4.0, pol["fix_ms"] / 4.0)
        self.recent = (self.recent + [oid])[-3:]
        vf = pol.get("shift_dps", 0.0) * dt_s; Am = math.hypot(wrap_deg(y - y0), p - p0)
        sm = pol.get("shift_mean")                                              # duration law: frames = ceil(A / mean deg per frame)
        if vf > 0 and pol.get("transit_eih"):                                  # the eye's shift, in the head, to where P is
            e0y, e0p = wrap_deg(y0 - self.hyaw[t]), p0 - self.hpitch[t]; n = len(self.pos); d = 1; lim = pol["eih_lim"]
            while True:                                                        # landing frame <-> duration: d only grows and
                tl = min(t + d - 1, n - 1); ly_, lp_ = look_at(self.cam(tl), P)   # the clipped amplitude is bounded, so it ends
                ely = float(np.clip(wrap_deg(ly_ - self.hyaw[tl]), -lim, lim)); elp = float(np.clip(lp_ - self.hpitch[tl], *PITCH_LIM))
                Ae = math.hypot(ely - e0y, elp - e0p); d_ = max(1, int(math.ceil(Ae / vf)))
                while Ae * max(min_jerk((i + 1) / d_) - min_jerk(i / d_) for i in range(d_)) > vf:
                    d_ += 1
                if d_ <= d:
                    break
                d = d_
            tl = min(t + d - 1, n - 1); ly_, lp_ = look_at(self.cam(tl), P)
            ely = float(np.clip(wrap_deg(ly_ - self.hyaw[tl]), -lim, lim)); elp = float(np.clip(lp_ - self.hpitch[tl], *PITCH_LIM))
            if d > 1:
                self.transit = dict(eih=True, e0y=e0y, e0p=e0p, ely=ely, elp=elp, k=1, d=d); f = min_jerk(1.0 / d)
                y, p = self.hyaw[t] + e0y + f * (ely - e0y), self.hpitch[t] + e0p + f * (elp - e0p)
            else:                                                              # one frame: hold from where the eye is (it
                ly_, lp_ = y, p; y, p = self.hyaw[t] + ely, self.hpitch[t] + elp     # may stop short at the range)
                self.anchor = (y, p, ly_, lp_, self.hyaw[t])
        elif vf > 0 and (Am > vf or (sm and Am > sm)):                         # large shift: spread over frames (peak gaze speed)
            d = max(int(math.ceil(Am / vf)), int(math.ceil(Am / sm)) if sm else 1)
            while Am * max(min_jerk((i + 1) / d) - min_jerk(i / d) for i in range(d)) > vf:
                d += 1
            self.transit = dict(y0=y0, p0=p0, k=1, d=d); f = min_jerk(1.0 / d)
            if pol.get("transit_cont"):
                self.transit["dy"] = wrap_deg(y - y0)
            y, p = y0 + f * wrap_deg(y - y0), p0 + f * (p - p0)
        self.log.append(dict(t=t, id=oid, kind=kind, amp_deg=round(A, 2), P=[round(float(x), 3) for x in P], cause=cause, a_near=None))
        self.gy_prev = y; return y, float(np.clip(p, self.hpitch[t] + PITCH_LIM[0], self.hpitch[t] + PITCH_LIM[1])), True

    def direction_jitter(self, t, frame):
        now = t * self.dt; pol = self.pol; hold = lambda ms: max(pol["min_hold"] * self.dt, self.rng.gamma(4.0, ms / 4.0))
        if t == 0:
            self.joff = (0.0, 0.0); self.jsac = None; self.jnext = hold(pol["ctr_ms"]); self.jout = False
            self.log.append(dict(t=0, id="centre", kind="centre", amp_deg=0.0, P=[0.0, 0.0, 0.0], cause="start", a_near=None))
        if self.jsac is not None and now >= self.jsac["t0"] + self.jsac["dur"]:
            self.jsac = None
        if self.jsac is None and now >= self.jnext:
            frm = self.joff
            if not self.jout:
                A = float(np.clip(self.rng.lognormal(math.log(pol["a_target"]), pol["a_sig"]), pol["a_min"], pol["a_max"]))
                dirs, w = [d for d, _ in pol["dirs"]], np.array([q for _, q in pol["dirs"]])
                d = dirs[self.rng.choice(len(dirs), p=w / w.sum())]
                th = math.radians(self.rng.uniform(0, 360) if d is None else d + math.degrees(self.rng.vonmises(0.0, 6.0)))
                to = (A * math.cos(th), -A * math.sin(th)); kind = "out"
            else:
                to = (0.0, 0.0); A = math.hypot(*frm); kind = "centre"
            self.jout = not self.jout; self.joff = to
            self.jsac = dict(t0=now - self.dt / 2, dur=21 + 2.2 * A, frm=frm, to=to)
            self.jnext = self.jsac["t0"] + self.jsac["dur"] + hold(pol["out_ms"] if self.jout else pol["ctr_ms"])
            h = math.radians(self.hyaw[t] + to[0]); P = self.cam(t) + 5.0 * np.array([math.sin(h), 0.0, math.cos(h)])
            self.log.append(dict(t=t, id=kind, kind=kind, amp_deg=round(A, 2), P=[round(float(x), 3) for x in P], cause="timer", a_near=None))
        if self.jsac is not None:
            s_ = min_jerk(min(1.0, (now - self.jsac["t0"]) / self.jsac["dur"])); (fy, fp), (ty, tp) = self.jsac["frm"], self.jsac["to"]
            return self.hyaw[t] + fy + s_ * (ty - fy), self.hpitch[t] + fp + s_ * (tp - fp), True
        return self.hyaw[t] + self.joff[0], self.hpitch[t] + self.joff[1], False

    def _eih_limit(self, t, y, p, s):
        """Oculomotor range (eih_lim, deg yaw): beyond it the eye is carried with the head at the limit. A gaze shift in
        progress continues from the carried position toward its target, re-timed under the same peak-speed limit."""
        lim = self.pol["eih_lim"]; d = wrap_deg(y - self.hyaw[t])
        if abs(d) <= lim:
            return y, p, s
        if self.pol.get("transit_cont"):                                       # stay in the transit's unwrapped yaw frame
            y = y - (d - math.copysign(lim, d))
        else:
            y = self.hyaw[t] + math.copysign(lim, d)
        self.gy_prev = y
        tr = getattr(self, "transit", None)
        if tr is not None and tr.get("eih"):                                   # in-range eye path: only float rounding here
            return y, p, s
        if tr is not None and self.pol.get("transit_abort") and not self.ok(t, self.target):
            ly, lp = look_at(self.cam(t), self.target)                           # pinned and the target is out of reach:
            self.transit = None; self.fix_t0 = t; self.anchor = (y, p, ly, lp, self.hyaw[t])   # hold here, re-pick (limit)
            return y, p, s
        if tr is not None:
            ly, lp = look_at(self.cam(t), self.target); vf = self.pol.get("shift_dps", 0.0) * self.dt / 1000.0
            if "dy" in tr:                                                     # remaining shift, same direction as before
                tr["dy"] = tr["dy"] + wrap_deg(ly - tr["y0"] - tr["dy"]) + tr["y0"] - y; dyr = tr["dy"]
            else:
                dyr = wrap_deg(ly - y)
            Am = math.hypot(dyr, lp - p); d_ = max(1, int(math.ceil(Am / vf))) if vf > 0 else 1
            while vf > 0 and Am * max(min_jerk((i + 1) / d_) - min_jerk(i / d_) for i in range(d_)) > vf:
                d_ += 1
            tr.update(y0=y, p0=p, k=0, d=d_)
        return y, p, s

    def direction(self, t, frame):
        """Gaze (yaw, pitch) for frame t, given the last rendered eye frame (None at t = 0)."""
        if self.pol.get("ehb"):
            out = self.direction_ehb(t, frame)
            if t and self.pol.get("eih_lim"):
                out = self._eih_limit(t, *out)
            if t:
                self.gy_hist.append(out[0]); self.gp_hist.append(out[1])
            return out
        if self.pol.get("coord"):
            return self.direction_coord(t, frame)
        if self.pol.get("jitter"):
            return self.direction_jitter(t, frame)
        now = t * self.dt; cam = self.cam(t)
        if self.pol.get("head"):
            self.hpitch[t] = self.hp_at(t)
        if self.sacc is not None and now >= self.sacc["t0"] + self.sacc["dur"]:
            self.sacc = None
        # limits hold on EVERY frame (2026-12-02, George): a fixation (or a saccade) whose target leaves the head-relative
        # limits ends at once with a saccade to a target in range; saccades run in eye-in-head coordinates (start = last
        # frame's eye-in-head, end = the target's eye-in-head now), so every frame stays inside the limit box
        lost = self.carry or self.target is None or not self.ok(t, self.target)
        if lost or (self.sacc is None and now >= self.fix_end):
            cause = "start" if self.target is None else ("limit" if lost else "timer"); self.a_near = None
            self.free = bool(self.pol.get("limit_free")) and cause == "limit"
            c = self.choose(t, frame) if frame is not None else None
            if c is None and self.pol.get("carry") and cause == "limit" and frame is not None:   # carried at the limit
                ey = float(np.clip(wrap_deg(frame[1] - self.hyaw[t - 1]), -YAW_LIM, YAW_LIM))
                ep = float(np.clip(frame[2] - self.hpitch[t - 1], *PITCH_LIM))
                if not self.carry:
                    self.carry = True; self.sacc = None; self.recent_pts.append(self.target)
                    self.log.append(dict(t=t, id="carried", kind="carried", amp_deg=0.0, P=[round(float(x), 3) for x in self.target],
                                         cause=cause, a_near=None))
                return self.hyaw[t] + ey, self.hpitch[t] + ep, False
            self.carry = False
            if c is None and (self.target is None or not self.ok(t, self.target)):   # start / nothing valid: look ahead
                h = math.radians(self.hyaw[t])                                   # 5 m straight ahead along the head yaw
                P = self.cam(t) + 5.0 * np.array([math.sin(h), 0.0, math.cos(h)])   # (the path can turn back within 5 m)
                A = 0.0 if frame is None else math.hypot(wrap_deg(look_at(cam, P)[0] - frame[1]), look_at(cam, P)[1] - frame[2])
                c = ("ahead", P, 1.0, "ahead", A)
                am = None if self.free else self.pol.get("a_max")
                if am and frame is not None and A > am:                          # step at most a_max toward ahead
                    ay, ap = look_at(cam, P); f_ = am / A
                    ny, npch = frame[1] + f_ * wrap_deg(ay - frame[1]), frame[2] + f_ * (ap - frame[2])
                    ij = project(cam, frame[1], frame[2], cam + basis(ny, npch)[0])
                    if ij is not None:
                        i, j = int(round(ij[0])), int(round(ij[1]))
                        if 0 <= i < thor.H and 0 <= j < thor.W:
                            c = ("ahead", backproject(cam, frame[1], frame[2], i, j, float(frame[5][i, j])), 1.0, "ahead", am)
            if c is not None:
                prev = (frame[1], frame[2]) if frame is not None else look_at(cam, c[1])
                oid, P, _, kind, A = c
                # the saccade starts between frames (half a frame before this one), so its first frame already shows movement
                frm = (wrap_deg(prev[0] - self.hyaw[t - 1]), prev[1] - self.hpitch[t - 1]) if t else None   # eye-in-head
                self.sacc = dict(t0=now - self.dt / 2, dur=21 + 2.2 * A, frm=frm) if frame is not None else None
                self.target, self.tid, self.kind = P, oid, kind
                if self.pol.get("head"):
                    self.hplan = self.plan_head(t, P, now - self.dt / 2); self.hpitch[t] = self.hp_at(t)
                self.recent = (self.recent + [oid])[-3:]; self.recent_pts.append(P)
                self.fix_end = (self.sacc["t0"] + self.sacc["dur"] if self.sacc else now) + self.rng.gamma(4.0, self.pol["fix_ms"] / 4.0)
                self.log.append(dict(t=t, id=oid, kind=kind, amp_deg=round(A, 2), P=[round(float(x), 3) for x in P],
                                     cause=cause, a_near=None if self.a_near is None else round(self.a_near, 2)))
            else:
                self.fix_end = now + self.dt                                     # keep fixating, retry next frame
        ty, tp = look_at(cam, self.target); plim = (self.hpitch[t] + PITCH_LIM[0], self.hpitch[t] + PITCH_LIM[1])
        if self.sacc is not None:
            s = min_jerk(min(1.0, (now - self.sacc["t0"]) / self.sacc["dur"]))
            fy, fp = self.sacc["frm"]; ry, rp = wrap_deg(ty - self.hyaw[t]), tp - self.hpitch[t]
            return self.hyaw[t] + fy + s * (ry - fy), float(np.clip(self.hpitch[t] + fp + s * (rp - fp), *plim)), True
        return ty, float(np.clip(tp, *plim)), False


def rooms_of(pos_u, house) -> np.ndarray:
    """Room index per frame (floor polygons, even-odd rule; outside all rooms keeps the previous room; -1 before any)."""
    polys = [np.array([[p["x"], p["z"]] for p in r["floorPolygon"]], float) for r in house["rooms"]]

    def inside(x, z, P):
        xi, zi, xj, zj = P[:, 0], P[:, 1], np.roll(P[:, 0], 1), np.roll(P[:, 1], 1)
        cross = ((zi > z) != (zj > z)) & (x < (xj - xi) * (z - zi) / np.where(zj == zi, 1e-12, zj - zi) + xi)
        return bool(cross.sum() % 2)
    out, prev = [], -1
    for x, z in pos_u:
        r = next((i for i, P in enumerate(polys) if inside(x, z, P)), None)
        prev = prev if r is None else r; out.append(prev)
    return np.array(out)


SPLIT_CODE = {"train": 0, "val": 1, "test": 2}


def walk_rng(split, hi, seed, pname):
    """Stable per (split, house, seed, policy): a walk's gaze is the same whatever else runs in the same job."""
    return np.random.default_rng([SPLIT_CODE[split], hi, seed, zlib.crc32(pname.encode())])


def run_walk(shot, pos, psi, goals, gf, room, pname, rng, head_yaw_deg=None, head_pitch_deg=None, dt_ms=DT_MS, state=None):
    """One walk under one policy. shot(t, yaw_deg, pitch_deg) -> (rgb, seg, depth, color_to_id). Head defaults to the
    body heading with pitch 0 (goalwalks); goalwalks2 passes its planned head yaw / pitch and 15 Hz frames."""
    N = len(pos); g = Gaze(pos, psi, goals, POLICIES[pname], rng, {}); g.room = room; g.goal_t = gf; g.state = state
    if head_yaw_deg is not None:
        g.hyaw, g.hpitch, g.dt = np.asarray(head_yaw_deg, float), np.array(head_pitch_deg, float), dt_ms
        g.hbase = g.hpitch.copy()
    DT = g.dt
    eye = np.zeros((N, thor.H, thor.W, 3), np.uint8); yaw_g = np.zeros(N); pitch_g = np.zeros(N); sacc = np.zeros(N, bool)
    tid = np.full(N, -1); hits = []; frame = None; lands = {}; segsh = np.zeros((N, 5), np.float16); cid = []
    dmin = np.zeros(N, np.float32)                                             # nearest surface per frame (inside-geometry check)
    for t in range(N):
        y_, p_, s_ = g.direction(t, frame)
        rgb, seg, dep, c2id = shot(t, y_, p_); g.c2id = c2id; dmin[t] = float(np.min(dep))
        eye[t], yaw_g[t], pitch_g[t], sacc[t], tid[t] = rgb, y_, p_, s_, len(g.log) - 1
        segsh[t] = seg_shares(seg, c2id); cid.append(str(c2id.get(tuple(int(v) for v in seg[thor.H // 2, thor.W // 2, :3]), "")))
        frame = (g.cam(t), y_, p_, rgb, seg, dep)
        L = g.log[-1]
        if not s_ and L["kind"] == "object":                             # self-check: target at the centre
            col = tuple(int(v) for v in seg[thor.H // 2, thor.W // 2, :3])
            hits.append(c2id.get(col) == L["id"])
        if not s_ and len(g.log) - 1 not in lands and L["kind"] != "object":   # landing check: the target point is at the
            f_ = basis(y_, p_)[0]; zc = (np.asarray(L["P"]) - g.cam(t)) @ f_  # image centre, not hidden (depth 5 % + 5 cm)
            lands[len(g.log) - 1] = (L["kind"], bool(zc <= dep[thor.H // 2, thor.W // 2] * 1.05 + 0.05))
    fix_frames = np.diff([L["t"] for L in g.log] + [N])
    rel = np.array([wrap_deg(yaw_g[t] - g.hyaw[t]) for t in range(N)]); relp = pitch_g - g.hpitch
    rec = dict(policy=pname, frames=N, dt_ms=round(DT, 1), fixations=len(g.log),
               fix_ms_mean=round(float(fix_frames.mean() * DT), 1), fix_frames_median=float(np.median(fix_frames)),
               amp_deg_median=round(float(np.median([L["amp_deg"] for L in g.log[1:]] or [0])), 2),
               amp_deg_pct_10_25_50_75_90=[round(float(x), 1) for x in np.percentile([L["amp_deg"] for L in g.log[1:]] or [0], [10, 25, 50, 75, 90])],
               causes={k: sum(L.get("cause") == k for L in g.log) for k in sorted({str(L.get("cause")) for L in g.log})},
               amp_by_cause={k: round(float(np.median([L["amp_deg"] for L in g.log[1:] if L.get("cause") == k] or [np.nan])), 1) for k in ("timer", "limit")},
               a_near_median=round(float(np.nanmedian([np.nan if L.get("a_near") is None else L["a_near"] for L in g.log[1:]] or [np.nan])), 1),
               kinds={k: sum(L["kind"] == k for L in g.log) for k in {L["kind"] for L in g.log}},
               object_hit_rate=round(float(np.mean(hits)), 3) if hits else None,
               land_ok={k: [sum(v for kk, v in lands.values() if kk == k), sum(kk == k for kk, _ in lands.values())]
                        for k in sorted({kk for kk, _ in lands.values()})},
               head_pitch_deg_pct_10_50_90=[round(float(x), 1) for x in np.percentile(g.hpitch, [10, 50, 90])],
               eye_in_head_pitch_pct_10_50_90=[round(float(x), 1) for x in np.percentile(pitch_g - g.hpitch, [10, 50, 90])],
               max_abs_gaze_minus_heading=round(float(np.abs(rel).max()), 1),
               eye_in_head_yaw_p99=round(float(np.percentile(np.abs(rel), 99)), 1),
               frac_eye_in_head_over_lim=round(float(np.mean(np.abs(rel) > g.pol.get("yaw_lim", YAW_LIM))), 4),
               eye_in_head_pitch_range=[round(float(relp.min()), 1), round(float(relp.max()), 1)],
               pitch_range=[round(float(pitch_g.min()), 1), round(float(pitch_g.max()), 1)], saccade_frames=int(sacc.sum()))
    arrays = dict(eye=eye, pos_u=pos, psi_u=psi, yaw_deg=yaw_g, pitch_deg=pitch_g, eye_in_head_deg=np.stack([rel, relp], -1),
                  head_pitch_deg=g.hpitch.copy(), head_pitch_offset_deg=g.hpitch - g.hbase, seg_share=segsh,
                  target_kind=np.array([g.log[i]["kind"] for i in tid]), centre_id=np.array(cid), head_yaw_deg=g.hyaw.copy(),
                  saccade=sacc, fix_idx=tid, eye_depth_min=dmin,
                  fix_t=np.array([L["t"] for L in g.log]), amp_deg=np.array([L.get("amp_deg", 0.0) for L in g.log]),
                  targets=np.array([L["P"] for L in g.log]), kinds=np.array([L["kind"] for L in g.log]),
                  causes=np.array([L.get("cause", "") for L in g.log]),
                  a_near=np.array([np.nan if L.get("a_near") is None else L["a_near"] for L in g.log]),
                  ids=np.array([str(L["id"]) for L in g.log]))
    return arrays, rec


def gaze_controller(scene):
    from ai2thor.controller import Controller
    from ai2thor.platform import CloudRendering
    c = Controller(scene=scene, platform=CloudRendering, width=thor.W, height=thor.H, gridSize=0.25, snapToGrid=False,
                   renderDepthImage=True, renderInstanceSegmentation=True, renderImage=False, makeAgentsVisible=False)
    c.step(action="PausePhysicsAutoSim")
    return c


def shooter(c, cam_id, pos, roll_deg=None):
    """roll_deg: per-frame camera roll (goalwalks2 head roll; the eye keeps it, no torsion). Target geometry ignores roll."""
    def shot(t, yaw, pitch):
        ev = c.step(action="UpdateThirdPartyCamera", thirdPartyCameraId=cam_id,
                    position=dict(x=float(pos[t, 0]), y=thor.CAM_H, z=float(pos[t, 1])),
                    rotation=dict(x=float(pitch), y=float(yaw), z=0.0 if roll_deg is None else float(roll_deg[t])))
        return (ev.third_party_camera_frames[cam_id][..., :3].copy(), ev.third_party_instance_segmentation_frames[cam_id].copy(),
                ev.third_party_depth_frames[cam_id].astype(np.float32).copy(), ev.color_to_object_id)
    return shot


def cmd_preview(a) -> int:
    houses = thor.load_split(a.houses_root, a.split); a.out.mkdir(parents=True, exist_ok=True)
    c = None; summary = []
    for hi in [int(x) for x in a.houses.split(",")]:
        house = houses[hi]
        if c is None:
            c = gaze_controller(house)
        else:
            thor.reset(c, house)
        thor.assert_agent_invisible(c, hi, "objects"); cam_id = thor.Camera(c).id
        z = np.load(a.plan / a.split / f"house_{hi:05d}" / "plan.npz")
        N = a.frames; pos, psi = z["pos_u"][a.seed_index][:N], z["psi_u"][a.seed_index][:N]
        gf = z["goal_frames"][a.seed_index]; gf = gf[gf >= 0]
        goals = z["pos_u"][a.seed_index][gf] if len(gf) else np.zeros((0, 2))
        room = rooms_of(pos, house); shot = shooter(c, cam_id, pos)
        head = np.stack([shot(t, math.degrees(psi[t]), 0.0)[0] for t in range(N)])
        for pname in a.policies.split(","):
            arrays, rec = run_walk(shot, pos, psi, goals, gf, room, pname,
                                   walk_rng(a.split, hi, int(z["seeds"][a.seed_index]), pname))
            rec = dict(house=hi, **rec)
            np.savez_compressed(a.out / f"house_{hi:05d}_{pname}.npz", head=head, **arrays)
            summary.append(rec); print(json.dumps(rec), flush=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0


def cmd_render(a) -> int:
    """Keepable render: every plannable walk of the given houses, full length, per policy. Resumable per house."""
    from .goalwalks import parse_houses
    houses = thor.load_split(a.houses_root, a.split); ids = parse_houses(a.houses)
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/")); ids = ids[k::n]
    pols = a.policies.split(","); c = None
    for hi in ids:
        pd_ = a.plan / a.split / f"house_{hi:05d}"; od = a.out / a.split / f"house_{hi:05d}"
        if (od / "render.json").exists():
            continue
        pm = json.loads((pd_ / "plan.json").read_text()); od.mkdir(parents=True, exist_ok=True)
        if not any(w["ok"] for w in pm["walks"]):
            (od / "render.json").write_text(json.dumps({"house_idx": hi, "split": a.split, "walks": [], "dropped": True}))
            print(f"house {hi}: no plannable walk, skipped", flush=True); continue
        house = houses[hi]; t0 = time.time()
        if c is None:
            c = gaze_controller(house)
        else:
            thor.reset(c, house)
        thor.assert_agent_invisible(c, hi, "objects"); cam_id = thor.Camera(c).id
        z = np.load(pd_ / "plan.npz"); meta = {"house_idx": hi, "split": a.split, "policies": pols, "walks": []}
        for j, seed in enumerate(int(s_) for s_ in z["seeds"]):
            pos, psi = z["pos_u"][j], z["psi_u"][j]
            gf = z["goal_frames"][j]; gf = gf[gf >= 0]
            goals = pos[gf] if len(gf) else np.zeros((0, 2))
            room = rooms_of(pos, house); shot = shooter(c, cam_id, pos)
            for pname in pols:
                if POLICIES[pname].get("hw8"):
                    arrays, rec, extra = run_hw8(c, cam_id, house, pos, gf, a.split, hi, seed, pname, lib(a), plan_dir=pd_,
                                                 head_frames=getattr(a, "head_frames", False))
                    np.savez_compressed(od / f"seed_{seed}_{pname}.npz", **extra, **arrays)
                    meta["walks"].append(dict(seed=seed, **rec)); continue
                arrays, rec = run_walk(shot, pos, psi, goals, gf, room, pname, walk_rng(a.split, hi, seed, pname))
                np.savez_compressed(od / f"seed_{seed}_{pname}.npz", pos_h=z["pos_h"][j], head_h=z["head_h"][j], **arrays)
                meta["walks"].append(dict(seed=seed, **rec))
        meta["render_s"] = round(time.time() - t0, 1)
        tmp = od / "render.json.tmp"; tmp.write_text(json.dumps(meta, indent=1)); tmp.replace(od / "render.json")
        print(f"house {hi}: {len(z['seeds'])} walks x {len(pols)} policies, {meta['render_s']:.0f}s", flush=True)
    return 0


_LIB = {}


def lib(a):
    """The hw8 Nymeria library (hw8.build_library npz; --hw8-lib or $HW8_LIB), loaded once."""
    import os
    from . import hw8
    p = str(getattr(a, "hw8_lib", "") or os.environ.get("HW8_LIB", ""))
    if p not in _LIB:
        _LIB[p] = hw8.load_library(p)
    return _LIB[p]


def hw8_poses(house, plan_pos, plan_gf, split, hi, seed, pname, L, N=None, plan_dir=None, pol=None):
    """hw8 body path + head only (no renderer): route (novel_route if the policy says so) -> hw8.motion. pol overrides
    POLICIES[pname] (parameter search; rng streams stay those of pname / rng_name). Returns (motion dict, plan_pos,
    plan_gf); the motion dict gets pos_h / head_h (habitat convention)."""
    from . import hw8
    P = POLICIES[pname] if pol is None else pol; rn = P.get("rng_name", pname)
    N = len(plan_pos) if N is None else N
    if P.get("novel"):                                                         # novelty-biased route from the plan's start
        reach = np.load(Path(plan_dir) / "reach.npy")
        plan_pos, plan_gf = hw8.novel_route(reach, rooms_of(reach, house), plan_pos[0], walk_rng(split, hi, seed, rn + ":route"),
                                            **P.get("route_kw", {}))
    objs = np.array([[o["position"]["x"], o["position"]["z"], o["position"]["y"]] for o in house.get("objects", [])], float).reshape(-1, 3)
    if P.get("lib_yaw_max"):                                                   # drop windows with non-human yaw steps
        L = hw8.clean_library(L, P["lib_yaw_max"])
    mk = dict(P.get("motion_kw", {}))
    if mk.get("reach_tol") is not None:                                        # footprint: the plan's reachable grid
        if plan_dir is None:
            raise ValueError("reach_tol needs plan_dir (reach.npy)")
        mk["reach"] = np.load(Path(plan_dir) / "reach.npy")
    m = hw8.motion(P["hw8"], plan_pos, plan_gf, N, L, walk_rng(split, hi, seed, rn + ":motion"),
                   rooms_of(plan_pos, house), objs, rooms_of(objs[:, :2], house) if len(objs) else None,
                   head_wn=P.get("head_wn"), part_wn=P.get("part_wn"), sm=P.get("sm"), **mk)
    hb = np.array([thor.to_habitat(x, zz, q) for (x, zz), q in zip(m["pos_u"], m["head_yaw_deg"])])
    m["pos_h"], m["head_h"] = hb[:, :2], hb[:, 2]
    return m, plan_pos, plan_gf


def run_hw8(c, cam_id, house, plan_pos, plan_gf, split, hi, seed, pname, L, N=None, plan_dir=None, head_frames=False):
    """hw8 walk: re-timed body path + head from hw8.motion (its own rng stream), then the eye under POLICIES[pname].
    Stored besides run_walk's arrays: pos_h / head_h (habitat convention, recomputed from the re-timed path and head
    yaw), body_h (travel), travel_deg, state, s_m (route arc length), lib_src (hw8r: library frame per frame), plan
    goal_frames remapped (goal_frames, N = not reached)."""
    N = len(plan_pos) if N is None else N
    m, plan_pos, plan_gf = hw8_poses(house, plan_pos, plan_gf, split, hi, seed, pname, L, N, plan_dir)
    pos = m["pos_u"]; room = rooms_of(pos, house); goals = plan_pos[plan_gf] if len(plan_gf) else np.zeros((0, 2))
    shot = shooter(c, cam_id, pos)
    arrays, rec = run_walk(shot, pos, np.radians(m["travel_deg"]), goals, m["goal_frames"], room, pname,
                           walk_rng(split, hi, seed, POLICIES[pname].get("rng_name", pname)), head_yaw_deg=m["head_yaw_deg"], head_pitch_deg=m["head_pitch_deg"],
                           state=m["state"])
    hb = np.c_[m["pos_h"], m["head_h"]]
    bb = np.array([thor.to_habitat(x, zz, q)[2] for (x, zz), q in zip(pos, m["travel_deg"])])
    st = m["state"]; rec.update(dist_m=round(float(m["s"][-1]), 1), pause_share=round(float(np.isin(st, ("pause", "pre_walk")).mean()), 3),
                                goals_reached=int((m["goal_frames"] < N).sum()))
    if head_frames:                                                            # the head camera view (+ nearest surface)
        hs_ = [shot(t, float(m["head_yaw_deg"][t]), float(m["head_pitch_deg"][t])) for t in range(N)]
        arrays["head"] = np.stack([x[0] for x in hs_]); arrays["head_depth_min"] = np.array([float(np.min(x[2])) for x in hs_], np.float32)
        del hs_
    rec.update(rooms_visited=int(len(set(room.tolist()))))
    return arrays, rec, dict(pos_h=hb[:, :2], head_h=hb[:, 2], body_h=bb, travel_deg=m["travel_deg"], state=st, s_m=m["s"],
                             lib_src=m["src"], goal_frames=m["goal_frames"])


GW2_DT_MS = 1000.0 / 15.0           # goalwalks2 frames: 15 Hz


def cmd_render2(a) -> int:
    """Gaze on procthor-goalwalks2 (furnished): body path, head yaw / pitch / roll and goals exactly as the goalwalks2 plan;
    the eye rotates in the head under each policy (head-relative limits, 15 Hz). Walks as house:seed (--walks) or every
    plannable walk of --houses. Per walk: <out>/<split>/house_XXXXX/seed_S_<policy>.npz, written via .tmp (resumable).
    Arrays: eye uint8 [N,120,160,3] (the rendered camera); body pos_u [N,2], travel_u (rad); head yaw_u / pitch / roll
    (rad, the goalwalks2 plan); head_pitch_deg [N] = the head pitch actually used (Unity deg, > 0 = down; = degrees(pitch)
    + head_pitch_offset_deg, the gaze-driven part; offset 0 for policies without `head`); head yaw and roll = plan; eye yaw_deg / pitch_deg (camera = eye-in-world, Unity deg, pitch > 0 down), eye_in_head_deg
    [N,2] (yaw, pitch); saccade, fix_idx; fixations fix_t, amp_deg, targets, kinds, ids; habitat pos_h, cam_h (camera
    heading), head_h (head heading); ego [N-1,4] = camera (dx, dy, dyaw, dpitch), ego_head [N-1,4] = goalwalks2 ego,
    ego_body [N-1,3] (ego_head uses head_pitch_deg); goal_frames; fps; policy params."""
    from . import goalwalks2 as G2
    from .goalwalks import parse_houses
    houses = thor.load_split(a.houses_root, a.split); pols = a.policies.split(","); c = None
    if a.walks:
        items = [tuple(int(x) for x in it.split(":")) for it in a.walks.split(",")]
    else:
        items = [(hi, None) for hi in parse_houses(a.houses)]
        if a.shard:
            k, n = (int(x) for x in a.shard.split("/")); items = items[k::n]
    for hi, want in items:
        pf = a.plan / a.split / f"house_{hi:05d}" / "plan.npz"; od = a.out / a.split / f"house_{hi:05d}"
        if not pf.exists():
            print(f"house {hi}: no plan, skipped", flush=True); continue
        z = np.load(pf); seeds = [int(x) for x in z["seeds"]]
        js = [seeds.index(want)] if want is not None else range(len(seeds))
        todo = [(j, p) for j in js for p in pols if not (od / f"seed_{seeds[j]}_{p}.npz").exists()]
        if not todo:
            continue
        od.mkdir(parents=True, exist_ok=True); house = houses[hi]
        if c is None:
            c = gaze_controller(house)
        else:
            thor.reset(c, house)
        thor.assert_agent_invisible(c, hi, "objects"); cam_id = thor.Camera(c).id
        for j, pname in todo:
            t0 = time.time(); seed = seeds[j]
            pos, travel = z["pos_u"][j], z["psi_u"][j]; yaw, pitch, roll = z["yaw_u"][j], z["pitch"][j], z["roll"][j]
            gfa = z["goal_frames"][j]; gf = gfa[gfa >= 0]; goals = pos[gf] if len(gf) else np.zeros((0, 2))
            room = rooms_of(pos, house); shot = shooter(c, cam_id, pos, np.degrees(roll))
            arrays, rec = run_walk(shot, pos, travel, goals, gf, room, pname, walk_rng(a.split, hi, seed, "gw2:" + pname),
                                   head_yaw_deg=np.degrees(yaw), head_pitch_deg=np.degrees(pitch), dt_ms=GW2_DT_MS)
            hb = np.array([thor.to_habitat(x, zz, math.degrees(q)) for (x, zz), q in zip(pos, yaw)])
            bb = np.array([thor.to_habitat(x, zz, math.degrees(q)) for (x, zz), q in zip(pos, travel)])
            eb = np.array([thor.to_habitat(x, zz, q)[2] for (x, zz), q in zip(pos, arrays["yaw_deg"])])
            arrays.pop("psi_u")
            if a.head_frames:                                                    # preview: the head view (head yaw, head
                arrays["head"] = np.stack([shot(t, math.degrees(yaw[t]), arrays["head_pitch_deg"][t])[0] for t in range(len(pos))])
            tmp = od / f"seed_{seed}_{pname}.tmp.npz"
            np.savez_compressed(tmp, **arrays, travel_u=travel, yaw_u=yaw, pitch=pitch, roll=roll, pos_h=hb[:, :2],
                                cam_h=eb, head_h=hb[:, 2], ego=ego4(hb[:, :2], eb, arrays["pitch_deg"]),
                                ego_head=G2.ego4(hb[:, :2], hb[:, 2], np.radians(arrays["head_pitch_deg"])),
                                ego_body=G2.ego4(bb[:, :2], bb[:, 2], np.zeros(len(pos)))[:, :3], goal_frames=gfa,
                                fps=G2.FPS, policy=json.dumps(dict(name=pname, **POLICIES[pname], yaw_lim=YAW_LIM,
                                                                   pitch_lim=PITCH_LIM, a0=A0, dt_ms=GW2_DT_MS)))
            tmp.rename(od / f"seed_{seed}_{pname}.npz")
            rec = dict(split=a.split, house=hi, seed=seed, render_s=round(time.time() - t0, 1), **rec)
            with open(a.out / f"render_{a.split}.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
    return 0


def ego4(pos_h, head_h, pitch_deg):
    """(dx_ego, dy_ego, dtheta_yaw, dpitch) between consecutive frames: the procthor-walks ego (step rotated into the
    PREVIOUS frame's yaw axes; forward = -dy, dtheta > 0 = left turn; m, m, rad) plus dpitch (rad, > 0 = further down)."""
    step = pos_h[1:] - pos_h[:-1]; c, s = np.cos(head_h[:-1]), np.sin(head_h[:-1])
    return np.stack([step[:, 0] * c - step[:, 1] * s, step[:, 0] * s + step[:, 1] * c,
                     (np.diff(head_h) + np.pi) % (2 * np.pi) - np.pi, np.diff(np.radians(pitch_deg))], -1)


def cmd_index(a) -> int:
    """Trajectory-only tables from a render dir: per policy (and 'none' = the goalwalks body path) one npz of
    [walks, 1000(-1), ...] arrays, plus index.csv (one row per walk and policy). No RGB."""
    rows, per = [], {}
    for rj in sorted(a.out.glob("*/house_*/render.json")):
        m = json.loads(rj.read_text())
        if m.get("dropped"):
            continue
        for w in m["walks"]:
            split, hi, seed, pol = m["split"], m["house_idx"], w["seed"], w["policy"]
            z = np.load(rj.parent / f"seed_{seed}_{pol}.npz")
            pos_h = z["pos_h"].astype(np.float64); head_h = z["head_h"].astype(np.float64)
            eye_h = np.array([thor.to_habitat(x, zz, y)[2] for (x, zz), y in zip(z["pos_u"], z["yaw_deg"])])
            cid = f"{split}/house_{hi:05d}/seed_{seed}"
            for name, hd, pitch in ((pol, eye_h, z["pitch_deg"]), ("none", head_h, np.zeros(len(head_h)))):
                if name == "none" and any(r["clip_id"] == cid and r["policy"] == "none" for r in rows):
                    continue
                d = per.setdefault(name, {k: [] for k in ("clip_id", "ego", "ego_body", "pos_h", "head_h", "eye_h",
                                                          "pitch_rad", "saccade", "fix_idx")})
                d["clip_id"].append(cid); d["ego"].append(ego4(pos_h, hd, pitch)); d["ego_body"].append(ego4(pos_h, head_h, np.zeros(len(head_h)))[:, :3])
                d["pos_h"].append(pos_h); d["head_h"].append(head_h); d["eye_h"].append(hd); d["pitch_rad"].append(np.radians(pitch))
                d["saccade"].append(z["saccade"] if name != "none" else np.zeros(len(head_h), bool))
                d["fix_idx"].append(z["fix_idx"] if name != "none" else np.full(len(head_h), -1))
                if name != "none":
                    np.savez_compressed(a.index_out / "fixations" / f"{cid.replace('/', '_')}_{name}.npz", fix_t=z["fix_t"],
                                        amp_deg=z["amp_deg"], targets=z["targets"], kinds=z["kinds"], ids=z["ids"])
                rows.append(dict(clip_id=cid, split=split, house_idx=hi, seed=seed, policy=name,
                                 **({k: w[k] for k in ("fixations", "fix_ms_mean", "amp_deg_median", "object_hit_rate",
                                                       "max_abs_gaze_minus_heading")} if name != "none" else {})))
    for name, d in per.items():
        np.savez_compressed(a.index_out / f"trajectories_{name}.npz", **{k: np.stack(v) for k, v in d.items()})
        print(name, len(d["clip_id"]), "walks", flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(a.index_out / "index.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join("" if r.get(k) is None else str(r.get(k)) for k in keys) + "\n")
    return 0


def main(argv=None) -> int:
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "render2":
        ap = argparse.ArgumentParser()
        ap.add_argument("--houses-root", type=Path, required=True)
        ap.add_argument("--plan", type=Path, required=True, help="goalwalks2 plan dir")
        ap.add_argument("--split", required=True); ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--walks", default="", help="house:seed,... (preview)"); ap.add_argument("--houses", default="")
        ap.add_argument("--policies", default="objects_in,walker_in"); ap.add_argument("--shard", default="")
        ap.add_argument("--head-frames", action="store_true", help="also store the head view (preview)")
        return cmd_render2(ap.parse_args(argv[1:]))
    if argv and argv[0] == "index":
        ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True, help="render dir")
        ap.add_argument("--index-out", type=Path, required=True); a = ap.parse_args(argv[1:])
        (a.index_out / "fixations").mkdir(parents=True, exist_ok=True)
        return cmd_index(a)
    render = bool(argv) and argv[0] == "render"
    ap = argparse.ArgumentParser()
    ap.add_argument("--houses-root", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True, help="goalwalks plan dir")
    ap.add_argument("--split", default="val")
    ap.add_argument("--houses", required=True, help="preview: 3,16,44; render: goalwalks syntax, e.g. 0-99")
    ap.add_argument("--policies", default="objects_in,walker_in" if render else ",".join(POLICIES))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed-index", type=int, default=0)
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--shard", default="")
    ap.add_argument("--hw8-lib", default="", help="hw8 Nymeria library npz (hw8 policies; or $HW8_LIB)")
    ap.add_argument("--head-frames", action="store_true", help="hw8 preview: also store the head camera view")
    a = ap.parse_args(argv[1:] if render else argv)
    return cmd_render(a) if render else cmd_preview(a)


if __name__ == "__main__":
    raise SystemExit(main())

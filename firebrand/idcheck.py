"""How much to trust a trajectory's ID, so you know which ones to look at.

A trajectory is one ember across its bounces (trajectory.py). Whether that is
true is the whole question: if a saltating ember comes out as three IDs, hop
lengths are nonsense, and if two embers come out as one ID, so are they. The
tags hold tens of thousands of trajectories per clip, so they cannot all be
looked at. This scores each join so the doubtful ones come first.

What a join is scored on, in order of how much it is worth:

  * **Ambiguity.** `hop_pairs` keeps every rise that passes its rules and then
    takes the nearest. A join chosen from one candidate is a different thing
    from a join chosen from five: the second is a guess. This is the count of
    candidates the end had, and it is the only component that measures the
    thing finding 9 warns about (chance alignments in dense showers).
  * **Tightness.** How much of the distance gate the join used (0 = the rise
    starts exactly where the fall ended, 1 = it only just passed). A join at
    the edge of the gate is the one a slightly different threshold would drop.
  * **Restitution.** speed out / speed in at the contact. A bounce loses
    energy, so roughly 0.2-0.9 is ordinary; near or above 1 means the "rise"
    is as fast as the fall, which a real impact rarely gives.
  * **Brightness step.** An ember's flux changes gradually as it burns, so a
    join that doubles or halves it is suspect. Weakest of the four: a contact
    foreshortens the streak and genuinely changes flux, so this only nudges.

`risk` is the worst of those four flags (each scaled by how much it is worth on
its own -- see TRUST), and `worst` names which one it was, so a sorted list says
not just that a join is doubtful but why. **It is a triage order, not a
probability.**
Nothing here has been checked against ground truth; `id_browser.py` records
verdicts by eye, and once there are enough of those, the weights can be fitted
or thrown away in favour of what they predict. Until then, treat a high risk as
"look at this one first" and nothing more.

Pure numpy: no video, no model, runs on any detections.csv.
"""
from __future__ import annotations

import numpy as np

from . import trajectory as TJ

# `risk` is the WORST flag, not the average of them. A join where the ember
# stopped dead is suspect however tidy its distance was, and a join chosen from
# five candidates is a coin flip however ordinary its brightness. Averaging
# buries exactly the joins worth looking at: the clip5 case that started this
# (a 32 px/frame streak joined to a speck drifting 1 px/frame) averages out to
# 0.17 and maxes out to 0.83. These numbers are how much each flag is trusted
# ON ITS OWN -- a brightness step has honest reasons to happen at a contact, so
# it can never carry a join past 0.5 by itself.
TRUST = dict(ambiguity=1.0, tightness=0.8, rest_odd=1.0, flux_jump=0.5)

REST_LO, REST_HI = 0.2, 0.9     # an ordinary bounce keeps this share of its speed
# How far outside the band counts as fully odd, and it is not symmetric. Below
# the band there is only 0.2 to fall through, and the bottom of it -- a "rise"
# that does not move -- is the clearest sign of all that this was a landing and
# not a bounce, so it has to be able to reach 1. Above the band an ember leaving
# faster than it arrived is just as wrong, but the scale is open-ended.
REST_SPAN_LO, REST_SPAN_HI = 0.2, 0.5
FLUX_SPAN = 2.0                 # |log2(flux ratio)| this big counts as fully odd


def _speed(dets, at_end):
    v = TJ._vel(dets, at_end)
    return None if v is None else float(np.hypot(*v))


def _flux(dets, at_end, n=3):
    """Median flux over a track's last (or first) few detections.

    A median over three, not the single outermost detection: the frame right at
    a contact is the one most likely to be clipped by the ground or merged with
    the ember's own glow."""
    part = dets[-n:] if at_end else dets[:n]
    vals = [float(d.flux) for d in part if np.isfinite(d.flux)]
    return float(np.median(vals)) if vals else float("nan")


def _outside(value, lo, hi, span_lo, span_hi=None):
    """0 inside [lo, hi], rising to 1 a span beyond either end."""
    if not np.isfinite(value):
        return 0.0
    span_hi = span_lo if span_hi is None else span_hi
    if value < lo:
        return float(min((lo - value) / span_lo, 1.0))
    if value > hi:
        return float(min((value - hi) / span_hi, 1.0))
    return 0.0


def join_rows(tracks, cfg: TJ.TrajConfig | None = None, scale=1.0):
    """One row per ACCEPTED join, with what makes it doubtful.

    tracks: as trajectory.build takes them (.id, .dets in frame order).
    scale:  width / 1920, like every pixel size in the kit.
    """
    cfg = cfg or TJ.TrajConfig()
    pairs, cand = TJ.hop_pairs(tracks, cfg, scale, return_candidates=True)
    per_end, per_start = {}, {}
    for _d, i, j, _gate in cand:
        per_end[i] = per_end.get(i, 0) + 1
        per_start[j] = per_start.get(j, 0) + 1
    gate_of = {(i, j): gate for _d, i, j, gate in cand}
    dist_of = {(i, j): d for d, i, j, _gate in cand}

    rows = []
    for i, j, (frame, x, y) in pairs:
        a, b = tracks[i], tracks[j]
        sa, sb = _speed(a.dets, True), _speed(b.dets, False)
        rest = float(sb / sa) if sa and sb is not None and sa > 1e-9 else float("nan")
        fa, fb = _flux(a.dets, True), _flux(b.dets, False)
        ratio = float(fb / fa) if fa and np.isfinite(fa) and fa > 1e-9 else float("nan")
        n_cand = per_end.get(i, 1)
        gate, dist = gate_of[(i, j)], dist_of[(i, j)]

        parts = dict(
            ambiguity=1.0 - 1.0 / max(n_cand, 1),
            tightness=float(min(dist / gate, 1.0)) if gate > 1e-9 else 0.0,
            rest_odd=_outside(rest, REST_LO, REST_HI, REST_SPAN_LO, REST_SPAN_HI),
            flux_jump=(0.0 if not np.isfinite(ratio) or ratio <= 0
                       else float(min(abs(np.log2(ratio)) / FLUX_SPAN, 1.0))),
        )
        rows.append(dict(
            from_track=int(a.id), to_track=int(b.id), frame=int(frame),
            x=round(float(x), 1), y=round(float(y), 1),
            n_candidates=int(n_cand), rival_starts=int(per_start.get(j, 1)),
            dist_px=round(float(dist), 2), gate_px=round(float(gate), 2),
            speed_in=round(sa, 2) if sa else float("nan"),
            speed_out=round(sb, 2) if sb else float("nan"),
            restitution=round(rest, 3), flux_ratio=round(ratio, 3),
            **{k: round(v, 3) for k, v in parts.items()},
            risk=round(max(TRUST[k] * v for k, v in parts.items()), 3),
            worst=max(parts, key=lambda k: TRUST[k] * parts[k]),
        ))
    return rows


def by_trajectory(traj_rows, joins):
    """{trajectory_id: (worst risk, mean risk, n_joins)} from trajectories.csv rows.

    A trajectory is only as good as its weakest join, so the worst one is what
    orders them; the mean is there for a trajectory with many hops, where one
    doubtful join among eight is a different thing from one among one."""
    risk_of = {(r["from_track"], r["to_track"]): r["risk"] for r in joins}
    by_from = {}
    for (i, _j), v in risk_of.items():
        by_from.setdefault(i, []).append(v)
    out = {}
    for r in traj_rows:
        ids = [int(t) for t in str(r.get("track_ids", "")).split() if t.lstrip("-").isdigit()]
        vals = [v for i in ids[:-1] for v in by_from.get(i, [])]
        out[int(r["trajectory_id"])] = (
            (round(max(vals), 3), round(float(np.mean(vals)), 3), len(vals)) if vals
            else (0.0, 0.0, 0))
    return out


def annotate(traj_rows, joins):
    """Add risk_worst / risk_mean / n_joins_scored to trajectory rows, in place."""
    table = by_trajectory(traj_rows, joins)
    for r in traj_rows:
        w, m, n = table[int(r["trajectory_id"])]
        r["risk_worst"], r["risk_mean"], r["n_joins_scored"] = w, m, n
    return traj_rows


# ---------------------------------------------------------------------------
# against ground truth: does a bounce come back as ONE ember?
# ---------------------------------------------------------------------------
# synth.SaltationSim keeps a particle's id through every ground contact, so a
# synthetic clip knows the answer the tags cannot: which pieces belong to the
# same ember. What follows measures the join rules against that, which is the
# only way to put a number on "if an ember bounces, does it stay one ID".
#
# What this canNOT see: the simulator's embers bounce until they leave the
# frame or fade, and never come to rest. The failure found on real footage --
# a fall joined to something that has stopped moving (finding 16) -- therefore
# cannot occur here. A good score below is necessary, not sufficient.

def bounce_frames(gt, eps=1e-6):
    """{ember id: [frames where it turned from going down to going up]}.

    Read off the ground-truth positions rather than recorded by the simulator,
    so it measures the same thing the tracker has to work from."""
    seqs = {}
    for f, row in enumerate(gt):
        for g in row:
            seqs.setdefault(int(g["track_id"]), []).append((f, float(g["y"])))
    out = {}
    for tid, pts in seqs.items():
        pts.sort()
        hits = []
        for k in range(1, len(pts) - 1):
            down = pts[k][1] - pts[k - 1][1] > eps
            up = pts[k + 1][1] - pts[k][1] < -eps
            if down and up:
                hits.append(pts[k][0])
        if hits:
            out[tid] = hits
    return out


def pieces_from_truth(gt, min_len=2):
    """Cut every true ember at its own bounces, as a perfect tracker would.

    Returns (tracks, owner, true_joins):
      tracks     -- one per flight segment, with made-up ids
      owner      -- {piece id: true ember id}
      true_joins -- {(piece id, next piece id)} that a correct joiner must make

    Pieces shorter than min_len are dropped, and a join is only required where
    BOTH its pieces survived: the joiner cannot be marked down for a bounce
    whose pieces were never there to join."""
    from .detect import Detection
    from .track import Track

    bounces = bounce_frames(gt)
    seqs = {}
    for f, row in enumerate(gt):
        for g in row:
            seqs.setdefault(int(g["track_id"]), []).append((f, g))
    tracks, owner, true_joins = [], {}, set()
    nxt = 0
    for tid in sorted(seqs):
        pts = sorted(seqs[tid])
        cuts = set(bounces.get(tid, []))
        runs, cur = [], []
        for f, g in pts:
            cur.append((f, g))
            if f in cuts:                    # the contact ends the descent
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        kept = []
        for run in runs:
            if len(run) < min_len:
                kept.append(None)            # a hole: no join can be required across it
                continue
            dets = [Detection(f, float(g["x"]), float(g["y"]), float(g.get("L", 6.0)), 2.0,
                              float(g.get("theta", 0.0)), float(g.get("peak_lin", 1.0)) * 255,
                              20, float(g.get("peak_lin", 1.0)) * 500)
                    for f, g in run]
            tracks.append(Track(nxt, dets))
            owner[nxt] = tid
            kept.append(nxt)
            nxt += 1
        for a, b in zip(kept, kept[1:]):
            if a is not None and b is not None:
                true_joins.add((a, b))
    return tracks, owner, true_joins


#: the rules a candidate join has to pass, in the order hop_pairs applies them
MISS_REASONS = ("fall_not_down", "rise_not_up", "rise_too_fast", "turns_back",
                "too_far", "lost_to_another")


def explain_misses(tracks, true_joins, cfg: TJ.TrajConfig | None = None, scale=1.0):
    """For each join that SHOULD have been made but was not, the first rule
    that stopped it. "26% recall" is a score; this is what to do about it."""
    cfg = cfg or TJ.TrajConfig()
    by_id = {t.id: t for t in tracks}
    pairs, _cand = TJ.hop_pairs(tracks, cfg, scale, return_candidates=True)
    made = {(tracks[i].id, tracks[j].id) for i, j, _c in pairs}
    counts = {r: 0 for r in MISS_REASONS}
    for a_id, b_id in sorted(true_joins):
        if (a_id, b_id) in made:
            continue
        a, b = by_id[a_id], by_id[b_id]
        va, vb = TJ._vel(a.dets, True), TJ._vel(b.dets, False)
        if va is None or vb is None:
            counts["fall_not_down"] += 1
            continue
        sa, sb = float(np.hypot(*va)), float(np.hypot(*vb))
        gap = b.dets[0].frame - a.dets[-1].frame
        d = float(np.hypot(b.dets[0].x - a.dets[-1].x, b.dets[0].y - a.dets[-1].y))
        if not TJ.vertical_ok(va, cfg, scale):
            counts["fall_not_down"] += 1
        elif not TJ.vertical_ok(vb, cfg, scale, rising=True):
            counts["rise_not_up"] += 1
        elif not 1 <= gap <= cfg.max_gap:
            counts["lost_to_another" if gap < 1 else "too_far"] += 1
        elif sb > cfg.speed_ratio * sa + 1.0:
            counts["rise_too_fast"] += 1
        elif va[0] * vb[0] < -cfg.reverse_frac * sa * sb:
            counts["turns_back"] += 1
        elif d > (sa + sb) * gap * 0.75 + cfg.near_px * scale:
            counts["too_far"] += 1
        else:
            counts["lost_to_another"] += 1       # passed everything; the greedy
        #                                          matcher spent an end elsewhere
    return counts


def score_rules(gt, cfg: TJ.TrajConfig | None = None, scale=1.0, min_len=2):
    """Run the joiner on perfectly tracked pieces: does it put the bounces back?

    No detector, no tracker, no rendering -- just the join rules against known
    truth, which is what isolates a rule change from everything else."""
    cfg = cfg or TJ.TrajConfig()
    tracks, owner, true_joins = pieces_from_truth(gt, min_len)
    if not tracks:
        return dict(pieces=0, true_joins=0, made=0, correct=0,
                    join_recall=float("nan"), join_precision=float("nan"),
                    embers_bouncing=0, embers_whole=0, whole_rate=float("nan"),
                    trajectories=0, mixed=0, mixed_rate=float("nan"))
    by_index = {i: t.id for i, t in enumerate(tracks)}
    pairs = TJ.hop_pairs(tracks, cfg, scale)
    made = {(by_index[i], by_index[j]) for i, j, _c in pairs}
    correct = made & true_joins

    rows, traj_of = TJ.build(tracks, None, cfg, scale=scale)
    members = {}
    for pid, tjid in traj_of.items():
        members.setdefault(tjid, []).append(pid)
    bouncing = {owner[a] for a, _b in true_joins}
    whole = 0
    for tid in bouncing:
        mine = {p for p, o in owner.items() if o == tid}
        if len({traj_of[p] for p in mine}) == 1:
            whole += 1
    mixed = sum(1 for ps in members.values() if len({owner[p] for p in ps}) > 1)
    return dict(
        pieces=len(tracks), true_joins=len(true_joins), made=len(made), correct=len(correct),
        join_recall=len(correct) / len(true_joins) if true_joins else float("nan"),
        join_precision=len(correct) / len(made) if made else float("nan"),
        embers_bouncing=len(bouncing), embers_whole=whole,
        whole_rate=whole / len(bouncing) if bouncing else float("nan"),
        trajectories=len(rows), mixed=mixed,
        mixed_rate=mixed / len(rows) if rows else float("nan"),
        misses=explain_misses(tracks, true_joins, cfg, scale))
